"""
ablation_table.py
=================
Fixed-parameter ablation for IA-KHTM on the held-out eval scenarios.

Protocol (matches main evaluation / seed-robustness scoring)
------------------------------------------------------------
  - Fixed calibrated SA and IA parameters
  - Fixed held-out eval scenarios (prefer saved eval JSON)
  - Fixed RNG: ``RANDOM_SEED + scenario_index`` (default seed 42)
  - For every variant: generate → truncate gen to real future length →
    score both real and gen over ``T_eval = min(real_len, BENCHMARK_EVAL_HORIZON)``
  - All variants are regenerated under this rule (no mixing with
    saved calibration rollouts by default)

IA leave-one-out table (paper Table VI)
---------------------------------------
  1. SA-KHTM                 — no gap, no proximity, default sharing
  2. IA-KHTM without gap     — proximity + calibrated sharing
  3. IA-KHTM without proximity — gap + calibrated sharing
  4. IA-KHTM without sharing — gap + proximity, default sharing
  5. Full IA-KHTM            — gap + proximity + calibrated sharing

SA leave-one-out table (interaction off; calibrated SA weights)
---------------------------------------------------------------
  1. Full SA-KHTM            — all calibrated SA weights
  2. − movement history      — ``w_hist_seq=0``, ``lambda_hist=0``
  3. − lateral regularization — ``w_lateral=0``
  4. − U-turn control        — ``w_uturn=0``
  5. − inertia/speed         — ``w_inertia=0``

Also writes a p_share sensitivity sweep (gap+proximity fixed at calibrated
weights; only cell_sharing_prob varies).

``Proximity`` = the close-proximity conflict term (``w_conflict`` in code).

Outputs
-------
  <results_root>/Analysis/ablation/
    direction_{A,B}/ablation_direction{X}.csv|.json
    direction_{A,B}/ablation_sa_direction{X}.csv|.json
    ablation_summary_both_directions.csv
    ablation_sa_summary_both_directions.csv
    ablation_summary.txt               # IA + SA plain-text tables
    ablation.log                       # full console log + final summary
    ablation_table.tex                 # IA leave-one-out physical metrics
    ablation_sa_table.tex              # SA leave-one-out table
    ablation_table_errors.tex          # |gen − real| errors (legacy view)
    pshare_sensitivity_*.csv|.tex

Usage
-----
  python Analysis/ablation_table.py
  python Analysis/ablation_table.py --directions A --skip-pshare
  python Analysis/ablation_table.py --skip-sa-ablation
  python Analysis/ablation_table.py --workers -1   # all CPU cores (default)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent

DEFAULT_RESULTS_ROOT = "khtm_outputs"

# Shared state for ProcessPool ablation workers (set via initializer).
_ABLATION_POOL_STATE: Dict[str, Any] = {}


def resolve_n_workers(n_workers: int = -1) -> int:
    """``-1`` / None → all logical CPUs; otherwise clamp to ``[1, cpu_count]``."""
    cpu = os.cpu_count() or 1
    if n_workers is None or int(n_workers) < 0:
        return int(cpu)
    return max(1, min(int(n_workers), int(cpu)))


def _init_ablation_pool(state: Dict[str, Any]) -> None:
    global _ABLATION_POOL_STATE
    _ABLATION_POOL_STATE = state
    root = state.get("project_root")
    if root and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    analysis = state.get("analysis_dir")
    if analysis and str(analysis) not in sys.path:
        sys.path.insert(0, str(analysis))

# Columns printed / written to ablation_summary.txt
# (label, gen/model column, digits, optional real_* column)
SUMMARY_DISPLAY_COLS: Tuple[Tuple[str, str, int, Optional[str]], ...] = (
    ("Conflict", "gen_conflict_rate", 4, "real_conflict_rate"),
    ("Mean NN", "gen_mean_nn_distance", 3, "real_mean_nn_distance"),
    ("P10 NN", "gen_p10_nn_distance", 3, "real_p10_nn_distance"),
    ("Same-cell", "gen_avg_same_cell_conflicts", 4, "real_avg_same_cell_conflicts"),
    ("PhysErr", "physical_error_score", 4, None),
    ("BLEU-2", "bleu2", 4, None),
    ("w_gap", "param_w_gap", 4, None),
    ("w_conf", "param_w_conflict", 4, None),
    ("p_share", "param_cell_sharing_prob", 4, None),
)

# SA leave-one-out table: same metrics, SA weight columns instead of IA weights.
SUMMARY_DISPLAY_COLS_SA: Tuple[Tuple[str, str, int, Optional[str]], ...] = (
    ("Conflict", "gen_conflict_rate", 4, "real_conflict_rate"),
    ("Mean NN", "gen_mean_nn_distance", 3, "real_mean_nn_distance"),
    ("P10 NN", "gen_p10_nn_distance", 3, "real_p10_nn_distance"),
    ("Same-cell", "gen_avg_same_cell_conflicts", 4, "real_avg_same_cell_conflicts"),
    ("PhysErr", "physical_error_score", 4, None),
    ("BLEU-2", "bleu2", 4, None),
    ("w_hist", "param_w_hist_seq", 3, None),
    ("w_lat", "param_w_lateral", 3, None),
    ("w_uturn", "param_w_uturn", 3, None),
    ("w_inrt", "param_w_inertia", 3, None),
)


class _Tee:
    """Write stdout to console and a log file simultaneously."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._stdout = sys.stdout
        self._file: TextIO = open(path, "w", encoding="utf-8", buffering=1)

    def write(self, text: str) -> int:
        self._stdout.write(text)
        self._stdout.flush()
        self._file.write(text)
        self._file.flush()
        return len(text)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        sys.stdout = self._stdout
        self._file.close()


def _fmt_metric(val: Any, digits: int) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _pad_table(headers: List[str], rows_str: List[List[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows_str:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    sep = "  ".join("-" * w for w in widths)
    hdr = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    lines = [hdr, sep]
    for row in rows_str:
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    return "\n".join(lines) + "\n"


def format_summary_table(
    df: pd.DataFrame,
    display_cols: Optional[Tuple[Tuple[str, str, int, Optional[str]], ...]] = None,
) -> str:
    """Plain-text ablation table: Real (data) row per direction, then variants."""
    if df.empty:
        return "(no rows)\n"

    cols = display_cols if display_cols is not None else SUMMARY_DISPLAY_COLS
    headers = ["Dir", "Variant"] + [h for h, _, _, _ in cols]
    rows_str: List[List[str]] = []

    # Preserve first-seen direction order from the dataframe.
    directions = list(dict.fromkeys(str(d) for d in df["direction"].tolist()))
    for direction in directions:
        sub = df[df["direction"].astype(str) == direction]
        if sub.empty:
            continue
        r0 = sub.iloc[0]
        real_row = [direction, "Real (data)"]
        for _, _gen_key, digits, real_key in cols:
            if real_key and real_key in r0.index:
                real_row.append(_fmt_metric(r0[real_key], digits))
            else:
                real_row.append("—")
        rows_str.append(real_row)

        for _, r in sub.iterrows():
            row = [direction, str(r.get("label", ""))]
            for _, key, digits, _ in cols:
                row.append(_fmt_metric(r[key], digits) if key in r.index else "—")
            rows_str.append(row)

    return _pad_table(headers, rows_str)


def format_sa_summary_table(df: pd.DataFrame) -> str:
    """Plain-text SA leave-one-out ablation table."""
    return format_summary_table(df, display_cols=SUMMARY_DISPLAY_COLS_SA)


def format_pshare_summary_table(df: pd.DataFrame) -> str:
    """Plain-text p_share sensitivity table (Real row once per direction)."""
    if df.empty:
        return ""
    # (header, gen/model col, digits, optional real col)
    cols: List[Tuple[str, str, Optional[int], Optional[str]]] = [
        ("Dir", "direction", None, None),
        ("Variant / p_share", "_label", None, None),
        ("Conflict", "gen_conflict_rate", 4, "real_conflict_rate"),
        ("Mean NN", "gen_mean_nn_distance", 3, "real_mean_nn_distance"),
        ("P10 NN", "gen_p10_nn_distance", 3, "real_p10_nn_distance"),
        ("Same-cell", "gen_avg_same_cell_conflicts", 4, "real_avg_same_cell_conflicts"),
        ("BLEU-2", "bleu2", 4, None),
        ("PhysErr", "physical_error_score", 4, None),
    ]
    headers = [h for h, _, _, _ in cols]
    rows_str: List[List[str]] = []
    directions = list(dict.fromkeys(str(d) for d in df["direction"].tolist()))
    for direction in directions:
        sub = df[df["direction"].astype(str) == direction]
        if sub.empty:
            continue
        r0 = sub.iloc[0]
        real_row: List[str] = []
        for h, key, digits, real_key in cols:
            if key == "direction":
                real_row.append(direction)
            elif key == "_label":
                real_row.append("Real (data)")
            elif real_key and real_key in r0.index:
                real_row.append(_fmt_metric(r0[real_key], int(digits or 3)))
            else:
                real_row.append("—")
        rows_str.append(real_row)

        for _, r in sub.iterrows():
            row = []
            for h, key, digits, _real in cols:
                if key == "direction":
                    row.append(direction)
                elif key == "_label":
                    p = r.get("param_cell_sharing_prob", float("nan"))
                    row.append(_fmt_metric(p, 4) if "param_cell_sharing_prob" in r.index else "—")
                elif digits is None:
                    row.append(str(r.get(key, "")))
                else:
                    row.append(_fmt_metric(r[key], digits) if key in r.index else "—")
            rows_str.append(row)

    return _pad_table(headers, rows_str)


def write_summary_txt(
    df: pd.DataFrame,
    path: Path,
    *,
    dataset: str,
    directions: Sequence[str],
    eval_horizon: Any = "?",
    pshare_df: Optional[pd.DataFrame] = None,
    sa_df: Optional[pd.DataFrame] = None,
) -> None:
    """Write a standalone summary .txt (easy to open / share)."""
    lines = [
        f"Ablation summary — {dataset}",
        "Protocol: fixed SA/IA calib params; fixed held-out eval scenarios;",
        "  all variants regenerated; scoring matches main evaluation:",
        "  truncate gen to real future length, then T_eval = min(real_len, horizon).",
        f"Directions: {list(directions)}",
        f"Eval horizon: {eval_horizon} steps",
        f"IA variants: {[lab for _, lab in VARIANTS]}",
        f"SA variants: {[lab for _, lab in SA_VARIANTS]}",
        "",
        "IA ablation (raw physical metrics + BLEU-2)",
        "",
        format_summary_table(df).rstrip(),
        "",
    ]
    if sa_df is not None and not sa_df.empty:
        lines.extend([
            "SA ablation (leave-one-out; interaction off; same scoring protocol)",
            "",
            format_sa_summary_table(sa_df).rstrip(),
            "",
        ])
    if pshare_df is not None and not pshare_df.empty:
        lines.extend([
            "p_share sensitivity (gap + proximity fixed at calibrated weights)",
            "",
            format_pshare_summary_table(pshare_df).rstrip(),
            "",
        ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary_table(df: pd.DataFrame) -> None:
    """Print the IA summary table (also captured by the log Tee)."""
    print("\n" + "=" * 72)
    print("SUMMARY TABLE (IA ablation variants)")
    print("=" * 72)
    print(format_summary_table(df), end="")
    print("=" * 72)


def print_sa_summary_table(df: pd.DataFrame) -> None:
    """Print the SA leave-one-out summary table."""
    print("\n" + "=" * 72)
    print("SUMMARY TABLE (SA ablation variants)")
    print("=" * 72)
    print(format_sa_summary_table(df), end="")
    print("=" * 72)

# Paper Table VI leave-one-out. "Proximity" = w_conflict (close-proximity term).
VARIANTS: Tuple[Tuple[str, str], ...] = (
    ("sa_khtm", "SA-KHTM"),
    ("ia_without_gap", "IA-KHTM without gap"),
    ("ia_without_proximity", "IA-KHTM without proximity"),
    ("ia_without_sharing", "IA-KHTM without sharing"),
    ("full_ia_khtm", "Full IA-KHTM"),
)

# SA leave-one-out (interaction off). Keys used in param / JSON outputs.
SA_VARIANTS: Tuple[Tuple[str, str], ...] = (
    ("sa_full", "Full SA-KHTM"),
    ("sa_no_history", "− movement history"),
    ("sa_no_lateral", "− lateral regularization"),
    ("sa_no_uturn", "− U-turn control"),
    ("sa_no_inertia", "− inertia/speed"),
)

# Optional load from calibration rollouts (``--use-saved-rollouts``).
SAVED_ROLLOUT_VARIANT_FIELDS: Dict[str, str] = {
    "full_ia_khtm": "generated_with_interaction",
}

ABLATION_PHYSICAL_METRICS: Tuple[str, ...] = (
    "conflict_rate",
    "mean_nn_distance",
    "p10_nn_distance",
    "avg_same_cell_conflicts",
    "ego_mean_nn_distance",
    "mean_occ_per_active_cell",
)

PHYSICAL_SCORE_COMPONENTS: Tuple[str, ...] = (
    "conflict_rate",
    "mean_nn_distance",
    "p10_nn_distance",
    "avg_same_cell_conflicts",
)

# Default p_share sensitivity grid (calibrated value is always inserted).
DEFAULT_PSHARE_GRID: Tuple[float, ...] = (0.25, 0.35, 0.45, 0.50, 0.55, 0.60)


def _load_khtm_module():
    path = PROJECT_ROOT / "khtm_model.py"
    spec = importlib.util.spec_from_file_location("khtm_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["khtm_model"] = mod
    spec.loader.exec_module(mod)
    return mod


def _khtm_direction_subdirs(model_run_label: str = "") -> List[str]:
    subs: List[str] = []
    if model_run_label:
        subs.append(model_run_label)
    if "" not in subs:
        subs.append("")
    subs.append("calibrate_interaction")
    seen: set[str] = set()
    out: List[str] = []
    for s in subs:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _direction_param_paths(
    results_root: Path,
    direction: str,
    model_run_label: str = "",
) -> List[Path]:
    paths: List[Path] = []
    for sub in _khtm_direction_subdirs(model_run_label):
        paths.append(
            results_root / sub / f"direction_{direction}"
            if sub else results_root / f"direction_{direction}"
        )
    paths.append(results_root / "calibrate_interaction" / f"direction_{direction}")
    return paths


def _has_calibration_outputs(
    results_root: Path,
    model_run_label: str = "",
) -> bool:
    for direction in ("A", "B"):
        for base in _direction_param_paths(results_root, direction, model_run_label):
            for name in (
                f"interaction_params_direction{direction}.json",
                f"interaction_params_calibrated_direction{direction}.json",
            ):
                if (base / name).is_file():
                    return True
    return False


def _load_sa_params_json(
    results_root: Path,
    direction: str,
    model_run_label: str,
    fallback: Dict[str, float],
) -> Dict[str, float]:
    candidates = [
        results_root / "calibrate_single_agent" / f"direction_{direction}"
        / f"sa_params_direction{direction}.json",
    ]
    candidates.extend(
        p / f"sa_params_direction{direction}.json"
        for p in _direction_param_paths(results_root, direction, model_run_label)
    )
    for path in candidates:
        if path.is_file():
            with open(path, encoding="utf-8") as f:
                obj = json.load(f)
            sa = obj.get("sa_params", obj)
            return {k: float(v) for k, v in sa.items() if isinstance(v, (int, float))}
    return dict(fallback)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_results_root(name: str, model_run_label: str) -> Path:
    p = Path(name)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.is_dir():
        raise FileNotFoundError(f"Results root not found: {p}")
    if not _has_calibration_outputs(p, model_run_label):
        raise FileNotFoundError(
            f"No calibration outputs under {p}. "
            "Run khtm_calibrate_interaction.py (Stage 2) first."
        )
    return p


def load_single_agent_params(
    results_root: Path,
    direction: str,
    model_run_label: str,
) -> Dict[str, float]:
    params = _load_sa_params_json(results_root, direction, model_run_label, {})
    if not params:
        raise FileNotFoundError(
            f"Calibrated SA params not found for direction {direction} under {results_root}. "
            "Run khtm_calibrate_single_agent.py first; do not run ablation with fallback parameters."
        )
    print(f"[LOAD] SA params direction {direction} (from calibration outputs)")
    return params


def load_interaction_params(
    results_root: Path,
    direction: str,
    model_run_label: str,
) -> Dict[str, float]:
    names = (
        f"interaction_params_direction{direction}.json",
        f"interaction_params_calibrated_direction{direction}.json",
    )
    for base in _direction_param_paths(results_root, direction, model_run_label):
        for name in names:
            path = base / name
            if not path.is_file():
                continue
            print(f"[LOAD] Interaction params direction {direction}: {path}")
            obj = read_json(path)
            if "best_interaction_params" in obj:
                obj = obj["best_interaction_params"]
            out = {k: float(v) for k, v in obj.items() if isinstance(v, (int, float))}
            if "cell_sharing_prob" not in out:
                raise FileNotFoundError(
                    f"{path} has no cell_sharing_prob. "
                    "Re-run khtm_calibrate_interaction.py before ablation."
                )
            return out

    raise FileNotFoundError(
        f"Calibrated interaction params not found for direction {direction} under {results_root}. "
        "Run khtm_calibrate_interaction.py (Stage 2 of run_all.py) first."
    )


def find_calibration_rollouts_path(
    results_root: Path,
    direction: str,
    model_run_label: str = "",
) -> Optional[Path]:
    """Path to rollouts saved during interaction calibration (main table source)."""
    for base in _direction_param_paths(results_root, direction, model_run_label):
        path = base / "scenario_evaluation" / f"rollouts_direction{direction}.json"
        if path.is_file():
            return path
    return None


def load_calibration_rollouts(path: Path) -> Dict[int, Dict[str, Any]]:
    items = read_json(path)
    if not isinstance(items, list):
        raise ValueError(f"Expected list in {path}")
    return {int(item["scenario_index"]): item for item in items}


def find_calibration_eval_summary_path(
    results_root: Path,
    direction: str,
    model_run_label: str = "",
) -> Optional[Path]:
    for base in _direction_param_paths(results_root, direction, model_run_label):
        path = base / "scenario_evaluation" / f"scenario_evaluation_direction{direction}.json"
        if path.is_file():
            return path
    return None


def make_ablation_variant_params(
    sa_params: Dict[str, float],
    interaction_params: Dict[str, float],
    default_csp: float,
) -> Dict[str, Dict[str, float]]:
    """Build param dicts for paper IA leave-one-out (+ helpers).

    Paper Table VI keys: ``sa_khtm``, ``ia_without_gap``,
    ``ia_without_proximity``, ``ia_without_sharing``, ``full_ia_khtm``.

    ``sharing_only`` is retained for seed-robustness / comparison helpers
    (not part of the IA ablation table).

    ``default_csp`` = hardcoded SA sharing baseline (``without sharing`` means
    not using the calibrated ``p_share``). ``Proximity`` maps to ``w_conflict``.
    """
    calibrated_csp = float(interaction_params["cell_sharing_prob"])
    w_gap = float(interaction_params.get("w_gap", 0.0))
    w_conflict = float(interaction_params.get("w_conflict", 0.0))

    spacing = {
        k: float(interaction_params[k])
        for k in ("target_median_nn", "target_mean_nn")
        if k in interaction_params
    }

    def _pack(w_g: float, w_c: float, csp: float) -> Dict[str, float]:
        # Mirror khtm_model scenario-eval packing: SA params + spacing + weights.
        return {
            **sa_params,
            **spacing,
            "w_gap": float(w_g),
            "w_conflict": float(w_c),
            "cell_sharing_prob": float(csp),
        }

    return {
        "sa_khtm": _pack(0.0, 0.0, default_csp),
        "sharing_only": _pack(0.0, 0.0, calibrated_csp),
        "ia_without_gap": _pack(0.0, w_conflict, calibrated_csp),
        "ia_without_proximity": _pack(w_gap, 0.0, calibrated_csp),
        "ia_without_sharing": _pack(w_gap, w_conflict, default_csp),
        "full_ia_khtm": _pack(w_gap, w_conflict, calibrated_csp),
    }


def make_sa_ablation_variant_params(
    sa_params: Dict[str, float],
    interaction_params: Dict[str, float],
    default_csp: float,
) -> Dict[str, Dict[str, float]]:
    """Build SA leave-one-out param dicts (interaction held at SA-KHTM baseline).

    Same fixed-parameter protocol as IA ablation: calibrated weights stay on
    except the ablated SA component, which is zeroed. Interaction is off
    (``w_gap=0``, ``w_conflict=0``, default sharing) for every SA variant.
    """
    spacing = {
        k: float(interaction_params[k])
        for k in ("target_median_nn", "target_mean_nn")
        if k in interaction_params
    }

    def _pack(**sa_overrides: float) -> Dict[str, float]:
        params = {
            **sa_params,
            **spacing,
            "w_gap": 0.0,
            "w_conflict": 0.0,
            "cell_sharing_prob": float(default_csp),
        }
        params.update({k: float(v) for k, v in sa_overrides.items()})
        return params

    return {
        "sa_full": _pack(),
        "sa_no_history": _pack(w_hist_seq=0.0, lambda_hist=0.0),
        "sa_no_lateral": _pack(w_lateral=0.0),
        "sa_no_uturn": _pack(w_uturn=0.0),
        "sa_no_inertia": _pack(w_inertia=0.0),
    }


def pshare_grid(
    calibrated_csp: float,
    grid: Sequence[float] = DEFAULT_PSHARE_GRID,
) -> List[float]:
    vals = sorted({round(float(v), 4) for v in list(grid) + [float(calibrated_csp)]})
    return vals


def prepare_direction_data(mod, direction: str, scenario_split_seed: int) -> Dict[str, Any]:
    """Build transition data from the SA train split used by the main pipeline.

    Prefer the vehicle-level split manifest (same as ``khtm_model`` calibration /
    scenario evaluation). Fall back to random fraction split only if no manifest.
    """
    centroids, polygons, bbox = mod.load_voronoi(mod.VORONOI_JSON[direction])
    trajectories = mod.load_trajectories(mod.TRAJ_JSON[direction])

    if trajectories and "road_coverage_pct" in trajectories[0]:
        trajectories = [r for r in trajectories if r.get("road_coverage_pct", 0) >= 60.0]
        print(f"[FILTER] Direction {direction}: {len(trajectories)} trajectories (>=60% road coverage)")
    else:
        trajectories = [r for r in trajectories if len(set(r["cell_sequence"])) > 40]
        print(f"[FILTER] Direction {direction}: {len(trajectories)} trajectories (>40 unique cells)")

    manifest_path = None
    resolve = getattr(mod, "resolve_vehicle_split_manifest", None)
    if callable(resolve):
        manifest_path = resolve(None)

    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = mod.load_vehicle_split_manifest(manifest_path)
        traj_train, traj_eval = mod.split_trajectories_by_vehicle_manifest(
            trajectories, manifest,
        )
        print(
            f"[SPLIT] Vehicle-manifest SA transitions  train={len(traj_train)}  "
            f"eval={len(traj_eval)}  ← {Path(manifest_path).name}"
        )
    else:
        traj_train, traj_eval = mod.split_trajectories_train_eval(
            trajectories,
            train_fraction=mod.SCENARIO_TRAIN_FRACTION,
            seed=scenario_split_seed,
        )
        print(
            f"[SPLIT] Random SA transitions  train={len(traj_train)}  "
            f"eval={len(traj_eval)}  seed={scenario_split_seed}"
        )

    transition_counts = mod.build_transition_counts(traj_train)
    neighbors = mod.build_neighbor_set(transition_counts)
    cell_kinematics = mod.build_cell_kinematics(traj_train)
    max_history_order = getattr(mod, "MAX_HISTORY_ORDER", 3)
    higher_order_counts = mod.build_higher_order_transition_counts(
        traj_train,
        max_order=max_history_order,
    )
    transition_counts, neighbors, higher_order_counts, cell_kinematics = (
        mod.sanitize_model_graph(
            centroids,
            transition_counts,
            neighbors=neighbors,
            higher_order_counts=higher_order_counts,
            cell_kinematics=cell_kinematics,
        )
    )
    norm_stats = mod.compute_normalization_stats(traj_train)
    mean_step_len, std_step_len = mod.compute_step_length_stats(transition_counts, centroids)

    return {
        "centroids": centroids,
        "polygons": polygons,
        "bbox": bbox,
        "transition_counts": transition_counts,
        "neighbors": neighbors,
        "cell_kinematics": cell_kinematics,
        "norm_stats": norm_stats,
        "mean_step_len": mean_step_len,
        "std_step_len": std_step_len,
        "higher_order_counts": higher_order_counts,
        "max_history_order": max_history_order,
    }


def load_eval_scenarios(mod, direction: str, scenario_split_seed: int) -> List[Dict[str, Any]]:
    df = mod.load_tracks_dataframe(mod.RAW_TRACKS_PATH)
    scenarios_all = mod.build_real_interaction_scenarios(
        df=df,
        direction=direction,
        n_agents=mod.SCENARIO_N_AGENTS,
        radius_m=mod.SCENARIO_RADIUS_M,
        future_horizon=mod.SCENARIO_MAX_FUTURE_STEPS,
        min_future_steps=mod.SCENARIO_MIN_FUTURE_STEPS,
        max_future_steps=mod.SCENARIO_MAX_FUTURE_STEPS,
        max_scenarios=None,
    )
    train_scenarios, eval_scenarios = mod.select_train_eval_scenarios(
        scenarios_all,
        total_to_use=mod.SCENARIO_TOTAL_TO_USE,
        train_fraction=mod.SCENARIO_TRAIN_FRACTION,
        seed=scenario_split_seed,
    )
    print(
        f"[SCENARIOS] Direction {direction}: pool={len(scenarios_all)}, "
        f"train={len(train_scenarios)}, eval={len(eval_scenarios)} "
        f"(seed={scenario_split_seed})"
    )
    return eval_scenarios


def _find_saved_eval_scenarios(results_root: Path, direction: str) -> Optional[Path]:
    candidates = [
        results_root / f"direction_{direction}" / "scenario_evaluation"
        / f"scenarios_eval_only_direction{direction}.json",
        results_root / "calibrate_interaction" / f"direction_{direction}"
        / "scenario_evaluation" / f"scenarios_eval_only_direction{direction}.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_fixed_eval_scenarios(
    mod,
    results_root: Path,
    direction: str,
    scenario_split_seed: int,
    max_scenarios: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Prefer saved eval-split scenarios so the test set matches the main tables."""
    saved = _find_saved_eval_scenarios(results_root, direction)
    if saved is not None:
        with open(saved, encoding="utf-8") as f:
            scenarios = json.load(f)
        if not isinstance(scenarios, list):
            raise ValueError(f"Expected list of scenarios in {saved}")
        print(f"[LOAD] Fixed eval scenarios ({len(scenarios)}) ← {saved}")
    else:
        print(
            f"[WARN] No saved eval-scenario JSON for direction {direction}; "
            f"rebuilding with split seed={scenario_split_seed}"
        )
        scenarios = load_eval_scenarios(mod, direction, scenario_split_seed)

    if max_scenarios is not None:
        scenarios = scenarios[: max(1, int(max_scenarios))]
        print(f"[CAP] Using first {len(scenarios)} eval scenarios (--max-scenarios)")
    return scenarios


def average_metric_dict(dicts: List[Dict[str, float]]) -> Dict[str, float]:
    if not dicts:
        return {}
    out: Dict[str, float] = {}
    for k in dicts[0].keys():
        vals = np.array([d.get(k, np.nan) for d in dicts], dtype=float)
        out[k] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
    return out


def compute_physical_error_score(result: Dict[str, Any]) -> float:
    """
    Combined normalized physical error vs real (lower is better).

    Sum of:
      |Δ conflict_rate|
      + |Δ mean_nn| / real_mean_nn
      + |Δ p10_nn| / max(real_p10_nn, 1e-6)
      + |Δ avg_same_cell_conflicts|   (same Voronoi-cell co-occupancy, not crash conflict)
    """
    real = result.get("real", {})
    e_cr = result.get("abs_error_conflict_rate")
    e_mnn = result.get("abs_error_mean_nn_distance")
    e_p10 = result.get("abs_error_p10_nn_distance")
    e_sc = result.get("abs_error_avg_same_cell_conflicts")

    components = (e_cr, e_mnn, e_p10, e_sc)
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in components):
        return float("nan")

    real_mnn = float(real.get("mean_nn_distance", float("nan")))
    real_p10 = float(real.get("p10_nn_distance", float("nan")))
    if math.isnan(real_mnn) or real_mnn <= 0.0 or math.isnan(real_p10):
        return float("nan")

    norm_mnn = float(e_mnn) / real_mnn
    norm_p10 = float(e_p10) / max(real_p10, 1e-6)
    return float(e_cr) + norm_mnn + norm_p10 + float(e_sc)


def _align_gen_to_real_length(
    gen_group: List[List[int]],
    real_group: List[List[int]],
) -> List[List[int]]:
    """Per-agent truncate generated trajs to real future length (main eval rule)."""
    return [
        g[: len(r)] if len(g) >= len(r) else g
        for g, r in zip(gen_group, real_group)
    ]


def _horizon_groups(
    mod,
    real_group: List[List[int]],
    gen_group: List[List[int]],
    horizon: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Match main ``run_model_on_real_scenarios`` + ``evaluate_scenario_results``.

    1. Truncate each generated traj to its real future length.
    2. Truncate both real and gen to ``BENCHMARK_EVAL_HORIZON``.

    Effective score window per agent: ``T_eval = min(len(real), horizon)``.
    """
    gen_aligned = _align_gen_to_real_length(gen_group, real_group)
    return (
        mod.truncate_cell_trajectory_group(real_group, horizon),
        mod.truncate_cell_trajectory_group(gen_aligned, horizon),
    )


def _score_scenario_groups(
    mod,
    real_group: List[List[int]],
    gen_group: List[List[int]],
    centroids: np.ndarray,
    horizon: int,
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    real_h, gen_h = _horizon_groups(mod, real_group, gen_group, horizon)
    real_m = mod.compute_group_interaction_metrics(real_h, centroids)
    gen_m = mod.compute_group_interaction_metrics(gen_h, centroids)
    bleu = mod._mean_bleu_multiagent_vs_real(gen_h, real_h, n=2)
    return real_m, gen_m, bleu


def _ablation_one_scenario(
    task: Tuple[int, Dict[str, Any], Optional[List[List[int]]]],
) -> Dict[str, Any]:
    """Worker: generate (optional) + score one scenario under main-eval windows."""
    s_idx, sc, saved_gen = task
    st = _ABLATION_POOL_STATE
    import khtm_model as mod  # noqa: WPS433 — spawn workers import fresh

    horizon = int(st["horizon"])
    centroids = st["centroids"]
    real_group = sc["real_future_cells"]

    if saved_gen is not None:
        gen_group = saved_gen
    else:
        gen_group = mod.generate_group_trajectories(
            sc["start_cells"],
            sc["start_speeds"],
            sc["start_accels"],
            centroids,
            st["transition_counts"],
            st["neighbors"],
            st["cell_kinematics"],
            st["norm_stats"],
            st["params"],
            st["mean_step_len"],
            st["std_step_len"],
            max_steps=int(st["max_steps"]),
            rng=np.random.default_rng(int(st["rng_base_seed"]) + int(s_idx)),
            direction_label=sc["direction"],
            higher_order_counts=st["higher_order_counts"],
            max_history_order=int(st["max_history_order"]),
        )

    real_m, gen_m, bleu = _score_scenario_groups(
        mod, real_group, gen_group, centroids, horizon,
    )
    out: Dict[str, Any] = {
        "scenario_index": int(s_idx),
        "real_m": real_m,
        "gen_m": gen_m,
        "bleu": float(bleu),
    }
    if st.get("output_rollouts"):
        real_h, gen_h = _horizon_groups(mod, real_group, gen_group, horizon)
        out["rollout"] = {
            "scenario_index": int(s_idx),
            "frame_ID": sc.get("frame_ID"),
            "vehicle_ids": sc.get("vehicle_ids"),
            "real_future_cells": real_h,
            f"generated_{st['variant_key']}": gen_h,
            "rollout_source": st["rollout_source"],
        }
    return out


def evaluate_variant(
    mod,
    scenarios: List[Dict[str, Any]],
    variant_key: str,
    params: Dict[str, float],
    data: Dict[str, Any],
    output_rollouts: bool = False,
    *,
    saved_rollouts_by_idx: Optional[Dict[int, Dict[str, Any]]] = None,
    saved_gen_field: Optional[str] = None,
    n_workers: int = -1,
) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    horizon = getattr(mod, "BENCHMARK_EVAL_HORIZON", 60)
    use_saved = (
        saved_rollouts_by_idx is not None
        and saved_gen_field is not None
        and variant_key in SAVED_ROLLOUT_VARIANT_FIELDS
    )
    if use_saved:
        print(
            f"  [WARN] Using saved calibration rollouts for {variant_key}; "
            "prefer regenerating all variants for a single scoring protocol."
        )
    rollout_source = "saved_calibration" if use_saved else "regenerated"

    workers = resolve_n_workers(n_workers)
    workers = min(workers, max(1, len(scenarios)))

    tasks: List[Tuple[int, Dict[str, Any], Optional[List[List[int]]]]] = []
    for s_idx, sc in enumerate(scenarios):
        saved_gen = None
        if use_saved:
            saved_item = saved_rollouts_by_idx.get(s_idx)  # type: ignore[union-attr]
            if saved_item is None:
                raise KeyError(
                    f"Missing saved rollout for scenario_index={s_idx} "
                    f"(variant={variant_key})"
                )
            # Prefer scenario real futures; fall back to saved if needed.
            sc_use = dict(sc)
            sc_use["real_future_cells"] = saved_item.get(
                "real_future_cells", sc["real_future_cells"],
            )
            saved_gen = saved_item[saved_gen_field]  # type: ignore[index]
            tasks.append((s_idx, sc_use, saved_gen))
        else:
            tasks.append((s_idx, sc, None))

    state = {
        "centroids": data["centroids"],
        "transition_counts": data["transition_counts"],
        "neighbors": data["neighbors"],
        "cell_kinematics": data["cell_kinematics"],
        "norm_stats": data["norm_stats"],
        "mean_step_len": data["mean_step_len"],
        "std_step_len": data["std_step_len"],
        "higher_order_counts": data["higher_order_counts"],
        "max_history_order": int(data["max_history_order"]),
        "params": params,
        "max_steps": int(mod.SCENARIO_SIM_MAX_STEPS),
        "horizon": int(horizon),
        "rng_base_seed": int(mod.RANDOM_SEED),
        "variant_key": variant_key,
        "rollout_source": rollout_source,
        "output_rollouts": bool(output_rollouts),
        "project_root": str(PROJECT_ROOT),
        "analysis_dir": str(_HERE),
    }

    if workers <= 1:
        _init_ablation_pool(state)
        scored = [_ablation_one_scenario(t) for t in tasks]
    else:
        print(f"  workers={workers}  scenarios={len(scenarios)}")
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_ablation_pool,
            initargs=(state,),
        ) as pool:
            scored = list(pool.map(_ablation_one_scenario, tasks, chunksize=1))

    # Preserve scenario order (pool.map already does; keep explicit sort for safety).
    scored.sort(key=lambda r: int(r["scenario_index"]))

    all_real = [r["real_m"] for r in scored]
    all_gen = [r["gen_m"] for r in scored]
    bleu_list = [float(r["bleu"]) for r in scored if not math.isnan(r["bleu"])]
    rollouts = [r["rollout"] for r in scored if "rollout" in r] if output_rollouts else []

    real_avg = average_metric_dict(all_real)
    gen_avg = average_metric_dict(all_gen)

    result: Dict[str, Any] = {
        "variant": variant_key,
        "n_scenarios": len(scenarios),
        "rollout_source": rollout_source,
        "n_workers": workers,
        "real": real_avg,
        "generated": gen_avg,
        "mean_per_agent_bleu2_vs_real": float(np.mean(bleu_list)) if bleu_list else float("nan"),
    }
    for metric in ABLATION_PHYSICAL_METRICS:
        if metric in real_avg and metric in gen_avg:
            result[f"abs_error_{metric}"] = abs(gen_avg[metric] - real_avg[metric])

    result["physical_error_score"] = compute_physical_error_score(result)

    return result, (rollouts if output_rollouts else None)


def flatten_row(direction: str, label: str, result: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "direction": direction,
        "variant": result["variant"],
        "label": label,
        "n_scenarios": result["n_scenarios"],
        "rollout_source": result.get("rollout_source"),
        "bleu2": result.get("mean_per_agent_bleu2_vs_real"),
        "physical_error_score": result.get("physical_error_score"),
    }
    for metric in ABLATION_PHYSICAL_METRICS:
        row[f"real_{metric}"] = result.get("real", {}).get(metric)
        row[f"gen_{metric}"] = result.get("generated", {}).get(metric)
        row[f"abs_err_{metric}"] = result.get(f"abs_error_{metric}")
    if "params" in result:
        for k, v in result["params"].items():
            row[f"param_{k}"] = v
    return row


def write_latex_table(
    df: pd.DataFrame,
    path: Path,
    *,
    dataset: str = "Lebanon",
    eval_horizon: int = 60,
) -> None:
    """Paper table with *raw* physical metrics (not only the aggregate score)."""
    label = "tab:ablation_chennai" if dataset.lower() == "chennai" else "tab:ablation"
    hz_note = (
        rf"{eval_horizon}-step / $\sim$6\,s @ 2\,Hz"
        if dataset.lower() == "chennai"
        else rf"{eval_horizon}-step / $\sim$6\,s @ 10\,Hz"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Leave-one-component-out IA-KHTM ablation ({dataset}) on held-out "
        rf"multi-agent scenarios ({hz_note}). "
        r"Variants remove gap realism, close-proximity control, or probabilistic "
        r"sharing while retaining the other two mechanisms (paper Table~VI). "
        r"Columns report \emph{raw} generated physical metrics (Conflict rate, "
        r"Mean NN, P10 NN, Avg.\ same-cell), the combined physical-error score, "
        r"and trajectory metrics. "
        r"\emph{Proximity} denotes the close-proximity conflict weight ($w_{\mathrm{conflict}}$).}",
        rf"\label{{{label}}}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Dir & Model & Conflict & Mean NN & P10 NN & Same-cell "
        r"& Phys.\ err$\downarrow$ & BLEU-2$\uparrow$ "
        r"& $p_{\mathrm{share}}$ \\",
        r"\midrule",
    ]

    def _fmt(val: Any, digits: int = 3) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "---"
        return f"{float(val):.{digits}f}"

    for direction in sorted(df["direction"].unique()):
        sub = df[df["direction"] == direction]
        # Real baseline row once per direction
        if len(sub):
            r0 = sub.iloc[0]
            lines.append(
                f"{direction} & Real (data) & "
                f"{_fmt(r0.get('real_conflict_rate'), 3)} & "
                f"{_fmt(r0.get('real_mean_nn_distance'), 2)} & "
                f"{_fmt(r0.get('real_p10_nn_distance'), 2)} & "
                f"{_fmt(r0.get('real_avg_same_cell_conflicts'), 3)} & "
                f"--- & --- & --- \\\\"
            )
        for _, r in sub.iterrows():
            lines.append(
                f"{direction} & {r['label']} & "
                f"{_fmt(r.get('gen_conflict_rate'), 3)} & "
                f"{_fmt(r.get('gen_mean_nn_distance'), 2)} & "
                f"{_fmt(r.get('gen_p10_nn_distance'), 2)} & "
                f"{_fmt(r.get('gen_avg_same_cell_conflicts'), 3)} & "
                f"{_fmt(r.get('physical_error_score'), 3)} & "
                f"{_fmt(r.get('bleu2'), 3)} & "
                f"{_fmt(r.get('param_cell_sharing_prob'), 3)} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVE] {path}")


def write_latex_errors_table(
    df: pd.DataFrame,
    path: Path,
    *,
    dataset: str = "Lebanon",
) -> None:
    """Supplemental table: absolute errors |gen − real| (legacy compressed view)."""
    main_label = "tab:ablation_chennai" if dataset.lower() == "chennai" else "tab:ablation"
    err_label = "tab:ablation_errors_chennai" if dataset.lower() == "chennai" else "tab:ablation_errors"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Ablation absolute errors $|\mathrm{{generated}}-\mathrm{{real}}|$ "
        rf"({dataset}; supplement to Table~\ref{{{main_label}}}).}}",
        rf"\label{{{err_label}}}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Dir & Model & Conflict err$\downarrow$ & Mean NN err$\downarrow$ "
        r"& P10 NN err$\downarrow$ & Same-cell err$\downarrow$ "
        r"& Phys.\ err$\downarrow$ & BLEU-2$\uparrow$ \\",
        r"\midrule",
    ]

    def _fmt(val: Any, digits: int = 3) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "---"
        return f"{float(val):.{digits}f}"

    for direction in sorted(df["direction"].unique()):
        sub = df[df["direction"] == direction]
        for _, r in sub.iterrows():
            lines.append(
                f"{direction} & {r['label']} & "
                f"{_fmt(r.get('abs_err_conflict_rate'), 3)} & "
                f"{_fmt(r.get('abs_err_mean_nn_distance'), 2)} & "
                f"{_fmt(r.get('abs_err_p10_nn_distance'), 2)} & "
                f"{_fmt(r.get('abs_err_avg_same_cell_conflicts'), 3)} & "
                f"{_fmt(r.get('physical_error_score'), 3)} & "
                f"{_fmt(r.get('bleu2'), 3)} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVE] {path}")


def write_latex_sa_table(
    df: pd.DataFrame,
    path: Path,
    *,
    dataset: str = "Lebanon",
    eval_horizon: int = 60,
) -> None:
    """Separate paper table for SA leave-one-out ablation."""
    label = "tab:ablation_sa_chennai" if dataset.lower() == "chennai" else "tab:ablation_sa"
    hz_note = (
        rf"{eval_horizon}-step / $\sim$6\,s @ 2\,Hz"
        if dataset.lower() == "chennai"
        else rf"{eval_horizon}-step / $\sim$6\,s @ 10\,Hz"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Fixed-parameter SA-KHTM leave-one-out ablation ({dataset}) on "
        rf"held-out multi-agent scenarios ({hz_note}). "
        r"Interaction is disabled ($w_{\mathrm{gap}}=w_{\mathrm{conflict}}=0$, "
        r"default sharing). Each row zeroes one calibrated SA component while "
        r"keeping the remaining SA weights fixed. Scoring matches the IA ablation "
        r"(truncate generated futures to the real length, then "
        r"$T_{\mathrm{eval}}=\min(\mathrm{real\_len},\mathrm{horizon})$).}",
        rf"\label{{{label}}}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Dir & Model & Conflict & Mean NN & P10 NN & Same-cell "
        r"& Phys.\ err$\downarrow$ & BLEU-2$\uparrow$ "
        r"& Ablated \\",
        r"\midrule",
    ]

    def _fmt(val: Any, digits: int = 3) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "---"
        return f"{float(val):.{digits}f}"

    ablated_label = {
        "sa_full": "---",
        "sa_no_history": "history",
        "sa_no_lateral": "lateral",
        "sa_no_uturn": "U-turn",
        "sa_no_inertia": "inertia",
    }

    for direction in sorted(df["direction"].unique()):
        sub = df[df["direction"] == direction]
        if len(sub):
            r0 = sub.iloc[0]
            lines.append(
                f"{direction} & Real (data) & "
                f"{_fmt(r0.get('real_conflict_rate'), 3)} & "
                f"{_fmt(r0.get('real_mean_nn_distance'), 2)} & "
                f"{_fmt(r0.get('real_p10_nn_distance'), 2)} & "
                f"{_fmt(r0.get('real_avg_same_cell_conflicts'), 3)} & "
                f"--- & --- & --- \\\\"
            )
        for _, r in sub.iterrows():
            key = str(r.get("variant", ""))
            lines.append(
                f"{direction} & {r['label']} & "
                f"{_fmt(r.get('gen_conflict_rate'), 3)} & "
                f"{_fmt(r.get('gen_mean_nn_distance'), 2)} & "
                f"{_fmt(r.get('gen_p10_nn_distance'), 2)} & "
                f"{_fmt(r.get('gen_avg_same_cell_conflicts'), 3)} & "
                f"{_fmt(r.get('physical_error_score'), 3)} & "
                f"{_fmt(r.get('bleu2'), 3)} & "
                f"{ablated_label.get(key, '---')} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVE] {path}")


def write_latex_pshare_table(
    df: pd.DataFrame,
    path: Path,
    *,
    dataset: str = "Lebanon",
) -> None:
    if df.empty:
        return
    label = (
        "tab:pshare_sensitivity_chennai"
        if dataset.lower() == "chennai"
        else "tab:pshare_sensitivity"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Sensitivity to cell-sharing probability $p_{{\mathrm{{share}}}}$ "
        rf"({dataset}) with calibrated gap and proximity weights held fixed. "
        r"Starred $p_{\mathrm{share}}$ is the IA-calibrated value.}",
        rf"\label{{{label}}}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Dir & $p_{\mathrm{share}}$ & Conflict & Mean NN & P10 NN & Same-cell "
        r"& Phys.\ err$\downarrow$ & BLEU-2$\uparrow$ \\",
        r"\midrule",
    ]

    def _fmt(val: Any, digits: int = 3) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "---"
        return f"{float(val):.{digits}f}"

    for direction in sorted(df["direction"].unique()):
        sub = df[df["direction"] == direction].sort_values("param_cell_sharing_prob")
        for _, r in sub.iterrows():
            star = r"*" if r.get("is_calibrated_pshare") else ""
            lines.append(
                f"{direction} & {_fmt(r.get('param_cell_sharing_prob'), 3)}{star} & "
                f"{_fmt(r.get('gen_conflict_rate'), 3)} & "
                f"{_fmt(r.get('gen_mean_nn_distance'), 2)} & "
                f"{_fmt(r.get('gen_p10_nn_distance'), 2)} & "
                f"{_fmt(r.get('gen_avg_same_cell_conflicts'), 3)} & "
                f"{_fmt(r.get('physical_error_score'), 3)} & "
                f"{_fmt(r.get('bleu2'), 3)} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVE] {path}")


def run_direction(
    mod,
    results_root: Path,
    direction: str,
    out_root: Path,
    scenario_split_seed: int,
    output_rollouts: bool,
    model_run_label: str,
    use_saved_rollouts: bool,
    *,
    skip_pshare: bool = False,
    skip_sa_ablation: bool = False,
    pshare_values: Optional[Sequence[float]] = None,
    n_workers: int = -1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("\n" + "=" * 72)
    print(f"ABLATION TABLE — Direction {direction}")
    print("=" * 72)

    data = prepare_direction_data(mod, direction, scenario_split_seed)
    scenarios = load_fixed_eval_scenarios(
        mod, results_root, direction, scenario_split_seed,
    )
    if not scenarios:
        raise RuntimeError(f"No eval scenarios for direction {direction}")

    workers_eff = min(resolve_n_workers(n_workers), max(1, len(scenarios)))
    print(f"[PARALLEL] scenario workers={workers_eff} (-1 → all cores)")

    sa_params = load_single_agent_params(results_root, direction, model_run_label)
    interaction_params = load_interaction_params(results_root, direction, model_run_label)
    default_csp = (
        mod.CELL_SHARING_PROBABILITY_A if direction == "A" else mod.CELL_SHARING_PROBABILITY_B
    )

    dir_out = out_root / f"direction_{direction}"
    dir_out.mkdir(parents=True, exist_ok=True)

    variant_params = make_ablation_variant_params(
        sa_params, interaction_params, default_csp,
    )

    saved_rollouts_by_idx: Optional[Dict[int, Dict[str, Any]]] = None
    rollouts_path = find_calibration_rollouts_path(results_root, direction, model_run_label)
    if use_saved_rollouts and rollouts_path is not None:
        saved_rollouts_by_idx = load_calibration_rollouts(rollouts_path)
        print(f"[LOAD] Calibration rollouts direction {direction}: {rollouts_path}")
        eval_path = find_calibration_eval_summary_path(results_root, direction, model_run_label)
        if eval_path is not None:
            eval_summary = read_json(eval_path)
            print(
                f"[CHECK] Main-table BLEU reference — "
                f"SA={eval_summary.get('mean_per_agent_bleu2_vs_real_no_interaction', float('nan')):.4f}  "
                f"IA={eval_summary.get('mean_per_agent_bleu2_vs_real_with_interaction', float('nan')):.4f}"
            )
    elif use_saved_rollouts:
        print(
            f"[WARN] No calibration rollouts for direction {direction}; "
            "Full IA-KHTM will be re-generated."
        )

    results: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []

    for key, label in VARIANTS:
        if key not in variant_params:
            print(f"[SKIP] {label} ({key}) — params unavailable")
            continue
        print(f"\n[VARIANT] {label} ({key})")
        params = variant_params[key]
        saved_field = SAVED_ROLLOUT_VARIANT_FIELDS.get(key)
        use_saved_for_variant = (
            use_saved_rollouts
            and saved_rollouts_by_idx is not None
            and saved_field is not None
        )
        result, rollouts = evaluate_variant(
            mod,
            scenarios,
            key,
            params,
            data,
            output_rollouts=output_rollouts,
            saved_rollouts_by_idx=saved_rollouts_by_idx if use_saved_for_variant else None,
            saved_gen_field=saved_field if use_saved_for_variant else None,
            n_workers=n_workers,
        )
        result["label"] = label
        result["params"] = {
            "w_gap": params.get("w_gap", 0.0),
            "w_conflict": params.get("w_conflict", 0.0),
            "cell_sharing_prob": params["cell_sharing_prob"],
        }
        results.append(result)
        rows.append(flatten_row(direction, label, result))

        print(
            f"  source={result.get('rollout_source', '?')}  "
            f"conflict={result['generated'].get('conflict_rate', float('nan')):.4f}  "
            f"mean_NN={result['generated'].get('mean_nn_distance', float('nan')):.3f}  "
            f"p10_NN={result['generated'].get('p10_nn_distance', float('nan')):.3f}  "
            f"same_cell={result['generated'].get('avg_same_cell_conflicts', float('nan')):.4f}  "
            f"phys_err={result.get('physical_error_score', float('nan')):.4f}  "
            f"BLEU-2={result['mean_per_agent_bleu2_vs_real']:.4f}"
        )

        if output_rollouts and rollouts is not None:
            rp = dir_out / f"rollouts_{key}_direction{direction}.json"
            with open(rp, "w", encoding="utf-8") as f:
                json.dump(rollouts, f, indent=2)

    # ── p_share sensitivity (gap + proximity fixed at calibrated weights) ──
    pshare_rows: List[Dict[str, Any]] = []
    if not skip_pshare:
        calibrated_csp = float(interaction_params["cell_sharing_prob"])
        w_gap = float(interaction_params.get("w_gap", 0.0))
        w_conflict = float(interaction_params.get("w_conflict", 0.0))
        grid = pshare_grid(
            calibrated_csp,
            pshare_values if pshare_values is not None else DEFAULT_PSHARE_GRID,
        )
        print(f"\n[PSHARE SWEEP] Direction {direction}: {grid}")
        for csp in grid:
            key = f"pshare_{csp:.4f}"
            label = f"p_share={csp:.3f}"
            params = {
                **sa_params,
                **{
                    k: float(interaction_params[k])
                    for k in ("target_median_nn", "target_mean_nn")
                    if k in interaction_params
                },
                "w_gap": w_gap,
                "w_conflict": w_conflict,
                "cell_sharing_prob": float(csp),
            }
            result, _ = evaluate_variant(
                mod, scenarios, key, params, data, n_workers=n_workers,
            )
            result["label"] = label
            result["params"] = {
                "w_gap": w_gap,
                "w_conflict": w_conflict,
                "cell_sharing_prob": float(csp),
            }
            row = flatten_row(direction, label, result)
            row["is_calibrated_pshare"] = abs(csp - calibrated_csp) < 1e-6
            pshare_rows.append(row)
            print(
                f"  p_share={csp:.3f}  "
                f"conflict={result['generated'].get('conflict_rate', float('nan')):.4f}  "
                f"phys_err={result.get('physical_error_score', float('nan')):.4f}  "
                f"BLEU-2={result['mean_per_agent_bleu2_vs_real']:.4f}"
            )
    else:
        print("[SKIP] p_share sensitivity (--skip-pshare)")

    # ── SA leave-one-out (interaction off; same scoring protocol) ──────────
    sa_rows: List[Dict[str, Any]] = []
    sa_results: List[Dict[str, Any]] = []
    if not skip_sa_ablation:
        sa_variant_params = make_sa_ablation_variant_params(
            sa_params, interaction_params, default_csp,
        )
        print(f"\n[SA ABLATION] Direction {direction}: {[lab for _, lab in SA_VARIANTS]}")
        for key, label in SA_VARIANTS:
            print(f"\n[SA VARIANT] {label} ({key})")
            params = sa_variant_params[key]
            result, rollouts = evaluate_variant(
                mod, scenarios, key, params, data,
                output_rollouts=output_rollouts,
                n_workers=n_workers,
            )
            result["label"] = label
            result["params"] = {
                "w_R": params.get("w_R", 0.0),
                "w_hist_seq": params.get("w_hist_seq", 0.0),
                "lambda_hist": params.get("lambda_hist", 0.0),
                "w_lateral": params.get("w_lateral", 0.0),
                "w_uturn": params.get("w_uturn", 0.0),
                "w_inertia": params.get("w_inertia", 0.0),
                "w_gap": params.get("w_gap", 0.0),
                "w_conflict": params.get("w_conflict", 0.0),
                "cell_sharing_prob": params["cell_sharing_prob"],
            }
            sa_results.append(result)
            sa_rows.append(flatten_row(direction, label, result))
            print(
                f"  source={result.get('rollout_source', '?')}  "
                f"conflict={result['generated'].get('conflict_rate', float('nan')):.4f}  "
                f"mean_NN={result['generated'].get('mean_nn_distance', float('nan')):.3f}  "
                f"p10_NN={result['generated'].get('p10_nn_distance', float('nan')):.3f}  "
                f"same_cell={result['generated'].get('avg_same_cell_conflicts', float('nan')):.4f}  "
                f"phys_err={result.get('physical_error_score', float('nan')):.4f}  "
                f"BLEU-2={result['mean_per_agent_bleu2_vs_real']:.4f}"
            )
            if output_rollouts and rollouts is not None:
                rp = dir_out / f"rollouts_{key}_direction{direction}.json"
                with open(rp, "w", encoding="utf-8") as f:
                    json.dump(rollouts, f, indent=2)
    else:
        print("[SKIP] SA leave-one-out ablation (--skip-sa-ablation)")

    json_path = dir_out / f"ablation_direction{direction}.json"
    csv_path = dir_out / f"ablation_direction{direction}.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\n[SAVE] {json_path}")
    print(f"[SAVE] {csv_path}")

    if sa_results:
        sa_json = dir_out / f"ablation_sa_direction{direction}.json"
        sa_csv = dir_out / f"ablation_sa_direction{direction}.csv"
        with open(sa_json, "w", encoding="utf-8") as f:
            json.dump(sa_results, f, indent=2)
        pd.DataFrame(sa_rows).to_csv(sa_csv, index=False)
        print(f"[SAVE] {sa_json}")
        print(f"[SAVE] {sa_csv}")

    if pshare_rows:
        pshare_csv = dir_out / f"pshare_sensitivity_direction{direction}.csv"
        pd.DataFrame(pshare_rows).to_csv(pshare_csv, index=False)
        print(f"[SAVE] {pshare_csv}")

    return rows, sa_rows, pshare_rows


def run_ablation_study(
    mod,
    results_root: Path,
    *,
    directions: Sequence[str],
    scenario_split_seed: Optional[int] = None,
    model_run_label: str = "",
    output_rollouts: bool = False,
    use_saved_rollouts: bool = False,
    skip_pshare: bool = False,
    skip_sa_ablation: bool = False,
    pshare_values: Optional[Sequence[float]] = None,
    dataset: str = "Lebanon",
    project_root: Optional[Path] = None,
    n_workers: int = -1,
) -> Path:
    """Shared Lebanon / Chennai entry. Returns the ablation output directory."""
    results_root = resolve_results_root(str(results_root), model_run_label)
    out_root = Path(results_root) / "Analysis" / "ablation"
    out_root.mkdir(parents=True, exist_ok=True)
    root_for_rel = project_root or PROJECT_ROOT

    split_seed = (
        int(scenario_split_seed)
        if scenario_split_seed is not None
        else int(mod.SCENARIO_SPLIT_SEED)
    )
    eval_horizon = int(getattr(mod, "BENCHMARK_EVAL_HORIZON", 60))
    workers_label = resolve_n_workers(n_workers)

    log_path = out_root / "ablation.log"
    tee = _Tee(log_path)
    sys.stdout = tee
    try:
        print(f"[CONFIG] dataset={dataset}")
        print(f"[CONFIG] results_root={results_root}")
        print(f"[CONFIG] output={out_root}")
        print(f"[CONFIG] log_file={log_path}")
        print(f"[CONFIG] eval_horizon={eval_horizon} steps")
        print(f"[CONFIG] workers={workers_label} (scenario rollouts; -1 → all cores)")
        print(f"[CONFIG] IA variants={[lab for _, lab in VARIANTS]}")
        print(f"[CONFIG] SA variants={[lab for _, lab in SA_VARIANTS]}")
        print(
            "[CONFIG] scoring=align gen to real length, then "
            f"T_eval=min(real_len, {eval_horizon})  (main-eval rule)"
        )
        print(
            f"[CONFIG] saved_rollouts="
            f"{'no (regenerate all variants)' if not use_saved_rollouts else 'yes (Full IA — not recommended)'}"
        )
        print(
            f"[CONFIG] skip_sa_ablation={skip_sa_ablation}"
        )
        print(
            f"[CONFIG] eval scenarios: n_agents={mod.SCENARIO_N_AGENTS}, "
            f"pool_cap={mod.SCENARIO_TOTAL_TO_USE}, "
            f"train_frac={mod.SCENARIO_TRAIN_FRACTION}, seed={split_seed}"
        )

        all_rows: List[Dict[str, Any]] = []
        all_sa_rows: List[Dict[str, Any]] = []
        all_pshare: List[Dict[str, Any]] = []
        for direction in directions:
            rows, sa_rows, pshare_rows = run_direction(
                mod,
                results_root,
                direction,
                out_root,
                split_seed,
                output_rollouts,
                model_run_label,
                use_saved_rollouts=use_saved_rollouts,
                skip_pshare=skip_pshare,
                skip_sa_ablation=skip_sa_ablation,
                pshare_values=pshare_values,
                n_workers=n_workers,
            )
            all_rows.extend(rows)
            all_sa_rows.extend(sa_rows)
            all_pshare.extend(pshare_rows)

        summary_path = out_root / "ablation_summary_both_directions.csv"
        summary_txt_path = out_root / "ablation_summary.txt"
        df = pd.DataFrame(all_rows)
        df.to_csv(summary_path, index=False)
        write_latex_table(
            df, out_root / "ablation_table.tex",
            dataset=dataset, eval_horizon=eval_horizon,
        )
        write_latex_errors_table(
            df, out_root / "ablation_table_errors.tex", dataset=dataset,
        )

        sa_df: Optional[pd.DataFrame] = None
        if all_sa_rows:
            sa_df = pd.DataFrame(all_sa_rows)
            sa_summary_path = out_root / "ablation_sa_summary_both_directions.csv"
            sa_df.to_csv(sa_summary_path, index=False)
            write_latex_sa_table(
                sa_df, out_root / "ablation_sa_table.tex",
                dataset=dataset, eval_horizon=eval_horizon,
            )
            print(f"[SAVE] {sa_summary_path}")

        pshare_df: Optional[pd.DataFrame] = None
        if all_pshare:
            pshare_df = pd.DataFrame(all_pshare)
            pshare_path = out_root / "pshare_sensitivity_summary.csv"
            pshare_df.to_csv(pshare_path, index=False)
            write_latex_pshare_table(
                pshare_df, out_root / "pshare_sensitivity_table.tex", dataset=dataset,
            )
            print(f"[SAVE] {pshare_path}")

        write_summary_txt(
            df,
            summary_txt_path,
            dataset=dataset,
            directions=directions,
            eval_horizon=eval_horizon,
            pshare_df=pshare_df,
            sa_df=sa_df,
        )

        print("\n" + "=" * 72)
        print(f"ABLATION TABLE COMPLETE ({dataset})")
        print("=" * 72)

        print_summary_table(df)
        if sa_df is not None and not sa_df.empty:
            print_sa_summary_table(sa_df)
        if pshare_df is not None and not pshare_df.empty:
            print("\n[TABLE] p_share sensitivity")
            print(format_pshare_summary_table(pshare_df), end="")

        def _rel(p: Path) -> str:
            try:
                return str(p.relative_to(root_for_rel))
            except ValueError:
                return str(p)

        print(f"\n[SAVE] {_rel(summary_path)}")
        print(f"[SAVE] {_rel(summary_txt_path)}")
        print(f"[SAVE] {_rel(out_root / 'ablation_table.tex')}")
        print(f"[SAVE] {_rel(out_root / 'ablation_table_errors.tex')}")
        if sa_df is not None and not sa_df.empty:
            print(f"[SAVE] {_rel(out_root / 'ablation_sa_table.tex')}")
            print(f"[SAVE] {_rel(out_root / 'ablation_sa_summary_both_directions.csv')}")
        print(f"[SAVE] {_rel(log_path)}")
    finally:
        tee.close()

    return out_root


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expanded fixed-parameter IA-KHTM ablation (eval scenarios).",
    )
    parser.add_argument("--directions", nargs="+", choices=["A", "B"], default=["A", "B"])
    parser.add_argument(
        "--results-root",
        default=DEFAULT_RESULTS_ROOT,
        help=f"Folder containing calibration outputs (default: {DEFAULT_RESULTS_ROOT}).",
    )
    parser.add_argument("--scenario-split-seed", type=int, default=None)
    parser.add_argument("--output-rollouts", action="store_true")
    parser.add_argument(
        "--use-saved-rollouts",
        action="store_true",
        help=(
            "Load Full-IA from calibration JSON "
            "(not recommended; default regenerates all variants)."
        ),
    )
    parser.add_argument(
        "--regenerate-all",
        action="store_true",
        help="Deprecated no-op: all variants are regenerated by default.",
    )
    parser.add_argument(
        "--skip-pshare",
        action="store_true",
        help="Skip p_share sensitivity sweep.",
    )
    parser.add_argument(
        "--skip-sa-ablation",
        action="store_true",
        help="Skip SA leave-one-out ablation table.",
    )
    parser.add_argument(
        "--pshare-grid",
        nargs="+",
        type=float,
        default=None,
        help="Override p_share sensitivity grid (calibrated value always included).",
    )
    parser.add_argument(
        "--workers", type=int, default=-1,
        help="CPU workers for scenario rollouts within each variant (-1 = all cores).",
    )
    args = parser.parse_args()

    mod = _load_khtm_module()
    model_run_label = getattr(mod, "RUN_LABEL", "") or ""
    results_root = (
        Path(args.results_root)
        if Path(args.results_root).is_absolute()
        else PROJECT_ROOT / args.results_root
    )
    run_ablation_study(
        mod,
        results_root,
        directions=args.directions,
        scenario_split_seed=args.scenario_split_seed,
        model_run_label=model_run_label,
        output_rollouts=args.output_rollouts,
        use_saved_rollouts=args.use_saved_rollouts,
        skip_pshare=args.skip_pshare,
        skip_sa_ablation=args.skip_sa_ablation,
        pshare_values=args.pshare_grid,
        dataset="Lebanon",
        n_workers=args.workers,
    )


if __name__ == "__main__":
    main()
