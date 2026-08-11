"""
seed_robustness.py
==================
Rollout-seed robustness for IA-KHTM (stochastic simulation variability).

Protocol (matches reviewer seed-robustness comment)
---------------------------------------------------
Keep fixed:
  - train/test (scenario) split
  - Voronoi cells
  - transition counts / kinematics (from SA train split)
  - calibrated SA and IA parameters
  - eval test scenarios

Change only:
  - random seed used during rollout / sampling
    (``rng_base_seed + scenario_index``, same pattern as the main eval)

For each seed S in {42, …, 51} (10 seeds; configurable):
  simulate all eval scenarios → aggregate metrics

Report mean ± std across seeds for SA-KHTM and IA-KHTM:
conflict rate, Mean NN, P10 NN, BLEU-2, avg same-cell, R_unsup, NLL_trans.

Outputs
-------
  <results_root>/Analysis/seed_robustness/
    seed_robustness_raw.csv
    seed_robustness_summary.csv
    seed_robustness_summary.txt         # plain-text mean ± std table
    seed_robustness_table.tex
    seed_robustness.log                 # full console log + final summary table
    direction_{A,B}/seed_{S}_evaluation.json   (optional detail)

Usage
-----
  python Analysis/seed_robustness.py
  python Analysis/seed_robustness.py --directions A --seeds 42 43 44 45 46 47 48 49 50 51
  python Analysis/seed_robustness.py --max-scenarios 20   # smoke test
  python Analysis/seed_robustness.py --workers -1         # all CPU cores (default)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from ablation_table import (  # noqa: E402
    load_fixed_eval_scenarios,
    load_interaction_params,
    load_single_agent_params,
    make_ablation_variant_params,
    prepare_direction_data,
    resolve_results_root,
)

DEFAULT_RESULTS_ROOT = "khtm_outputs"
DEFAULT_SEEDS = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)

# Models reported in the seed-robustness table (main table row labels).
MODELS: Tuple[Tuple[str, str, str], ...] = (
    # (variant_key in ablation params, eval JSON prefix, display label)
    ("sa_khtm", "base", "SA-KHTM"),
    ("full_ia_khtm", "with_interaction", "IA-KHTM"),
)

METRIC_SPECS: Tuple[Tuple[str, str, str], ...] = (
    # (column name, source key template, how to extract)
    ("conflict_rate", "conflict_rate", "gen"),
    ("mean_nn", "mean_nn_distance", "gen"),
    ("p10_nn", "p10_nn_distance", "gen"),
    ("avg_same_cell", "avg_same_cell_conflicts", "gen"),
    ("bleu2", "bleu2", "top"),
    ("r_unsup", "unsupported_transition_rate", "sec"),
    ("nll_trans", "transition_nll", "sec"),
)

SUMMARY_DISPLAY_COLS: Tuple[Tuple[str, str, int], ...] = (
    # (label, metric key, digits)
    ("Conflict", "conflict_rate", 4),
    ("Mean NN", "mean_nn", 3),
    ("P10 NN", "p10_nn", 3),
    ("Same-cell", "avg_same_cell", 4),
    ("BLEU-2", "bleu2", 4),
    ("R_unsup", "r_unsup", 4),
    ("NLL_trans", "nll_trans", 4),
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


def _load_khtm_module():
    path = PROJECT_ROOT / "khtm_model.py"
    spec = importlib.util.spec_from_file_location("khtm_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    # Prefer already-loaded module from ablation_table helpers.
    existing = sys.modules.get("khtm_model")
    if existing is not None and hasattr(existing, "run_model_on_real_scenarios"):
        return existing
    mod = importlib.util.module_from_spec(spec)
    sys.modules["khtm_model"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_model_params(
    mod,
    sa_params: Dict[str, float],
    interaction_params: Dict[str, float],
    direction: str,
) -> Dict[str, Dict[str, float]]:
    default_csp = (
        mod.CELL_SHARING_PROBABILITY_A if direction == "A" else mod.CELL_SHARING_PROBABILITY_B
    )
    variants = make_ablation_variant_params(sa_params, interaction_params, default_csp)
    return {
        "params_base": variants["sa_khtm"],
        "params_sharing": variants["sharing_only"],
        "params_inter": variants["full_ia_khtm"],
    }


def _extract_model_metrics(
    evaluation: Dict[str, Any],
    eval_prefix: str,
) -> Dict[str, float]:
    """Pull Table-2-style scalars for one model from evaluate_scenario_results output."""
    if eval_prefix == "base":
        gen = evaluation.get("generated_base", {}) or {}
        bleu = evaluation.get("mean_per_agent_bleu2_vs_real_base", float("nan"))
        sec = (
            evaluation.get("secondary_base")
            or gen.get("secondary")
            or {}
        )
    elif eval_prefix == "no_interaction":
        gen = evaluation.get("generated_no_interaction", {}) or {}
        bleu = evaluation.get(
            "mean_per_agent_bleu2_vs_real_no_interaction", float("nan")
        )
        sec = evaluation.get("secondary_no_interaction") or gen.get("secondary") or {}
    else:
        gen = evaluation.get("generated_with_interaction", {}) or {}
        bleu = evaluation.get(
            "mean_per_agent_bleu2_vs_real_with_interaction", float("nan")
        )
        sec = (
            evaluation.get("secondary_with_interaction") or gen.get("secondary") or {}
        )

    out = {
        "conflict_rate": float(gen.get("conflict_rate", float("nan"))),
        "mean_nn": float(gen.get("mean_nn_distance", float("nan"))),
        "p10_nn": float(gen.get("p10_nn_distance", float("nan"))),
        "avg_same_cell": float(gen.get("avg_same_cell_conflicts", float("nan"))),
        "bleu2": float(bleu) if bleu is not None else float("nan"),
        "r_unsup": float(sec.get("unsupported_transition_rate", float("nan"))),
        "nll_trans": float(sec.get("transition_nll", float("nan"))),
    }
    # Fallback: secondary fields flattened onto generated_* dicts by evaluate_scenario_results
    if math.isnan(out["r_unsup"]):
        out["r_unsup"] = float(gen.get("unsupported_transition_rate", float("nan")))
    if math.isnan(out["nll_trans"]):
        out["nll_trans"] = float(gen.get("transition_nll", float("nan")))
    return out


def run_seed(
    mod,
    scenarios: List[Dict[str, Any]],
    data: Dict[str, Any],
    params: Dict[str, Dict[str, float]],
    rng_base_seed: int,
    n_workers: int = -1,
) -> Dict[str, Any]:
    results, timings = mod.run_model_on_real_scenarios(
        scenarios,
        data["centroids"],
        data["transition_counts"],
        data["neighbors"],
        data["cell_kinematics"],
        data["norm_stats"],
        params["params_sharing"],
        params["params_inter"],
        data["mean_step_len"],
        data["std_step_len"],
        max_steps=mod.SCENARIO_SIM_MAX_STEPS,
        params_base=params["params_base"],
        higher_order_counts=data["higher_order_counts"],
        max_history_order=data["max_history_order"],
        rng_base_seed=rng_base_seed,
        n_workers=n_workers,
    )
    evaluation = mod.evaluate_scenario_results(
        results,
        data["centroids"],
        eval_horizon=mod.BENCHMARK_EVAL_HORIZON,
        transition_counts=data["transition_counts"],
    )
    evaluation["_rollout_timings"] = timings
    return evaluation


def fmt_mean_std(mean: float, std: float, digits: int = 4) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "—"
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def summarize_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [m[0] for m in METRIC_SPECS]
    rows: List[Dict[str, Any]] = []
    for (direction, model), grp in raw_df.groupby(["direction", "model"], sort=False):
        row: Dict[str, Any] = {
            "direction": direction,
            "model": model,
            "n_seeds": int(grp["seed"].nunique()),
            "n_scenarios": int(grp["n_scenarios"].iloc[0]),
        }
        for col in metric_cols:
            vals = pd.to_numeric(grp[col], errors="coerce")
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def build_latex(summary_df: pd.DataFrame, *, dataset: str = "Lebanon") -> str:
    metric_headers = [
        ("Conflict Rate", "conflict_rate"),
        ("Mean NN", "mean_nn"),
        ("P10 NN", "p10_nn"),
        ("Same-cell", "avg_same_cell"),
        ("BLEU-2", "bleu2"),
        ("R_unsup", "r_unsup"),
        ("NLL_trans", "nll_trans"),
    ]
    label = "tab:seed_robustness_chennai" if dataset.lower() == "chennai" else "tab:seed_robustness"
    lines = [
        r"% Auto-generated by Analysis/seed_robustness.py",
        rf"% Dataset: {dataset}. Fixed params + fixed eval scenarios; only rollout seed varies.",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{Seed-robustness of KHTM rollouts ({dataset}) on the fixed held-out "
        r"eval scenarios. Entries are mean~$\pm$~std across rollout seeds "
        r"(calibrated parameters and test scenarios held fixed).}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{ll" + "c" * len(metric_headers) + "}",
        r"\toprule",
        "Dir & Model & "
        + " & ".join(h for h, _ in metric_headers)
        + r" \\",
        r"\midrule",
    ]
    for _, r in summary_df.iterrows():
        cells = [
            str(r["direction"]),
            str(r["model"]),
        ]
        for _, key in metric_headers:
            cells.append(
                fmt_mean_std(r[f"{key}_mean"], r[f"{key}_std"]).replace("±", r"$\pm$")
            )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def run_direction(
    mod,
    results_root: Path,
    direction: str,
    seeds: Sequence[int],
    scenario_split_seed: int,
    model_run_label: str,
    max_scenarios: Optional[int],
    out_dir: Path,
    save_per_seed_json: bool,
    n_workers: int = -1,
) -> pd.DataFrame:
    print("\n" + "=" * 72)
    print(f"SEED ROBUSTNESS — Direction {direction}")
    print("=" * 72)

    data = prepare_direction_data(mod, direction, scenario_split_seed)
    scenarios = load_fixed_eval_scenarios(
        mod, results_root, direction, scenario_split_seed, max_scenarios,
    )
    if not scenarios:
        raise RuntimeError(f"No eval scenarios for direction {direction}")

    sa_params = load_single_agent_params(results_root, direction, model_run_label)
    interaction_params = load_interaction_params(
        results_root, direction, model_run_label,
    )
    params = build_model_params(mod, sa_params, interaction_params, direction)

    if hasattr(mod, "_resolve_n_workers"):
        workers_eff = int(mod._resolve_n_workers(n_workers))
    else:
        import os
        cpu = os.cpu_count() or 1
        workers_eff = cpu if n_workers is None or int(n_workers) < 0 else max(1, int(n_workers))
    workers_eff = min(workers_eff, max(1, len(scenarios)))

    print(
        f"[FIXED] scenarios={len(scenarios)}  "
        f"seeds={list(seeds)}  "
        f"workers={workers_eff}  "
        f"w_gap={params['params_inter'].get('w_gap'):.4f}  "
        f"w_conflict={params['params_inter'].get('w_conflict'):.4f}  "
        f"csp={params['params_inter'].get('cell_sharing_prob'):.4f}"
    )

    dir_out = out_dir / f"direction_{direction}"

    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        t0 = time.perf_counter()
        print(f"\n[SEED] base={seed}  (rng = {seed} + scenario_index)  workers={workers_eff}")
        evaluation = run_seed(
            mod, scenarios, data, params,
            rng_base_seed=int(seed),
            n_workers=n_workers,
        )
        elapsed = time.perf_counter() - t0
        print(f"  done in {elapsed / 60.0:.1f} min")

        if save_per_seed_json:
            path = dir_out / f"seed_{seed}_evaluation.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(evaluation, f, indent=2)

        for _variant_key, eval_prefix, label in MODELS:
            metrics = _extract_model_metrics(evaluation, eval_prefix)
            row = {
                "direction": direction,
                "model": label,
                "seed": int(seed),
                "n_scenarios": int(evaluation.get("n_scenarios", len(scenarios))),
                "elapsed_seconds": elapsed,
                **metrics,
            }
            rows.append(row)
            print(
                f"  {label:10s}  "
                f"conflict={metrics['conflict_rate']:.4f}  "
                f"BLEU-2={metrics['bleu2']:.4f}  "
                f"R_unsup={metrics['r_unsup']:.4f}  "
                f"NLL={metrics['nll_trans']:.4f}"
            )

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Seed-robustness: fixed calibrated params + fixed eval scenarios; "
            "vary only rollout RNG seed."
        ),
    )
    p.add_argument("--results", default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--directions", nargs="+", default=["A", "B"], choices=["A", "B"])
    p.add_argument(
        "--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
        help=f"Rollout base seeds (default: {' '.join(map(str, DEFAULT_SEEDS))})",
    )
    p.add_argument(
        "--scenario-split-seed", type=int, default=None,
        help="Only used if saved eval scenarios are missing (default: khtm SCENARIO_SPLIT_SEED).",
    )
    p.add_argument("--model-run-label", default="")
    p.add_argument(
        "--max-scenarios", type=int, default=None,
        help="Cap eval scenarios (debug / smoke test).",
    )
    p.add_argument(
        "--save-per-seed-json", action="store_true",
        help="Write full evaluate_scenario_results JSON per seed.",
    )
    p.add_argument(
        "--workers", type=int, default=-1,
        help="CPU workers for scenario rollouts within each seed (-1 = all cores).",
    )
    return p.parse_args()


def print_summary_table(summary_df: pd.DataFrame) -> None:
    """Print a full mean ± std table (also captured by the log Tee)."""
    print("\n" + "=" * 72)
    print("SUMMARY TABLE (mean ± std across seeds)")
    print("=" * 72)
    text = format_summary_table(summary_df)
    print(text)
    print("=" * 72)


def format_summary_table(summary_df: pd.DataFrame) -> str:
    """Plain-text mean ± std summary table."""
    if summary_df.empty:
        return "(no rows)\n"

    headers = ["Dir", "Model", "N_seeds", "N_scen"] + [h for h, _, _ in SUMMARY_DISPLAY_COLS]
    rows_str: List[List[str]] = []
    for _, r in summary_df.iterrows():
        row = [
            str(r["direction"]),
            str(r["model"]),
            str(int(r["n_seeds"])),
            str(int(r["n_scenarios"])),
        ]
        for _, key, digits in SUMMARY_DISPLAY_COLS:
            row.append(fmt_mean_std(r[f"{key}_mean"], r[f"{key}_std"], digits))
        rows_str.append(row)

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


def write_summary_txt(
    summary_df: pd.DataFrame,
    path: Path,
    *,
    dataset: str,
    seeds: Sequence[int],
    eval_horizon: Any = "?",
) -> None:
    """Write a standalone summary .txt (easy to open / share)."""
    lines = [
        f"Seed-robustness summary — {dataset}",
        f"Protocol: fixed calibrated params + fixed eval scenarios; only rollout seed varies.",
        f"Seeds: {list(seeds)}",
        f"Eval horizon: {eval_horizon} steps",
        "",
        "Entries are mean ± std across seeds.",
        "",
        format_summary_table(summary_df).rstrip(),
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_seed_robustness(
    mod,
    results_root: Path,
    *,
    directions: Sequence[str],
    seeds: Sequence[int],
    scenario_split_seed: Optional[int] = None,
    model_run_label: str = "",
    max_scenarios: Optional[int] = None,
    save_per_seed_json: bool = False,
    dataset: str = "Lebanon",
    project_root: Optional[Path] = None,
    n_workers: int = -1,
) -> Path:
    """Shared entry for Lebanon / Chennai wrappers. Returns the output directory."""
    results_root = resolve_results_root(str(results_root), model_run_label)
    split_seed = (
        int(scenario_split_seed)
        if scenario_split_seed is not None
        else int(mod.SCENARIO_SPLIT_SEED)
    )
    out_dir = results_root / "Analysis" / "seed_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    root_for_rel = project_root or PROJECT_ROOT

    if hasattr(mod, "_resolve_n_workers"):
        workers_label = int(mod._resolve_n_workers(n_workers))
    else:
        import os
        cpu = os.cpu_count() or 1
        workers_label = cpu if n_workers is None or int(n_workers) < 0 else max(1, int(n_workers))

    log_path = out_dir / "seed_robustness.log"
    tee = _Tee(log_path)
    sys.stdout = tee
    try:
        print(f"Dataset      : {dataset}")
        print(f"Results root : {results_root}")
        print(f"Output dir   : {out_dir}")
        print(f"Log file     : {log_path}")
        print(f"Seeds        : {list(seeds)}")
        print(f"Workers      : {workers_label} (scenario rollouts; -1 → all cores)")
        print(f"Split seed   : {split_seed} (scenarios fixed once loaded)")
        print(f"Eval horizon : {getattr(mod, 'BENCHMARK_EVAL_HORIZON', '?')} steps")
        print(
            "Protocol     : fixed params + fixed eval scenarios; "
            "only rng_base_seed changes"
        )

        frames: List[pd.DataFrame] = []
        for direction in directions:
            frames.append(
                run_direction(
                    mod,
                    results_root,
                    direction,
                    seeds,
                    split_seed,
                    model_run_label,
                    max_scenarios,
                    out_dir,
                    save_per_seed_json,
                    n_workers=n_workers,
                )
            )

        raw_df = pd.concat(frames, ignore_index=True)
        summary_df = summarize_raw(raw_df)

        raw_path = out_dir / "seed_robustness_raw.csv"
        summary_path = out_dir / "seed_robustness_summary.csv"
        summary_txt_path = out_dir / "seed_robustness_summary.txt"
        tex_path = out_dir / "seed_robustness_table.tex"
        raw_df.to_csv(raw_path, index=False)
        summary_df.to_csv(summary_path, index=False)
        write_summary_txt(
            summary_df,
            summary_txt_path,
            dataset=dataset,
            seeds=seeds,
            eval_horizon=getattr(mod, "BENCHMARK_EVAL_HORIZON", "?"),
        )
        tex_path.write_text(build_latex(summary_df, dataset=dataset), encoding="utf-8")

        print_summary_table(summary_df)

        def _rel(p: Path) -> str:
            try:
                return str(p.relative_to(root_for_rel))
            except ValueError:
                return str(p)

        print(f"\n[SAVE] {_rel(raw_path)}")
        print(f"[SAVE] {_rel(summary_path)}")
        print(f"[SAVE] {_rel(summary_txt_path)}")
        print(f"[SAVE] {_rel(tex_path)}")
        print(f"[SAVE] {_rel(log_path)}")
    finally:
        tee.close()

    return out_dir


def main() -> int:
    args = parse_args()
    mod = _load_khtm_module()
    run_seed_robustness(
        mod,
        Path(args.results) if Path(args.results).is_absolute() else PROJECT_ROOT / args.results,
        directions=args.directions,
        seeds=args.seeds,
        scenario_split_seed=args.scenario_split_seed,
        model_run_label=args.model_run_label,
        max_scenarios=args.max_scenarios,
        save_per_seed_json=args.save_per_seed_json,
        dataset="Lebanon",
        n_workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
