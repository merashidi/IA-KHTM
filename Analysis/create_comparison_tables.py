"""
create_comparison_tables.py
===========================
Reads results from a KHTM output folder and builds two comparison tables:

  Table 1  Single-agent trajectory quality
           Markov vs SA-KHTM  —  JSD ↓, BLEU-2 ↑, |ΔEntropy| ↓

  Table 2  Multi-agent scenario comparison  (main result table)
           Real / SA-KHTM / IA-KHTM / SDP Model /
           Social LSTM / Trajectron++
           —  Conflict Rate, Mean NN (m), P10 NN (m), BLEU-2 ↑,
              Avg Same-Cell, R_unsup, NLL_trans
           R_unsup / NLL_trans are feasibility diagnostics (not IA-objective terms).
           SDP Model reads ``benchmarks/self_driven_particle_calibrated``
           (falls back to ``benchmarks/self_driven_particle`` if missing).
           All cell-based metrics use the shared 60-step benchmark horizon
           (``BENCHMARK_EVAL_HORIZON`` in khtm_model.py).
           Models whose result JSONs are missing are omitted from the table.

Best value in each column is marked with * in console output and \\textbf{} in LaTeX.
For metrics that should match Real data (conflict_rate, mean_nn_dist, p10_nn_dist,
avg_same_cell) the model with smallest absolute error vs Real is marked as best.
R_unsup and NLL_trans: lowest wins.

Outputs
-------
  <results_root>/comparison_tables/table1_single_agent_{A,B}.csv
  <results_root>/comparison_tables/table2_multi_agent_{A,B}.csv
  <results_root>/comparison_tables/tables_combined.tex
  <results_root>/comparison_tables/lebanon_tables_meta.json
  <results_root>/comparison_tables/create_comparison_tables.log

Usage
-----
  python Analysis/create_comparison_tables.py
  python Analysis/create_comparison_tables.py --results khtm_outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from secondary_table_metrics import (  # noqa: E402
    SecondaryMetricCache,
    lebanon_cache,
)

DIRECTIONS = ["A", "B"]

DEFAULT_RESULTS_ROOT = "khtm_outputs"

# (data key prefix, benchmarks/ folder name, display name)
BENCHMARK_SOURCES: List[Tuple[str, str, str]] = [
    ("sf",   "self_driven_particle_calibrated", "SDP Model"),
    ("lstm", "social_lstm",                    "Social LSTM"),
    ("traj", "trajectron",                     "Trajectron++"),
]

# Older / alternate benchmark output folders (fallback if primary missing)
_BENCHMARK_FOLDER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "self_driven_particle_calibrated": (
        "self_driven_particle",
        "social_force",
        "self_driven_particle_v2",
        "social_force_v2",
    ),
    "trajectron": ("trajectron_v2",),
}

TABLE2_FEASIBILITY_KEYS = (
    "unsupported_transition_rate",
    "transition_nll",
)

TABLE2_COL_DEC = [4, 4, 4, 4, 4, 4, 4]

# Primary vs-real: 0,1,2,4. BLEU max: 3. Feasibility min: 5–6.
_TABLE2_VS_REAL_COLS = (0, 1, 2, 4)
_TABLE2_BLEU_COL = 3
_TABLE2_MIN_COLS = (5, 6)

# Multi-agent Table 2 row labels (distinct from Table 1 single-agent SA-KHTM).
LABEL_SA_PURE = "SA-KHTM"
LABEL_IA = "IA-KHTM"
KHTM_MULTI_AGENT_MODELS = (LABEL_SA_PURE, LABEL_IA)
# Reserved for models shown but excluded from * ranking (currently unused).
NON_COMPETING_MODELS: frozenset = frozenset()


# ── JSON helpers ──────────────────────────────────────────────────────────────

def _load(path: Path) -> Optional[Dict]:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _get(d: Optional[Dict], *keys, default=None):
    if d is None:
        return default
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# ── Load all result files ─────────────────────────────────────────────────────

MODEL_RUN_LABEL = ""


def _khtm_direction_candidates(root: Path, direction: str) -> List[Path]:
    """KHTM result dirs to try, in priority order."""
    subs: List[str] = []
    if MODEL_RUN_LABEL:
        subs.append(MODEL_RUN_LABEL)
    subs.extend(["", "calibrate_interaction"])
    seen: set[str] = set()
    out: List[Path] = []
    for sub in subs:
        if sub in seen:
            continue
        seen.add(sub)
        out.append(
            root / sub / f"direction_{direction}" if sub
            else root / f"direction_{direction}"
        )
    return out


def _direction_base(root: Path, direction: str) -> Path:
    for p in _khtm_direction_candidates(root, direction):
        if p.is_dir():
            return p
    candidates = _khtm_direction_candidates(root, direction)
    return candidates[0] if candidates else root / f"direction_{direction}"


def _single_agent_metrics(root: Path, direction: str, kind: str) -> Optional[Dict]:
    if kind == "markov":
        filenames = [f"metrics_markov_direction{direction}.json", "metrics_markov.json"]
    else:
        filenames = [f"metrics_direction{direction}.json", "metrics.json"]

    search_dirs = [
        _direction_base(root, direction) / "single_agent",
        root / "calibrate_single_agent" / f"direction_{direction}",
        root / f"direction_{direction}" / "single_agent",
    ]
    seen: set[Path] = set()
    for sa_dir in search_dirs:
        if sa_dir in seen:
            continue
        seen.add(sa_dir)
        for fname in filenames:
            loaded = _load(sa_dir / fname)
            if loaded is not None:
                return loaded
    return None


def _results_has_data(root: Path) -> bool:
    """True if ``root`` contains at least one expected result artifact."""
    if not root.is_dir():
        return False
    for direction in DIRECTIONS:
        d = direction
        for base in _khtm_direction_candidates(root, d):
            if _load(base / "scenario_evaluation"
                      / f"scenario_evaluation_direction{d}.json"):
                return True
        if _single_agent_metrics(root, d, "") or _single_agent_metrics(root, d, "markov"):
            return True
        for _, folder, _ in BENCHMARK_SOURCES:
            cell, cont = _load_benchmark_pair(root, d, folder)
            if cell is not None or cont is not None:
                return True
    return False


def _benchmark_folder_candidates(folder: str) -> List[str]:
    names = [folder]
    for alt in _BENCHMARK_FOLDER_ALIASES.get(folder, ()):
        if alt not in names:
            names.append(alt)
    return names


def _load_benchmark_pair(
    root: Path, direction: str, folder: str,
) -> Tuple[Optional[Dict], Optional[Dict]]:
    """Load cell + continuous metrics; try folder (+ legacy alias) and ``_fast``."""
    for name in _benchmark_folder_candidates(folder):
        for variant in (name, f"{name}_fast"):
            base = root / "benchmarks" / variant / f"direction_{direction}"
            cell = _load(base / "metrics_cell.json")
            cont = _load(base / "metrics_continuous.json")
            if cell is not None or cont is not None:
                return cell, cont
    return None, None


def _benchmark_table2_ready(cell: Optional[Dict], cont: Optional[Dict]) -> bool:
    return cell is not None


def _scenario_ready(scenario: Optional[Dict]) -> bool:
    return isinstance(scenario, dict) and bool(scenario)


def _scenario_has_real(scenario: Optional[Dict]) -> bool:
    return _scenario_ready(scenario) and isinstance(scenario.get("real"), dict)


def _scenario_has_base(scenario: Optional[Dict]) -> bool:
    return (
        _scenario_ready(scenario)
        and isinstance(scenario.get("generated_base"), dict)
    )


def _scenario_has_with_interaction(scenario: Optional[Dict]) -> bool:
    return (
        _scenario_ready(scenario)
        and isinstance(scenario.get("generated_with_interaction"), dict)
    )


def _row_table2(
    model: str,
    *,
    conflict: Any = None,
    mean_nn: Any = None,
    p10_nn: Any = None,
    bleu2: Any = None,
    avg_same: Any = None,
    secondary: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[Any]]:
    sec = secondary or {}
    return model, [
        conflict if conflict is not None else _nan(),
        mean_nn if mean_nn is not None else _nan(),
        p10_nn if p10_nn is not None else _nan(),
        bleu2 if bleu2 is not None else _nan(),
        avg_same if avg_same is not None else _nan(),
        *[sec.get(k, _nan()) for k in TABLE2_FEASIBILITY_KEYS],
    ]


def _row_benchmark_table2(
    display_name: str,
    cell: Optional[Dict],
    *,
    secondary: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[Any]]:
    return _row_table2(
        display_name,
        conflict=_get(cell, "conflict_rate"),
        mean_nn=_get(cell, "mean_nn_distance"),
        p10_nn=_get(cell, "p10_nn_distance"),
        bleu2=_get(cell, "BLEU_2"),
        avg_same=_get(cell, "avg_same_cell_conflicts"),
        secondary=secondary,
    )


def _is_non_competing(model: str) -> bool:
    return model in NON_COMPETING_MODELS


def _rows_for_display(rows: List[Tuple[str, List[Any]]]) -> List[Tuple[str, List[Any]]]:
    return [(name, vals) for name, vals in rows if not _is_non_competing(name)]


def _remap_masks_for_display(
    rows: List[Tuple[str, List[Any]]],
    masks: Optional[List[List[bool]]],
) -> Optional[List[List[bool]]]:
    if masks is None:
        return None
    keep = [i for i, (name, _) in enumerate(rows) if not _is_non_competing(name)]
    return [[masks[c][i] for i in keep] for c in range(len(masks))]


def _ranking_mask_for_column(
    rows: List[Tuple[str, List[Any]]],
    col_idx: int,
    *,
    mode: str,
    real_val: Any = None,
) -> List[bool]:
    """Best-value mask over *rows*, excluding Real and NON_COMPETING_MODELS."""
    result = [False] * len(rows)
    competing = [
        (i, row[1][col_idx])
        for i, row in enumerate(rows)
        if row[0] != "Real (data)" and not _is_non_competing(row[0])
    ]
    if not competing:
        return result
    vals = [v for _, v in competing]
    if mode == "vs_real":
        sub = _best_mask_vs_real(vals, real_val)
    elif mode == "min":
        sub = _best_mask(vals, "min")
    elif mode == "max":
        sub = _best_mask(vals, "max")
    else:
        sub = [False] * len(vals)
    for (row_i, _), is_best in zip(competing, sub):
        result[row_i] = is_best
    return result


def _table2_best_masks(
    rows: List[Tuple[str, List[Any]]],
    headers: List[str],
) -> List[List[bool]]:
    """Best masks for Table 2; Real and NON_COMPETING_MODELS excluded from selection."""
    if not rows:
        return [[] for _ in headers]

    has_real = rows[0][0] == "Real (data)"
    real_vals = rows[0][1] if has_real else None

    best_masks: List[List[bool]] = []
    for c in range(len(headers)):
        if has_real and c in _TABLE2_VS_REAL_COLS:
            mask = _ranking_mask_for_column(
                rows, c, mode="vs_real", real_val=real_vals[c],  # type: ignore[index]
            )
        elif c == _TABLE2_BLEU_COL:
            mask = _ranking_mask_for_column(rows, c, mode="max")
        elif c in _TABLE2_MIN_COLS:
            mask = _ranking_mask_for_column(rows, c, mode="min")
        else:
            mask = [False] * len(rows)
        best_masks.append(mask)
    return best_masks


def load_results(root: Path) -> Dict[str, Dict]:
    """Return nested dict: data[direction][key] = json_dict_or_None."""
    data: Dict[str, Dict] = {}
    for d in DIRECTIONS:
        base = _direction_base(root, d)
        entry: Dict[str, Any] = {
            "sa_single": _single_agent_metrics(root, d, ""),
            "markov":    _single_agent_metrics(root, d, "markov"),
            "scenario":  _load(
                base / "scenario_evaluation" / f"scenario_evaluation_direction{d}.json"
            ),
        }
        for prefix, folder, _ in BENCHMARK_SOURCES:
            cell, cont = _load_benchmark_pair(root, d, folder)
            entry[f"{prefix}_cell"] = cell
            entry[f"{prefix}_cont"] = cont
        data[d] = entry
    return data


# ── Table-building helpers ────────────────────────────────────────────────────

def _nan() -> float:
    return float("nan")


def _isnan(v) -> bool:
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return True


def _fmt(v, dec: int = 4) -> str:
    if _isnan(v):
        return "—"
    return f"{v:.{dec}f}"


def _best_mask(values: List[float], mode: str) -> List[bool]:
    """
    Return a boolean mask indicating the best entry.
    mode = 'min'  → lowest finite value is best
    mode = 'max'  → highest finite value is best
    mode = 'real' → passed as (values, real_value) — closest to real is best
                    (handled separately)
    """
    finite = [v for v in values if not _isnan(v)]
    if not finite:
        return [False] * len(values)
    best_val = min(finite) if mode == "min" else max(finite)
    return [not _isnan(v) and abs(v - best_val) < 1e-10 for v in values]


def _best_mask_vs_real(values: List[float], real: float) -> List[bool]:
    """Best = smallest |value − real|."""
    if _isnan(real):
        return [False] * len(values)
    errs = [abs(v - real) if not _isnan(v) else float("inf") for v in values]
    best_err = min(errs)
    return [abs(e - best_err) < 1e-10 for e in errs]


# ── Logging ───────────────────────────────────────────────────────────────────

class _Tee:
    """Mirror stdout to a log file."""

    def __init__(self, file_path: Path) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        self._file   = open(file_path, "w", buffering=1, encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout   = self

    def write(self, data: str) -> None:
        try:
            self._stdout.write(data)
        except (UnicodeEncodeError, UnicodeDecodeError):
            enc  = getattr(self._stdout, "encoding", None) or "ascii"
            safe = data.encode(enc, errors="replace").decode(enc, errors="replace")
            self._stdout.write(safe)
        self._file.write(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        sys.stdout = self._stdout
        self._file.close()


# ── Console printing ──────────────────────────────────────────────────────────

def _col_dec(col_dec: Optional[List[int]], col_idx: int, default: int = 4) -> int:
    if col_dec and col_idx < len(col_dec):
        return col_dec[col_idx]
    return default


def _print_table(
    title: str,
    headers: List[str],
    rows: List[Tuple[str, List[Any]]],
    best_masks: Optional[List[List[bool]]] = None,
    col_dec: Optional[List[int]] = None,
) -> None:
    """Print a nicely formatted table to stdout."""
    display_rows = _rows_for_display(rows)
    display_masks = _remap_masks_for_display(rows, best_masks)
    col_w = [max(len(h), 10) for h in headers]
    row_w = 18

    sep = "─" * (row_w + 2 + sum(c + 3 for c in col_w))
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)

    header_line = f"  {'Model':<{row_w}}  " + "  ".join(
        f"{h:>{col_w[i]}}" for i, h in enumerate(headers)
    )
    print(header_line)
    print("  " + "─" * (row_w + sum(c + 2 for c in col_w) + 2 * len(headers)))

    for r_idx, (model, vals) in enumerate(display_rows):
        cells = []
        for c_idx, v in enumerate(vals):
            s = _fmt(v, dec=_col_dec(col_dec, c_idx)) if not isinstance(v, str) else v
            is_best = (
                display_masks is not None
                and c_idx < len(display_masks)
                and r_idx < len(display_masks[c_idx])
                and display_masks[c_idx][r_idx]
            )
            cells.append(f"{'*' if is_best else ' '}{s:>{col_w[c_idx] - 1}}")
        print(f"  {model:<{row_w}}  " + "  ".join(cells))

    print(sep)


# ── LaTeX helpers ─────────────────────────────────────────────────────────────

def _latex_val(v, dec: int = 4, bold: bool = False) -> str:
    if _isnan(v):
        return "—"
    s = f"{v:.{dec}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _latex_table(
    caption: str,
    label: str,
    headers: List[str],
    rows: List[Tuple[str, List[Any]]],
    best_masks: Optional[List[List[bool]]] = None,
    dec: int = 4,
    col_dec: Optional[List[int]] = None,
) -> str:
    n_cols = len(headers)
    col_spec = "l" + "r" * n_cols
    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        "    \\toprule",
        "    Model & " + " & ".join(headers) + " \\\\",
        "    \\midrule",
    ]
    for r_idx, (model, vals) in enumerate(_rows_for_display(rows)):
        cells = []
        disp_masks = _remap_masks_for_display(rows, best_masks)
        for c_idx, v in enumerate(vals):
            bold = (
                disp_masks is not None
                and c_idx < len(disp_masks)
                and r_idx < len(disp_masks[c_idx])
                and disp_masks[c_idx][r_idx]
            )
            cells.append(_latex_val(v, dec=_col_dec(col_dec, c_idx, dec), bold=bold))
        lines.append("    " + model + " & " + " & ".join(cells) + " \\\\")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


# ── CSV save ──────────────────────────────────────────────────────────────────

def _save_csv(path: Path, headers: List[str],
              rows: List[Tuple[str, List[Any]]],
              col_dec: Optional[List[int]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model"] + headers)
        for model, vals in rows:
            row_vals = []
            for c_idx, v in enumerate(vals):
                if _isnan(v):
                    row_vals.append("")
                elif isinstance(v, str):
                    row_vals.append(v)
                else:
                    d = _col_dec(col_dec, c_idx)
                    row_vals.append(f"{v:.{d}f}")
            w.writerow([model] + row_vals)
    print(f"  [SAVE] {path.relative_to(PROJECT_ROOT)}")


# ── Table 1 — Single-agent trajectory quality ─────────────────────────────────

def build_table1(data: Dict, direction: str) -> Tuple[list, list, list]:
    d = data[direction]

    headers = ["JSD ↓", "BLEU-2 ↑", "|ΔEntropy| ↓"]
    rows: List[Tuple[str, List[Any]]] = []

    if d.get("markov") is not None:
        rows.append(("Markov", [
            _get(d["markov"], "jsd",          default=_nan()),
            _get(d["markov"], "avg_bleu_2",   default=_nan()),
            _get(d["markov"], "entropy_diff", default=_nan()),
        ]))

    if d.get("sa_single") is not None:
        rows.append(("SA-KHTM", [
            _get(d["sa_single"], "jsd",          default=_nan()),
            _get(d["sa_single"], "avg_bleu_2",   default=_nan()),
            _get(d["sa_single"], "entropy_diff", default=_nan()),
        ]))

    modes = ["min", "max", "min"]
    vals_per_col = [[r[1][c] for r in rows] for c in range(3)]
    best_masks = [
        _best_mask(vals_per_col[c], modes[c]) if rows else []
        for c in range(3)
    ]
    return headers, rows, best_masks


# ── Table 2 — Multi-agent scenario comparison ────────────────────────────────

def build_table2(
    data: Dict,
    direction: str,
    root: Path,
    *,
    sec_cache: Optional[SecondaryMetricCache] = None,
) -> Tuple[list, list, list]:
    d    = data[direction]
    sc   = d.get("scenario")
    real = (sc or {}).get("real", {})
    cache = sec_cache or lebanon_cache()
    base_dir = _direction_base(root, direction)

    headers = [
        "Conflict Rate", "Mean NN (m)", "P10 NN (m)", "BLEU-2 ↑",
        "Avg Same-Cell",
        "R_unsup ↓", "NLL_trans ↓",
    ]

    rows: List[Tuple[str, List[Any]]] = []

    if _scenario_has_real(sc):
        rows.append(_row_table2(
            "Real (data)",
            conflict=_get(real, "conflict_rate"),
            mean_nn=_get(real, "mean_nn_distance"),
            p10_nn=_get(real, "p10_nn_distance"),
            avg_same=_get(real, "avg_same_cell_conflicts"),
        ))

    if _scenario_has_base(sc):
        base = sc["generated_base"]
        rows.append(_row_table2(
            LABEL_SA_PURE,
            conflict=_get(base, "conflict_rate"),
            mean_nn=_get(base, "mean_nn_distance"),
            p10_nn=_get(base, "p10_nn_distance"),
            bleu2=sc.get("mean_per_agent_bleu2_vs_real_base", _nan()),
            avg_same=_get(base, "avg_same_cell_conflicts"),
            secondary=cache.for_khtm(
                sc, LABEL_SA_PURE, direction=direction, direction_base=base_dir,
            ),
        ))

    if _scenario_has_with_interaction(sc):
        wi = sc["generated_with_interaction"]
        rows.append(_row_table2(
            LABEL_IA,
            conflict=_get(wi, "conflict_rate"),
            mean_nn=_get(wi, "mean_nn_distance"),
            p10_nn=_get(wi, "p10_nn_distance"),
            bleu2=sc.get("mean_per_agent_bleu2_vs_real_with_interaction", _nan()),
            avg_same=_get(wi, "avg_same_cell_conflicts"),
            secondary=cache.for_khtm(
                sc, LABEL_IA, direction=direction, direction_base=base_dir,
            ),
        ))

    for prefix, folder, display_name in BENCHMARK_SOURCES:
        cell = d.get(f"{prefix}_cell")
        if _benchmark_table2_ready(cell, None):
            sec = cache.for_benchmark(
                cell,
                direction=direction,
                results_root=root,
                folder=folder,
                folder_aliases=_BENCHMARK_FOLDER_ALIASES,
            )
            rows.append(_row_benchmark_table2(
                display_name, cell, secondary=sec,
            ))

    best_masks = _table2_best_masks(rows, headers)
    return headers, rows, best_masks


def _benchmark_status(data: Dict, direction: str) -> Dict[str, str]:
    status: Dict[str, str] = {}
    d = data[direction]
    for prefix, folder, display in BENCHMARK_SOURCES:
        cell = d.get(f"{prefix}_cell")
        cont = d.get(f"{prefix}_cont")
        if cell is not None and cont is not None:
            status[display] = "complete"
        elif cell is not None or cont is not None:
            status[display] = "partial"
        else:
            status[display] = "missing"
        status[f"{display}_folder"] = folder
    return status


# ── LaTeX document ────────────────────────────────────────────────────────────

def build_latex(all_tables: Dict) -> str:
    lines = [
        "% Auto-generated by create_comparison_tables.py",
        "% Requires: \\usepackage{booktabs}",
        "",
    ]
    for direction in DIRECTIONS:
        t = all_tables[direction]
        lines.append(f"% ─────────────── Direction {direction} ───────────────")

        lines.append(_latex_table(
            caption=f"Single-agent trajectory quality — Direction {direction}. "
                    "Best value per column in \\textbf{{bold}}.",
            label=f"tab:single_agent_{direction.lower()}",
            headers=t["t1"]["headers"],
            rows=t["t1"]["rows"],
            best_masks=t["t1"]["best_masks"],
            dec=4,
        ))
        lines.append("")

        lines.append(_latex_table(
            caption=f"Multi-agent scenario comparison — Direction {direction}. "
                    "Primary physical columns (Conflict Rate, Mean~NN, P10~NN, "
                    "Avg Same-Cell): \\textbf{bold} = closest to Real. "
                    "BLEU-2: highest. "
                    "R\\_unsup and NLL\\_trans: lowest. "
                    "R\\_unsup / NLL\\_trans are feasibility diagnostics "
                    "(not IA-objective terms). "
                    "Missing result files omit that model from the table.",
            label=f"tab:multi_agent_{direction.lower()}",
            headers=t["t2"]["headers"],
            rows=t["t2"]["rows"],
            best_masks=t["t2"]["best_masks"],
            dec=4,
            col_dec=TABLE2_COL_DEC,
        ))
        lines.append("")

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build comparison tables from KHTM result JSONs."
    )
    p.add_argument(
        "--results", default=DEFAULT_RESULTS_ROOT,
        help="Folder name (relative to project root) containing results. "
             f"Default: {DEFAULT_RESULTS_ROOT}",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_root = PROJECT_ROOT / args.results
    output_dir   = results_root / "comparison_tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "create_comparison_tables.log"
    tee = _Tee(log_path)

    try:
        print(f"\n{'='*68}")
        print(f"  Comparison Tables — KHTM vs Benchmarks")
        print(f"  Results root : {results_root.relative_to(PROJECT_ROOT)}")
        print(f"  Output dir   : {output_dir.relative_to(PROJECT_ROOT)}")
        print(f"  Log file     : {log_path.relative_to(PROJECT_ROOT)}")
        print(f"{'='*68}")

        if not _results_has_data(results_root):
            print(
                f"\n[WARN] No result JSONs found under {results_root.relative_to(PROJECT_ROOT)}/.\n"
                f"       Run KHTM calibration and benchmarks first.\n"
            )

        data = load_results(results_root)
        sec_cache = lebanon_cache()

        # Check what was loaded
        for d in DIRECTIONS:
            loaded = [k for k, v in data[d].items() if v is not None]
            missing = [k for k, v in data[d].items() if v is None]
            print(f"  Direction {d}: loaded={loaded}")
            if missing:
                print(f"            missing={missing}")

        all_tables: Dict = {}
        latex_parts: List[str] = [
            "% Auto-generated by create_comparison_tables.py\n"
            "% Requires: \\usepackage{booktabs}\n",
        ]

        for direction in DIRECTIONS:
            all_tables[direction] = {}

            h1, r1, m1 = build_table1(data, direction)
            h2, r2, m2 = build_table2(
                data, direction, results_root, sec_cache=sec_cache,
            )

            print(f"\n  Direction {direction} — models included:")
            print(f"    Table 1: {[r[0] for r in r1] or ['(none)']}")
            print(f"    Table 2: {[r[0] for r in r2] or ['(none)']}")

            all_tables[direction] = {
                "t1": {"headers": h1, "rows": r1, "best_masks": m1},
                "t2": {"headers": h2, "rows": r2, "best_masks": m2},
            }

            # ── Console ───────────────────────────────────────────────────────
            _print_table(
                f"Table 1 — Single-Agent Trajectory Quality  (Direction {direction})\n"
                f"  * = best among models",
                h1, r1, m1,
            )
            _print_table(
                f"Table 2 — Multi-Agent Scenario Comparison  (Direction {direction})\n"
                f"  * = best among models",
                h2, r2, m2, col_dec=TABLE2_COL_DEC,
            )

            # ── CSV ─────────────────────────────────────────────────────────
            _save_csv(output_dir / f"table1_single_agent_{direction}.csv", h1, r1)
            _save_csv(output_dir / f"table2_multi_agent_{direction}.csv",  h2, r2, TABLE2_COL_DEC)

            # ── LaTeX ───────────────────────────────────────────────────────
            latex_parts.append(f"% ─── Direction {direction} ───")
            latex_parts.append(_latex_table(
                caption=f"Single-agent trajectory quality — Direction {direction}. "
                        r"Best value per column in \textbf{bold}.",
                label=f"tab:single_agent_{direction.lower()}",
                headers=h1, rows=r1, best_masks=m1, dec=4,
            ))
            latex_parts.append("")
            latex_parts.append(_latex_table(
                caption=(
                    f"Multi-agent scenario comparison — Direction {direction}. "
                    r"Primary physical columns: \textbf{bold} = closest to Real. "
                    r"BLEU-2: highest. "
                    r"R\_unsup and NLL\_trans: lowest. "
                    r"R\_unsup / NLL\_trans are feasibility diagnostics, "
                    r"not IA-objective terms. "
                    r"Models without result JSONs are omitted."
                ),
                label=f"tab:multi_agent_{direction.lower()}",
                headers=h2, rows=r2, best_masks=m2, dec=4, col_dec=TABLE2_COL_DEC,
            ))
            latex_parts.append("")

        meta = {
            "dataset": "Lebanon",
            "directions": list(DIRECTIONS),
            "results_root": str(results_root.relative_to(PROJECT_ROOT)),
            "benchmark_status": {
                d: _benchmark_status(data, d) for d in DIRECTIONS
            },
            "tables": ["table1_single_agent", "table2_multi_agent"],
        }
        with open(output_dir / "lebanon_tables_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"  [SAVE] {output_dir.relative_to(PROJECT_ROOT)}/lebanon_tables_meta.json")

        tex_path = output_dir / "tables_combined.tex"
        tex_path.write_text("\n".join(latex_parts), encoding="utf-8")
        print(f"  [SAVE] {tex_path.relative_to(PROJECT_ROOT)}")

        print(f"\n{'='*68}")
        print(f"  Done. All outputs in: {output_dir.relative_to(PROJECT_ROOT)}")
        print(f"{'='*68}\n")
    finally:
        tee.close()


if __name__ == "__main__":
    main()
