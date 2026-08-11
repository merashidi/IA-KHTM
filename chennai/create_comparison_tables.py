"""
create_comparison_tables.py  (Chennai)
=======================================
Build comparison tables for the Chennai production run (Direction A only).

Tables
------
  Table 1  Single-agent — Markov vs SA-KHTM
           JSD ↓, BLEU-2 ↑, |ΔEntropy| ↓
  Table 2  Multi-agent comparison (main result table)
           Real / SA-KHTM / IA-KHTM / benchmarks
           Conflict Rate, Mean NN, P10 NN, BLEU-2, Avg Same-Cell,
           R_unsup, NLL_trans
           R_unsup / NLL_trans are feasibility diagnostics (not IA-objective terms).

Benchmark rows appear when ``metrics_cell.json`` / ``metrics_continuous.json``
exist under ``khtm_outputs/chennai/benchmarks/<name>/direction_A/``.

Usage
-----
  python chennai/create_comparison_tables.py
  python chennai/create_comparison_tables.py --work-dir chennai/production
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chennai_config import (  # noqa: E402
    CHENNAI_EVAL_HORIZON,
    DIRECTION,
    PRODUCTION_DIR,
    chennai_khtm_root,
)

sys.path.insert(0, str(PROJECT_ROOT / "Analysis"))
from secondary_table_metrics import (  # noqa: E402
    SecondaryMetricCache,
    chennai_cache,
)

DIRECTIONS = [DIRECTION]

BENCHMARK_SOURCES: List[Tuple[str, str, str]] = [
    ("sf", "self_driven_particle_calibrated", "SDP Model"),
    ("lstm", "social_lstm", "Social LSTM"),
    ("traj", "trajectron", "Trajectron++"),
]

# Fallback when calibrated SDP has not been run for Chennai yet.
_BENCHMARK_FOLDER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "self_driven_particle_calibrated": ("self_driven_particle",),
}

# Feasibility diagnostics retained in Table 2 (not IA-objective terms).
TABLE2_FEASIBILITY_KEYS = (
    "unsupported_transition_rate",
    "transition_nll",
)

TABLE2_HEADERS = [
    "Conflict Rate",
    "Mean NN (m)",
    "P10 NN (m)",
    "BLEU-2",
    "Avg Same-Cell",
    "R_unsup ↓",
    "NLL_trans ↓",
]
TABLE2_COL_DEC = [4, 4, 4, 4, 4, 4, 4]

# Primary vs-real: 0,1,2,4. BLEU max: 3. Feasibility min: 5–6.
_TABLE2_VS_REAL_COLS = (0, 1, 2, 4)
_TABLE2_BLEU_COL = 3
_TABLE2_MIN_COLS = (5, 6)

# Multi-agent Table 2 labels (Table 1 single-agent row stays "SA-KHTM").
LABEL_SA_PURE = "SA-KHTM"
LABEL_IA = "IA-KHTM"
KHTM_MULTI_AGENT_MODELS = (LABEL_SA_PURE, LABEL_IA)
NON_COMPETING_MODELS: frozenset = frozenset()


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


def _nan() -> float:
    return float("nan")


def _isnan(v: Any) -> bool:
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return True


def _fmt(v: Any, dec: int = 4) -> str:
    if v is None or _isnan(v):
        return "—"
    return f"{float(v):.{dec}f}"


def _direction_base(root: Path) -> Path:
    return root / f"direction_{DIRECTION}"


def _single_agent_metrics(root: Path, kind: str) -> Optional[Dict]:
    if kind == "markov":
        names = [f"metrics_markov_direction{DIRECTION}.json"]
    else:
        names = [f"metrics_direction{DIRECTION}.json"]
    for d in (
        _direction_base(root) / "single_agent",
        root / "calibrate_single_agent" / f"direction_{DIRECTION}",
    ):
        for name in names:
            loaded = _load(d / name)
            if loaded is not None:
                return loaded
    return None


def _benchmark_folder_candidates(folder: str) -> List[str]:
    names = [folder]
    for alt in _BENCHMARK_FOLDER_ALIASES.get(folder, ()):
        if alt not in names:
            names.append(alt)
    return names


def _load_benchmark_pair(root: Path, folder: str) -> Tuple[Optional[Dict], Optional[Dict]]:
    for name in _benchmark_folder_candidates(folder):
        for variant in (name, f"{name}_fast"):
            base = root / "benchmarks" / variant / f"direction_{DIRECTION}"
            cell = _load(base / "metrics_cell.json")
            cont = _load(base / "metrics_continuous.json")
            if cell is not None or cont is not None:
                return cell, cont
    return None, None


def _scenario_eval(root: Path) -> Optional[Dict]:
    return _load(
        _direction_base(root) / "scenario_evaluation"
        / f"scenario_evaluation_direction{DIRECTION}.json"
    )


def load_results(root: Path) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "sa_single": _single_agent_metrics(root, "khtm"),
        "markov": _single_agent_metrics(root, "markov"),
        "scenario": _scenario_eval(root),
    }
    for prefix, folder, display in BENCHMARK_SOURCES:
        cell, cont = _load_benchmark_pair(root, folder)
        entry[f"{prefix}_cell"] = cell
        entry[f"{prefix}_cont"] = cont
        entry[f"{prefix}_name"] = display
        entry[f"{prefix}_folder"] = folder
    return entry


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


def build_table1(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for label, key in [("Markov", "markov"), ("SA-KHTM", "sa_single")]:
        d = data.get(key)
        rows.append({
            "model": label,
            "JSD": _get(d, "jsd", default=_nan()),
            "BLEU_2": _get(d, "avg_bleu_2", default=_nan()),
            "entropy_diff": abs(
                float(_get(d, "gen_entropy", default=0.0))
                - float(_get(d, "ref_entropy", default=0.0))
            ),
        })
    return rows


def build_table2(
    data: Dict[str, Any],
    root: Path,
    *,
    sec_cache: Optional[SecondaryMetricCache] = None,
    work_dir: Optional[Path] = None,
) -> List[Tuple[str, List[Any]]]:
    sc = data.get("scenario")
    real = _get(sc, "real", default={}) or {}
    base = _get(sc, "generated_base", default={}) or {}
    ia = _get(sc, "generated_with_interaction", default={}) or {}
    cache = sec_cache or chennai_cache(
        work_dir or root.parent, eval_horizon=CHENNAI_EVAL_HORIZON,
    )
    base_dir = _direction_base(root)

    rows: List[Tuple[str, List[Any]]] = [
        _row_table2(
            "Real (data)",
            conflict=_get(real, "conflict_rate"),
            mean_nn=_get(real, "mean_nn_distance"),
            p10_nn=_get(real, "p10_nn_distance"),
            avg_same=_get(real, "avg_same_cell_conflicts"),
        ),
    ]

    if base:
        rows.append(_row_table2(
            LABEL_SA_PURE,
            conflict=_get(base, "conflict_rate"),
            mean_nn=_get(base, "mean_nn_distance"),
            p10_nn=_get(base, "p10_nn_distance"),
            bleu2=_get(sc, "mean_per_agent_bleu2_vs_real_base"),
            avg_same=_get(base, "avg_same_cell_conflicts"),
            secondary=cache.for_khtm(
                sc, LABEL_SA_PURE, direction=DIRECTION, direction_base=base_dir,
            ),
        ))

    if ia:
        rows.append(_row_table2(
            LABEL_IA,
            conflict=_get(ia, "conflict_rate"),
            mean_nn=_get(ia, "mean_nn_distance"),
            p10_nn=_get(ia, "p10_nn_distance"),
            bleu2=_get(sc, "mean_per_agent_bleu2_vs_real_with_interaction"),
            avg_same=_get(ia, "avg_same_cell_conflicts"),
            secondary=cache.for_khtm(
                sc, LABEL_IA, direction=DIRECTION, direction_base=base_dir,
            ),
        ))

    for prefix, folder, display in BENCHMARK_SOURCES:
        cell = data.get(f"{prefix}_cell")
        cont = data.get(f"{prefix}_cont")
        if cell is None and cont is None:
            continue
        sec = cache.for_benchmark(
            cell, direction=DIRECTION, results_root=root, folder=folder,
            folder_aliases=_BENCHMARK_FOLDER_ALIASES,
        )
        rows.append(_row_table2(
            display,
            conflict=_get(cell, "conflict_rate"),
            mean_nn=_get(cell, "mean_nn_distance"),
            p10_nn=_get(cell, "p10_nn_distance"),
            bleu2=_get(cell, "BLEU_2"),
            avg_same=_get(cell, "avg_same_cell_conflicts"),
            secondary=sec,
        ))
    return rows


def _best_mask(values: List[float], mode: str) -> List[bool]:
    finite = [v for v in values if not _isnan(v)]
    if not finite:
        return [False] * len(values)
    best_val = min(finite) if mode == "min" else max(finite)
    return [not _isnan(v) and abs(v - best_val) < 1e-10 for v in values]


def _best_mask_vs_real(values: List[float], real: float) -> List[bool]:
    if _isnan(real):
        return [False] * len(values)
    errs = [abs(v - real) if not _isnan(v) else float("inf") for v in values]
    best_err = min(errs)
    return [abs(e - best_err) < 1e-10 for e in errs]


def _table1_best_masks(rows: List[Tuple[str, List[Any]]]) -> List[List[bool]]:
    modes = ["min", "max", "min"]
    return [
        _best_mask([r[1][c] for r in rows], modes[c]) if rows else []
        for c in range(3)
    ]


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


def _table2_best_masks(rows: List[Tuple[str, List[Any]]]) -> List[List[bool]]:
    if not rows:
        return [[] for _ in TABLE2_HEADERS]
    has_real = rows[0][0] == "Real (data)"
    real_vals = rows[0][1] if has_real else None

    masks: List[List[bool]] = []
    for c in range(len(TABLE2_HEADERS)):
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
        masks.append(mask)
    return masks


def _col_dec(col_dec: List[int], col_idx: int, default: int = 4) -> int:
    return col_dec[col_idx] if col_idx < len(col_dec) else default


def _print_table(
    title: str,
    headers: List[str],
    rows: List[Tuple[str, List[Any]]],
    *,
    best_masks: Optional[List[List[bool]]] = None,
    col_dec: Optional[List[int]] = None,
) -> None:
    display_rows = _rows_for_display(rows)
    display_masks = _remap_masks_for_display(rows, best_masks)
    col_w = [max(len(h), 10) for h in headers]
    row_w = 18
    sep = "─" * (row_w + 2 + sum(c + 3 for c in col_w))
    print(f"\n{sep}\n  {title}\n{sep}")
    print(f"  {'Model':<{row_w}}  " + "  ".join(f"{h:>{col_w[i]}}" for i, h in enumerate(headers)))
    print("  " + "─" * (row_w + sum(c + 2 for c in col_w) + 2 * len(headers)))
    for r_idx, (model, vals) in enumerate(display_rows):
        cells = []
        for c_idx, v in enumerate(vals):
            dec = _col_dec(col_dec or [], c_idx)
            s = _fmt(v, dec=dec) if not isinstance(v, str) else v
            star = (
                display_masks is not None
                and c_idx < len(display_masks)
                and r_idx < len(display_masks[c_idx])
                and display_masks[c_idx][r_idx]
            )
            cells.append(f"{'*' if star else ' '}{s:>{col_w[c_idx] - 1}}")
        print(f"  {model:<{row_w}}  " + "  ".join(cells))
    print(sep)


def _latex_val(v: Any, dec: int = 4, bold: bool = False) -> str:
    if _isnan(v):
        return "—"
    s = f"{float(v):.{dec}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _latex_table(
    caption: str,
    label: str,
    headers: List[str],
    rows: List[Tuple[str, List[Any]]],
    *,
    best_masks: Optional[List[List[bool]]] = None,
    col_dec: Optional[List[int]] = None,
) -> str:
    col_spec = "l" + "r" * len(headers)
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
    disp_masks = _remap_masks_for_display(rows, best_masks)
    for r_idx, (model, vals) in enumerate(_rows_for_display(rows)):
        cells = []
        for c_idx, v in enumerate(vals):
            bold = (
                disp_masks is not None
                and c_idx < len(disp_masks)
                and r_idx < len(disp_masks[c_idx])
                and disp_masks[c_idx][r_idx]
            )
            cells.append(_latex_val(v, dec=_col_dec(col_dec or [], c_idx), bold=bold))
        lines.append("    " + model + " & " + " & ".join(cells) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def _write_csv_rows(path: Path, headers: List[str], rows: List[Tuple[str, List[Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model"] + headers)
        for model, vals in rows:
            w.writerow([model] + list(vals))


def _write_csv_dict(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _benchmark_status(data: Dict[str, Any]) -> Dict[str, str]:
    status: Dict[str, str] = {}
    for prefix, folder, display in BENCHMARK_SOURCES:
        cell = data.get(f"{prefix}_cell")
        cont = data.get(f"{prefix}_cont")
        if cell is not None and cont is not None:
            status[display] = "complete"
        elif cell is not None or cont is not None:
            status[display] = "partial"
        else:
            status[display] = "missing"
        status[f"{display}_folder"] = folder
    return status


class _Tee:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, data: str) -> None:
        self._stdout.write(data)
        self._file.write(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        sys.stdout = self._stdout
        self._file.close()


def main() -> int:
    p = argparse.ArgumentParser(description="Chennai comparison tables (Direction A).")
    p.add_argument("--work-dir", type=Path, default=PRODUCTION_DIR)
    args = p.parse_args()

    work_dir = args.work_dir.resolve()
    khtm_root = chennai_khtm_root(work_dir)
    if not khtm_root.is_dir():
        raise SystemExit(f"Missing KHTM outputs at {khtm_root}")

    out_dir = khtm_root / "comparison_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tee = _Tee(out_dir / "create_comparison_tables.log")

    try:
        data = load_results(khtm_root)
        sec_cache = chennai_cache(work_dir, eval_horizon=CHENNAI_EVAL_HORIZON)
        t1 = build_table1(data)
        t2 = build_table2(data, khtm_root, sec_cache=sec_cache, work_dir=work_dir)

        t2_masks = _table2_best_masks(t2)
        t1_rows = [
            (r["model"], [r["JSD"], r["BLEU_2"], r["entropy_diff"]])
            for r in t1
        ]
        t1_masks = _table1_best_masks(t1_rows)

        _write_csv_dict(out_dir / f"table1_single_agent_{DIRECTION}.csv", t1)
        _write_csv_rows(out_dir / f"table2_multi_agent_{DIRECTION}.csv", TABLE2_HEADERS, t2)

        bench_status = _benchmark_status(data)
        meta = {
            "dataset": "Chennai",
            "direction": DIRECTION,
            "eval_horizon_steps": CHENNAI_EVAL_HORIZON,
            "work_dir": str(work_dir.relative_to(PROJECT_ROOT)),
            "benchmark_status": bench_status,
            "n_scenarios_khtm": _get(data.get("scenario"), "n_scenarios"),
            "tables": ["table1_single_agent", "table2_multi_agent"],
        }
        with open(out_dir / "chennai_tables_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        latex_parts = [
            "% Auto-generated by chennai/create_comparison_tables.py",
            f"% Direction {DIRECTION} | eval horizon = {CHENNAI_EVAL_HORIZON} steps @ 2 Hz",
            "",
            _latex_table(
                f"Single-agent trajectory quality — Chennai Direction {DIRECTION}. "
                "Best value per column in \\textbf{bold}; * in console.",
                f"tab:chennai_sa_{DIRECTION.lower()}",
                ["JSD", "BLEU-2", "|ΔEntropy|"],
                t1_rows,
                best_masks=t1_masks,
            ),
            "",
            _latex_table(
                f"Multi-agent scenario comparison — Chennai Direction {DIRECTION}. "
                f"Eval horizon = {CHENNAI_EVAL_HORIZON} cell steps (~6 s @ 2 Hz). "
                "Primary physical columns: closest to Real. BLEU-2: highest. "
                "R\\_unsup and NLL\\_trans: lowest. "
                "R\\_unsup / NLL\\_trans are feasibility diagnostics, not IA-objective terms.",
                f"tab:chennai_ma_{DIRECTION.lower()}",
                TABLE2_HEADERS,
                t2,
                best_masks=t2_masks,
                col_dec=TABLE2_COL_DEC,
            ),
        ]
        tex_path = out_dir / "tables_combined.tex"
        tex_path.write_text("\n".join(latex_parts) + "\n", encoding="utf-8")

        print(f"[SAVE] Tables → {out_dir.relative_to(PROJECT_ROOT)}")
        print(f"[SAVE] LaTeX  → {tex_path.relative_to(PROJECT_ROOT)}")
        print(f"[META] Benchmark status: {bench_status}")

        _print_table(
            f"Table 1 — Single-agent (Direction {DIRECTION})\n  * = best among models",
            ["JSD", "BLEU-2", "entropy_diff"],
            t1_rows,
            best_masks=t1_masks,
        )
        _print_table(
            f"Table 2 — Multi-agent comparison (Direction {DIRECTION})\n"
            f"  * = best among models",
            TABLE2_HEADERS, t2,
            best_masks=t2_masks, col_dec=TABLE2_COL_DEC,
        )
    finally:
        tee.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
