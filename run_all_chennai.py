"""
run_all_chennai.py
==================
Master runner for the Chennai mixed-traffic pipeline.

Stages
------
  0  Prepare   — check / build Final_Chennai_Data.csv
  1  Pipeline  — Voronoi + trajectories + tracks_with_cells (strict train-only split)
  2  KHTM      — SA-KHTM + IA-KHTM calibration + scenario evaluation
  3  Benchmarks — SDP, Social LSTM, Trajectron++ (Direction A)
  4  Analysis  — comparison tables (incl. spatial metrics)

Cell size
---------
Chennai uses a fixed Voronoi grid step (default: 5 m via ``--cell-size``).

Usage
-----
  python run_all_chennai.py                          # 5 m default
  python run_all_chennai.py --cell-size 5
  python run_all_chennai.py --skip-benchmarks
  python run_all_chennai.py --only khtm
  python run_all_chennai.py --promote-from-sensitivity 5
  python run_all_chennai.py --legacy-split --legacy-all-data   # old protocol
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent
CHENNAI_DIR = ROOT / "chennai"
LOG_DIR = ROOT / "khtm_outputs" / "chennai" / "logs"
LOG_FILE = LOG_DIR / "run_all_chennai.log"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(CHENNAI_DIR) not in sys.path:
    sys.path.append(str(CHENNAI_DIR))  # after ROOT — avoid shadowing root data_split.py

from chennai_config import (  # noqa: E402
    CHENNAI_SCENARIO_N_AGENTS,
    CHENNAI_SCENARIO_RADIUS_M,
    DATA_CSV,
    DEFAULT_CELL_SIZE,
    DEFAULT_IA_MAXITER,
    DEFAULT_MAX_SCENARIOS_PER_ITER,
    DEFAULT_POPSIZE,
    DEFAULT_SA_MAXITER,
    PRODUCTION_DIR,
    ensure_chennai_manifest,
    khtm_complete,
    pipeline_complete,
    promote_cell_size,
)
from chennai_pipeline import (  # noqa: E402
    configure_runtime,
    init_data,
    run_data_pipeline,
    run_khtm_pipeline,
)


class _Tee:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()
        self._file.write(text)
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def _hms(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _banner(tee: _Tee, text: str, char: str = "=") -> None:
    line = char * 68
    tee.write(f"\n{line}\n  {text}\n{line}\n")


def _run_script(
    label: str,
    script: Path,
    args: List[str],
    tee: _Tee,
    continue_on_error: bool,
    *,
    legacy_split: bool = False,
) -> bool:
    cmd = [sys.executable, "-u", str(script)] + args
    tee.write(f"\n[RUN] {' '.join(cmd)}\n")
    t0 = time.perf_counter()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    if legacy_split:
        env["KHTM_LEGACY_SPLIT"] = "1"
    else:
        env.pop("KHTM_LEGACY_SPLIT", None)

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        tee.write(line)
    proc.wait()
    elapsed = time.perf_counter() - t0
    if proc.returncode == 0:
        tee.write(f"\n  ✓  {label} completed in {_hms(elapsed)}\n")
        return True
    tee.write(f"\n  ✗  {label} FAILED (exit {proc.returncode}) after {_hms(elapsed)}\n")
    if not continue_on_error:
        tee.write("  Stopping. Use --continue-on-error to keep going.\n")
    return False


def _resolve_cell_size(args: argparse.Namespace) -> int:
    if args.promote_from_sensitivity is not None:
        return int(args.promote_from_sensitivity)
    return int(args.cell_size)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chennai master runner: pipeline → KHTM → benchmarks → analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--cell-size", type=int, default=DEFAULT_CELL_SIZE, metavar="M",
                   help=f"Grid step in meters (default: {DEFAULT_CELL_SIZE}).")
    p.add_argument("--promote-from-sensitivity", type=int, default=None, metavar="M",
                   help="Copy sensitivity_results/cell_<M> to production/ and exit.")
    p.add_argument("--sa-only", action="store_true", help="Skip IA calibration in KHTM stage.")
    p.add_argument(
        "--sa-maxiter", type=int, default=DEFAULT_SA_MAXITER,
        help=f"SA-KHTM DE generations (default: {DEFAULT_SA_MAXITER}).",
    )
    p.add_argument(
        "--ia-maxiter", type=int, default=DEFAULT_IA_MAXITER,
        help=f"IA-KHTM DE generations (default: {DEFAULT_IA_MAXITER}).",
    )
    p.add_argument("--popsize", type=int, default=DEFAULT_POPSIZE)
    p.add_argument("--max-scenarios-per-iter", type=int, default=DEFAULT_MAX_SCENARIOS_PER_ITER)
    p.add_argument("--skip-prepare", action="store_true")
    p.add_argument("--skip-pipeline", action="store_true")
    p.add_argument("--skip-khtm", action="store_true")
    p.add_argument("--skip-benchmarks", action="store_true")
    p.add_argument("--skip-analysis", action="store_true")
    p.add_argument("--only", choices=["prepare", "pipeline", "khtm", "benchmarks", "analysis"])
    p.add_argument("--force-pipeline", action="store_true")
    p.add_argument("--legacy-split", action="store_true")
    p.add_argument("--legacy-all-data", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--lstm-fast", action="store_true")
    p.add_argument("--lstm-gpu", type=int, default=None, metavar="ID")
    p.add_argument("--lstm-cpu", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tee = _Tee(LOG_FILE)

    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _banner(tee, f"Chennai IA-KHTM — Full Run   {started}")
    tee.write(f"Log file : {LOG_FILE}\n")
    tee.write(
        f"Split    : {'LEGACY SA + all Voronoi + random IA' if args.legacy_split else 'SA manifest + time-block IA scenarios'}\n"
    )
    tee.write(
        f"Voronoi  : {'all GPS (legacy)' if args.legacy_all_data else 'train vehicles only'}\n"
    )

    if args.promote_from_sensitivity is not None:
        promote_cell_size(args.promote_from_sensitivity, force=args.force_pipeline)
        tee.close()
        return

    cell_size = _resolve_cell_size(args)
    work_dir = PRODUCTION_DIR
    tee.write(f"Cell size: {cell_size} m\n")
    tee.write(f"IA scen. : n={CHENNAI_SCENARIO_N_AGENTS}  r={CHENNAI_SCENARIO_RADIUS_M} m  (time-block 80/20 + horizon gap)\n")
    tee.write(f"Work dir : {work_dir.relative_to(ROOT)}\n")

    train_only = not args.legacy_all_data
    use_split = not args.legacy_split
    configure_runtime(train_only_voronoi=train_only, use_vehicle_split=use_split)

    if args.only:
        run_prepare = args.only == "prepare"
        run_pipeline = args.only == "pipeline"
        run_khtm = args.only == "khtm"
        run_benchmarks = args.only == "benchmarks"
        run_analysis = args.only == "analysis"
    else:
        run_prepare = not args.skip_prepare
        run_pipeline = not args.skip_pipeline
        run_khtm = not args.skip_khtm
        run_benchmarks = not args.skip_benchmarks
        run_analysis = not args.skip_analysis

    wall_start = time.perf_counter()
    results: List[tuple[str, bool]] = []

    # ── Stage 0: Prepare ─────────────────────────────────────────────────────
    if run_prepare:
        _banner(tee, "STAGE: Prepare", char="-")
        if not DATA_CSV.exists():
            ok = _run_script(
                "Prepare Chennai CSV",
                CHENNAI_DIR / "prepare_chennai_dataset.py",
                [],
                tee, args.continue_on_error,
            )
            results.append(("Prepare dataset", ok))
            if not ok and not args.continue_on_error:
                tee.close()
                sys.exit(1)
        else:
            tee.write(f"  [OK] {DATA_CSV.relative_to(ROOT)} exists\n")
            results.append(("Prepare dataset", True))
        if use_split:
            ensure_chennai_manifest()
            tee.write(f"  [OK] Split manifest: {DATA_CSV.parent / 'Final_Chennai_Data_split_manifest.json'}\n")

    init_data(train_only_voronoi=train_only)

    # ── Stage 1: Data pipeline ───────────────────────────────────────────────
    if run_pipeline:
        _banner(tee, "STAGE: Pipeline", char="-")
        if not args.force_pipeline and pipeline_complete(work_dir):
            tee.write("  [AUTO-SKIP] Pipeline outputs exist. Use --force-pipeline to rebuild.\n")
            results.append(("Pipeline", True))
        else:
            ok = run_data_pipeline(cell_size, work_dir, force=args.force_pipeline)
            results.append(("Pipeline", ok))
            if not ok and not args.continue_on_error:
                tee.close()
                sys.exit(1)

    # ── Stage 2: KHTM ────────────────────────────────────────────────────────
    if run_khtm:
        _banner(tee, "STAGE: KHTM", char="-")
        if not pipeline_complete(work_dir):
            tee.write("  [ERROR] Pipeline incomplete — run pipeline stage first.\n")
            results.append(("KHTM", False))
            if not args.continue_on_error:
                tee.close()
                sys.exit(1)
        elif not args.force_pipeline and khtm_complete(work_dir, sa_only=args.sa_only):
            tee.write("  [AUTO-SKIP] KHTM outputs exist. Use --force-pipeline to rebuild.\n")
            results.append(("KHTM", True))
        else:
            ok = run_khtm_pipeline(
                cell_size, work_dir,
                sa_only=args.sa_only,
                sa_maxiter=args.sa_maxiter,
                ia_maxiter=args.ia_maxiter,
                popsize=args.popsize,
                max_scenarios_per_iter=args.max_scenarios_per_iter,
                run_final_eval=not args.sa_only,
            )
            results.append(("KHTM", ok))
            if not ok and not args.continue_on_error:
                tee.close()
                sys.exit(1)

    # ── Stage 3: Benchmarks ──────────────────────────────────────────────────
    if run_benchmarks:
        _banner(tee, "STAGE: Benchmarks", char="-")
        bench_args: List[str] = ["--work-dir", str(work_dir)]
        if args.lstm_fast:
            bench_args.append("--fast")
        if args.lstm_cpu:
            bench_args.append("--cpu")
        elif args.lstm_gpu is not None:
            bench_args += ["--gpu", str(args.lstm_gpu)]
        ok = _run_script(
            "Chennai benchmarks",
            CHENNAI_DIR / "run_benchmarks.py",
            bench_args,
            tee, args.continue_on_error,
        )
        results.append(("Benchmarks", ok))
        if not ok and not args.continue_on_error:
            tee.close()
            sys.exit(1)

    # ── Stage 4: Analysis ────────────────────────────────────────────────────
    if run_analysis:
        _banner(tee, "STAGE: Analysis", char="-")
        ok = _run_script(
            "Comparison tables",
            CHENNAI_DIR / "create_comparison_tables.py",
            ["--work-dir", str(work_dir)],
            tee, args.continue_on_error,
        )
        results.append(("Analysis", ok))
        if not ok and not args.continue_on_error:
            tee.close()
            sys.exit(1)

    total = time.perf_counter() - wall_start
    _banner(tee, f"SUMMARY   total time: {_hms(total)}")
    for label, ok in results:
        tee.write(f"  {'✓' if ok else '✗'}  {label}\n")
    n_fail = sum(1 for _, ok in results if not ok)
    tee.write(f"\n  {len(results) - n_fail} succeeded   {n_fail} failed\n")
    if n_fail == 0:
        tee.write(f"\n[DONE] Chennai pipeline completed in {_hms(total)}.\n")
        tee.write(f"       Production: {work_dir.relative_to(ROOT)}\n")
        if run_analysis:
            tables = work_dir / "khtm_outputs" / "comparison_tables"
            tee.write(f"       Tables: {tables.relative_to(ROOT)}\n")
        tee.write(f"       Log: {LOG_FILE}\n")
    tee.close()
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
