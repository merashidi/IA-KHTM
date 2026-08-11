"""
run_all.py
==========
Master runner: KHTM pipeline → Benchmarks → Analysis.

Execution order
---------------
  Stage 0  Chennai   — optional (--with-chennai or --only chennai); runs before Lebanon
  Stage 1  Pipeline   — build Voronoi grid (run_id=1 only), tracks, trajectories
  Stage 2  KHTM       — calibrate single-agent params, then interaction weights
  Stage 3  Benchmarks — SDP Model + Social LSTM + Trajectron++
  Stage 4  Analysis   — ablation, sensitivity, significance, comparison tables,
                        scenario robustness, seed robustness, qualitative figures
                        (+ Chennai ablation / comparison tables / seed robustness when
                        --with-chennai or Chennai outputs exist)

Each stage streams its output live to the terminal and into a master log file.
A stage that fails stops the run by default; use --continue-on-error to override.

Pipeline stages are auto-skipped when their output files already exist.
Use --force-pipeline to re-build even if outputs are present.

Usage
-----
  python run_all.py                                      # full run, Social LSTM in full mode
  python run_all.py --lstm-fast                          # LSTM + Trajectron in fast mode
  python run_all.py --lstm-gpu 0                         # LSTM + Trajectron on GPU 0
  python run_all.py --lstm-direction A                   # LSTM + Trajectron for direction A only
  python run_all.py --lstm-full --lstm-gpu 0             # full mode on GPU 0, both directions
  python run_all.py --skip-pipeline                      # data already built — skip stage 1
  python run_all.py --skip-khtm                         # skip stage 2
  python run_all.py --skip-benchmarks                    # skip stage 3
  python run_all.py --skip-analysis                      # skip stage 4
  python run_all.py --only benchmarks                    # run only stage 3
  python run_all.py --continue-on-error                  # keep going even if a stage fails
  python run_all.py --force-pipeline                     # re-run pipeline even if outputs exist
  python run_all.py --legacy-split                       # random SA split + all-data Voronoi (IA still random scenarios)
  python run_all.py --skip-sa-calibration                # skip single-agent calibration, use existing params
  python run_all.py --with-chennai                       # Chennai pipeline first, then Lebanon (default 5 m)
  python run_all.py --with-chennai --skip-benchmarks     # Chennai + Lebanon, skip both benchmark stages
  python run_all.py --with-chennai --only analysis       # Chennai + Lebanon comparison tables only
  python run_all.py --only chennai                       # Chennai only (no Lebanon)
  python run_all.py --only chennai --skip-khtm           # Chennai pipeline only, no KHTM calibration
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

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent   # Code/
LOG_DIR  = ROOT / "khtm_outputs"
LOG_FILE = LOG_DIR / "run_all.log"
RUN_ALL_CHENNAI = ROOT / "run_all_chennai.py"
CHENNAI_DIR = ROOT / "chennai"
CHENNAI_PRODUCTION = CHENNAI_DIR / "production"
CHENNAI_DEFAULT_CELL_SIZE = 5

# Split manifest path (auto-created by data_split.ensure_split_manifest in pipeline/KHTM)
_SPLIT_MANIFEST = ROOT / "Data" / "Final_Lebanon_Data_split_manifest.json"

# Pipeline output sentinels — if ALL exist the pipeline is considered done
_PIPELINE_SENTINELS = [
    ROOT / "voronoi_cells" / "voronoi_direction_A.json",
    ROOT / "voronoi_cells" / "voronoi_direction_B.json",
    ROOT / "cell_trajectories" / "trajectories_direction_A.json",
    ROOT / "cell_trajectories" / "trajectories_direction_B.json",
    ROOT / "data"            / "tracks_with_cells.csv",
]

# ── Stage definitions ─────────────────────────────────────────────────────────
#
# Each entry: (label, script_path_relative_to_ROOT, extra_args)

PIPELINE_STEPS = [
    ("Build Voronoi grid",        "build_voronoi_grid.py",       []),
    ("Assign GPS → cells",        "build_tracks_with_cells.py",  []),
    ("Encode cell trajectories",  "encode_cell_trajectories.py", []),
]

KHTM_STEPS = [
    ("Calibrate single-agent",    "khtm_calibrate_single_agent.py",  []),
    ("Calibrate IA-KHTM",         "khtm_calibrate_interaction.py",   []),
]

# Social LSTM and Trajectron++ share runtime args (--lstm-fast, --lstm-gpu, etc.)
BENCHMARK_STEPS = [
    ("SDP Model benchmark",         "Benchmarks/benchmark_self_driven_particle_calibrated.py", []),
    ("Social LSTM benchmark",       "Benchmarks/benchmark_social_lstm.py",          None),  # None = ML args
    ("Trajectron++ benchmark",      "Benchmarks/benchmark_trajectron.py",           None),  # None = ML args
]

ANALYSIS_STEPS_BASE = [
    ("Ablation study",            "Analysis/ablation_table.py",              []),
    ("Comparison tables",         "Analysis/create_comparison_tables.py",        []),
    ("Seed robustness",           "Analysis/seed_robustness.py",                 []),
]

CHENNAI_ANALYSIS_STEPS = [
    (
        "Chennai ablation study",
        "chennai/ablation_table.py",
        ["--work-dir", str(CHENNAI_PRODUCTION.relative_to(ROOT))],
    ),
    (
        "Chennai comparison tables",
        "chennai/create_comparison_tables.py",
        ["--work-dir", str(CHENNAI_PRODUCTION.relative_to(ROOT))],
    ),
    (
        "Chennai seed robustness",
        "chennai/seed_robustness.py",
        ["--work-dir", str(CHENNAI_PRODUCTION.relative_to(ROOT))],
    ),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

class _Tee:
    """Write to both stdout and a log file simultaneously."""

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


def run_step(
    label: str,
    script: Path,
    args: List[str],
    tee: _Tee,
    continue_on_error: bool,
    *,
    legacy_split: bool = False,
) -> bool:
    """
    Run one script as a subprocess, streaming its output live.
    Returns True on success, False on failure.
    """
    # -u forces unbuffered stdout/stderr inside the child process so every
    # print() appears immediately rather than being held in an 8 KB block buffer.
    cmd = [sys.executable, "-u", str(script)] + args
    tee.write(f"\n[RUN] {' '.join(str(c) for c in cmd)}\n")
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
    else:
        tee.write(
            f"\n  ✗  {label} FAILED (exit code {proc.returncode}) "
            f"after {_hms(elapsed)}\n"
        )
        if not continue_on_error:
            tee.write("  Stopping. Use --continue-on-error to keep going.\n")
        return False


def pipeline_already_built() -> bool:
    return all(p.exists() for p in _PIPELINE_SENTINELS)


def chennai_khtm_outputs_ready() -> bool:
    """True if Chennai production has scenario-eval JSONs for comparison tables."""
    scen_dir = (
        CHENNAI_PRODUCTION / "khtm_outputs" / "direction_A" / "scenario_evaluation"
    )
    if not scen_dir.is_dir():
        return False
    return any(scen_dir.glob("scenario_evaluation_*.json"))


def _build_chennai_args(args: argparse.Namespace) -> List[str]:
    """Forward shared flags to ``run_all_chennai.py``."""
    chennai_args: List[str] = [
        "--cell-size", str(args.chennai_cell_size),
    ]
    if args.only == "analysis" and args.with_chennai:
        chennai_args += ["--only", "analysis"]
        if args.continue_on_error:
            chennai_args.append("--continue-on-error")
        return chennai_args
    if args.skip_pipeline:
        chennai_args.append("--skip-pipeline")
    if args.skip_khtm:
        chennai_args.append("--skip-khtm")
    if args.skip_benchmarks:
        chennai_args.append("--skip-benchmarks")
    # When invoked from run_all (full --with-chennai), defer comparison tables to Stage 4.
    if args.with_chennai and args.only != "chennai" and not args.skip_analysis:
        chennai_args.append("--skip-analysis")
    elif args.skip_analysis:
        chennai_args.append("--skip-analysis")
    if args.force_pipeline:
        chennai_args.append("--force-pipeline")
    if args.legacy_split:
        chennai_args.append("--legacy-split")
    if args.chennai_legacy_all_data:
        chennai_args.append("--legacy-all-data")
    if args.chennai_sa_only:
        chennai_args.append("--sa-only")
    if args.lstm_fast:
        chennai_args.append("--lstm-fast")
    if args.lstm_cpu:
        chennai_args.append("--lstm-cpu")
    elif args.lstm_gpu is not None:
        chennai_args += ["--lstm-gpu", str(args.lstm_gpu)]
    if args.continue_on_error:
        chennai_args.append("--continue-on-error")
    return chennai_args


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Master runner: KHTM → Benchmarks → Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--lstm-fast", action="store_true",
        help="Run Social LSTM and Trajectron++ in fast mode. Default: full mode.",
    )
    p.add_argument(
        "--lstm-gpu", type=int, default=None, metavar="ID",
        help="CUDA device index for Social LSTM and Trajectron++ (e.g. 0 or 1).",
    )
    p.add_argument(
        "--lstm-direction", choices=["A", "B", "both"], default="both",
        help="Direction for Social LSTM and Trajectron++: A, B, or both (default: both).",
    )
    p.add_argument(
        "--lstm-cpu", action="store_true",
        help="Force Social LSTM and Trajectron++ to run on CPU (ignores --lstm-gpu).",
    )
    p.add_argument(
        "--skip-pipeline", action="store_true",
        help="Skip stage 1 (Voronoi, tracks, cell encoding). Auto-skipped if outputs exist.",
    )
    p.add_argument(
        "--skip-khtm", action="store_true",
        help="Skip stage 2 (KHTM calibration).",
    )
    p.add_argument(
        "--skip-benchmarks", action="store_true",
        help="Skip stage 3 (SDP Model + Social LSTM + Trajectron++ benchmarks).",
    )
    p.add_argument(
        "--skip-analysis", action="store_true",
        help="Skip stage 4 (ablation, sensitivity, significance, comparison tables, robustness, qualitative figures).",
    )
    p.add_argument(
        "--only",
        choices=["chennai", "pipeline", "khtm", "benchmarks", "analysis"],
        metavar="STAGE",
        help="Run only this stage. Use 'chennai' for Chennai only; other choices are Lebanon.",
    )
    p.add_argument(
        "--continue-on-error", action="store_true",
        help="Continue to the next step even if a step fails.",
    )
    p.add_argument(
        "--force-pipeline", action="store_true",
        help="Re-run pipeline even if output files already exist.",
    )
    p.add_argument(
        "--legacy-split",
        action="store_true",
        help="Use legacy random SA split, all-data Voronoi, and random IA scenario split.",
    )
    p.add_argument(
        "--skip-sa-calibration", action="store_true",
        help="Skip single-agent calibration and use existing params from khtm_outputs/calibrate_single_agent/.",
    )
    p.add_argument(
        "--with-chennai", action="store_true",
        help="Run Chennai pipeline (Stage 0) before the Lebanon stages. Default cell size: 5 m.",
    )
    p.add_argument(
        "--chennai-cell-size", type=int, default=CHENNAI_DEFAULT_CELL_SIZE, metavar="M",
        help=f"Chennai Voronoi grid step in metres (default: {CHENNAI_DEFAULT_CELL_SIZE}).",
    )
    p.add_argument(
        "--chennai-sa-only", action="store_true",
        help="Chennai: SA-KHTM calibration only (skip IA).",
    )
    p.add_argument(
        "--chennai-legacy-all-data", action="store_true",
        help="Chennai: build Voronoi from all GPS points (legacy).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tee = _Tee(LOG_FILE)

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _banner(tee, f"IA-KHTM — Full Run   {started_at}")
    tee.write(f"Log file : {LOG_FILE}\n")
    tee.write(f"LSTM mode: {'FAST (--lstm-fast flag)' if args.lstm_fast else 'FULL (paper-quality)'}\n")
    tee.write(f"LSTM GPU : {args.lstm_gpu if args.lstm_gpu is not None else 'auto'}\n")
    tee.write(f"LSTM dir : {args.lstm_direction}\n")
    tee.write(
        f"Split    : {'LEGACY SA + all Voronoi + random IA (--legacy-split)' if args.legacy_split else 'SA manifest + time-block IA scenarios'}\n"
    )
    run_chennai = args.with_chennai or args.only == "chennai"
    chennai_only = args.only == "chennai"
    chennai_analysis_in_stage0 = (
        run_chennai and args.only == "analysis" and args.with_chennai
    )
    tee.write(
        f"Chennai   : {'YES (Stage 0, before Lebanon)' if run_chennai and not chennai_only else 'YES (only)' if chennai_only else 'NO'}\n"
    )
    if run_chennai:
        tee.write(f"Chennai cell: {args.chennai_cell_size} m\n")

    # Resolve which Lebanon stages to run
    if args.only and args.only != "chennai":
        run_pipeline   = args.only == "pipeline"
        run_khtm       = args.only == "khtm"
        run_benchmarks = args.only == "benchmarks"
        run_analysis   = args.only == "analysis"
    elif chennai_only:
        run_pipeline = run_khtm = run_benchmarks = run_analysis = False
    else:
        run_pipeline   = not args.skip_pipeline
        run_khtm       = not args.skip_khtm
        run_benchmarks = not args.skip_benchmarks
        run_analysis   = not args.skip_analysis

    tee.write(f"SA calib : {'SKIPPED (--skip-sa-calibration)' if args.skip_sa_calibration else 'ENABLED'}\n")

    # Build KHTM steps, optionally skipping single-agent calibration
    khtm_steps = [s for s in KHTM_STEPS
                  if not (args.skip_sa_calibration and "single_agent" in s[1])]

    # Shared ML benchmark args (Social LSTM + Trajectron++)
    lstm_args = ["--fast"] if args.lstm_fast else []
    if args.lstm_cpu:
        lstm_args += ["--cpu"]
    elif args.lstm_gpu is not None:
        lstm_args += ["--gpu", str(args.lstm_gpu)]
    if args.lstm_direction != "both":
        lstm_args += ["--direction", args.lstm_direction]
    benchmark_steps = [
        (label, script, (lstm_args if extra is None else extra))
        for label, script, extra in BENCHMARK_STEPS
    ]
    analysis_steps = list(ANALYSIS_STEPS_BASE)
    if run_analysis and not chennai_analysis_in_stage0:
        if args.with_chennai or chennai_khtm_outputs_ready():
            analysis_steps.extend(CHENNAI_ANALYSIS_STEPS)

    wall_start = time.perf_counter()
    results: list[tuple[str, bool]] = []   # (label, success)

    def run_stage(stage_label: str, steps: list) -> bool:
        """Run all steps in a stage. Returns False if any step fails."""
        _banner(tee, f"STAGE: {stage_label}", char="-")
        stage_ok = True
        for label, rel_script, extra_args in steps:
            script = ROOT / rel_script
            voronoi_args = list(extra_args)
            if (
                not args.legacy_split
                and rel_script == "build_voronoi_grid.py"
                and "--legacy-all-data" not in voronoi_args
            ):
                pass  # strict is default in build_voronoi_grid when KHTM_LEGACY_SPLIT unset
            elif args.legacy_split and rel_script == "build_voronoi_grid.py":
                voronoi_args = voronoi_args + ["--legacy-all-data"]
            ok = run_step(
                label, script, voronoi_args, tee, args.continue_on_error,
                legacy_split=args.legacy_split,
            )
            results.append((label, ok))
            if not ok:
                stage_ok = False
                if not args.continue_on_error:
                    return False
        return stage_ok

    # ── Stage 0 — Chennai (optional, before Lebanon) ──────────────────────────
    if run_chennai:
        _banner(tee, "STAGE 0: Chennai dataset (before Lebanon)", char="-")
        chennai_args = _build_chennai_args(args)
        ok = run_step(
            "Chennai full pipeline",
            RUN_ALL_CHENNAI,
            chennai_args,
            tee,
            args.continue_on_error,
            legacy_split=args.legacy_split,
        )
        results.append(("Chennai pipeline", ok))
        if not ok and not args.continue_on_error:
            tee.write("\n[ABORT] Chennai stage failed. Stopping.\n")
            tee.close()
            sys.exit(1)
        if chennai_only:
            total = time.perf_counter() - wall_start
            _banner(tee, f"SUMMARY   total time: {_hms(total)}")
            for label, step_ok in results:
                tee.write(f"  {'✓' if step_ok else '✗'}  {label}\n")
            tee.close()
            sys.exit(0 if ok else 1)

    # ── Stage 1 — Pipeline ────────────────────────────────────────────────────
    if run_pipeline:
        if not args.force_pipeline and pipeline_already_built():
            _banner(tee, "STAGE: Pipeline  [AUTO-SKIPPED — outputs already exist]", char="-")
            tee.write(
                "  All pipeline outputs found. Use --force-pipeline to re-build.\n"
            )
        else:
            ok = run_stage("Pipeline", PIPELINE_STEPS)
            if not ok and not args.continue_on_error:
                tee.write("\n[ABORT] Pipeline failed. Stopping.\n")
                tee.close()
                sys.exit(1)

    # ── Stage 2 — KHTM ───────────────────────────────────────────────────────
    if run_khtm:
        ok = run_stage("KHTM Model", khtm_steps)
        if not ok and not args.continue_on_error:
            tee.write("\n[ABORT] KHTM stage failed. Stopping.\n")
            tee.close()
            sys.exit(1)

    # ── Stage 3 — Benchmarks ─────────────────────────────────────────────────
    if run_benchmarks:
        ok = run_stage("Benchmarks", benchmark_steps)
        if not ok and not args.continue_on_error:
            tee.write("\n[ABORT] Benchmarks stage failed. Stopping.\n")
            tee.close()
            sys.exit(1)

    # ── Stage 4 — Analysis ────────────────────────────────────────────────────
    if run_analysis:
        ok = run_stage("Analysis", analysis_steps)
        if not ok and not args.continue_on_error:
            tee.write("\n[ABORT] Analysis stage failed. Stopping.\n")
            tee.close()
            sys.exit(1)

    # ── Final summary ─────────────────────────────────────────────────────────
    total = time.perf_counter() - wall_start
    _banner(tee, f"SUMMARY   total time: {_hms(total)}")

    n_ok   = sum(1 for _, ok in results if ok)
    n_fail = sum(1 for _, ok in results if not ok)

    for label, ok in results:
        mark = "✓" if ok else "✗"
        tee.write(f"  {mark}  {label}\n")

    tee.write(f"\n  {n_ok} succeeded   {n_fail} failed\n")

    if n_fail == 0:
        tee.write(f"\n[DONE] All steps completed successfully in {_hms(total)}.\n")
        tee.write(f"       Log: {LOG_FILE}\n")
    else:
        tee.write(f"\n[DONE with errors] {n_fail} step(s) failed. Check log: {LOG_FILE}\n")

    tee.close()
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
