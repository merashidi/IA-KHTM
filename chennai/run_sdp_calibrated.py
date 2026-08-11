"""
run_sdp_calibrated.py
=====================
Calibrated SDP / MTM benchmark for the Chennai production pipeline.

Uses ``Benchmarks/benchmark_self_driven_particle_calibrated.py`` with Chennai
paths, 2 Hz horizons, and scenario settings from ``chennai_config``.

Outputs
-------
  khtm_outputs/chennai/benchmarks/self_driven_particle_calibrated/

Usage
-----
  python chennai/run_sdp_calibrated.py --de-workers -1
  python chennai/run_sdp_calibrated.py --work-dir chennai/production \\
      --max-calib-scenarios 40 --de-maxiter 8 --de-workers -1
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from multiprocessing import freeze_support
from pathlib import Path
from typing import Any, Optional

from chennai_config import (
    CHENNAI_BENCHMARK_T_OBS,
    CHENNAI_BENCHMARK_T_PRED,
    CHENNAI_DT_S,
    CHENNAI_SCENARIO_N_AGENTS,
    CHENNAI_SCENARIO_RADIUS_M,
    DIRECTION,
    PRODUCTION_DIR,
    PROJECT_ROOT,
    get_patched_khtm,
    pipeline_complete,
)
from run_benchmarks import _patch_benchmark_module

BENCHMARK_DIR = PROJECT_ROOT / "Benchmarks"
SDP_LIB_DIR = PROJECT_ROOT / "Old" / "Benchmark_NotUsed"
SDP_SCRIPT = "benchmark_self_driven_particle.py"
CALIB_SCRIPT = "benchmark_self_driven_particle_calibrated.py"


def _ensure_benchmarks_importable() -> None:
    """Put Benchmarks/ and SDP backend paths on ``sys.path`` / ``PYTHONPATH``."""
    extras = [str(BENCHMARK_DIR), str(SDP_LIB_DIR)]
    for bench in extras:
        if bench not in sys.path:
            sys.path.insert(0, bench)
    prev = os.environ.get("PYTHONPATH", "")
    parts = [p for p in prev.split(os.pathsep) if p]
    for bench in extras:
        if bench not in parts:
            parts.insert(0, bench)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)


def _load_benchmark_by_canonical_name(
    script_name: str,
    khtm: Any,
    *,
    search_dir: Optional[Path] = None,
) -> Any:
    """
    Load a Benchmarks script under its real module name (``path.stem``).

    Windows ``spawn`` workers pickle top-level callables by module name. The
    generic Chennai loader uses ``chennai_<stem>``, which child processes cannot
    import → ``ModuleNotFoundError``. Canonical names are required for
    ``ProcessPoolExecutor`` inside calibrated SDP.
    """
    sys.modules["khtm_model"] = khtm
    _ensure_benchmarks_importable()

    root = search_dir or BENCHMARK_DIR
    path = root / script_name
    mod_name = path.stem  # e.g. benchmark_self_driven_particle_calibrated
    sys.modules.pop(mod_name, None)
    # Drop the chennai_* alias if a prior run_benchmarks load left one behind.
    sys.modules.pop(f"chennai_{mod_name}", None)

    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    sys.modules["khtm_model"] = khtm
    return mod


def _load_calibrated_sdp(khtm: Any) -> Any:
    """
    Load the SDP simulation backend, then the calibrated entry point so
    ``import benchmark_self_driven_particle as sdp`` resolves.
    """
    sdp = _load_benchmark_by_canonical_name(
        SDP_SCRIPT, khtm, search_dir=SDP_LIB_DIR,
    )
    _patch_benchmark_module(sdp, khtm)
    sys.modules["benchmark_self_driven_particle"] = sdp

    calib = _load_benchmark_by_canonical_name(CALIB_SCRIPT, khtm)
    _patch_benchmark_module(calib, khtm)
    calib.sdp = sdp
    for name in (
        "VORONOI_JSON",
        "RAW_TRACKS_PATH",
        "OUTPUT_ROOT",
        "BENCHMARK_EVAL_HORIZON",
        "T_PRED",
        "DT",
        "DIRECTIONS",
        "build_real_interaction_scenarios",
        "split_ia_scenarios_train_eval",
        "load_tracks_dataframe",
        "RAW_VEHICLE_PATH",
    ):
        if hasattr(sdp, name):
            setattr(calib, name, getattr(sdp, name))
    calib.OUTPUT_DIR = khtm.OUTPUT_ROOT / "benchmarks" / calib.RUN_LABEL
    return calib


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chennai calibrated SDP/MTM benchmark (Direction A).",
    )
    p.add_argument(
        "--work-dir", type=Path, default=PRODUCTION_DIR,
        help="Chennai production folder (default: chennai/production).",
    )
    p.add_argument("--max-calib-scenarios", type=int, default=60)
    p.add_argument("--max-eval-scenarios", type=int, default=None)
    p.add_argument("--de-maxiter", type=int, default=12)
    p.add_argument("--de-popsize", type=int, default=8)
    p.add_argument("--de-seed", type=int, default=42)
    p.add_argument(
        "--de-workers", type=int, default=-1,
        help="Scenario workers inside each DE loss (default: -1 = all cores).",
    )
    p.add_argument("--skip-calib", action="store_true")
    p.add_argument("--progress-every", type=int, default=25)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir.resolve()
    _ensure_benchmarks_importable()

    if not pipeline_complete(work_dir):
        raise SystemExit(
            f"Incomplete pipeline at {work_dir} — "
            "run run_all_chennai.py --only pipeline first."
        )

    khtm = get_patched_khtm(work_dir)
    print("=" * 70)
    print("  Chennai Calibrated SDP / MTM Benchmark")
    print("=" * 70)
    print(f"[CALIB-SDP] work_dir={work_dir.relative_to(PROJECT_ROOT)}")
    print(f"[CALIB-SDP] tracks={khtm.RAW_TRACKS_PATH}")
    print(f"[CALIB-SDP] output={khtm.OUTPUT_ROOT / 'benchmarks' / 'self_driven_particle_calibrated'}")
    print(
        f"[CALIB-SDP] scenarios n={CHENNAI_SCENARIO_N_AGENTS} "
        f"r={CHENNAI_SCENARIO_RADIUS_M}m  "
        f"steps={khtm.SCENARIO_MIN_FUTURE_STEPS}-{khtm.SCENARIO_MAX_FUTURE_STEPS}"
    )
    print(
        f"[CALIB-SDP] T_OBS/T_PRED={CHENNAI_BENCHMARK_T_OBS}/{CHENNAI_BENCHMARK_T_PRED} "
        f"@ dt={CHENNAI_DT_S}s"
    )
    print(
        f"[CALIB-SDP] DE maxiter={args.de_maxiter} popsize={args.de_popsize} "
        f"workers={args.de_workers}  calib_scenarios={args.max_calib_scenarios}"
    )

    t0 = time.perf_counter()
    try:
        calib = _load_calibrated_sdp(khtm)
        calib.main(
            directions=[DIRECTION],
            max_calib_scenarios=args.max_calib_scenarios,
            max_eval_scenarios=args.max_eval_scenarios,
            de_maxiter=args.de_maxiter,
            de_popsize=args.de_popsize,
            de_seed=args.de_seed,
            de_workers=args.de_workers,
            skip_calib=bool(args.skip_calib),
            progress_every=args.progress_every,
        )
    except Exception as exc:
        print(f"\n  ✗  Calibrated SDP FAILED: {exc}")
        import traceback
        traceback.print_exc()
        return 1

    elapsed = time.perf_counter() - t0
    print(f"\n  ✓  Calibrated SDP completed in {elapsed / 60:.1f} min")
    print(
        f"  → Then: python chennai/create_comparison_tables.py "
        f"--work-dir {work_dir.relative_to(PROJECT_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    freeze_support()
    sys.exit(main())
