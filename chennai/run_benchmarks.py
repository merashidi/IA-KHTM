"""
run_benchmarks.py
=================
Run SDP, Social LSTM, and Trajectron++ benchmarks on the Chennai production
pipeline (Direction A, 2 Hz, SA vehicle manifest, time-block IA scenario split).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

from chennai_config import (
    CHENNAI_BENCHMARK_T_OBS,
    CHENNAI_BENCHMARK_T_PRED,
    CHENNAI_DT_S,
    CHENNAI_SCENARIO_N_AGENTS,
    CHENNAI_SCENARIO_RADIUS_M,
    DATA_CSV,
    DIRECTION,
    PROJECT_ROOT,
    PRODUCTION_DIR,
    chennai_scenario_kwargs,
    get_patched_khtm,
    pipeline_complete,
)

BENCHMARK_DIR = PROJECT_ROOT / "Benchmarks"

BENCHMARKS = [
    ("SDP Model", "benchmark_self_driven_particle_calibrated.py", {}),
    ("Social LSTM", "benchmark_social_lstm.py", {"supports_ml_args": True}),
    ("Trajectron++", "benchmark_trajectron.py", {"supports_ml_args": True}),
]


def _load_benchmark_module(script_name: str, khtm: Any) -> Any:
    """Load a benchmark script reusing the patched ``khtm_model`` in ``sys.modules``."""
    sys.modules["khtm_model"] = khtm
    path = BENCHMARK_DIR / script_name
    mod_name = f"chennai_{path.stem}"
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    sys.modules["khtm_model"] = khtm
    return mod


def _patch_benchmark_module(mod: Any, khtm: Any) -> None:
    mod.VORONOI_JSON = khtm.VORONOI_JSON
    mod.RAW_TRACKS_PATH = khtm.RAW_TRACKS_PATH
    mod.OUTPUT_ROOT = khtm.OUTPUT_ROOT
    mod.BENCHMARK_EVAL_HORIZON = khtm.BENCHMARK_EVAL_HORIZON
    mod.T_PRED = CHENNAI_BENCHMARK_T_PRED
    mod.DT = CHENNAI_DT_S
    if hasattr(mod, "T_OBS"):
        mod.T_OBS = CHENNAI_BENCHMARK_T_OBS
    if hasattr(mod, "SCENARIO_N_AGENTS"):
        mod.SCENARIO_N_AGENTS = CHENNAI_SCENARIO_N_AGENTS
    if hasattr(mod, "SCENARIO_RADIUS_M"):
        mod.SCENARIO_RADIUS_M = CHENNAI_SCENARIO_RADIUS_M
    if hasattr(mod, "SOCIAL_RADIUS_M"):
        mod.SOCIAL_RADIUS_M = CHENNAI_SCENARIO_RADIUS_M
    if hasattr(mod, "EDGE_RADIUS_M"):
        mod.EDGE_RADIUS_M = CHENNAI_SCENARIO_RADIUS_M
    if hasattr(mod, "load_tracks_dataframe"):
        mod.load_tracks_dataframe = khtm.load_tracks_dataframe
    if hasattr(mod, "SCENARIO_MIN_FUTURE_STEPS"):
        mod.SCENARIO_MIN_FUTURE_STEPS = khtm.SCENARIO_MIN_FUTURE_STEPS
    if hasattr(mod, "SCENARIO_MAX_FUTURE_STEPS"):
        mod.SCENARIO_MAX_FUTURE_STEPS = khtm.SCENARIO_MAX_FUTURE_STEPS
    if hasattr(mod, "DIRECTIONS"):
        mod.DIRECTIONS = [DIRECTION]
    if hasattr(mod, "RAW_VEHICLE_PATH"):
        mod.RAW_VEHICLE_PATH = DATA_CSV

    _build = khtm.build_real_interaction_scenarios
    _scenario_kw = chennai_scenario_kwargs(khtm)

    def _build_scenarios(df, direction, **kwargs):
        merged = {**_scenario_kw, **kwargs}
        return _build(df, direction, **merged)

    if hasattr(mod, "build_real_interaction_scenarios"):
        mod.build_real_interaction_scenarios = _build_scenarios
    if hasattr(mod, "split_ia_scenarios_train_eval"):
        mod.split_ia_scenarios_train_eval = khtm.split_ia_scenarios_train_eval

    def _dim_lookup(*_args, **_kwargs):
        return khtm.load_vehicle_dimension_lookup(DATA_CSV)

    mod.load_vehicle_dimension_lookup = _dim_lookup
    run_label = getattr(mod, "RUN_LABEL", "")
    mod.OUTPUT_DIR = mod.OUTPUT_ROOT / "benchmarks" / run_label


def _run_one_benchmark(
    label: str,
    script_name: str,
    khtm: Any,
    *,
    fast: bool = False,
    gpu: Optional[int] = None,
    force_cpu: bool = False,
    supports_ml_args: bool = False,
) -> bool:
    print(f"\n{'=' * 70}\n  BENCHMARK: {label}\n{'=' * 70}")
    t0 = time.perf_counter()
    try:
        mod = _load_benchmark_module(script_name, khtm)
        _patch_benchmark_module(mod, khtm)

        if supports_ml_args:
            mod.main(
                fast=fast,
                gpu=gpu,
                directions=[DIRECTION],
                force_cpu=force_cpu,
            )
        else:
            mod.main(directions=[DIRECTION])

        elapsed = time.perf_counter() - t0
        print(f"\n  ✓  {label} completed in {elapsed / 60:.1f} min")
        return True
    except Exception as exc:
        print(f"\n  ✗  {label} FAILED: {exc}")
        import traceback
        traceback.print_exc()
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chennai benchmarks (Direction A).")
    p.add_argument(
        "--work-dir", type=Path, default=PRODUCTION_DIR,
        help="Chennai production folder with tracks_with_cells.csv (default: chennai/production).",
    )
    p.add_argument("--fast", action="store_true", help="Fast mode for LSTM + Trajectron.")
    p.add_argument("--gpu", type=int, default=None, metavar="ID", help="CUDA device index.")
    p.add_argument("--cpu", action="store_true", help="Force CPU for ML benchmarks.")
    p.add_argument(
        "--only",
        choices=["sdp", "lstm", "trajectron"],
        help="Run a single benchmark.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir.resolve()

    if not pipeline_complete(work_dir):
        raise SystemExit(
            f"Incomplete pipeline at {work_dir} — run run_all_chennai.py --only pipeline first."
        )

    khtm = get_patched_khtm(work_dir)
    print(f"[BENCHMARKS] work_dir={work_dir.relative_to(PROJECT_ROOT)}")
    print(f"[BENCHMARKS] tracks={khtm.RAW_TRACKS_PATH}")
    print(
        f"[BENCHMARKS] scenarios n={CHENNAI_SCENARIO_N_AGENTS} r={CHENNAI_SCENARIO_RADIUS_M}m "
        f"steps={khtm.SCENARIO_MIN_FUTURE_STEPS}-{khtm.SCENARIO_MAX_FUTURE_STEPS}"
    )
    print(
        f"[BENCHMARKS] T_OBS/T_PRED={CHENNAI_BENCHMARK_T_OBS}/{CHENNAI_BENCHMARK_T_PRED} "
        f"@ dt={CHENNAI_DT_S}s"
    )

    only_map = {
        "sdp": {"benchmark_self_driven_particle_calibrated.py"},
        "lstm": {"benchmark_social_lstm.py"},
        "trajectron": {"benchmark_trajectron.py"},
    }
    selected = only_map.get(args.only) if args.only else None

    results: List[tuple[str, bool]] = []
    for label, script, meta in BENCHMARKS:
        if selected and script not in selected:
            continue
        ok = _run_one_benchmark(
            label, script, khtm,
            fast=args.fast,
            gpu=args.gpu,
            force_cpu=args.cpu,
            supports_ml_args=meta.get("supports_ml_args", False),
        )
        results.append((label, ok))

    n_fail = sum(1 for _, ok in results if not ok)
    for label, ok in results:
        print(f"  {'✓' if ok else '✗'}  {label}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
