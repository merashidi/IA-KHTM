"""
seed_robustness.py  (Chennai)
=============================
Rollout-seed robustness for Chennai production IA-KHTM.

Same protocol as ``Analysis/seed_robustness.py``:
  fixed calibrated params + fixed eval scenarios; vary only rollout RNG seed.

Chennai specifics
-----------------
  - Direction A only
  - 2 Hz horizons (``CHENNAI_EVAL_HORIZON`` = 12 steps ≈ 6 s)
  - Paths / constants via ``chennai_config.get_patched_khtm``
  - Defaults to ``chennai/production`` (outputs: ``khtm_outputs/chennai/``)
  - Scenario rollouts use all CPU cores by default (``--workers -1``)

Outputs
-------
  khtm_outputs/chennai/Analysis/seed_robustness/
    seed_robustness_raw.csv
    seed_robustness_summary.csv
    seed_robustness_summary.txt
    seed_robustness_table.tex
    seed_robustness.log

Usage
-----
  python chennai/seed_robustness.py
  python chennai/seed_robustness.py --seeds 42 43 44 45 46 47 48 49 50 51
  python chennai/seed_robustness.py --max-scenarios 20
  python chennai/seed_robustness.py --workers -1
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

from chennai_config import (
    DIRECTION,
    PRODUCTION_DIR,
    PROJECT_ROOT,
    chennai_khtm_root,
    get_patched_khtm,
    pipeline_complete,
)

ANALYSIS_DIR = PROJECT_ROOT / "Analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import seed_robustness as sr  # noqa: E402


DEFAULT_SEEDS = list(sr.DEFAULT_SEEDS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Chennai seed-robustness: fixed calibrated params + fixed eval "
            "scenarios; vary only rollout RNG seed."
        ),
    )
    p.add_argument("--work-dir", type=Path, default=PRODUCTION_DIR)
    p.add_argument(
        "--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
        help=f"Rollout base seeds (default: {' '.join(map(str, DEFAULT_SEEDS))})",
    )
    p.add_argument(
        "--scenario-split-seed", type=int, default=None,
        help="Only used if saved eval scenarios are missing.",
    )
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


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir.resolve()
    if not pipeline_complete(work_dir):
        raise SystemExit(
            f"Incomplete Chennai pipeline under {work_dir}. "
            "Run chennai/chennai_pipeline.py first."
        )

    khtm = get_patched_khtm(work_dir, use_vehicle_split=True)
    # Ensure Analysis helpers reuse the patched module (paths + 2 Hz horizons).
    sys.modules["khtm_model"] = khtm
    sr._load_khtm_module = lambda: khtm  # type: ignore[assignment]

    results_root = chennai_khtm_root(work_dir)
    print(f"Work dir     : {work_dir.relative_to(PROJECT_ROOT)}")
    print(f"Results root : {results_root.relative_to(PROJECT_ROOT)}")
    print(f"Direction    : {DIRECTION}")
    print(f"Eval horizon : {khtm.BENCHMARK_EVAL_HORIZON} steps @ 2 Hz")
    print(f"Workers      : {args.workers} (-1 = all cores)")

    kwargs = dict(
        directions=[DIRECTION],
        seeds=args.seeds,
        scenario_split_seed=args.scenario_split_seed,
        max_scenarios=args.max_scenarios,
        save_per_seed_json=args.save_per_seed_json,
        dataset="Chennai",
        project_root=PROJECT_ROOT,
        n_workers=args.workers,
    )
    sig = inspect.signature(sr.run_seed_robustness)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not accepts_var_kw:
        dropped = [k for k in kwargs if k not in sig.parameters]
        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        if dropped:
            print(f"[WARN] Ignoring unsupported run_seed_robustness kwargs: {dropped}")
            print("       Sync Analysis/seed_robustness.py from Box for full features.")

    sr.run_seed_robustness(khtm, results_root, **kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
