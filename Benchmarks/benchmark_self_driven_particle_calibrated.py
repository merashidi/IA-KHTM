"""
benchmark_self_driven_particle_calibrated.py
============================================
Calibrated Self-Driven Particle / Mixed Traffic Model (MTM) benchmark.

Protocol
--------
  • Same scenario pool / 80–20 split / eval horizon as IA-KHTM.
  • On the **train** scenarios only, calibrate SDP parameters by minimizing
    the same physical interaction error used for IA-KHTM
    (``khtm_model.compute_physical_error`` on conflict rate, mean NN, P10 NN,
    same-cell co-occupancy).
  • Decision variables (relative to Kanagaraj & Treiber Tables 1–2):
      MTM:  s_y0, s_y0t, lam, tau, lam_dw, p
      CF:   v0_scale, T_scale, s0_scale, a_scale
  • Optimizer: ``scipy.optimize.differential_evolution`` (always serial).
  • Parallelism: ``--de-workers`` parallelizes **scenario scoring inside each
    loss evaluation** via ProcessPoolExecutor (Windows-safe; avoids SciPy's
    unpickleable nested-loss workers).
  • Hold out eval scenarios for the final report (never used in the loss).

Outputs
-------
  khtm_outputs/benchmarks/self_driven_particle_calibrated/direction_{A,B}/
    calibrated_params_direction{A,B}.json
    metrics_*.json, rollouts_*.json
  khtm_outputs/benchmarks/self_driven_particle_calibrated/final_summary/

Usage
-----
  python Benchmarks/benchmark_self_driven_particle_calibrated.py --de-workers -1
  python Benchmarks/benchmark_self_driven_particle_calibrated.py --directions A \\
      --max-calib-scenarios 40 --de-maxiter 8 --de-workers -1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import differential_evolution

# Printed at startup — if Windows log lacks this string, the copy is stale.
FILE_VERSION = "2026-07-20-calib-v4-spawn-safe"

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SDP_LIB = _ROOT / "Old" / "Benchmark_NotUsed"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_SDP_LIB) not in sys.path:
    sys.path.insert(0, str(_SDP_LIB))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# Ensure SDP backend is importable for Windows spawn workers.
_prev_pp = os.environ.get("PYTHONPATH", "")
_pp_parts = [p for p in _prev_pp.split(os.pathsep) if p]
for _extra in (str(_SDP_LIB), str(_HERE)):
    if _extra not in _pp_parts:
        _pp_parts.insert(0, _extra)
os.environ["PYTHONPATH"] = os.pathsep.join(_pp_parts)

import benchmark_self_driven_particle as sdp  # noqa: E402
import khtm_model as _khtm  # noqa: E402

RUN_LABEL = "self_driven_particle_calibrated"
OUTPUT_DIR = sdp.OUTPUT_ROOT / "benchmarks" / RUN_LABEL

CALIB_NAMES: Tuple[str, ...] = (
    "s_y0", "s_y0t", "lam", "tau", "lam_dw", "p",
    "v0_scale", "T_scale", "s0_scale", "a_scale",
)

CALIB_BOUNDS: List[Tuple[float, float]] = [
    (0.05, 0.40),  # s_y0
    (0.10, 0.60),  # s_y0t
    (0.15, 0.80),  # lam
    (0.40, 2.50),  # tau
    (0.20, 1.20),  # lam_dw
    (0.00, 0.60),  # p
    (0.50, 1.50),  # v0_scale
    (0.50, 1.80),  # T_scale
    (0.50, 1.80),  # s0_scale
    (0.50, 1.80),  # a_scale
]

PHYSICAL_KEYS = (
    "conflict_rate",
    "mean_nn_distance",
    "p10_nn_distance",
    "avg_same_cell_conflicts",
)

# Per-process state for scenario workers (set by initializer).
_SCORE_WORKER_STATE: Dict[str, Any] = {}


def _resolve_n_jobs(workers: int) -> int:
    w = int(workers)
    if w == 0 or w == 1:
        return 1
    if w < 0:
        return max(1, int(os.cpu_count() or 1))
    return w


def _unpack_x(x: Sequence[float]) -> Dict[str, float]:
    return {name: float(val) for name, val in zip(CALIB_NAMES, x)}


def _shared_from_params(p: Dict[str, float]) -> Dict[str, float]:
    shared = dict(sdp.MTM_SHARED)
    shared["s_y0"] = float(p["s_y0"])
    shared["s_y0t"] = float(p["s_y0t"])
    shared["s_y0b"] = float(p["s_y0"])
    shared["s_y0bt"] = float(p["s_y0t"]) * (0.25 / 0.30)
    shared["lam"] = float(p["lam"])
    shared["tau"] = float(p["tau"])
    shared["lam_dw"] = float(p["lam_dw"])
    shared["p"] = float(p["p"])
    return shared


def _scale_vehicle_lookup(
    base: Dict[Tuple[int, int], sdp.AgentCF],
    p: Dict[str, float],
) -> Dict[Tuple[int, int], sdp.AgentCF]:
    out: Dict[Tuple[int, int], sdp.AgentCF] = {}
    for key, cf in base.items():
        out[key] = replace(
            cf,
            v0=max(0.5, float(cf.v0) * p["v0_scale"]),
            T=max(0.05, float(cf.T) * p["T_scale"]),
            s0=max(0.05, float(cf.s0) * p["s0_scale"]),
            a_max=max(0.1, float(cf.a_max) * p["a_scale"]),
        )
    return out


def _avg_physical(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in PHYSICAL_KEYS:
        vals = [
            float(m[key])
            for m in metrics_list
            if key in m and np.isfinite(m[key])
        ]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def _real_physical_metrics(
    scenarios: List[Dict[str, Any]],
    centroids: np.ndarray,
    *,
    horizon: int,
) -> Dict[str, float]:
    rows: List[Dict[str, float]] = []
    for sc in scenarios:
        real = sdp.truncate_cell_trajectory_group(
            [[int(c) for c in seq] for seq in sc["real_future_cells"]],
            horizon,
        )
        if len(real) < 2:
            continue
        rows.append(sdp.compute_group_interaction_metrics(real, centroids))
    return _avg_physical(rows)


def _init_score_worker(
    voronoi_lookup: sdp.VoronoiLookup,
    centroids: np.ndarray,
    vel_lookup: Dict[Tuple[int, int, int], np.ndarray],
    base_veh_lookup: Dict[Tuple[int, int], sdp.AgentCF],
    road_angle: float,
    y_lo: float,
    y_hi: float,
    t_pred: int,
    dt: float = sdp.DT,
    eval_horizon: int = sdp.BENCHMARK_EVAL_HORIZON,
) -> None:
    # Pass dt / horizon explicitly: Windows spawn re-imports this module fresh
    # and would otherwise lose Chennai (or other) runtime patches.
    _SCORE_WORKER_STATE.clear()
    _SCORE_WORKER_STATE.update(
        voronoi_lookup=voronoi_lookup,
        centroids=centroids,
        vel_lookup=vel_lookup,
        base_veh_lookup=base_veh_lookup,
        road_angle=float(road_angle),
        y_lo=float(y_lo),
        y_hi=float(y_hi),
        t_pred=int(t_pred),
        dt=float(dt),
        eval_horizon=int(eval_horizon),
    )


def _sim_one_scenario_metrics(
    payload: Tuple[Dict[str, Any], Dict[str, float], Dict[str, float]],
) -> Optional[Dict[str, float]]:
    """Module-level worker (picklable on Windows spawn)."""
    sc, shared, scales = payload
    st = _SCORE_WORKER_STATE
    voronoi_lookup = st["voronoi_lookup"]
    centroids = st["centroids"]
    vel_lookup = st["vel_lookup"]
    base_veh = st["base_veh_lookup"]
    road_angle = st["road_angle"]
    y_lo = st["y_lo"]
    y_hi = st["y_hi"]
    t_pred = st["t_pred"]
    dt = float(st.get("dt", sdp.DT))
    eval_horizon = int(st.get("eval_horizon", sdp.BENCHMARK_EVAL_HORIZON))

    run_id = int(sc["run_id"])
    frame_id = int(sc["frame_id"])
    vids = [int(v) for v in sc["vehicle_ids"]]
    n_agents = len(vids)

    default = sdp.AgentCF(
        **{**sdp.KANAGARAJ_CF_BY_TYPE["car"], "b_max": sdp.B_MAX,
           "coolness": sdp.ACC_COOLNESS, "veh_type": "car"}
    )
    agents: List[sdp.AgentCF] = []
    for vid in vids:
        cf = base_veh.get((run_id, vid), default)
        agents.append(
            replace(
                cf,
                v0=max(0.5, float(cf.v0) * scales["v0_scale"]),
                T=max(0.05, float(cf.T) * scales["T_scale"]),
                s0=max(0.05, float(cf.s0) * scales["s0_scale"]),
                a_max=max(0.1, float(cf.a_max) * scales["a_scale"]),
            )
        )

    init_xy = np.asarray(sc["positions_xy"], dtype=np.float64)
    init_vel = np.zeros((n_agents, 2), dtype=np.float64)
    for i, vid in enumerate(vids):
        key = (run_id, vid, frame_id)
        if key in vel_lookup:
            init_vel[i] = vel_lookup[key]
        else:
            spd = float(sc["init_speeds"][i]) if "init_speeds" in sc else 10.0
            init_vel[i] = np.array([np.cos(road_angle), np.sin(road_angle)]) * spd

    init_pos_r, init_vel_r = sdp.to_road_frame(init_xy, init_vel, road_angle)
    try:
        traj_r = sdp.simulate_scenario(
            init_pos_r, init_vel_r, agents, y_lo, y_hi, t_pred, shared, dt=dt,
        )
    except Exception:
        return None

    pred_xy = sdp.trajectories_from_road_frame(traj_r, road_angle)
    pred_cells = [voronoi_lookup.map_trajectory(pred_xy[i]) for i in range(n_agents)]
    if len(pred_cells) < 2:
        return None

    real = sdp.truncate_cell_trajectory_group(
        [[int(c) for c in seq] for seq in sc["real_future_cells"]],
        eval_horizon,
    )
    aligned = []
    for g, r in zip(pred_cells, real):
        L = min(len(g), len(r), t_pred)
        if L >= 2:
            aligned.append(g[:L])
    if len(aligned) < 2:
        return None
    return sdp.compute_group_interaction_metrics(aligned, centroids)


def _score_scenarios_physical(
    scenarios: List[Dict[str, Any]],
    *,
    shared: Dict[str, float],
    scales: Dict[str, float],
    real_avg: Dict[str, float],
    pool: Optional[ProcessPoolExecutor] = None,
    # Serial fallback state:
    voronoi_lookup: Optional[sdp.VoronoiLookup] = None,
    centroids: Optional[np.ndarray] = None,
    vel_lookup: Optional[Dict[Tuple[int, int, int], np.ndarray]] = None,
    base_veh_lookup: Optional[Dict[Tuple[int, int], sdp.AgentCF]] = None,
    road_angle: float = 0.0,
    y_lo: float = 0.0,
    y_hi: float = 1.0,
    t_pred: int = 60,
) -> Tuple[float, Dict[str, float]]:
    payloads = [(sc, shared, scales) for sc in scenarios]

    if pool is not None:
        gen_rows = [m for m in pool.map(_sim_one_scenario_metrics, payloads) if m]
    else:
        assert voronoi_lookup is not None and centroids is not None
        assert vel_lookup is not None and base_veh_lookup is not None
        _init_score_worker(
            voronoi_lookup, centroids, vel_lookup, base_veh_lookup,
            road_angle, y_lo, y_hi, t_pred,
            dt=sdp.DT,
            eval_horizon=sdp.BENCHMARK_EVAL_HORIZON,
        )
        gen_rows = [m for m in map(_sim_one_scenario_metrics, payloads) if m]

    gen_avg = _avg_physical(gen_rows)
    if any(not np.isfinite(gen_avg[k]) for k in PHYSICAL_KEYS):
        return 1e6, gen_avg
    if any(not np.isfinite(real_avg[k]) for k in PHYSICAL_KEYS):
        return 1e6, gen_avg
    phys = _khtm.compute_physical_error(real_avg, gen_avg)
    return float(phys["physical_score"]), gen_avg


class _CalibObjective:
    """Serial SciPy-DE objective; optionally uses a process pool for scenarios."""

    def __init__(
        self,
        *,
        train_scenarios: List[Dict[str, Any]],
        voronoi_lookup: sdp.VoronoiLookup,
        centroids: np.ndarray,
        vel_lookup: Dict[Tuple[int, int, int], np.ndarray],
        base_veh_lookup: Dict[Tuple[int, int], sdp.AgentCF],
        road_angle: float,
        y_lo: float,
        y_hi: float,
        t_pred: int,
        real_avg: Dict[str, float],
        pool: Optional[ProcessPoolExecutor] = None,
    ) -> None:
        self.train_scenarios = train_scenarios
        self.voronoi_lookup = voronoi_lookup
        self.centroids = centroids
        self.vel_lookup = vel_lookup
        self.base_veh_lookup = base_veh_lookup
        self.road_angle = float(road_angle)
        self.y_lo = float(y_lo)
        self.y_hi = float(y_hi)
        self.t_pred = int(t_pred)
        self.real_avg = real_avg
        self.pool = pool
        self.eval_count = 0

    def __call__(self, x: np.ndarray) -> float:
        p = _unpack_x(x)
        shared = _shared_from_params(p)
        score, _ = _score_scenarios_physical(
            self.train_scenarios,
            shared=shared,
            scales=p,
            real_avg=self.real_avg,
            pool=self.pool,
            voronoi_lookup=self.voronoi_lookup,
            centroids=self.centroids,
            vel_lookup=self.vel_lookup,
            base_veh_lookup=self.base_veh_lookup,
            road_angle=self.road_angle,
            y_lo=self.y_lo,
            y_hi=self.y_hi,
            t_pred=self.t_pred,
        )
        self.eval_count += 1
        if self.eval_count <= 3 or self.eval_count % 10 == 0:
            print(
                f"  [CALIB] eval#{self.eval_count}: phys={score:.4f}  "
                f"v0×={p['v0_scale']:.3f} T×={p['T_scale']:.3f} "
                f"lam={p['lam']:.3f} tau={p['tau']:.3f}",
                flush=True,
            )
        return float(score)


def calibrate_direction(
    *,
    direction: str,
    train_scenarios: List[Dict[str, Any]],
    voronoi_lookup: sdp.VoronoiLookup,
    centroids: np.ndarray,
    vel_lookup: Dict[Tuple[int, int, int], np.ndarray],
    base_veh_lookup: Dict[Tuple[int, int], sdp.AgentCF],
    road_angle: float,
    y_lo: float,
    y_hi: float,
    t_pred: int,
    de_maxiter: int,
    de_popsize: int,
    de_seed: int,
    workers: int,
) -> Dict[str, Any]:
    real_avg = _real_physical_metrics(
        train_scenarios, centroids, horizon=sdp.BENCHMARK_EVAL_HORIZON,
    )
    print(
        f"[CALIB] Dir {direction}: train={len(train_scenarios)}  "
        f"real CSR={real_avg['conflict_rate']:.4f}  "
        f"NN={real_avg['mean_nn_distance']:.2f}  "
        f"P10={real_avg['p10_nn_distance']:.2f}  "
        f"same={real_avg['avg_same_cell_conflicts']:.4f}"
    )

    n_jobs = _resolve_n_jobs(workers)
    pool: Optional[ProcessPoolExecutor] = None
    if n_jobs > 1:
        pool = ProcessPoolExecutor(
            max_workers=n_jobs,
            initializer=_init_score_worker,
            initargs=(
                voronoi_lookup, centroids, vel_lookup, base_veh_lookup,
                road_angle, y_lo, y_hi, t_pred,
                float(sdp.DT),
                int(sdp.BENCHMARK_EVAL_HORIZON),
            ),
        )

    objective = _CalibObjective(
        train_scenarios=train_scenarios,
        voronoi_lookup=voronoi_lookup,
        centroids=centroids,
        vel_lookup=vel_lookup,
        base_veh_lookup=base_veh_lookup,
        road_angle=road_angle,
        y_lo=y_lo,
        y_hi=y_hi,
        t_pred=t_pred,
        real_avg=real_avg,
        pool=pool,
    )

    print(
        f"[CALIB] DE start  maxiter={de_maxiter}  popsize={de_popsize}  "
        f"scenario_workers={n_jobs}  (SciPy DE always serial)  "
        f"dim={len(CALIB_NAMES)}  file={FILE_VERSION}"
    )
    t0 = time.perf_counter()
    try:
        # IMPORTANT: never pass workers>1 to SciPy DE on Windows — nested/local
        # callables (and SciPy wrappers) fail to pickle under spawn.
        result = differential_evolution(
            objective,
            bounds=CALIB_BOUNDS,
            maxiter=int(de_maxiter),
            popsize=int(de_popsize),
            seed=int(de_seed),
            polish=True,
            updating="immediate",
            workers=1,
            disp=True,
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    best = _unpack_x(result.x)
    elapsed = time.perf_counter() - t0
    print(
        f"[CALIB] Dir {direction} done in {elapsed/60:.1f} min  "
        f"best_phys={float(result.fun):.4f}  nfev={result.nfev}"
    )
    return {
        "direction": direction,
        "params": best,
        "shared": _shared_from_params(best),
        "physical_score_train": float(result.fun),
        "real_train_metrics": real_avg,
        "n_train_scenarios": len(train_scenarios),
        "nfev": int(result.nfev),
        "success": bool(result.success),
        "message": str(result.message),
        "wall_time_seconds": float(elapsed),
        "scenario_workers": n_jobs,
        "file_version": FILE_VERSION,
        "calib_names": list(CALIB_NAMES),
        "calib_bounds": [list(b) for b in CALIB_BOUNDS],
        "optimizer": "scipy.optimize.differential_evolution (serial) + ProcessPool scenario scoring",
        "objective": "khtm_model.compute_physical_error on train scenarios",
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Calibrated SDP/MTM benchmark (separate from published-params SDP).",
    )
    p.add_argument("--directions", nargs="+", default=None, choices=["A", "B"])
    p.add_argument("--max-calib-scenarios", type=int, default=60)
    p.add_argument("--max-eval-scenarios", type=int, default=None)
    p.add_argument("--de-maxiter", type=int, default=12)
    p.add_argument("--de-popsize", type=int, default=8)
    p.add_argument("--de-seed", type=int, default=42)
    p.add_argument(
        "--de-workers", type=int, default=1,
        help="Parallel scenario workers inside each DE loss eval "
             "(1=serial, N=N processes, -1=all cores). SciPy DE itself stays serial.",
    )
    p.add_argument("--skip-calib", action="store_true")
    p.add_argument("--progress-every", type=int, default=25)
    return p.parse_args()


def main(
    directions: Optional[List[str]] = None,
    max_calib_scenarios: int = 60,
    max_eval_scenarios: Optional[int] = None,
    de_maxiter: int = 12,
    de_popsize: int = 8,
    de_seed: int = 42,
    de_workers: int = 1,
    skip_calib: bool = False,
    progress_every: int = 25,
) -> None:
    if directions is None and max_eval_scenarios is None and len(sys.argv) > 1:
        args = parse_args()
        directions = args.directions
        max_calib_scenarios = args.max_calib_scenarios
        max_eval_scenarios = args.max_eval_scenarios
        de_maxiter = args.de_maxiter
        de_popsize = args.de_popsize
        de_seed = args.de_seed
        de_workers = args.de_workers
        skip_calib = bool(args.skip_calib)
        progress_every = args.progress_every

    directions = directions or list(sdp.DIRECTIONS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tee = sdp._Tee(OUTPUT_DIR / "run_log.txt")
    sys.stdout = tee

    print("=" * 70)
    print("Calibrated Self-Driven Particle / MTM Benchmark")
    print(f"  FILE_VERSION = {FILE_VERSION}")
    print(f"  script       = {Path(__file__).resolve()}")
    print("  (calibrates MTM / car-following scales on train scenarios only)")
    print("=" * 70)
    print(f"T_PRED              : {sdp.T_PRED} frames ({sdp.T_PRED * sdp.DT:.1f} s)")
    print(f"max_calib_scenarios : {max_calib_scenarios}")
    print(f"DE maxiter/popsize  : {de_maxiter} / {de_popsize}")
    print(f"scenario_workers    : {_resolve_n_jobs(de_workers)}")
    print(f"Output              : {OUTPUT_DIR}")

    if not sdp.RAW_TRACKS_PATH.exists():
        raise FileNotFoundError(
            f"tracks_with_cells.csv not found at {sdp.RAW_TRACKS_PATH}."
        )

    print(f"\n[LOAD] {sdp.RAW_TRACKS_PATH}")
    df_all = sdp.load_tracks_dataframe(sdp.RAW_TRACKS_PATH)
    print(f"       {len(df_all):,} rows")

    print(f"\n[VEHICLES] Loading base CF params from {sdp._resolve_vehicle_csv()}")
    veh_csv = sdp._resolve_vehicle_csv()
    v0_by_type: Optional[Dict[str, float]] = None
    class_map = sdp._vehicle_class_map_for_csv(veh_csv)
    if "chennai" in veh_csv.name.lower():
        v0_by_type = sdp.estimate_v0_by_type_from_csv(
            veh_csv, class_map, percentile=90.0,
        )
        print(f"           empirical v0 p90 by type: "
              f"{ {k: round(v, 2) for k, v in v0_by_type.items()} }")
    base_veh_lookup = sdp.build_vehicle_param_lookup(veh_csv, v0_by_type=v0_by_type)

    print(f"\n[LOOKUP] Building velocity and position lookups (dt={sdp.DT:.3f}s)...")
    t0 = time.perf_counter()
    vel_lookup = sdp.build_velocity_lookup(df_all, dt=sdp.DT)
    gt_xy_lookup = sdp.build_gt_xy_lookup(df_all)
    print(f"         {len(vel_lookup):,} velocity entries  ({time.perf_counter()-t0:.1f}s)")

    all_results: Dict[str, Any] = {}

    for direction in directions:
        print(f"\n{'=' * 70}")
        print(f"DIRECTION  {direction}")
        print(f"{'=' * 70}")

        dir_out = OUTPUT_DIR / f"direction_{direction}"
        dir_out.mkdir(parents=True, exist_ok=True)

        centroids, polygons, _ = sdp.load_voronoi(sdp.VORONOI_JSON[direction])
        v_lookup = sdp.VoronoiLookup(polygons, centroids)

        print(f"\n[SCENARIOS] Building scenario pool for direction {direction}...")
        t0 = time.perf_counter()
        all_scenarios = sdp.build_real_interaction_scenarios(df_all, direction)
        print(f"[SCENARIOS] {len(all_scenarios)} total  ({time.perf_counter()-t0:.1f}s)")

        train_scen, eval_scen, _ = sdp.split_ia_scenarios_train_eval(
            all_scenarios,
            direction=direction,
            log_prefix="SCENARIOS",
        )
        if max_calib_scenarios and max_calib_scenarios > 0:
            train_for_calib = train_scen[: int(max_calib_scenarios)]
        else:
            train_for_calib = list(train_scen)
        if max_eval_scenarios is not None:
            eval_scen = eval_scen[: int(max_eval_scenarios)]
        print(
            f"[SCENARIOS] train={len(train_scen)}  "
            f"calib_use={len(train_for_calib)}  eval={len(eval_scen)}"
        )

        print("\n[GEOMETRY] Road axis + 12 m boundaries (paper Section 4)...")
        df_dir = sdp.filter_tracks_by_coverage(df_all, direction, min_fraction=0.60)
        all_vels = np.array([
            vel_lookup[(int(r.run_id), int(r.object_ID), int(r.frame_ID))]
            for r in df_dir.itertuples(index=False)
            if (int(r.run_id), int(r.object_ID), int(r.frame_ID)) in vel_lookup
        ], dtype=np.float64)
        road_angle = sdp.estimate_road_angle(all_vels)
        y_lo, y_hi = sdp.estimate_road_boundaries_paper(
            df_dir, road_angle, sdp.ROAD_WIDTH_M,
        )
        print(f"         Road angle  = {np.degrees(road_angle):.2f}°")
        print(f"         y bounds    = [{y_lo:.2f}, {y_hi:.2f}] m")

        if skip_calib:
            print("[CALIB] skipped — using published Table-1/2 parameters")
            identity = {
                "s_y0": sdp.MTM_SHARED["s_y0"],
                "s_y0t": sdp.MTM_SHARED["s_y0t"],
                "lam": sdp.MTM_SHARED["lam"],
                "tau": sdp.MTM_SHARED["tau"],
                "lam_dw": sdp.MTM_SHARED["lam_dw"],
                "p": sdp.MTM_SHARED["p"],
                "v0_scale": 1.0,
                "T_scale": 1.0,
                "s0_scale": 1.0,
                "a_scale": 1.0,
            }
            calib_info = {
                "direction": direction,
                "params": identity,
                "shared": _shared_from_params(identity),
                "skipped": True,
                "file_version": FILE_VERSION,
            }
        else:
            calib_info = calibrate_direction(
                direction=direction,
                train_scenarios=train_for_calib,
                voronoi_lookup=v_lookup,
                centroids=centroids,
                vel_lookup=vel_lookup,
                base_veh_lookup=base_veh_lookup,
                road_angle=road_angle,
                y_lo=y_lo,
                y_hi=y_hi,
                t_pred=sdp.T_PRED,
                de_maxiter=de_maxiter,
                de_popsize=de_popsize,
                de_seed=de_seed + (0 if direction == "A" else 17),
                workers=de_workers,
            )

        params = calib_info["params"]
        shared = _shared_from_params(params)
        veh_lookup = _scale_vehicle_lookup(base_veh_lookup, params)

        calib_path = dir_out / f"calibrated_params_direction{direction}.json"
        with open(calib_path, "w", encoding="utf-8") as f:
            json.dump(calib_info, f, indent=2)
        print(f"[SAVE] {calib_path}")

        print("\n[EVAL] Held-out scenarios with calibrated parameters...")
        metrics = sdp.run_direction(
            direction=direction,
            voronoi_lookup=v_lookup,
            centroids=centroids,
            scenarios_eval=eval_scen,
            vel_lookup=vel_lookup,
            gt_xy_lookup=gt_xy_lookup,
            veh_lookup=veh_lookup,
            road_angle=road_angle,
            y_lo=y_lo,
            y_hi=y_hi,
            out_dir=dir_out,
            t_pred=sdp.T_PRED,
            shared=shared,
            progress_every=progress_every,
        )
        metrics["calibration"] = {
            "params": params,
            "physical_score_train": calib_info.get("physical_score_train"),
            "n_train_scenarios": calib_info.get("n_train_scenarios"),
            "file_version": FILE_VERSION,
        }
        all_results[direction] = metrics

    summary_dir = OUTPUT_DIR / "final_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[DONE] Results saved to {OUTPUT_DIR}")
    sys.stdout = tee._stdout
    tee.close()


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
