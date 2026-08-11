"""
khtm_calibrate_single_agent.py
================================
Calibrate single-agent parameters (w_R, w_hist_seq, w_lateral, w_uturn,
w_inertia, lambda_hist, tau) via differential evolution for both
directions independently. Uses ``khtm_model.py``.

Outputs
-------
    khtm_outputs/calibrate_single_agent/direction_A/sa_params_directionA.json
    khtm_outputs/calibrate_single_agent/direction_B/sa_params_directionB.json
    khtm_outputs/calibrate_single_agent/direction_{A,B}/metrics_direction{A,B}.json
    khtm_outputs/calibrate_single_agent/direction_{A,B}/metrics_markov_direction{A,B}.json
    khtm_outputs/calibrate_single_agent/direction_{A,B}/khtm_vs_markov_direction{A,B}.png

Each ``sa_params`` JSON includes optional ``de_calibration`` (SciPy DE: final convergence,
``nfev``, ``nit``, ``success``, ``message``). Eval metrics (JSD, BLEU-2, entropy) are
computed on the held-out trajectory split after calibration.

These files are read automatically by khtm_calibrate_interaction.py.

Usage
-----
    python khtm_calibrate_single_agent.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

# ── Load khtm_model without re-executing its __main__ block ───────────────────
_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("khtm_model", _HERE / "khtm_model.py")
_mod  = importlib.util.module_from_spec(_spec)
sys.modules["khtm_model"] = _mod
_spec.loader.exec_module(_mod)

_Tee                               = _mod._Tee
load_voronoi                       = _mod.load_voronoi
load_trajectories                  = _mod.load_trajectories
build_transition_counts            = _mod.build_transition_counts
build_neighbor_set                 = _mod.build_neighbor_set
build_cell_kinematics              = _mod.build_cell_kinematics
compute_normalization_stats        = _mod.compute_normalization_stats
compute_step_length_stats          = _mod.compute_step_length_stats
build_length_stats_by_origin       = _mod.build_length_stats_by_origin
build_distance_stats_by_origin     = _mod.build_distance_stats_by_origin
build_origin_classes               = _mod.build_origin_classes
build_length_stats_by_origin_class = _mod.build_length_stats_by_origin_class
build_higher_order_transition_counts = _mod.build_higher_order_transition_counts
calibrate_single_agent             = _mod.calibrate_single_agent
generate_trajectory                = _mod.generate_trajectory
evaluate_single_agent              = _mod.evaluate_single_agent
run_markov_baseline                = _mod.run_markov_baseline
compare_khtm_vs_markov             = _mod.compare_khtm_vs_markov
split_trajectories_train_eval      = _mod.split_trajectories_train_eval
split_trajectories_by_vehicle_manifest = _mod.split_trajectories_by_vehicle_manifest
load_vehicle_split_manifest        = _mod.load_vehicle_split_manifest
resolve_vehicle_split_manifest     = _mod.resolve_vehicle_split_manifest

VORONOI_JSON = _mod.VORONOI_JSON
TRAJ_JSON    = _mod.TRAJ_JSON
OUTPUT_ROOT  = _mod.OUTPUT_ROOT
RANDOM_SEED  = _mod.RANDOM_SEED
MAX_HISTORY_ORDER = _mod.MAX_HISTORY_ORDER
PLOT_FMT     = _mod.PLOT_FMT
SCENARIO_TRAIN_FRACTION = _mod.SCENARIO_TRAIN_FRACTION
SCENARIO_SPLIT_SEED     = _mod.SCENARIO_SPLIT_SEED

_SA_KEYS = [
    "w_R", "w_hist_seq", "w_lateral", "w_uturn",
    "w_inertia", "lambda_hist", "tau",
]

# ── DE settings ───────────────────────────────────────────────────────────────
MAXITER = _mod.SINGLE_AGENT_CALIB_MAXITER
POPSIZE = 8

# ── Output label ─────────────────────────────────────────────────────────────
RUN_LABEL = "calibrate_single_agent"


def run_calibrate_sa_for_direction(direction: str) -> None:
    print(f"\n{'=' * 65}")
    print(f"  KHTM — Calibrate single-agent params — Direction {direction}")
    print(f"{'=' * 65}")
    print(f"  DE settings: maxiter={MAXITER}, popsize={POPSIZE}")

    out_dir = OUTPUT_ROOT / RUN_LABEL / f"direction_{direction}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_dir = time.perf_counter()
    tee = _Tee(out_dir / "run.log")

    # ── Load data ────────────────────────────────────────────────
    centroids, polygons, bbox = load_voronoi(VORONOI_JSON[direction])
    trajectories              = load_trajectories(TRAJ_JSON[direction])

    if trajectories and "road_coverage_pct" in trajectories[0]:
        trajectories = [r for r in trajectories if r.get("road_coverage_pct", 0) >= 60.0]
        print(f"[FILTER] {len(trajectories)} trajectories with ≥60% road coverage retained")
    else:
        trajectories = [r for r in trajectories if len(set(r["cell_sequence"])) > 40]
        print(f"[FILTER] {len(trajectories)} trajectories with >40 unique cells retained "
              f"(fallback: road_coverage_pct not found)")

    manifest_path = resolve_vehicle_split_manifest()
    if manifest_path is not None:
        manifest = (
            load_vehicle_split_manifest(manifest_path)
            if isinstance(manifest_path, Path)
            else manifest_path
        )
        traj_train, traj_eval = split_trajectories_by_vehicle_manifest(trajectories, manifest)
        print(
            f"[SPLIT] Single-agent trajectories (vehicle manifest): "
            f"train={len(traj_train)}  eval={len(traj_eval)}  "
            f"(train={manifest.get('n_train', '?')}, eval={manifest.get('n_eval', '?')})"
        )
    else:
        traj_train, traj_eval = split_trajectories_train_eval(
            trajectories,
            train_fraction=SCENARIO_TRAIN_FRACTION,
            seed=SCENARIO_SPLIT_SEED,
        )
        print(
            f"[SPLIT] Single-agent trajectories  train={len(traj_train)}  eval={len(traj_eval)}  "
            f"(fraction={SCENARIO_TRAIN_FRACTION:.2f}, seed={SCENARIO_SPLIT_SEED}, legacy random)"
        )
    if not traj_eval:
        print(
            "[WARN] Eval split is empty (too few trajectories after filter); "
            "using train split for both calibration and eval metrics."
        )
        traj_eval = list(traj_train)

    # ── Build training structures (train split — no eval leakage) ────────────
    print("\n[BUILD] Building training data structures (train split)...")
    transition_counts = build_transition_counts(traj_train)
    higher_order_counts = build_higher_order_transition_counts(
        traj_train, max_order=MAX_HISTORY_ORDER,
    )
    neighbors         = build_neighbor_set(transition_counts)
    cell_kinematics   = build_cell_kinematics(traj_train)
    norm_stats        = compute_normalization_stats(traj_train)

    for rec in traj_train + traj_eval:
        seq = rec["cell_sequence"]
        if not seq:
            continue
        own_stats = rec.get("cell_stats", {})
        if str(seq[0]) in own_stats:
            rec["init_v"] = float(own_stats[str(seq[0])]["avg_speed"])
            rec["init_a"] = float(own_stats[str(seq[0])]["avg_acceleration"])
        else:
            kin = cell_kinematics.get(seq[0], {"mean_v": 5.0, "mean_a": 0.0})
            rec["init_v"] = kin["mean_v"]
            rec["init_a"] = kin["mean_a"]

    mean_step_len, std_step_len = compute_step_length_stats(transition_counts, centroids)
    lengths_by_origin  = build_length_stats_by_origin(traj_train)
    distance_by_origin = build_distance_stats_by_origin(traj_train, centroids)
    origin_class_map   = build_origin_classes(traj_train, centroids, n_bins=3)
    lengths_by_class   = build_length_stats_by_origin_class(traj_train, origin_class_map)

    print(f"  Unique cells with transitions : {len(transition_counts)}")
    print(f"  Unique cells with kinematics  : {len(cell_kinematics)}")
    print(f"  Step length                   : mean={mean_step_len:.3f}  std={std_step_len:.3f}")

    # ── Calibrate (train split only) ─────────────────────────────
    best_params = calibrate_single_agent(
        traj_train,
        centroids,
        transition_counts,
        neighbors,
        cell_kinematics,
        norm_stats,
        mean_step_len,
        std_step_len,
        maxiter=MAXITER,
        popsize=POPSIZE,
        seed=RANDOM_SEED,
        lengths_by_origin=lengths_by_origin,
        origin_class_map=origin_class_map,
        lengths_by_class=lengths_by_class,
        distance_by_origin=distance_by_origin,
    )

    sa_params = {k: best_params[k] for k in _SA_KEYS if k in best_params}

    # ── Evaluate on held-out eval split ──────────────────────────
    print(f"\n[EVAL] Generating trajectories on eval split (n={len(traj_eval)})...")
    rng = np.random.default_rng(RANDOM_SEED)
    reference_seqs = [r["cell_sequence"] for r in traj_eval if len(r["cell_sequence"]) >= 2]
    generated_seqs: list[list[int]] = []

    for rec in traj_eval:
        seq = rec["cell_sequence"]
        if not seq:
            continue
        generated_seqs.append(
            generate_trajectory(
                seq[0], rec.get("init_v", 5.0), rec.get("init_a", 0.0),
                centroids, transition_counts, neighbors, cell_kinematics, norm_stats,
                sa_params, mean_step_len, std_step_len, max_steps=200, rng=rng,
                lengths_by_origin=lengths_by_origin,
                origin_class_map=origin_class_map,
                lengths_by_class=lengths_by_class,
                distance_by_origin=distance_by_origin,
                higher_order_counts=higher_order_counts,
                max_history_order=MAX_HISTORY_ORDER,
            )
        )

    metrics = evaluate_single_agent(
        generated_seqs, reference_seqs,
        label=f"IA-KHTM Direction {direction} (SA calib, eval split)",
        centroids=centroids,
    )
    metrics_path = out_dir / f"metrics_direction{direction}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[SAVE] Eval metrics → {metrics_path}")

    markov_metrics = run_markov_baseline(
        traj_eval, transition_counts, neighbors,
        label=f"Markov baseline Direction {direction} (eval split)",
        centroids=centroids,
    )
    markov_path = out_dir / f"metrics_markov_direction{direction}.json"
    with open(markov_path, "w", encoding="utf-8") as f:
        json.dump(markov_metrics, f, indent=2)
    print(f"[SAVE] Markov metrics → {markov_path}")

    compare_khtm_vs_markov(
        metrics, markov_metrics,
        save_path=out_dir / f"khtm_vs_markov_direction{direction}.{PLOT_FMT}",
    )

    # ── Save calibrated params ───────────────────────────────────
    out_path = out_dir / f"sa_params_direction{direction}.json"
    payload: dict = {
        "direction": direction,
        "sa_params": sa_params,
        "eval": metrics,
        "eval_markov": markov_metrics,
        "wall_time_seconds": time.perf_counter() - t_dir,
    }
    de_cal = best_params.get("de_calibration")
    if de_cal is not None:
        payload["de_calibration"] = de_cal
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVE] SA params → {out_path}")
    print(f"  {sa_params}")

    print(f"\n[DONE] Direction {direction} → {out_dir}")
    tee.close()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    for direction in ["A", "B"]:
        run_calibrate_sa_for_direction(direction)
