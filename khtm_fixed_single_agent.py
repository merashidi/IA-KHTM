"""
khtm_run_fixed.py
=================
Run the KHTM single-agent pipeline for both directions.  Calibration is
skipped; single-agent weights are loaded from ``khtm_calibrate_single_agent.py``
output when available, otherwise from the hardcoded ``FIXED_PARAMS`` fallback.

Imports all building blocks from khtm_model.py and executes:
  1. Data loading + filtering
  2. Training-structure construction
  3. Single-agent trajectory generation (calibrated or FIXED_PARAMS)
  4. Single-agent evaluation (JSD, BLEU-2, entropy)
  5. Markov-baseline comparison
  6. Sample trajectory plots + parameter-sensitivity plot
  7. Optional: top-N trajectory plots by paired BLEU-2 in single_agent/best plot/

Outputs are written to:
    khtm_outputs/fixed_params/direction_A/single_agent/
    khtm_outputs/fixed_params/direction_B/single_agent/

Usage
-----
    python khtm_run_fixed.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

# ── Load khtm_model without re-executing its __main__ block ─────────────
_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("khtm_model", _HERE / "khtm_model.py")
_mod  = importlib.util.module_from_spec(_spec)
sys.modules["khtm_model"] = _mod
_spec.loader.exec_module(_mod)

# Pull everything we need into local names for readability
_Tee                          = _mod._Tee
load_voronoi                  = _mod.load_voronoi
load_trajectories             = _mod.load_trajectories
build_transition_counts       = _mod.build_transition_counts
build_higher_order_transition_counts = _mod.build_higher_order_transition_counts
build_neighbor_set            = _mod.build_neighbor_set
build_cell_kinematics         = _mod.build_cell_kinematics
compute_normalization_stats   = _mod.compute_normalization_stats
compute_step_length_stats     = _mod.compute_step_length_stats
build_length_stats_by_origin  = _mod.build_length_stats_by_origin
build_distance_stats_by_origin= _mod.build_distance_stats_by_origin
build_origin_classes          = _mod.build_origin_classes
build_length_stats_by_origin_class = _mod.build_length_stats_by_origin_class
generate_trajectory           = _mod.generate_trajectory
evaluate_single_agent         = _mod.evaluate_single_agent
run_markov_baseline           = _mod.run_markov_baseline
compare_khtm_vs_markov        = _mod.compare_khtm_vs_markov
plot_single_trajectory        = _mod.plot_single_trajectory
plot_parameter_sensitivity    = _mod.plot_parameter_sensitivity
bleu_score                    = _mod.bleu_score
split_trajectories_train_eval = _mod.split_trajectories_train_eval
load_single_agent_params      = _mod.load_single_agent_params

VORONOI_JSON  = _mod.VORONOI_JSON
TRAJ_JSON     = _mod.TRAJ_JSON
OUTPUT_ROOT   = _mod.OUTPUT_ROOT
RANDOM_SEED   = _mod.RANDOM_SEED
N_SAMPLE_PLOTS= _mod.N_SAMPLE_PLOTS
SCENARIO_TRAIN_FRACTION = _mod.SCENARIO_TRAIN_FRACTION
SCENARIO_SPLIT_SEED     = _mod.SCENARIO_SPLIT_SEED
MAX_HISTORY_ORDER       = _mod.MAX_HISTORY_ORDER

# ── Plot output quality (edit here) ───────────────────────────────────────────
# PLOT_DPI: resolution in dots per inch (higher = sharper, larger files).
# PLOT_FMT: "png", "pdf", "svg", "jpg", etc.
PLOT_DPI = 300
PLOT_FMT = "png"

_mod.PLOT_DPI = PLOT_DPI
_mod.PLOT_FMT = PLOT_FMT

# ── Output label ─────────────────────────────────────────────────────────────
RUN_LABEL = "fixed_params"

# ── Best-trajectory plots (ranked by paired BLEU-2 vs each record's reference) ─
ENABLE_BEST_TRAJECTORY_PLOTS = True  # set True to write single_agent/best plot/
N_BEST_TRAJECTORY_PLOTS      = 10     # per direction; capped by available pairs
BEST_PLOT_SUBDIR             = "best plot"

# ── Fallback single-agent parameters (per direction) ─────────────────────────
# Used only when ``khtm_outputs/calibrate_single_agent/.../sa_params_*.json``
# is missing.  Edit these values to change the fallback behaviour.

FIXED_PARAMS: dict[str, dict] = {
    "A": {
        "w_R":          2.7786649382691593,
        "w_hist_seq":   1.0,
        "w_lateral":    0.14619598082247176,
        "w_uturn":     -1.3453273685827172,
        "w_inertia":    0.5,
        "lambda_hist":  0.5,
        "tau":          2.849764713293765,
    },
    "B": {
        "w_R":          2.7789763914936634,
        "w_hist_seq":   0.5,
        "w_lateral":    0.0003899954228598901,
        "w_uturn":     -1.2083567657061045,
        "w_inertia":    0.5,
        "lambda_hist":  0.5,
        "tau":          2.807574681080213,
    },
}

CALIB_SA_DIR = OUTPUT_ROOT / "calibrate_single_agent"


def _calibrated_sa_params_path(direction: str) -> Path:
    return CALIB_SA_DIR / f"direction_{direction}" / f"sa_params_direction{direction}.json"


def resolve_sa_params(direction: str) -> dict:
    """Prefer ``khtm_calibrate_single_agent.py`` output; else ``FIXED_PARAMS``."""
    calib_path = _calibrated_sa_params_path(direction)
    if calib_path.is_file():
        params = load_single_agent_params(direction)
        print(f"[PARAMS] Loaded calibrated SA params from {calib_path}")
        print(f"  {params}")
        return params
    print(
        f"[WARN] Calibrated SA params not found at {calib_path}; "
        f"using hardcoded FIXED_PARAMS fallback"
    )
    params = dict(FIXED_PARAMS[direction])
    print(f"  {params}")
    return params


# ── Per-direction pipeline ────────────────────────────────────────────────────

def run_fixed_for_direction(direction: str) -> None:
    print(f"\n{'=' * 65}")
    print(f"  KHTM (fixed params) — Direction {direction}")
    print(f"{'=' * 65}")

    params = resolve_sa_params(direction)

    out_dir          = OUTPUT_ROOT / RUN_LABEL / f"direction_{direction}"
    single_agent_dir = out_dir / "single_agent"
    single_agent_dir.mkdir(parents=True, exist_ok=True)

    tee = _Tee(out_dir / "run.log")

    # ── Load data ────────────────────────────────────────────────
    centroids, polygons, bbox = load_voronoi(VORONOI_JSON[direction])
    trajectories              = load_trajectories(TRAJ_JSON[direction])

    # Filter: keep trajectories with ≥ 60 % road coverage (or fallback)
    if trajectories and "road_coverage_pct" in trajectories[0]:
        trajectories = [r for r in trajectories if r.get("road_coverage_pct", 0) >= 60.0]
        print(f"[FILTER] {len(trajectories)} trajectories with ≥60% road coverage retained")
    else:
        trajectories = [r for r in trajectories if len(set(r["cell_sequence"])) > 40]
        print(f"[FILTER] {len(trajectories)} trajectories with >40 unique cells retained "
              f"(fallback: road_coverage_pct not found)")

    traj_train, traj_eval = split_trajectories_train_eval(
        trajectories,
        train_fraction=SCENARIO_TRAIN_FRACTION,
        seed=SCENARIO_SPLIT_SEED,
    )
    print(
        f"[SPLIT] Single-agent trajectories  train={len(traj_train)}  eval={len(traj_eval)}  "
        f"(fraction={SCENARIO_TRAIN_FRACTION:.2f}, seed={SCENARIO_SPLIT_SEED})"
    )
    if not traj_eval:
        print(
            "[WARN] Eval split is empty (too few trajectories after filter); "
            "using train split for single-agent metrics."
        )
        traj_eval = list(traj_train)

    # ── Build training structures (train split) ─────────────────
    print("\n[BUILD] Building training data structures (train split)...")
    transition_counts = build_transition_counts(traj_train)
    higher_order_counts = build_higher_order_transition_counts(
        traj_train, max_order=MAX_HISTORY_ORDER,
    )
    neighbors         = build_neighbor_set(transition_counts)
    cell_kinematics   = build_cell_kinematics(traj_train)
    norm_stats        = compute_normalization_stats(traj_train)

    # Enrich each trajectory record with its initial kinematics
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
    print(f"  Norm stats                    : {norm_stats}")
    print(f"  Step length                   : mean={mean_step_len:.3f}  std={std_step_len:.3f}")
    print(f"  Origin cells with length data : {len(lengths_by_origin)}")
    print(f"  Origin class bins             : {len(lengths_by_class)}")

    # ── Generate single-agent trajectories (eval split) ─────────
    print(f"\n[GENERATE] Generating single-agent trajectories (eval split, n={len(traj_eval)})...")
    rng            = np.random.default_rng(RANDOM_SEED)
    reference_seqs = [r["cell_sequence"] for r in traj_eval if len(r["cell_sequence"]) >= 2]

    generated_seqs: list[list[int]] = []
    paired_ref_gen: list[tuple[list[int], list[int]]] = []
    for rec in traj_eval:
        seq = rec["cell_sequence"]
        if not seq:
            continue
        traj = generate_trajectory(
            seq[0], rec.get("init_v", 5.0), rec.get("init_a", 0.0),
            centroids, transition_counts, neighbors, cell_kinematics, norm_stats,
            params, mean_step_len, std_step_len, max_steps=200, rng=rng,
            lengths_by_origin=lengths_by_origin,
            origin_class_map=origin_class_map,
            lengths_by_class=lengths_by_class,
            distance_by_origin=distance_by_origin,
            higher_order_counts=higher_order_counts,
            max_history_order=MAX_HISTORY_ORDER,
        )
        generated_seqs.append(traj)
        paired_ref_gen.append((seq, traj))

    # ── Evaluate ─────────────────────────────────────────────────
    metrics = evaluate_single_agent(
        generated_seqs, reference_seqs,
        label=f"KHTM (fixed) Direction {direction} (single-agent eval split)",
    )
    with open(single_agent_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[SAVE] Metrics → {single_agent_dir / 'metrics.json'}")

    # ── Markov baseline comparison ───────────────────────────────
    markov_metrics = run_markov_baseline(
        traj_eval,
        transition_counts,
        neighbors,
        label="Markov Baseline (single-agent eval split)",
    )
    with open(single_agent_dir / "metrics_markov.json", "w") as f:
        json.dump(markov_metrics, f, indent=2)
    compare_khtm_vs_markov(
        metrics, markov_metrics,
        save_path=single_agent_dir / f"khtm_vs_markov.{PLOT_FMT}",
        dpi=PLOT_DPI,
    )

    # ── Save generated trajectories ──────────────────────────────
    gen_records = [{"cell_sequence": traj, "n_cells": len(traj)} for traj in generated_seqs]
    with open(single_agent_dir / "generated_trajectories.json", "w") as f:
        json.dump(gen_records, f, indent=2)
    print(f"[SAVE] {len(gen_records)} generated trajectories → {single_agent_dir}")

    # ── Sample trajectory plots ───────────────────────────────────
    ref_by_origin: dict[int, list[int]] = {}
    for rec in traj_eval:
        seq = rec["cell_sequence"]
        if seq:
            ref_by_origin.setdefault(seq[0], seq)

    plot_rng   = np.random.default_rng(RANDOM_SEED)
    candidates = list(enumerate(generated_seqs))
    chosen     = (
        [candidates[k] for k in plot_rng.choice(
            len(candidates), size=min(N_SAMPLE_PLOTS, len(candidates)), replace=False
        )]
        if candidates else []
    )

    traj_dir = single_agent_dir / "trajectory_plots"
    traj_dir.mkdir(parents=True, exist_ok=True)
    for i, (idx, traj) in enumerate(chosen):
        plot_single_trajectory(
            trajectory=traj, polygons=polygons, centroids=centroids, bbox=bbox,
            title=f"KHTM (fixed) | Dir {direction} | {len(traj)} cells",
            save_path=traj_dir / f"trajectory_{i + 1}.{PLOT_FMT}",
            reference_trajectory=ref_by_origin.get(traj[0]),
        )

    # ── Best trajectories by paired BLEU-2 (optional) ─────────────
    if ENABLE_BEST_TRAJECTORY_PLOTS:
        ranked: list[tuple[float, list[int], list[int]]] = []
        for ref_seq, gen_seq in paired_ref_gen:
            if len(gen_seq) < 2:
                continue
            b = float(bleu_score(gen_seq, ref_seq, n=2))
            ranked.append((b, gen_seq, ref_seq))
        ranked.sort(key=lambda t: t[0], reverse=True)
        n_plot = min(N_BEST_TRAJECTORY_PLOTS, len(ranked))
        best_dir = single_agent_dir / BEST_PLOT_SUBDIR
        best_dir.mkdir(parents=True, exist_ok=True)
        manifest: list[dict] = []
        for rank in range(n_plot):
            b, gen_seq, ref_seq = ranked[rank]
            n_cells = len(gen_seq)
            fname = f"plot{rank + 1}_direction{direction}_{n_cells}cells.{PLOT_FMT}"
            plot_single_trajectory(
                trajectory=gen_seq,
                polygons=polygons,
                centroids=centroids,
                bbox=bbox,
                title=f"Direction {direction}",
                save_path=best_dir / fname,
                reference_trajectory=ref_seq if len(ref_seq) >= 2 else None,
            )
            manifest.append(
                {
                    "file": fname,
                    "rank": rank + 1,
                    "paired_bleu_2": b,
                    "n_cells_generated": len(gen_seq),
                    "n_cells_reference": len(ref_seq),
                }
            )
        with open(best_dir / "best_plots_manifest.json", "w") as f:
            json.dump(
                {
                    "direction": direction,
                    "metric": "paired_bleu_2_vs_same_record_reference",
                    "n_plotted": n_plot,
                    "entries": manifest,
                },
                f,
                indent=2,
            )
        print(f"[SAVE] {n_plot} best-trajectory plots → {best_dir}")

    # ── Parameter sensitivity ────────────────────────────────────
    plot_parameter_sensitivity(
        best_params=params, train_trajectories=traj_train,
        centroids=centroids, transition_counts=transition_counts,
        neighbors=neighbors, cell_kinematics=cell_kinematics,
        norm_stats=norm_stats, mean_step_len=mean_step_len,
        std_step_len=std_step_len,
        save_path=single_agent_dir / f"parameter_sensitivity.{PLOT_FMT}",
    )

    print(f"\n[DONE] Direction {direction} → {out_dir}")
    tee.close()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    for direction in ["A", "B"]:
        run_fixed_for_direction(direction)
