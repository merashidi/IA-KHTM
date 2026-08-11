"""
khtm_fixed_interaction.py
==========================
Run the full KHTM interaction-aware pipeline for both directions using
hardcoded, pre-calibrated parameters.  Calibration is skipped entirely.

Imports all building blocks from khtm_model_V8.py and executes:
  1. Data loading + filtering
  2. Training-structure construction
  3. Multi-agent debug (qualitative interaction check)
  4. Real-scenario evaluation (no-interaction vs interaction-aware)
  5. Single-agent generation + evaluation (JSD, BLEU-2, entropy)
  6. Markov-baseline comparison
  7. Sample trajectory plots + parameter-sensitivity plot
  8. Optional: top-N single-agent trajectories in ``single_agent/best plot/`` (paired BLEU-2 vs reference)
  9. Optional: top-N scenario plots in ``best plot/`` (mean per-agent BLEU-2, interaction vs real)
  10. Optional: top-N scenario plots in ``best plot V2/`` (ego-only BLEU-2 for ranking)
  11. Optional: ``scenario_evaluation/multiagent_plots/`` — 3×2 grids (real vs interaction
      rollout) for ego + two highest-BLEU companions; scenarios ranked by mean BLEU-2 of those three
  12. Final cross-direction summary tables and plots

Outputs are written to:
    khtm_outputs/fixed_params_interaction/direction_A/
    khtm_outputs/fixed_params_interaction/direction_B/
    khtm_outputs/fixed_params_interaction/final_summary/

Usage
-----
    python khtm_fixed_interaction.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

# ── Load khtm_model without re-executing its __main__ block ─────
_HERE = Path(__file__).resolve().parent
_MODEL_NAME = "khtm_model_V8"
_spec = importlib.util.spec_from_file_location(
    _MODEL_NAME, _HERE / "khtm_model_V8.py"
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_MODEL_NAME] = _mod
_spec.loader.exec_module(_mod)

# Pull everything we need into local names for readability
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
generate_trajectory                = _mod.generate_trajectory
evaluate_single_agent              = _mod.evaluate_single_agent
run_markov_baseline                = _mod.run_markov_baseline
compare_khtm_vs_markov             = _mod.compare_khtm_vs_markov
plot_single_trajectory             = _mod.plot_single_trajectory
plot_parameter_sensitivity         = _mod.plot_parameter_sensitivity
run_multiagent_debug               = _mod.run_multiagent_debug
run_scenario_evaluation_for_direction = _mod.run_scenario_evaluation_for_direction
run_final_evaluation               = _mod.run_final_evaluation
plot_scenario_comparison           = _mod.plot_scenario_comparison
pick_ego_two_companions_by_bleu2   = _mod.pick_ego_two_companions_by_bleu2
plot_scenario_ego_two_companions_grid = _mod.plot_scenario_ego_two_companions_grid
_mean_bleu_multiagent_vs_real      = _mod._mean_bleu_multiagent_vs_real
bleu_score                         = _mod.bleu_score
split_trajectories_train_eval      = _mod.split_trajectories_train_eval

VORONOI_JSON     = _mod.VORONOI_JSON
TRAJ_JSON        = _mod.TRAJ_JSON
OUTPUT_ROOT      = _mod.OUTPUT_ROOT
RAW_TRACKS_PATH  = _mod.RAW_TRACKS_PATH
SCENARIOS_ENABLE = _mod.SCENARIOS_ENABLE
SCENARIO_N_AGENTS= _mod.SCENARIO_N_AGENTS
RANDOM_SEED      = _mod.RANDOM_SEED
N_SAMPLE_PLOTS   = _mod.N_SAMPLE_PLOTS
PLOT_FMT         = _mod.PLOT_FMT
SCENARIO_TRAIN_FRACTION = _mod.SCENARIO_TRAIN_FRACTION
SCENARIO_SPLIT_SEED     = _mod.SCENARIO_SPLIT_SEED
INTERACTION_PARAM_NAMES = _mod.INTERACTION_PARAM_NAMES

# ── Output label ─────────────────────────────────────────────────────────────
RUN_LABEL = "fixed_params_interaction"

# ── Best scenario plots (V1: mean per-agent BLEU-2; V2: ego BLEU-2 only) ──────
ENABLE_BEST_SCENARIO_INTERACTION_PLOTS = False  # → scenario_evaluation/best plot/
ENABLE_BEST_SCENARIO_INTERACTION_PLOTS_V2 = False  # → scenario_evaluation/best plot V2/
N_BEST_SCENARIO_INTERACTION_PLOTS = 100
BEST_SCENARIO_PLOT_SUBDIR = "best plot"
BEST_SCENARIO_PLOT_V2_SUBDIR = "best plot V2"
# Ego index for V2 ranking and plot_scenario_comparison (must match).
SCENARIO_BEST_PLOT_EGO_IDX = 0

# ── Multi-agent 3×2 scenario grids (ego + two best-BLEU companions) ──────────
ENABLE_MULTI_AGENT_SCENARIO_GRID_PLOTS = True
MULTI_AGENT_PLOTS_SUBDIR = "multiagent_plots"
N_MULTI_AGENT_SCENARIO_GRID_PLOTS = 100

# ── Single-agent trajectory PNGs (sample + best) ─────────────────────────────
ENABLE_SAMPLE_TRAJECTORY_PLOTS = False  # → single_agent/trajectory_plots/
# ── Best single-agent trajectory plots (paired BLEU-2; same idea as fixed_single_agent) ─
ENABLE_BEST_TRAJECTORY_PLOTS = False  # → single_agent/best plot/
N_BEST_TRAJECTORY_PLOTS = 100
BEST_TRAJECTORY_PLOT_SUBDIR = "best plot"

# Best scenario plots need enough rollouts; bump a numeric cap upward. In
# khtm_model_V8.py, SCENARIO_MAX_SCENARIOS may be None (no extraction cap)
# — leave None unchanged; only raise finite caps below N_BEST.
_scenario_cap = _mod.SCENARIO_MAX_SCENARIOS
if _scenario_cap is not None:
    _mod.SCENARIO_MAX_SCENARIOS = max(
        int(_scenario_cap),
        int(N_BEST_SCENARIO_INTERACTION_PLOTS),
        int(N_MULTI_AGENT_SCENARIO_GRID_PLOTS),
    )

# ── Hardcoded single-agent parameters (per direction) ────────────────────────
# Interaction weights + cell sharing (reservation layer).

SINGLE_AGENT_PARAMS: dict[str, dict] = {
    "A": {
        "w_R":          2.7786649382691593,
        "w_hist_seq":   1.0,
        "w_lateral":    0.14619598082247176,
        "w_uturn":     -1.3453273685827172,
        "w_inertia":    0.5,
        "lambda_hist":  0.5,
        "tau":          2.849764713293765,
        "w_occ":        0.0,
        "w_dist_align": 0.0,
        "w_follow":     0.0,
        "w_cohesion":   0.0,
    },
    "B": {
        "w_R":          2.7789763914936634,
        "w_hist_seq":   0.5,
        "w_lateral":    0.0003899954228598901,
        "w_uturn":     -1.2083567657061045,
        "w_inertia":    0.5,
        "lambda_hist":  0.5,
        "tau":          2.807574681080213,
        "w_occ":        0.0,
        "w_dist_align": 0.0,
        "w_follow":     0.0,
        "w_cohesion":   0.0,
    },
}

# ── Interaction parameters (gap + conflict + sharing) ─────────────────────
# Default: read khtm_outputs/direction_*/interaction_params_direction*.json
# If those files are missing, embedded fallbacks are used.

_EMBEDDED_INTERACTION_PARAMS: dict[str, dict[str, float]] = {
    "A": {
        "w_gap": 0.2, "w_conflict": 0.3, "cell_sharing_prob": 0.45,
    },
    "B": {
        "w_gap": 0.2, "w_conflict": 0.3, "cell_sharing_prob": 0.60,
    },
}


def interaction_calibration_json(direction: str) -> Path:
    return (
        OUTPUT_ROOT
        / f"direction_{direction}"
        / f"interaction_params_direction{direction}.json"
    )


def load_interaction_params(direction: str) -> dict[str, float]:
    path = interaction_calibration_json(direction)
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        raw = data["best_interaction_params"]
        out = {k: float(raw[k]) for k in INTERACTION_PARAM_NAMES if k in raw}
        if "cell_sharing_prob" not in out:
            out["cell_sharing_prob"] = float(_EMBEDDED_INTERACTION_PARAMS[direction]["cell_sharing_prob"])
        return out
    print(
        f"[WARN] Interaction calibration JSON not found ({path}); "
        "using embedded calibrate_interaction values."
    )
    return dict(_EMBEDDED_INTERACTION_PARAMS[direction])


INTERACTION_PARAMS: dict[str, dict[str, float]] = {
    "A": load_interaction_params("A"),
    "B": load_interaction_params("B"),
}


def write_best_scenario_interaction_plots(
    direction: str,
    out_dir: Path,
    polygons: list,
    centroids: np.ndarray,
    bbox: tuple,
) -> None:
    """
    After rollouts are saved, rank scenarios by mean BLEU-2 (interaction rollout vs real)
    and write plot_scenario_comparison figures for the top N.
    """
    eval_dir = out_dir / "scenario_evaluation"
    rollout_path = eval_dir / f"rollouts_direction{direction}.json"
    if not rollout_path.is_file():
        print(f"[BEST SCENARIO PLOTS] Skip — no rollouts file at {rollout_path}")
        return
    with open(rollout_path, encoding="utf-8") as f:
        results: list = json.load(f)
    if not results:
        print("[BEST SCENARIO PLOTS] Skip — empty rollouts.")
        return

    scored: list[tuple[float, dict]] = []
    for item in results:
        real_g = item.get("real_future_cells") or []
        gen_i = item.get("generated_with_interaction") or []
        b = _mean_bleu_multiagent_vs_real(gen_i, real_g, n=2)
        if math.isnan(b):
            continue
        scored.append((b, item))
    scored.sort(key=lambda t: t[0], reverse=True)
    n_plot = min(N_BEST_SCENARIO_INTERACTION_PLOTS, len(scored))
    if n_plot == 0:
        print("[BEST SCENARIO PLOTS] Skip — no finite BLEU scores.")
        return

    best_dir = eval_dir / BEST_SCENARIO_PLOT_SUBDIR
    best_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for rank, (b, item) in enumerate(scored[:n_plot]):
        fid = item.get("frame_ID")
        frame_slug = "unknown" if fid is None else str(fid).replace(".", "_")
        fname = f"plot{rank + 1}_direction{direction}_frame{frame_slug}.{PLOT_FMT}"
        plot_scenario_comparison(
            item["real_future_cells"],
            item["generated_no_interaction"],
            item["generated_with_interaction"],
            polygons,
            centroids,
            bbox,
            title=f"Direction {direction}",
            save_path=best_dir / fname,
            ego_idx=SCENARIO_BEST_PLOT_EGO_IDX,
            bleu_caption_mode="mean",
        )
        manifest.append(
            {
                "file": fname,
                "mean_bleu2_interaction_vs_real": b,
                "scenario_index": item.get("scenario_index"),
                "frame_ID": item.get("frame_ID"),
            }
        )
    with open(best_dir / "best_scenario_plots_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "direction": direction,
                "metric": "mean_per_agent_bleu2_generated_with_interaction_vs_real",
                "n_plotted": n_plot,
                "entries": manifest,
            },
            f,
            indent=2,
        )
    print(f"[SAVE] {n_plot} best scenario (interaction) plots → {best_dir}")


def write_best_scenario_interaction_plots_v2(
    direction: str,
    out_dir: Path,
    polygons: list,
    centroids: np.ndarray,
    bbox: tuple,
    ego_idx: int = SCENARIO_BEST_PLOT_EGO_IDX,
) -> None:
    """
    Same figures as V1, but rank scenarios by BLEU-2 of the ego vehicle only
    (interaction rollout vs real future for agent ``ego_idx``).
    """
    eval_dir = out_dir / "scenario_evaluation"
    rollout_path = eval_dir / f"rollouts_direction{direction}.json"
    if not rollout_path.is_file():
        print(f"[BEST SCENARIO PLOTS V2] Skip — no rollouts file at {rollout_path}")
        return
    with open(rollout_path, encoding="utf-8") as f:
        results: list = json.load(f)
    if not results:
        print("[BEST SCENARIO PLOTS V2] Skip — empty rollouts.")
        return

    scored: list[tuple[float, dict]] = []
    for item in results:
        real_g = item.get("real_future_cells") or []
        gen_i = item.get("generated_with_interaction") or []
        if ego_idx >= len(real_g) or ego_idx >= len(gen_i):
            continue
        b = float(bleu_score(gen_i[ego_idx], real_g[ego_idx], n=2))
        scored.append((b, item))

    scored.sort(key=lambda t: t[0], reverse=True)
    n_plot = min(N_BEST_SCENARIO_INTERACTION_PLOTS, len(scored))
    if n_plot == 0:
        print("[BEST SCENARIO PLOTS V2] Skip — no scenarios with a valid ego trajectory.")
        return

    best_dir = eval_dir / BEST_SCENARIO_PLOT_V2_SUBDIR
    best_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for rank, (b, item) in enumerate(scored[:n_plot]):
        fid = item.get("frame_ID")
        frame_slug = "unknown" if fid is None else str(fid).replace(".", "_")
        fname = f"plot{rank + 1}_direction{direction}_frame{frame_slug}.{PLOT_FMT}"
        plot_scenario_comparison(
            item["real_future_cells"],
            item["generated_no_interaction"],
            item["generated_with_interaction"],
            polygons,
            centroids,
            bbox,
            title=f"Direction {direction}",
            save_path=best_dir / fname,
            ego_idx=ego_idx,
            bleu_caption_mode="ego",
        )
        manifest.append(
            {
                "file": fname,
                "ego_bleu2_interaction_vs_real": b,
                "ego_idx": ego_idx,
                "scenario_index": item.get("scenario_index"),
                "frame_ID": item.get("frame_ID"),
            }
        )
    with open(best_dir / "best_scenario_plots_v2_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "direction": direction,
                "metric": "ego_bleu2_generated_with_interaction_vs_real",
                "ego_idx": ego_idx,
                "n_plotted": n_plot,
                "entries": manifest,
            },
            f,
            indent=2,
        )
    print(f"[SAVE] {n_plot} best scenario V2 (ego BLEU-2) plots → {best_dir}")


def write_multi_agent_scenario_grid_plots(
    direction: str,
    out_dir: Path,
    polygons: list,
    centroids: np.ndarray,
    bbox: tuple,
    ego_idx: int = SCENARIO_BEST_PLOT_EGO_IDX,
) -> None:
    """
    For each rollout scenario, pick ``ego_idx`` plus the two other agents with highest
    per-agent BLEU-2 (interaction rollout vs real). Rank scenarios by the mean of those
    three BLEU-2 scores and save a **3×2** figure per top-N scenario under
    ``scenario_evaluation/multiagent_plots/`` (left: real cells, right: modeled cells).
    """
    eval_dir = out_dir / "scenario_evaluation"
    rollout_path = eval_dir / f"rollouts_direction{direction}.json"
    if not rollout_path.is_file():
        print(f"[MULTI-AGENT PLOTS] Skip — no rollouts at {rollout_path}")
        return
    with open(rollout_path, encoding="utf-8") as f:
        results: list = json.load(f)
    if not results:
        print("[MULTI-AGENT PLOTS] Skip — empty rollouts.")
        return

    scored: list[tuple[float, dict, list[int], list[float]]] = []
    for item in results:
        real_g = item.get("real_future_cells") or []
        gen_i = item.get("generated_with_interaction") or []
        picked = pick_ego_two_companions_by_bleu2(real_g, gen_i, ego_idx=ego_idx)
        if picked is None:
            continue
        order, bleus, mean_b = picked
        if math.isnan(mean_b):
            continue
        scored.append((mean_b, item, order, bleus))

    scored.sort(key=lambda t: t[0], reverse=True)
    n_plot = min(N_MULTI_AGENT_SCENARIO_GRID_PLOTS, len(scored))
    if n_plot == 0:
        print("[MULTI-AGENT PLOTS] Skip — no scenario with ego + two valid companions.")
        return

    plot_dir = eval_dir / MULTI_AGENT_PLOTS_SUBDIR
    plot_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for rank, (mean_b, item, order, bleus) in enumerate(scored[:n_plot]):
        real_g = item["real_future_cells"]
        gen_i = item["generated_with_interaction"]
        fid = item.get("frame_ID")
        frame_slug = "unknown" if fid is None else str(fid).replace(".", "_")
        fname = f"plot{rank + 1}_direction{direction}_frame{frame_slug}.{PLOT_FMT}"
        plot_scenario_ego_two_companions_grid(
            real_group=real_g,
            gen_model=gen_i,
            agent_order=order,
            row_bleus=bleus,
            polygons=polygons,
            centroids=centroids,
            bbox=bbox,
            save_path=plot_dir / fname,
            ego_idx=ego_idx,
        )
        manifest.append(
            {
                "file": fname,
                "rank": rank + 1,
                "mean_bleu2_ego_two_companions": mean_b,
                "agent_order_ego_first": order,
                "bleu2_per_agent": {str(order[i]): float(bleus[i]) for i in range(3)},
                "scenario_index": item.get("scenario_index"),
                "frame_ID": item.get("frame_ID"),
            }
        )

    with open(plot_dir / "multi_agent_plots_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "direction": direction,
                "ego_idx": ego_idx,
                "ranking_metric": "mean_bleu2_of_ego_and_two_highest_bleu_companions_vs_real",
                "n_plotted": n_plot,
                "entries": manifest,
            },
            f,
            indent=2,
        )
    print(f"[SAVE] {n_plot} multi-agent 3×2 grid plots → {plot_dir}")


# ── Per-direction pipeline ────────────────────────────────────────────────────

def run_fixed_interaction_for_direction(direction: str) -> None:
    print(f"\n{'=' * 65}")
    print(f"  KHTM (fixed params, interaction-aware) — Direction {direction}")
    print(f"{'=' * 65}")

    base_params        = SINGLE_AGENT_PARAMS[direction]
    interaction_params = INTERACTION_PARAMS[direction]

    print(f"[PARAMS] Single-agent parameters:\n  {base_params}")
    print(f"[PARAMS] Interaction parameters:\n  {interaction_params}")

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

    # ── Multi-agent debug ────────────────────────────────────────
    run_multiagent_debug(
        direction=direction, trajectories=traj_train, polygons=polygons,
        centroids=centroids, bbox=bbox, transition_counts=transition_counts,
        neighbors=neighbors, cell_kinematics=cell_kinematics, norm_stats=norm_stats,
        best_params=base_params, mean_step_len=mean_step_len, std_step_len=std_step_len,
        out_dir=out_dir, ego_idx=0, n_agents=SCENARIO_N_AGENTS,
        interaction_params=interaction_params,
    )

    # ── Real-scenario evaluation ─────────────────────────────────
    if SCENARIOS_ENABLE:
        if RAW_TRACKS_PATH.exists():
            run_scenario_evaluation_for_direction(
                direction=direction, raw_tracks_path=RAW_TRACKS_PATH,
                centroids=centroids, polygons=polygons, bbox=bbox,
                transition_counts=transition_counts, neighbors=neighbors,
                cell_kinematics=cell_kinematics, norm_stats=norm_stats,
                best_params=base_params, mean_step_len=mean_step_len,
                std_step_len=std_step_len, out_dir=out_dir,
                interaction_params=interaction_params,
                split_seed=SCENARIO_SPLIT_SEED,
            )
            if ENABLE_BEST_SCENARIO_INTERACTION_PLOTS:
                write_best_scenario_interaction_plots(
                    direction, out_dir, polygons, centroids, bbox,
                )
            if ENABLE_BEST_SCENARIO_INTERACTION_PLOTS_V2:
                write_best_scenario_interaction_plots_v2(
                    direction, out_dir, polygons, centroids, bbox,
                    ego_idx=SCENARIO_BEST_PLOT_EGO_IDX,
                )
            if ENABLE_MULTI_AGENT_SCENARIO_GRID_PLOTS:
                write_multi_agent_scenario_grid_plots(
                    direction,
                    out_dir,
                    polygons,
                    centroids,
                    bbox,
                    ego_idx=SCENARIO_BEST_PLOT_EGO_IDX,
                )
        else:
            print(f"[SCENARIO EVALUATION] Skipped — raw tracks not found at {RAW_TRACKS_PATH}")

    # ── Single-agent generation (eval split) ───────────────────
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
            base_params, mean_step_len, std_step_len, max_steps=200, rng=rng,
            lengths_by_origin=lengths_by_origin,
            origin_class_map=origin_class_map,
            lengths_by_class=lengths_by_class,
            distance_by_origin=distance_by_origin,
        )
        generated_seqs.append(traj)
        paired_ref_gen.append((seq, traj))

    # ── Single-agent evaluation ──────────────────────────────────
    metrics = evaluate_single_agent(
        generated_seqs, reference_seqs,
        label=f"KHTM (fixed+interaction) Direction {direction} (single-agent eval split)",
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
            title=f"KHTM (fixed+interaction) | Dir {direction} | {len(traj)} cells",
            save_path=traj_dir / f"trajectory_{i + 1}.{PLOT_FMT}",
            reference_trajectory=ref_by_origin.get(traj[0]),
        )

    # ── Best single-agent trajectories by paired BLEU-2 (optional) ────────────
    if ENABLE_BEST_TRAJECTORY_PLOTS:
        ranked: list[tuple[float, list[int], list[int]]] = []
        for ref_seq, gen_seq in paired_ref_gen:
            if len(gen_seq) < 2:
                continue
            b = float(bleu_score(gen_seq, ref_seq, n=2))
            ranked.append((b, gen_seq, ref_seq))
        ranked.sort(key=lambda t: t[0], reverse=True)
        n_best = min(N_BEST_TRAJECTORY_PLOTS, len(ranked))
        best_traj_dir = single_agent_dir / BEST_TRAJECTORY_PLOT_SUBDIR
        best_traj_dir.mkdir(parents=True, exist_ok=True)
        manifest_traj: list[dict] = []
        for rank in range(n_best):
            b, gen_seq, ref_seq = ranked[rank]
            n_cells = len(gen_seq)
            fname = f"plot{rank + 1}_direction{direction}_{n_cells}cells.{PLOT_FMT}"
            plot_single_trajectory(
                trajectory=gen_seq,
                polygons=polygons,
                centroids=centroids,
                bbox=bbox,
                title=f"Direction {direction}",
                save_path=best_traj_dir / fname,
                reference_trajectory=ref_seq if len(ref_seq) >= 2 else None,
                subtitle_paired_bleu2=b,
            )
            manifest_traj.append(
                {
                    "file": fname,
                    "rank": rank + 1,
                    "paired_bleu_2": b,
                    "n_cells_generated": len(gen_seq),
                    "n_cells_reference": len(ref_seq),
                }
            )
        with open(best_traj_dir / "best_plots_manifest.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "direction": direction,
                    "metric": "paired_bleu_2_vs_same_record_reference",
                    "n_plotted": n_best,
                    "entries": manifest_traj,
                },
                f,
                indent=2,
            )
        print(f"[SAVE] {n_best} best single-agent trajectory plots → {best_traj_dir}")

    # ── Parameter sensitivity (includes interaction axes at fixed optimum) ───
    plot_parameter_sensitivity(
        best_params={**base_params, **interaction_params},
        train_trajectories=traj_train,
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
        run_fixed_interaction_for_direction(direction)

    run_final_evaluation(OUTPUT_ROOT / RUN_LABEL)
