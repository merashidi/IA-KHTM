"""
benchmark_social_lstm.py
=========================

Uses the full multi-agent scenario pool (``SCENARIO_TOTAL_TO_USE = None`` in khtm_model).
Social LSTM baseline (Alahi et al., CVPR 2016) adapted for the IA-KHTM
comparison framework on chaotic / lane-less traffic data.

Architecture
------------
  One LSTM per agent; neighbouring agents (within SOCIAL_RADIUS_M) share
  hidden states through a (GRID_SIZE × GRID_SIZE) Social pooling tensor
  exactly as in Eq. 1 of the paper.  Position output is a bivariate
  Gaussian (μx, μy, σx, σy, ρ); the mean is used for deterministic metrics.

  Positions are shifted so that each agent's last observed position is the
  origin before entering the LSTM (relative coordinates), then reconstructed
  to metric space for evaluation.

Training
--------
  Teacher-forced negative log-likelihood of bivariate Gaussian over T_PRED
  steps.  Scenes are mini-groups extracted from tracks_with_cells.csv where
  >= 2 vehicles are within SOCIAL_RADIUS_M.

Evaluation
----------
  Uses the SAME scenarios as IA-KHTM (from build_real_interaction_scenarios).

  Paper cell / interaction metrics (after projecting predicted x-y → Voronoi cells):
    conflict_rate          fraction of steps with ≥2 agents in the same cell
    mean_nn_distance       mean nearest-neighbour cell centroid distance
    p10_nn_distance        10th-percentile NN distance
    avg_same_cell_conflicts  same-cell co-occupancy
    BLEU-2                 bigram overlap with ground-truth cell sequence
    R_unsup / NLL_trans    unsupported-transition rate and transition NLL
    (plus speed_error / accel_error in continuous JSON for diagnostics)

Outputs
-------
  khtm_outputs/benchmarks/social_lstm/direction_{A,B}/
    metrics_continuous.json
    metrics_cell.json
    rollouts.json            same schema as IA-KHTM rollouts_direction*.json
    run_log.txt
    training_convergence.png / .pdf
    training_history.json
  khtm_outputs/benchmarks/social_lstm/final_summary/
    summary.json

Usage
-----
  python benchmark_social_lstm.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError:
    raise ImportError(
        "PyTorch is required for this benchmark.\n"
        "Install with:  pip install torch"
    )

# ── Import building blocks from khtm_model without running __main__ ──────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent   # Code/ directory — where khtm_model.py lives
_khtm = sys.modules.get("khtm_model")
if _khtm is None:
    _spec = importlib.util.spec_from_file_location("khtm_model", _ROOT / "khtm_model.py")
    _khtm = importlib.util.module_from_spec(_spec)
    sys.modules["khtm_model"] = _khtm
    _spec.loader.exec_module(_khtm)

load_voronoi                      = _khtm.load_voronoi
aggregate_rollout_spatial_metrics = _khtm.aggregate_rollout_spatial_metrics
aggregate_rollout_secondary_metrics = _khtm.aggregate_rollout_secondary_metrics
build_transition_counts = _khtm.build_transition_counts
load_trajectories = getattr(_khtm, "load_trajectories", None)
TRAJ_JSON = getattr(_khtm, "TRAJ_JSON", {})
load_vehicle_dimension_lookup     = _khtm.load_vehicle_dimension_lookup
bleu_score                        = _khtm.bleu_score
compute_jsd                       = _khtm.compute_jsd
evaluate_single_agent             = _khtm.evaluate_single_agent
compute_group_interaction_metrics = _khtm.compute_group_interaction_metrics
truncate_cell_trajectory_group    = _khtm.truncate_cell_trajectory_group
get_group_state_at_step           = _khtm.get_group_state_at_step
build_real_interaction_scenarios  = _khtm.build_real_interaction_scenarios
split_ia_scenarios_train_eval     = _khtm.split_ia_scenarios_train_eval
filter_tracks_by_coverage         = _khtm.filter_tracks_by_coverage
load_tracks_dataframe             = _khtm.load_tracks_dataframe
_Tee                              = _khtm._Tee

VORONOI_JSON              = _khtm.VORONOI_JSON
RAW_TRACKS_PATH           = _khtm.RAW_TRACKS_PATH
OUTPUT_ROOT               = _khtm.OUTPUT_ROOT
RANDOM_SEED               = _khtm.RANDOM_SEED
SCENARIO_N_AGENTS         = _khtm.SCENARIO_N_AGENTS
SCENARIO_RADIUS_M         = _khtm.SCENARIO_RADIUS_M
SCENARIO_MIN_FUTURE_STEPS = _khtm.SCENARIO_MIN_FUTURE_STEPS
SCENARIO_MAX_FUTURE_STEPS = _khtm.SCENARIO_MAX_FUTURE_STEPS
SCENARIO_FUTURE_HORIZON   = _khtm.SCENARIO_FUTURE_HORIZON
SCENARIO_TRAIN_FRACTION   = _khtm.SCENARIO_TRAIN_FRACTION
SCENARIO_SPLIT_SEED       = _khtm.SCENARIO_SPLIT_SEED
SCENARIO_TOTAL_TO_USE     = _khtm.SCENARIO_TOTAL_TO_USE
BENCHMARK_EVAL_HORIZON    = _khtm.BENCHMARK_EVAL_HORIZON

# ── Benchmark configuration ──────────────────────────────────────────────────
RUN_LABEL   = "social_lstm"
OUTPUT_DIR  = OUTPUT_ROOT / "benchmarks" / RUN_LABEL
DIRECTIONS  = ["A", "B"]

# Training windows (frames at ~10 Hz)
T_OBS       = 20          # observation history  (~2 s)
T_PRED      = BENCHMARK_EVAL_HORIZON  # 60 steps — shared benchmark evaluation horizon
DT          = 0.1         # seconds per frame (10 Hz)

# Model hyper-parameters (matching the paper)
EMBEDDING_DIM  = 64
HIDDEN_DIM     = 128
GRID_SIZE      = 8         # N_o in Eq. 1 (8 × 8 grid)
SOCIAL_RADIUS_M = SCENARIO_RADIUS_M   # 20 m — same neighbourhood as KHTM

# Training
# ── Speed knobs (in order of impact) ──────────────────────────────────────────
# MAX_TRAIN_SCENES : scenes/direction fed to the LSTM each epoch.
#                    3000 → full quality  |  500 → ~6× faster  |  200 → very fast
# N_EPOCHS         : upper bound on epochs (early stopping usually cuts this).
#                    500 → full  |  30 → fast  |  10 → smoke-test
# PATIENCE         : early-stopping window.  Smaller = quits sooner.
# HIDDEN_DIM       : model size.  64 → ~2× faster forward pass than 128.
# GRID_SIZE        : social-pooling tensor N×N.  4 → 4× smaller than 8.
# ──────────────────────────────────────────────────────────────────────────────
N_EPOCHS         = 500
LR               = 1e-4   # lowered from 5e-4 — vehicles have large coord scale
WEIGHT_DECAY     = 1e-4
CLIP_GRAD        = 1.0
PATIENCE         = 15      # early-stopping patience (epochs without improvement)
MAX_TRAIN_SCENES = 3000    # cap per direction to keep training tractable
BATCH_SIZE       = 64      # scenes per training batch (groups by n_agents)

# Evaluation
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # overridden by --gpu


# ============================================================
# Voronoi lookup  (same logic as encode_cell_trajectories.py)
# ============================================================

def _point_in_poly(px: float, py: float, poly: np.ndarray) -> bool:
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi
        ):
            inside = not inside
        j = i
    return inside


class VoronoiLookup:
    """Fast (x, y) → Voronoi cell index via bbox pre-filter + ray-casting."""

    def __init__(self, polygons: List[np.ndarray], centroids: np.ndarray):
        self.polygons  = polygons
        self.centroids = centroids
        self.bboxes    = np.array(
            [[p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()]
             for p in polygons],
            dtype=np.float64,
        )  # (K, 4): xmin, xmax, ymin, ymax

    def query(self, x: float, y: float) -> int:
        bx = self.bboxes
        cands = np.where(
            (x >= bx[:, 0]) & (x <= bx[:, 1]) &
            (y >= bx[:, 2]) & (y <= bx[:, 3])
        )[0]
        for idx in cands:
            if _point_in_poly(x, y, self.polygons[idx]):
                return int(idx)
        # Fallback: nearest centroid
        dists = np.sum((self.centroids - np.array([x, y])) ** 2, axis=1)
        return int(np.argmin(dists))

    def map_trajectory(self, xy: np.ndarray) -> List[int]:
        """Map (T, 2) positions to a deduplicated cell sequence."""
        raw = [self.query(float(x), float(y)) for x, y in xy]
        deduped = [raw[0]]
        for c in raw[1:]:
            if c != deduped[-1]:
                deduped.append(c)
        return deduped


# ============================================================
# Social LSTM model
# ============================================================

class SocialLSTM(nn.Module):
    """
    Social LSTM (Alahi et al., CVPR 2016).

    For each agent i, builds a (GRID_SIZE × GRID_SIZE × HIDDEN_DIM) social
    pooling tensor H_i by placing each neighbour j's hidden state h_j into
    the grid cell corresponding to j's relative position w.r.t. i.
    """

    def __init__(
        self,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_dim: int = HIDDEN_DIM,
        grid_size: int = GRID_SIZE,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim    = hidden_dim
        self.grid_size     = grid_size

        # φ: (x, y) → embedding_dim
        self.pos_embed = nn.Sequential(
            nn.Linear(2, embedding_dim),
            nn.ReLU(),
        )

        # ψ: flattened social tensor → embedding_dim
        social_input_dim = grid_size * grid_size * hidden_dim
        self.social_embed = nn.Sequential(
            nn.Linear(social_input_dim, embedding_dim),
            nn.ReLU(),
        )

        # LSTM: (2 * embedding_dim) → hidden_dim
        self.lstm_cell = nn.LSTMCell(2 * embedding_dim, hidden_dim)

        # Output head: hidden_dim → 5 Gaussian params
        self.output_layer = nn.Linear(hidden_dim, 5)

    # ── Social pooling (Eq. 1) — vectorized for all agents simultaneously ──────

    def _social_pool_all(
        self,
        h: torch.Tensor,          # (B, n, hidden_dim)
        positions: torch.Tensor,  # (B, n, 2)
        social_radius: float,
    ) -> torch.Tensor:
        """
        Batched social pooling for all scenes and agents in one pass.
        Returns (B, n, GRID_SIZE² × hidden_dim).
        """
        B, n, _ = positions.shape
        G, D = self.grid_size, self.hidden_dim
        cell_size = 2.0 * social_radius / G

        # rel[b, i, j] = pos[b, j] - pos[b, i]  →  (B, n, n, 2)
        rel = positions.unsqueeze(1) - positions.unsqueeze(2)

        gx   = ((rel[..., 0] + social_radius) / cell_size).long().clamp(0, G - 1)  # (B, n, n)
        gy   = ((rel[..., 1] + social_radius) / cell_size).long().clamp(0, G - 1)  # (B, n, n)
        slot = gx * G + gy  # (B, n, n)

        H_social  = torch.zeros(B, n, G * G, D, device=positions.device)
        self_mask = torch.eye(n, dtype=torch.bool, device=positions.device)  # (n, n)
        slot_exp  = slot.unsqueeze(-1).expand(B, n, n, D)           # (B, n, n, D)
        h_j       = h.detach().unsqueeze(1).expand(B, n, n, D)      # (B, n, n, D): h[b,j] for all i
        h_j       = h_j * (~self_mask).float().unsqueeze(-1)        # zero diagonal
        H_social.scatter_add_(2, slot_exp, h_j)

        return H_social.view(B, n, G * G * D)

    # ── Single time-step forward pass — batched over scenes and agents ─────────

    def step(
        self,
        positions: torch.Tensor,                        # (B, n_agents, 2)
        hidden: Tuple[torch.Tensor, torch.Tensor],      # (h, c) each (B, n, hidden_dim)
        social_radius: float = SOCIAL_RADIUS_M,
        propagate_social: bool = True,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        One time-step for a full batch of scenes simultaneously.

        Returns
        -------
        params     : (B, n_agents, 5) Gaussian parameters
        new_hidden : (h, c) each (B, n_agents, hidden_dim)
        """
        B, n, _ = positions.shape
        h, c    = hidden

        if propagate_social and n > 1:
            H_flat = self._social_pool_all(h, positions, social_radius)  # (B, n, G²D)
        else:
            H_flat = torch.zeros(B, n, self.grid_size ** 2 * self.hidden_dim,
                                 device=positions.device)

        # Flatten B×n for the linear/LSTM layers, then restore
        pos_2d = positions.view(B * n, 2)
        H_2d   = H_flat.view(B * n, -1)
        h_2d   = h.view(B * n, self.hidden_dim)
        c_2d   = c.view(B * n, self.hidden_dim)

        r_all = self.pos_embed(pos_2d)           # (B*n, E)
        a_all = self.social_embed(H_2d)          # (B*n, E)
        inp   = torch.cat([r_all, a_all], dim=1) # (B*n, 2E)

        h_new, c_new = self.lstm_cell(inp, (h_2d, c_2d))  # (B*n, D) each
        params = self.output_layer(h_new)                   # (B*n, 5)

        return (
            params.view(B, n, 5),
            (h_new.view(B, n, self.hidden_dim), c_new.view(B, n, self.hidden_dim)),
        )

    def init_hidden(
        self, batch_size: int, n_agents: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, n_agents, self.hidden_dim, device=DEVICE)
        c = torch.zeros(batch_size, n_agents, self.hidden_dim, device=DEVICE)
        return h, c


# ============================================================
# Bivariate Gaussian NLL loss
# ============================================================

def bivariate_nll(
    params: torch.Tensor,   # (n_agents, 5)
    target: torch.Tensor,   # (n_agents, 2)
) -> torch.Tensor:
    """
    Negative log-likelihood of bivariate Gaussian (minus the log(2π) constant).

    params layout: [μx, μy, log_σx, log_σy, ρ_raw]
      σx  = exp(log_σx)  clamped to [1e-3, ∞)
      σy  = exp(log_σy)  clamped to [1e-3, ∞)
      ρ   = tanh(ρ_raw)  in (-1, 1)
    """
    mu_x   = params[:, 0]
    mu_y   = params[:, 1]
    log_sx = params[:, 2]
    log_sy = params[:, 3]
    rho    = torch.tanh(params[:, 4])

    sx = torch.exp(log_sx).clamp(min=1e-3)
    sy = torch.exp(log_sy).clamp(min=1e-3)

    dx = (target[:, 0] - mu_x) / sx
    dy = (target[:, 1] - mu_y) / sy

    rho2 = rho ** 2
    z    = dx ** 2 + dy ** 2 - 2.0 * rho * dx * dy
    nll  = (
        log_sx + log_sy
        + 0.5 * torch.log(1.0 - rho2 + 1e-8)
        + z / (2.0 * (1.0 - rho2 + 1e-8))
    )
    return nll.mean()


# ============================================================
# Training scene extraction
# ============================================================

def extract_training_scenes(
    df: pd.DataFrame,
    direction: str,
    t_obs: Optional[int] = None,
    t_pred: Optional[int] = None,
    social_radius: Optional[float] = None,
    max_scenes: int = MAX_TRAIN_SCENES,
    seed: int = RANDOM_SEED,
) -> List[np.ndarray]:
    """
    Extract mini-scenes for Social LSTM training.

    Each scene is an (n_agents, t_obs + t_pred, 2) float32 array of
    metric (x, y) positions.  Agents within social_radius at the anchor
    frame are included.  Only scenes where all agents have complete
    T_OBS + T_PRED history are kept.

    Returns a list of variable-length (n_agents, T, 2) arrays.
    """
    if t_obs is None:
        t_obs = T_OBS
    if t_pred is None:
        t_pred = T_PRED
    if social_radius is None:
        social_radius = SOCIAL_RADIUS_M

    df_dir = filter_tracks_by_coverage(df, direction, min_fraction=0.60)
    df_dir = df_dir.sort_values(["run_id", "object_ID", "frame_ID"]).reset_index(drop=True)

    # Vectorized extraction — one loop instead of two itertuples passes
    run_arr   = df_dir["run_id"].to_numpy(dtype=np.int64)
    obj_arr   = df_dir["object_ID"].to_numpy(dtype=np.int64)
    frame_arr = df_dir["frame_ID"].to_numpy(dtype=np.int64)
    x_arr     = df_dir["x"].to_numpy(dtype=np.float32)
    y_arr     = df_dir["y"].to_numpy(dtype=np.float32)

    pos_lookup: Dict[Tuple[int, int, int], np.ndarray] = {}
    vehicle_frames: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    for r, o, f, x, y in zip(run_arr, obj_arr, frame_arr, x_arr, y_arr):
        pos_lookup[(int(r), int(o), int(f))] = np.array([x, y], dtype=np.float32)
        vehicle_frames[(int(r), int(o))].append(int(f))

    for k in vehicle_frames:
        vehicle_frames[k].sort()

    # O(1) frame-position index (replaces O(n) list.index() in the inner loop)
    vehicle_frame_pos: Dict[Tuple[int, int, int], int] = {}
    for (r, o), _frames in vehicle_frames.items():
        for idx, f in enumerate(_frames):
            vehicle_frame_pos[(int(r), int(o), int(f))] = idx

    rng    = np.random.default_rng(seed)
    scenes = []
    seen:  set = set()

    # Iterate over frames to find anchor points
    for (run_id, frame_id), frame_df in df_dir.groupby(["run_id", "frame_ID"]):
        if len(scenes) >= max_scenes:
            break

        coords = frame_df[["x", "y"]].to_numpy(dtype=float)
        vids   = frame_df["object_ID"].astype(int).tolist()

        for anchor_idx, vid_anchor in enumerate(vids):
            if len(scenes) >= max_scenes:
                break

            anchor_xy = coords[anchor_idx]
            dists = np.linalg.norm(coords - anchor_xy, axis=1)
            near  = [vids[k] for k in np.where(dists <= social_radius)[0]]

            if len(near) < 2:
                continue

            key = (int(run_id), int(frame_id), tuple(sorted(near)))
            if key in seen:
                continue
            seen.add(key)

            # Build (n_agents, T_OBS+T_PRED, 2) array
            agent_trajs = []
            valid = True
            for vid in near:
                frames    = vehicle_frames[(int(run_id), int(vid))]
                start_pos = vehicle_frame_pos.get((int(run_id), int(vid), int(frame_id)), -1)
                if start_pos == -1:
                    valid = False
                    break

                obs_start = start_pos - t_obs
                if obs_start < 0 or start_pos + t_pred > len(frames):
                    valid = False
                    break

                window = frames[obs_start: start_pos + t_pred]
                if len(window) != t_obs + t_pred:
                    valid = False
                    break

                traj = np.array(
                    [pos_lookup.get((int(run_id), int(vid), int(f)),
                                    np.array([np.nan, np.nan], dtype=np.float32))
                     for f in window],
                    dtype=np.float32,
                )
                if np.any(np.isnan(traj)):
                    valid = False
                    break

                agent_trajs.append(traj)

            if valid and len(agent_trajs) >= 2:
                scenes.append(np.stack(agent_trajs, axis=0))   # (n, T, 2)

    rng.shuffle(scenes)
    print(f"  [DATA] Extracted {len(scenes)} training scenes for direction {direction}")
    return scenes


def compute_disp_stats(
    scenes: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and std of per-frame displacements across all training scenes.

    Each scene is (n_agents, T, 2).  We collect all consecutive-frame Δx/Δy
    values and return their mean and std as (2,) arrays.  All inputs to the LSTM
    and all regression targets are divided by disp_std (and centred by
    disp_mean) so the model sees O(1) values instead of O(speed × T) values.
    This is the single most important fix for vehicle-scale data where raw
    coordinates span hundreds of metres.
    """
    all_disp: List[np.ndarray] = []
    for scene in scenes:                         # (n, T, 2)
        disp = scene[:, 1:, :] - scene[:, :-1, :]   # (n, T-1, 2)
        all_disp.append(disp.reshape(-1, 2))
    arr  = np.concatenate(all_disp, axis=0)      # (N_total, 2)
    mean = arr.mean(axis=0).astype(np.float32)
    std  = arr.std(axis=0).clip(min=1e-3).astype(np.float32)
    return mean, std


# ============================================================
# Training loop
# ============================================================

def _run_batch(
    model: SocialLSTM,
    batch: torch.Tensor,          # (B, n, T_OBS+T_PRED, 2)
    t_obs: int,
    t_pred: int,
    disp_mean: torch.Tensor,      # (2,)  — broadcast over B, n
    disp_std:  torch.Tensor,      # (2,)
) -> torch.Tensor:
    """
    Forward pass for one batch. Returns scalar NLL loss.

    Inputs to the LSTM are per-frame displacements (Δx, Δy) normalised by
    disp_mean/disp_std so the network sees O(1) values regardless of vehicle
    speed or coordinate scale.  Regression targets are the same normalised
    displacements, so the bivariate Gaussian operates in a well-conditioned
    space and σ→0 collapse is far less likely.
    """
    B, n = batch.shape[0], batch.shape[1]

    # All consecutive-frame displacements, normalised: (B, n, T_OBS+T_PRED-1, 2)
    all_disp   = batch[:, :, 1:, :] - batch[:, :, :-1, :]
    norm_disp  = (all_disp - disp_mean) / disp_std

    obs_disp   = norm_disp[:, :, :t_obs - 1, :]   # (B, n, T_OBS-1, 2)
    pred_disp  = norm_disp[:, :, t_obs - 1:, :]   # (B, n, T_PRED,  2)

    hidden = model.init_hidden(B, n)
    zero   = torch.zeros(B, n, 2, device=batch.device)

    # Encode observation: zero-displacement seed then T_OBS-1 measured steps
    _, hidden = model.step(zero, hidden, social_radius=SOCIAL_RADIUS_M)
    for t in range(obs_disp.shape[2]):
        _, hidden = model.step(obs_disp[:, :, t, :], hidden, social_radius=SOCIAL_RADIUS_M)

    # Predict with teacher forcing on normalised displacements
    total_nll = torch.tensor(0.0, device=batch.device)
    for t in range(t_pred):
        inp_t = zero if t == 0 else pred_disp[:, :, t - 1, :]
        params, hidden = model.step(inp_t, hidden, social_radius=SOCIAL_RADIUS_M)
        target_t = pred_disp[:, :, t, :].reshape(B * n, 2)
        total_nll = total_nll + bivariate_nll(params.reshape(B * n, 5), target_t)

    return total_nll / t_pred


def train_social_lstm(
    model: SocialLSTM,
    scenes: List[np.ndarray],
    disp_mean: np.ndarray,
    disp_std:  np.ndarray,
    val_scenes: Optional[List[np.ndarray]] = None,
    n_epochs: int = N_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    clip_grad: float = CLIP_GRAD,
    patience: int = PATIENCE,
    t_obs: int = T_OBS,
    t_pred: int = T_PRED,
    batch_size: int = BATCH_SIZE,
) -> Dict[str, Any]:
    """Train Social LSTM with batched teacher forcing and early stopping."""
    model.to(DEVICE)
    model.train()
    dm = torch.tensor(disp_mean, dtype=torch.float32, device=DEVICE)
    ds = torch.tensor(disp_std,  dtype=torch.float32, device=DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=patience // 2, factor=0.5, min_lr=1e-5
    )

    best_val_loss = float("inf")
    best_state    = None
    best_epoch    = 0
    no_improve    = 0
    early_stopped = False
    stop_epoch    = n_epochs
    history_epochs: List[int] = []
    history_train: List[float] = []
    history_val: List[float] = []

    # Group scenes by n_agents once — reused every epoch
    scene_groups: Dict[int, List[np.ndarray]] = defaultdict(list)
    for s in scenes:
        scene_groups[s.shape[0]].append(s)
    n_agent_counts = sorted(scene_groups.keys())
    print(f"  Batch size={batch_size}  agent-count groups: "
          f"{[f'{k}ag×{len(v)}sc' for k, v in scene_groups.items()]}", flush=True)

    _train_t0 = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        _epoch_t0 = time.perf_counter()
        model.train()
        epoch_loss  = 0.0
        epoch_steps = 0

        for n_agents in n_agent_counts:
            group = scene_groups[n_agents]
            random.shuffle(group)
            for i in range(0, len(group), batch_size):
                batch_list = group[i: i + batch_size]
                batch = torch.tensor(
                    np.stack(batch_list), dtype=torch.float32, device=DEVICE
                )  # (B, n, T_OBS+T_PRED, 2)

                optimizer.zero_grad()
                loss = _run_batch(model, batch, t_obs, t_pred, dm, ds)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()

                epoch_loss  += loss.item()
                epoch_steps += 1

        avg_train = epoch_loss / max(epoch_steps, 1)

        # ── Validation ────────────────────────────────────────────────
        avg_val = _eval_loss(model, val_scenes or scenes[-50:], t_obs, t_pred, dm, ds, batch_size)
        scheduler.step(avg_val)
        history_epochs.append(epoch)
        history_train.append(avg_train)
        history_val.append(avg_val)

        epoch_s          = time.perf_counter() - _epoch_t0
        total_s          = time.perf_counter() - _train_t0
        eta_s            = (n_epochs - epoch) * epoch_s
        print(
            f"  Epoch {epoch:3d}/{n_epochs}  "
            f"train_nll={avg_train:.4f}  val_nll={avg_val:.4f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"epoch={epoch_s:.0f}s  elapsed={total_s:.0f}s  ETA={eta_s/60:.0f}min",
            flush=True,
        )

        if avg_val < best_val_loss - 1e-5:
            best_val_loss = avg_val
            best_epoch    = epoch
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                early_stopped = True
                stop_epoch    = epoch
                print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break
        stop_epoch = epoch

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    print(f"  Training done. Best val NLL = {best_val_loss:.4f}")

    return {
        "epochs": history_epochs,
        "train": history_train,
        "val_epochs": history_epochs,
        "val": history_val,
        "best_val": best_val_loss,
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "stop_epoch": stop_epoch,
    }


@torch.no_grad()
def _eval_loss(
    model: SocialLSTM,
    scenes: List[np.ndarray],
    t_obs: int,
    t_pred: int,
    disp_mean: torch.Tensor,
    disp_std:  torch.Tensor,
    batch_size: int = BATCH_SIZE,
) -> float:
    model.eval()
    total, steps = 0.0, 0

    groups: Dict[int, List[np.ndarray]] = defaultdict(list)
    for s in scenes:
        groups[s.shape[0]].append(s)

    for n_agents, group in groups.items():
        for i in range(0, len(group), batch_size):
            batch = torch.tensor(
                np.stack(group[i: i + batch_size]), dtype=torch.float32, device=DEVICE
            )
            total += _run_batch(model, batch, t_obs, t_pred, disp_mean, disp_std).item()
            steps += 1

    model.train()
    return total / max(steps, 1)


# ============================================================
# Inference: predict a multi-agent scene
# ============================================================

@torch.no_grad()
def predict_scene(
    model: SocialLSTM,
    obs_xy: np.ndarray,        # (n_agents, T_OBS, 2) absolute metric positions
    t_pred: int,
    disp_mean: np.ndarray,     # (2,)
    disp_std:  np.ndarray,     # (2,)
) -> np.ndarray:
    """
    Autoregressively predict future positions for all agents.

    The LSTM operates on normalised per-frame displacements.  Predicted
    displacements are de-normalised and accumulated into absolute positions.

    Returns
    -------
    pred_xy : (n_agents, t_pred, 2) absolute metric positions (mean of Gaussian)
    """
    model.eval()
    n_agents = obs_xy.shape[0]

    dm = torch.tensor(disp_mean, dtype=torch.float32, device=DEVICE)
    ds = torch.tensor(disp_std,  dtype=torch.float32, device=DEVICE)

    obs_t = torch.tensor(obs_xy[np.newaxis], dtype=torch.float32, device=DEVICE)  # (1, n, T_OBS, 2)
    obs_disp      = obs_t[:, :, 1:, :] - obs_t[:, :, :-1, :]   # (1, n, T_OBS-1, 2)
    norm_obs_disp = (obs_disp - dm) / ds

    hidden = model.init_hidden(1, n_agents)
    zero   = torch.zeros(1, n_agents, 2, device=DEVICE)

    # Encode observation: zero seed then T_OBS-1 measured displacements
    _, hidden = model.step(zero, hidden, social_radius=SOCIAL_RADIUS_M)
    for t in range(norm_obs_disp.shape[2]):
        _, hidden = model.step(norm_obs_disp[:, :, t, :], hidden, social_radius=SOCIAL_RADIUS_M)

    # Autoregressive prediction — accumulate absolute positions
    pred_steps: List[torch.Tensor] = []
    cur_pos_abs    = obs_t[:, :, -1, :]   # (1, n, 2) last observed position
    cur_disp_norm  = zero                  # start with zero displacement

    for _ in range(t_pred):
        params, hidden = model.step(cur_disp_norm, hidden, social_radius=SOCIAL_RADIUS_M)
        pred_disp_norm = params[:, :, 0:2]                        # (1, n, 2) mean
        pred_disp_abs  = pred_disp_norm * ds + dm                 # de-normalise
        cur_pos_abs    = cur_pos_abs + pred_disp_abs
        pred_steps.append(cur_pos_abs)
        cur_disp_norm  = pred_disp_norm                           # autoregressive

    pred_abs = torch.stack(pred_steps, dim=2).squeeze(0).cpu().numpy()  # (n, t_pred, 2)
    return pred_abs


# ============================================================
# Continuous-space metrics
# ============================================================

def ade(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    """Average Displacement Error (m) over all agents and time steps."""
    return float(np.mean(np.linalg.norm(pred_xy - gt_xy, axis=-1)))


def fde(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    """Final Displacement Error (m) — error at the last predicted step."""
    return float(np.mean(np.linalg.norm(pred_xy[:, -1, :] - gt_xy[:, -1, :], axis=-1)))


def speed_from_xy(xy: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
    """(n, T-1) speed in m/s from (n, T, 2) position array."""
    dt = float(DT if dt is None else dt)
    return np.linalg.norm(np.diff(xy, axis=1) / dt, axis=-1)


def accel_from_xy(xy: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
    """(n, T-2) acceleration magnitude in m/s² from (n, T, 2) positions."""
    dt = float(DT if dt is None else dt)
    v   = np.diff(xy, axis=1) / dt          # (n, T-1, 2) velocity
    return np.linalg.norm(np.diff(v, axis=1) / dt, axis=-1)  # (n, T-2)


def speed_error(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    sp = speed_from_xy(pred_xy)
    sg = speed_from_xy(gt_xy)
    n  = min(sp.shape[1], sg.shape[1])
    return float(np.mean(np.abs(sp[:, :n] - sg[:, :n])))


def accel_error(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    ap = accel_from_xy(pred_xy)
    ag = accel_from_xy(gt_xy)
    n  = min(ap.shape[1], ag.shape[1])
    if n == 0:
        return float("nan")
    return float(np.mean(np.abs(ap[:, :n] - ag[:, :n])))


# ============================================================
# Past-trajectory lookup for scenarios
# ============================================================

def build_past_lookup(
    df: pd.DataFrame,
    t_obs: int = T_OBS,
) -> Dict[Tuple[int, int, int], np.ndarray]:
    """
    Build lookup: (run_id, object_ID, anchor_frame_ID) →
                  (t_obs, 2) float32 array of past x-y positions.
    If fewer than t_obs frames are available, pad by repeating the earliest frame.
    """
    df = df.sort_values(["run_id", "object_ID", "frame_ID"]).reset_index(drop=True)
    lookup: Dict[Tuple[int, int, int], np.ndarray] = {}

    for (run_id, vid), grp in df.groupby(["run_id", "object_ID"]):
        frames = grp["frame_ID"].to_numpy(dtype=int)
        xs     = grp["x"].to_numpy(dtype=np.float32)
        ys     = grp["y"].to_numpy(dtype=np.float32)

        for i, fid in enumerate(frames):
            start     = max(0, i - t_obs)
            window_xy = np.stack([xs[start: i + 1], ys[start: i + 1]], axis=1)
            # Pad at front if shorter than t_obs
            if len(window_xy) < t_obs:
                pad = np.repeat(window_xy[:1], t_obs - len(window_xy), axis=0)
                window_xy = np.concatenate([pad, window_xy], axis=0)
            lookup[(int(run_id), int(vid), int(fid))] = window_xy[-t_obs:]

    return lookup


# ============================================================
# Per-direction evaluation pipeline
# ============================================================

def run_direction(
    direction: str,
    df_tracks: pd.DataFrame,
    model: SocialLSTM,
    voronoi_lookup: VoronoiLookup,
    centroids: np.ndarray,
    scenarios_eval: List[Dict[str, Any]],
    out_dir: Path,
    disp_mean: np.ndarray,
    disp_std:  np.ndarray,
    t_obs: int = T_OBS,
    t_pred: int = T_PRED,
) -> Dict[str, Any]:
    """
    Evaluate the trained Social LSTM on the eval scenarios for one direction.

    Returns a dict of aggregate metrics.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  [EVAL] Direction {direction}: {len(scenarios_eval)} scenarios")

    _eval_t0 = time.perf_counter()
    past_lookup = build_past_lookup(df_tracks, t_obs=t_obs)

    # Per-scenario accumulators
    speed_err_list, accel_err_list = [], []
    rollouts: List[Dict[str, Any]] = []

    # For cell-based single-agent metrics
    gen_cell_seqs: List[List[int]] = []
    ref_cell_seqs: List[List[int]] = []

    # For multi-agent cell metrics
    group_metric_list: List[Dict[str, float]] = []

    for scen in scenarios_eval:
        run_id    = int(scen["run_id"])
        frame_id  = int(scen["frame_id"])
        vids      = [int(v) for v in scen["vehicle_ids"]]
        real_fut  = scen["real_future_cells"]    # list of list[int]
        gt_xy_start = np.array(scen["positions_xy"], dtype=np.float32)  # (n, 2)

        n_agents = len(vids)

        # ── Build observed x-y history for each agent ─────────────────
        obs_xy = np.zeros((n_agents, t_obs, 2), dtype=np.float32)
        for i, vid in enumerate(vids):
            key = (run_id, vid, frame_id)
            if key in past_lookup:
                obs_xy[i] = past_lookup[key]
            else:
                # Fallback: use start position repeated
                obs_xy[i] = gt_xy_start[i][np.newaxis, :].repeat(t_obs, axis=0)

        # ── Build ground-truth future x-y from tracks ─────────────────
        gt_xy_fut = np.zeros((n_agents, t_pred, 2), dtype=np.float32)
        df_scen   = df_tracks[
            (df_tracks["run_id"] == run_id) &
            (df_tracks["object_ID"].isin(vids)) &
            (df_tracks["frame_ID"] > frame_id) &
            (df_tracks["frame_ID"] <= frame_id + t_pred)
        ].copy()

        gt_valid = True
        for i, vid in enumerate(vids):
            agent_df = df_scen[df_scen["object_ID"] == vid].sort_values("frame_ID")
            if len(agent_df) < t_pred:
                # Pad with last available position
                n_avail = len(agent_df)
                if n_avail == 0:
                    gt_valid = False
                    break
                xy_avail = agent_df[["x", "y"]].to_numpy(dtype=np.float32)
                gt_xy_fut[i, :n_avail, :] = xy_avail[:t_pred]
                gt_xy_fut[i, n_avail:, :] = xy_avail[-1]
            else:
                gt_xy_fut[i] = agent_df[["x", "y"]].to_numpy(
                    dtype=np.float32
                )[:t_pred]

        if not gt_valid:
            continue

        # ── Predict ────────────────────────────────────────────────────
        try:
            pred_xy = predict_scene(model, obs_xy, t_pred, disp_mean, disp_std)  # (n, T, 2)
        except Exception as exc:
            print(f"    [WARN] predict_scene failed for scenario run={run_id} "
                  f"frame={frame_id}: {exc}")
            continue

        # ── Continuous diagnostics (speed / accel; ADE/FDE not reported) ─
        speed_err_list.append(speed_error(pred_xy, gt_xy_fut))
        accel_err_list.append(accel_error(pred_xy, gt_xy_fut))

        # ── Project to Voronoi cells ───────────────────────────────────
        pred_cell_seqs: List[List[int]] = [
            voronoi_lookup.map_trajectory(pred_xy[i]) for i in range(n_agents)
        ]
        ref_cell_seqs_scen = truncate_cell_trajectory_group(
            [[int(c) for c in seq] for seq in real_fut],
            BENCHMARK_EVAL_HORIZON,
        )

        # Single-agent contribution (ego = agent 0)
        gen_cell_seqs.append(pred_cell_seqs[0])
        if ref_cell_seqs_scen:
            ref_cell_seqs.append(ref_cell_seqs_scen[0])

        # Multi-agent group metrics
        if len(pred_cell_seqs) >= 2:
            gm = compute_group_interaction_metrics(pred_cell_seqs, centroids)
            group_metric_list.append(gm)

        rollouts.append({
            "run_id":                  run_id,
            "frame_id":                frame_id,
            "direction":               direction,
            "vehicle_ids":             vids,
            "real_future_cells":       ref_cell_seqs_scen,
            "generated_cells":         pred_cell_seqs,
            "pred_xy":                 pred_xy.tolist(),
            "gt_xy":                   gt_xy_fut.tolist(),
        })

    # ── Aggregate continuous metrics ───────────────────────────────────────
    cont_metrics: Dict[str, float] = {
        "speed_error": float(np.mean(speed_err_list))  if speed_err_list else float("nan"),
        "accel_error": float(np.nanmean(accel_err_list)) if accel_err_list else float("nan"),
        "n_scenarios": len(rollouts),
    }

    # ── Aggregate cell-based metrics ───────────────────────────────────────
    jsd_val  = compute_jsd(gen_cell_seqs, ref_cell_seqs) if gen_cell_seqs else float("nan")
    bleu_scores = [
        max(bleu_score(g, r) for r in ref_cell_seqs)
        for g in gen_cell_seqs if g
    ] if gen_cell_seqs else []

    cell_metrics: Dict[str, float] = {
        "eval_horizon_steps": BENCHMARK_EVAL_HORIZON,
        "JSD":              jsd_val,
        "BLEU_2":           float(np.mean(bleu_scores)) if bleu_scores else float("nan"),
        "conflict_rate":    float(np.mean([m["conflict_rate"]    for m in group_metric_list])) if group_metric_list else float("nan"),
        "mean_nn_distance": float(np.mean([m["mean_nn_distance"] for m in group_metric_list])) if group_metric_list else float("nan"),
        "p10_nn_distance":  float(np.mean([m["p10_nn_distance"]  for m in group_metric_list])) if group_metric_list else float("nan"),
        "avg_same_cell_conflicts": float(np.mean([m["avg_same_cell_conflicts"] for m in group_metric_list])) if group_metric_list else float("nan"),
        "n_scenarios":      len(rollouts),
        "wall_time_seconds": time.perf_counter() - _eval_t0,
    }

    dim_lookup = load_vehicle_dimension_lookup(_ROOT / "Data" / "Final_Lebanon_Data.csv")
    spatial = aggregate_rollout_spatial_metrics(rollouts, dim_lookup)
    cell_metrics.update(spatial)
    cont_metrics.update(spatial)

    try:
        traj_path = TRAJ_JSON.get(direction) if isinstance(TRAJ_JSON, dict) else None
        if traj_path is not None and Path(traj_path).exists() and load_trajectories is not None:
            train_trajs = load_trajectories(Path(traj_path))
            tcounts = build_transition_counts(train_trajs)
            secondary = aggregate_rollout_secondary_metrics(
                rollouts, centroids, tcounts,
            )
            cell_metrics.update(secondary)
            cont_metrics.update(secondary)
    except Exception as exc:
        print(f"  [WARN] secondary feasibility metrics skipped: {exc}")

    # ── Print summary ──────────────────────────────────────────────────────
    print(f"\n  ── Direction {direction} results ────────────────────────")
    print(f"  Cell-based:  conflict_rate={cell_metrics['conflict_rate']:.4f}  "
          f"mean_NN={cell_metrics['mean_nn_distance']:.2f} m  "
          f"P10_NN={cell_metrics['p10_nn_distance']:.2f} m  "
          f"same_cell={cell_metrics['avg_same_cell_conflicts']:.4f}  "
          f"BLEU-2={cell_metrics['BLEU_2']:.4f}")
    if "unsupported_transition_rate" in cell_metrics:
        print(
            f"  Secondary:   R_unsup={cell_metrics.get('unsupported_transition_rate', float('nan')):.4f}  "
            f"NLL_trans={cell_metrics.get('transition_nll', float('nan')):.4f}"
        )

    # ── Save outputs ───────────────────────────────────────────────────────
    with open(out_dir / "metrics_continuous.json", "w") as f:
        json.dump(cont_metrics, f, indent=2)

    with open(out_dir / "metrics_cell.json", "w") as f:
        json.dump(cell_metrics, f, indent=2)

    with open(out_dir / f"rollouts_direction{direction}.json", "w") as f:
        json.dump(rollouts, f, indent=2)

    return {**cont_metrics, **cell_metrics}


# ============================================================
# Training convergence plot
# ============================================================

def _save_training_convergence_figure(
    histories: Dict[str, Dict[str, Any]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Write train/val NLL curves plus JSON history for Social LSTM."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    directions = [d for d in ("A", "B") if d in histories] or sorted(histories.keys())
    fig, axes = plt.subplots(1, len(directions), figsize=(5.5 * len(directions), 4.2), squeeze=False)
    colors = {"train": "#2563eb", "val": "#dc2626", "best": "#16a34a"}

    for col, direction in enumerate(directions):
        ax = axes[0, col]
        h = histories[direction]
        epochs = h["epochs"]
        val_epochs = h.get("val_epochs", epochs)
        best_epoch = h.get("best_epoch")
        best_val = h.get("best_val")
        stop_note = "early stop" if h.get("early_stopped") else f"cap @ {h.get('stop_epoch', epochs[-1] if epochs else 0)}"

        ax.plot(epochs, h["train"], color=colors["train"], lw=1.8, label="Train NLL")
        ax.plot(val_epochs, h["val"], color=colors["val"], lw=1.8, label="Val NLL")
        if best_epoch is not None and best_val is not None:
            ax.scatter([best_epoch], [best_val], color=colors["best"], s=70, zorder=5,
                       label=f"Best val (ep {best_epoch})")
            ax.axvline(best_epoch, color=colors["best"], ls="--", lw=0.9, alpha=0.5)
        ax.set_title(f"Direction {direction}  ({stop_note})")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=8, integer=True))
        if best_val is not None:
            ax.text(0.03, 0.97, f"Best val = {best_val:.4f}", transform=ax.transAxes,
                    va="top", ha="left", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#ccc", alpha=0.9))
        if col == 0:
            ax.set_ylabel("Negative log-likelihood (lower is better)")
        ax.legend(loc="best", framealpha=0.95, fontsize=9)

    fig.suptitle("Social LSTM training convergence", fontsize=13, y=1.02)
    fig.tight_layout()
    png_path = out_dir / "training_convergence.png"
    pdf_path = out_dir / "training_convergence.pdf"
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


# ============================================================
# Main entry point
# ============================================================

def main(fast: bool = False, gpu: int | None = None, directions: list[str] | None = None, force_cpu: bool = False) -> None:
    global N_EPOCHS, PATIENCE, MAX_TRAIN_SCENES, HIDDEN_DIM, GRID_SIZE, RUN_LABEL, OUTPUT_DIR, DEVICE, DIRECTIONS

    if force_cpu:
        DEVICE = torch.device("cpu")
        n_threads = os.cpu_count() or 1
        torch.set_num_threads(n_threads)
    elif gpu is not None:
        DEVICE = torch.device(f"cuda:{gpu}")

    if directions is not None:
        DIRECTIONS = directions

    if fast:
        N_EPOCHS         = 30
        PATIENCE         = 5
        MAX_TRAIN_SCENES = 500
        HIDDEN_DIM       = 64
        GRID_SIZE        = 4
        RUN_LABEL        = "social_lstm_fast"
        OUTPUT_DIR       = OUTPUT_ROOT / "benchmarks" / RUN_LABEL

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / "run_log.txt"
    tee = _Tee(log_path)

    print("=" * 70)
    print("Social LSTM Benchmark  (Alahi et al., CVPR 2016)"
          + ("  [--fast mode]" if fast else ""))
    print("=" * 70)
    print(f"Device          : {DEVICE}" + (f"  ({torch.get_num_threads()} threads)" if DEVICE.type == "cpu" else ""))
    print(f"Directions      : {', '.join(DIRECTIONS)}")
    print(f"T_OBS / T_PRED  : {T_OBS} / {T_PRED} frames")
    print(f"N_EPOCHS        : {N_EPOCHS}  PATIENCE={PATIENCE}  "
          f"MAX_TRAIN_SCENES={MAX_TRAIN_SCENES}")
    print(f"HIDDEN_DIM      : {HIDDEN_DIM}  GRID_SIZE={GRID_SIZE}  BATCH_SIZE={BATCH_SIZE}")
    print(f"Output          : {OUTPUT_DIR}")

    # ── Load raw tracks ────────────────────────────────────────────────────
    if not RAW_TRACKS_PATH.exists():
        raise FileNotFoundError(
            f"tracks_with_cells.csv not found at {RAW_TRACKS_PATH}.\n"
            "Run build_tracks_with_cells.py first."
        )
    print(f"\n[LOAD] {RAW_TRACKS_PATH}")
    df_all = load_tracks_dataframe(RAW_TRACKS_PATH)
    print(f"       {len(df_all):,} rows loaded")

    summary: Dict[str, Any] = {"directions": {}}
    train_histories: Dict[str, Dict[str, Any]] = {}

    for direction in DIRECTIONS:
        print(f"\n{'='*70}")
        print(f"DIRECTION  {direction}")
        print(f"{'='*70}")

        dir_out = OUTPUT_DIR / f"direction_{direction}"
        dir_out.mkdir(parents=True, exist_ok=True)
        t_dir = time.perf_counter()

        # ── Load Voronoi ───────────────────────────────────────────────
        centroids, polygons, _ = load_voronoi(VORONOI_JSON[direction])
        v_lookup = VoronoiLookup(polygons, centroids)

        # ── Extract scenarios (same pool as IA-KHTM) ──────────────────
        print(f"\n[SCENARIOS] Building scenario pool for direction {direction}...")
        t0 = time.perf_counter()
        all_scenarios = build_real_interaction_scenarios(df_all, direction)
        print(f"[SCENARIOS] {len(all_scenarios)} total  ({time.perf_counter() - t0:.1f}s)")

        train_scen, eval_scen, _ = split_ia_scenarios_train_eval(
            all_scenarios,
            direction=direction,
            log_prefix="SCENARIOS",
        )
        print(f"[SCENARIOS] train={len(train_scen)}  eval={len(eval_scen)}")

        # ── Extract training scenes from raw tracks ────────────────────
        print(f"\n[TRAIN DATA] Extracting training scenes...")
        df_dir = df_all[df_all["direction"] == direction].copy()
        train_scenes = extract_training_scenes(
            df_dir, direction, t_obs=T_OBS, t_pred=T_PRED, social_radius=SOCIAL_RADIUS_M,
        )

        # Use last 10% as validation
        n_val     = max(1, len(train_scenes) // 10)
        val_scenes = train_scenes[-n_val:]
        tr_scenes  = train_scenes[:-n_val]
        print(f"  train_scenes={len(tr_scenes)}  val_scenes={len(val_scenes)}")

        # Displacement normalisation stats (computed from training split only)
        disp_mean, disp_std = compute_disp_stats(tr_scenes)
        print(f"  disp_mean={disp_mean}  disp_std={disp_std}")
        stats_path = dir_out / "disp_stats.json"
        with open(stats_path, "w") as _f:
            json.dump({"disp_mean": disp_mean.tolist(), "disp_std": disp_std.tolist()}, _f, indent=2)
        print(f"  Displacement stats saved → {stats_path}")

        # ── Instantiate and train model ────────────────────────────────
        print(f"\n[TRAIN] Training Social LSTM for direction {direction}...")
        model = SocialLSTM(
            embedding_dim=EMBEDDING_DIM,
            hidden_dim=HIDDEN_DIM,
            grid_size=GRID_SIZE,
        ).to(DEVICE)
        if hasattr(torch, "compile") and DEVICE.type == "cuda":
            if sys.platform == "win32":
                try:
                    model = torch.compile(model, backend="aot_eager")
                    print("  torch.compile enabled (aot_eager backend — Windows fallback)")
                except Exception as e:
                    print(f"  torch.compile skipped ({e})")
            else:
                model = torch.compile(model)
                print("  torch.compile enabled (inductor backend)")

        t_train = time.perf_counter()
        train_histories[direction] = train_social_lstm(
            model, tr_scenes, disp_mean, disp_std, val_scenes,
            n_epochs=N_EPOCHS,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            clip_grad=CLIP_GRAD,
            patience=PATIENCE,
            t_obs=T_OBS,
            t_pred=T_PRED,
        )
        print(f"  Training time: {time.perf_counter() - t_train:.1f} s")

        # Save model weights
        model_path = dir_out / "model.pt"
        torch.save(model.state_dict(), model_path)
        print(f"  Model saved → {model_path}")

        # ── Evaluate on eval scenarios ─────────────────────────────────
        metrics = run_direction(
            direction=direction,
            df_tracks=df_all,
            model=model,
            voronoi_lookup=v_lookup,
            centroids=centroids,
            scenarios_eval=eval_scen,
            out_dir=dir_out,
            disp_mean=disp_mean,
            disp_std=disp_std,
            t_obs=T_OBS,
            t_pred=T_PRED,
        )
        metrics["wall_time_seconds"] = time.perf_counter() - t_dir
        cell_path = dir_out / "metrics_cell.json"
        with open(cell_path, encoding="utf-8") as f:
            cell = json.load(f)
        cell["wall_time_seconds"] = metrics["wall_time_seconds"]
        with open(cell_path, "w", encoding="utf-8") as f:
            json.dump(cell, f, indent=2)

        summary["directions"][direction] = metrics

    # ── Final summary ──────────────────────────────────────────────────────
    summary_dir = OUTPUT_DIR / "final_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    for d, m in summary["directions"].items():
        print(f"  Direction {d}")
        print(f"    conflict_rate={m.get('conflict_rate', float('nan')):.4f}   "
              f"mean_NN={m.get('mean_nn_distance', float('nan')):.2f} m   "
              f"P10_NN={m.get('p10_nn_distance', float('nan')):.2f} m   "
              f"same_cell={m.get('avg_same_cell_conflicts', float('nan')):.4f}")
        print(f"    BLEU-2={m.get('BLEU_2', float('nan')):.4f}   "
              f"R_unsup={m.get('unsupported_transition_rate', float('nan')):.4f}   "
              f"NLL_trans={m.get('transition_nll', float('nan')):.4f}")

    if train_histories:
        png_path, pdf_path = _save_training_convergence_figure(train_histories, OUTPUT_DIR)
        print(f"\n[PLOT] Training convergence → {png_path}")
        print(f"[PLOT] Training convergence → {pdf_path}")

    print(f"\n[DONE] Results saved to {OUTPUT_DIR}")
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Social LSTM benchmark")
    parser.add_argument(
        "--fast", action="store_true",
        help="Quick run: fewer scenes, epochs, and smaller model "
             "(N_EPOCHS=30, PATIENCE=5, MAX_TRAIN_SCENES=500, "
             "HIDDEN_DIM=64, GRID_SIZE=4)",
    )
    parser.add_argument(
        "--gpu", type=int, default=None, metavar="ID",
        help="CUDA device index to use (e.g. 0 or 1). "
             "Defaults to cuda:0 if a GPU is available, otherwise CPU.",
    )
    parser.add_argument(
        "--direction", choices=["A", "B", "both"], default="both",
        help="Which traffic direction to run: A, B, or both (default: both).",
    )
    parser.add_argument(
        "--cpu", action="store_true",
        help="Force CPU execution using all available cores (ignores --gpu).",
    )
    args = parser.parse_args()
    dirs = ["A", "B"] if args.direction == "both" else [args.direction]
    main(fast=args.fast, gpu=args.gpu, directions=dirs, force_cpu=args.cpu)
