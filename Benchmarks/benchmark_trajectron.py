"""
benchmark_trajectron.py
=======================
Uses the full multi-agent scenario pool (``SCENARIO_TOTAL_TO_USE = None`` in khtm_model).
Trajectron++ — GPU-optimised benchmark (Salzmann et al., ECCV 2020).

Training
--------
  • True mini-batch training: scenes grouped by agent count, stacked (B, n, T, 2)
  • Vectorised InfoVAE loss over all |Z|=25 latent classes
  • Parallel decode over latent classes via batched GRU passes
  • Batched scene-graph encoding (cdist + tensor rel-vel; no .item() GPU syncs)
  • Mixed precision (AMP) on CUDA, torch.compile when available
  • cudnn.benchmark + high matmul precision; validation every VAL_EVERY epochs

Outputs
-------
  khtm_outputs/benchmarks/trajectron/direction_{A,B}/
  khtm_outputs/benchmarks/trajectron/
    run_log.txt
    training_convergence.png / .pdf
    training_history.json

Usage
-----
  python Benchmarks/benchmark_trajectron.py
  python Benchmarks/benchmark_trajectron.py --fast
  python Benchmarks/benchmark_trajectron.py --direction A --gpu 0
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
    import torch.nn.functional as F
    import torch.optim as optim
except ImportError:
    raise ImportError("PyTorch required: pip install torch")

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
compute_group_interaction_metrics = _khtm.compute_group_interaction_metrics
truncate_cell_trajectory_group    = _khtm.truncate_cell_trajectory_group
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
RUN_LABEL   = "trajectron"
OUTPUT_DIR  = OUTPUT_ROOT / "benchmarks" / RUN_LABEL
DIRECTIONS  = ["A", "B"]

# Training windows (frames at ~10 Hz)
T_OBS  = 20   # observation history  (~2 s)
T_PRED = BENCHMARK_EVAL_HORIZON  # 60 steps — shared benchmark evaluation horizon
DT     = 0.1  # seconds per frame (10 Hz)

# Scene graph
EDGE_RADIUS_M = SCENARIO_RADIUS_M   # 20 m

# Model hyper-parameters (matching the paper's base variant)
NODE_ENC_DIM   = 32     # node encoder hidden size
EDGE_ENC_DIM   = 8      # edge encoder hidden / embed dim
ATT_DIM        = 8      # attention embedding = edge_enc_dim
CONTEXT_DIM    = NODE_ENC_DIM + ATT_DIM   # 40
FUTURE_ENC_DIM = 32     # bi-LSTM gives 2×16 = 32 total
Z_DIM          = 25     # categorical latent size |Z|
GRU_DIM        = 128    # GRU decoder hidden size

# InfoVAE loss weights
BETA_KL   = 1.0
ALPHA_MI  = 1.0

# Training
N_EPOCHS         = 500
LR               = 1e-4
WEIGHT_DECAY     = 1e-4
CLIP_GRAD        = 1.0
PATIENCE         = 15
MAX_TRAIN_SCENES = 3000
BATCH_SIZE       = 64
VAL_EVERY        = 2      # validate every N epochs (batched)
USE_AMP          = True   # mixed precision on CUDA

# Best-of-N samples for evaluation
N_SAMPLES = 20

# Device — overridden by --gpu flag
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
# Trajectron++ model components
# ============================================================

class NodeEncoder(nn.Module):
    """
    Per-node encoder: linear embedding (2→32, tanh) then LSTM over velocity history.
    """

    def __init__(self, input_dim: int = 2, embed_dim: int = NODE_ENC_DIM,
                 hidden_dim: int = NODE_ENC_DIM):
        super().__init__()
        self.embed  = nn.Sequential(nn.Linear(input_dim, embed_dim), nn.Tanh())
        self.lstm   = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, vel_seq: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        vel_seq : (B, T, 2) velocity sequence (finite differences of positions)

        Returns
        -------
        h_node : (B, hidden_dim)  last hidden state
        """
        B, T, _ = vel_seq.shape
        embedded = self.embed(vel_seq.reshape(B * T, 2)).reshape(B, T, -1)
        _, (h, _) = self.lstm(embedded)
        return h.squeeze(0)   # (B, hidden_dim)


class EdgeEncoder(nn.Module):
    """
    Shared-weight edge encoder: linear embedding (2→8, tanh) then LSTM over
    relative velocity sequence (vel_i − vel_j) for directed edge i→j.
    """

    def __init__(self, input_dim: int = 2, embed_dim: int = EDGE_ENC_DIM,
                 hidden_dim: int = EDGE_ENC_DIM):
        super().__init__()
        self.embed  = nn.Sequential(nn.Linear(input_dim, embed_dim), nn.Tanh())
        self.lstm   = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, rel_vel_seq: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        rel_vel_seq : (E, T, 2) relative velocity sequences for E edges

        Returns
        -------
        h_edge : (E, hidden_dim) last hidden state
        """
        E, T, _ = rel_vel_seq.shape
        embedded = self.embed(rel_vel_seq.reshape(E * T, 2)).reshape(E, T, -1)
        _, (h, _) = self.lstm(embedded)
        return h.squeeze(0)   # (E, hidden_dim)


class AdditiveAttention(nn.Module):
    """
    Additive (Bahdanau-style) attention to aggregate incoming edge encodings.
    score_k = v^T tanh(W h_edge_k),  weight_k = softmax(scores), output = sum
    """

    def __init__(self, edge_dim: int = EDGE_ENC_DIM, att_dim: int = ATT_DIM):
        super().__init__()
        self.W = nn.Linear(edge_dim, att_dim, bias=False)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def forward(self, h_edges: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h_edges : (K, edge_dim) K incoming edge encodings

        Returns
        -------
        h_att : (edge_dim,)
        """
        scores  = self.v(torch.tanh(self.W(h_edges))).squeeze(-1)  # (K,)
        weights = torch.softmax(scores, dim=0)                       # (K,)
        return (weights.unsqueeze(-1) * h_edges).sum(dim=0)         # (edge_dim,)


class FutureEncoder(nn.Module):
    """
    Bi-directional LSTM over future velocity sequence.
    Input: 2-D velocity, output: 32-D concatenated forward+backward last hidden.
    """

    def __init__(self, input_dim: int = 2, hidden_dim: int = 16):
        super().__init__()
        self.embed  = nn.Sequential(nn.Linear(input_dim, NODE_ENC_DIM), nn.Tanh())
        self.bilstm = nn.LSTM(NODE_ENC_DIM, hidden_dim, batch_first=True,
                              bidirectional=True)
        self.out_dim = hidden_dim * 2   # 32

    def forward(self, vel_seq: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        vel_seq : (B, T, 2)

        Returns
        -------
        h_fut : (B, 32)
        """
        B, T, _ = vel_seq.shape
        embedded = self.embed(vel_seq.reshape(B * T, 2)).reshape(B, T, -1)
        _, (h, _) = self.bilstm(embedded)
        # h : (2, B, 16) — [forward, backward]
        return torch.cat([h[0], h[1]], dim=-1)   # (B, 32)


class TrajectronPP(nn.Module):
    """
    Trajectron++ base model (Salzmann et al., ECCV 2020).

    Components:
      - NodeEncoder      (velocity history → 32-d)
      - EdgeEncoder      (relative velocity → 8-d, shared weights)
      - AdditiveAttention
      - FutureEncoder    (bi-LSTM, 32-d)
      - CVAE with discrete categorical z (|Z|=25)
      - GRU decoder (128-d hidden, bivariate Gaussian output)
    """

    def __init__(
        self,
        node_enc_dim:   int = NODE_ENC_DIM,
        edge_enc_dim:   int = EDGE_ENC_DIM,
        context_dim:    int = CONTEXT_DIM,
        future_enc_dim: int = FUTURE_ENC_DIM,
        z_dim:          int = Z_DIM,
        gru_dim:        int = GRU_DIM,
    ):
        super().__init__()
        self.node_enc_dim   = node_enc_dim
        self.edge_enc_dim   = edge_enc_dim
        self.context_dim    = context_dim
        self.future_enc_dim = future_enc_dim
        self.z_dim          = z_dim
        self.gru_dim        = gru_dim

        # Encoders
        self.node_encoder   = NodeEncoder(2, node_enc_dim, node_enc_dim)
        self.edge_encoder   = EdgeEncoder(2, edge_enc_dim, edge_enc_dim)
        self.attention      = AdditiveAttention(edge_enc_dim, edge_enc_dim)
        self.future_encoder = FutureEncoder(2, future_enc_dim // 2)

        # CVAE heads
        # Prior  pθ(z|x): context → z_dim logits
        self.prior_net     = nn.Linear(context_dim, z_dim)
        # Posterior qφ(z|x,y): [context, h_future] → z_dim logits
        self.posterior_net = nn.Linear(context_dim + future_enc_dim, z_dim)

        # GRU decoder
        # input = concat(context[40], z_onehot[25], vel_prev[2]) = 67-dim
        self.gru_cell   = nn.GRUCell(context_dim + z_dim + 2, gru_dim)
        self.output_net = nn.Linear(gru_dim, 5)   # (μx, μy, log_σx, log_σy, ρ_raw)

    # ── Context extraction (encode a scene: positions → context vectors) ─────

    def encode_scene(
        self,
        vel_hist: torch.Tensor,   # (B, n, T_OBS, 2) or (n, T_OBS, 2)
        pos_last: torch.Tensor,   # (B, n, 2) or (n, 2)
    ) -> torch.Tensor:
        """
        Encode scene(s) for all agents.

        Returns
        -------
        context : (B, n, CONTEXT_DIM) or (n, CONTEXT_DIM) when unbatched
        """
        squeeze = vel_hist.dim() == 3
        if squeeze:
            vel_hist = vel_hist.unsqueeze(0)
            pos_last = pos_last.unsqueeze(0)

        B, n, T, _ = vel_hist.shape
        h_node = self.node_encoder(
            vel_hist.reshape(B * n, T, 2)
        ).reshape(B, n, -1)

        h_att = torch.zeros(
            B, n, self.edge_enc_dim,
            device=vel_hist.device, dtype=h_node.dtype,
        )

        if n > 1:
            dists = torch.cdist(pos_last, pos_last)
            eye = torch.eye(n, device=vel_hist.device, dtype=torch.bool).unsqueeze(0)
            adj = (dists <= EDGE_RADIUS_M) & (~eye)
            rel_vel = vel_hist.unsqueeze(2) - vel_hist.unsqueeze(1)  # (B, n, n, T, 2)

            for j in range(n):
                for b in range(B):
                    inc = adj[b, :, j].nonzero(as_tuple=False).squeeze(-1)
                    if inc.numel() == 0:
                        continue
                    h_edges = self.edge_encoder(rel_vel[b, inc, j])
                    h_att[b, j] = self.attention(h_edges)

        context = torch.cat([h_node, h_att], dim=-1)
        return context.squeeze(0) if squeeze else context

    # ── Decoder: one forward pass given context + z + vel_prev ──────────────

    def decode(
        self,
        context: torch.Tensor,      # (n, context_dim)
        z_onehot: torch.Tensor,     # (n, z_dim)
        vel_future: Optional[torch.Tensor],  # (n, T_PRED, 2) or None (autoregressive)
        t_pred: int,
        teacher_force: bool = True,
    ) -> torch.Tensor:
        """
        Decode T_PRED future steps.

        Returns
        -------
        params : (n, t_pred, 5) Gaussian parameters at each step
        """
        n = context.shape[0]
        h = torch.zeros(n, self.gru_dim, device=context.device)
        vel_prev = torch.zeros(n, 2, device=context.device)

        params_list: List[torch.Tensor] = []
        for t in range(t_pred):
            inp = torch.cat([context, z_onehot, vel_prev], dim=-1)  # (n, 40+25+2=67)
            h   = self.gru_cell(inp, h)
            out = self.output_net(h)   # (n, 5)
            params_list.append(out)

            if teacher_force and vel_future is not None:
                vel_prev = vel_future[:, t, :]
            else:
                # Autoregressive: use predicted mean as next input
                vel_prev = out[:, :2]

        return torch.stack(params_list, dim=1)   # (n, t_pred, 5)

    def decode_all_z(
        self,
        context: torch.Tensor,      # (N, context_dim)
        vel_future: torch.Tensor,   # (N, T_PRED, 2)
        t_pred: int,
        teacher_force: bool = True,
    ) -> torch.Tensor:
        """Decode all |Z| latent classes in one batched GRU pass."""
        n, ctx_dim = context.shape
        Z = self.z_dim
        ctx_exp = context.unsqueeze(1).expand(n, Z, ctx_dim).reshape(n * Z, ctx_dim)
        z_onehot = torch.eye(Z, device=context.device, dtype=context.dtype).repeat(n, 1)
        vf = vel_future.unsqueeze(1).expand(n, Z, t_pred, 2).reshape(n * Z, t_pred, 2)
        params = self.decode(
            ctx_exp, z_onehot, vf, t_pred, teacher_force=teacher_force,
        )
        return params.reshape(n, Z, t_pred, 5).permute(0, 2, 3, 1)  # (N, T, 5, Z)

    # ── Full forward (used during training) ─────────────────────────────────

    def forward(
        self,
        vel_hist:   torch.Tensor,   # (B, n, T_OBS, 2) or (n, T_OBS, 2)
        pos_last:   torch.Tensor,   # (B, n, 2) or (n, 2)
        vel_future: torch.Tensor,   # (B, n, T_PRED, 2) or (n, T_PRED, 2)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        params_all : (B, n, T_PRED, 5, Z_DIM) or (n, T_PRED, 5, Z_DIM)
        q_logits   : (B, n, Z_DIM) or (n, Z_DIM)
        p_logits   : (B, n, Z_DIM) or (n, Z_DIM)
        context    : (B, n, context_dim) or (n, context_dim)
        """
        batched = vel_hist.dim() == 4
        if not batched:
            vel_hist   = vel_hist.unsqueeze(0)
            pos_last   = pos_last.unsqueeze(0)
            vel_future = vel_future.unsqueeze(0)

        B, n, t_pred, _ = vel_future.shape
        context = self.encode_scene(vel_hist, pos_last)
        N = B * n
        ctx_flat = context.reshape(N, -1)
        vf_flat  = vel_future.reshape(N, t_pred, 2)

        h_future = self.future_encoder(vf_flat)
        p_logits = self.prior_net(ctx_flat).reshape(B, n, self.z_dim)
        q_logits = self.posterior_net(
            torch.cat([ctx_flat, h_future], dim=-1)
        ).reshape(B, n, self.z_dim)

        params_all = self.decode_all_z(
            ctx_flat, vf_flat, t_pred, teacher_force=True,
        ).reshape(B, n, t_pred, 5, self.z_dim)

        if not batched:
            params_all = params_all.squeeze(0)
            q_logits   = q_logits.squeeze(0)
            p_logits   = p_logits.squeeze(0)
            context    = context.squeeze(0)

        return params_all, q_logits, p_logits, context

    # ── Inference-time: ML prediction ────────────────────────────────────────

    @torch.no_grad()
    def predict_ml(
        self,
        vel_hist: torch.Tensor,   # (n, T_OBS, 2)
        pos_last: torch.Tensor,   # (n, 2)
        t_pred:   int,
    ) -> torch.Tensor:
        """
        Most-likely prediction: argmax z from prior, autoregressive decoding.

        Returns
        -------
        pred_vel : (n, t_pred, 2) predicted velocity at each step
        """
        context  = self.encode_scene(vel_hist, pos_last)
        p_logits = self.prior_net(context)
        z_idx    = p_logits.argmax(dim=-1)   # (n,)

        # Per-agent z (agents may get different z values)
        z_onehot = torch.zeros(context.shape[0], self.z_dim, device=context.device)
        z_onehot.scatter_(1, z_idx.unsqueeze(1), 1.0)

        params = self.decode(context, z_onehot, None, t_pred, teacher_force=False)
        return params[:, :, :2]   # (n, t_pred, 2) — mean velocities

    @torch.no_grad()
    def predict_sample(
        self,
        vel_hist: torch.Tensor,   # (n, T_OBS, 2)
        pos_last: torch.Tensor,   # (n, 2)
        t_pred:   int,
    ) -> torch.Tensor:
        """
        Sample one z from prior, autoregressive decoding.

        Returns
        -------
        pred_vel : (n, t_pred, 2)
        """
        context  = self.encode_scene(vel_hist, pos_last)
        p_logits = self.prior_net(context)
        # Gumbel-max sampling from categorical
        gumbel   = -torch.log(-torch.log(torch.rand_like(p_logits).clamp(1e-8, 1.0)))
        z_idx    = (p_logits + gumbel).argmax(dim=-1)

        z_onehot = torch.zeros(context.shape[0], self.z_dim, device=context.device)
        z_onehot.scatter_(1, z_idx.unsqueeze(1), 1.0)

        params = self.decode(context, z_onehot, None, t_pred, teacher_force=False)
        return params[:, :, :2]   # (n, t_pred, 2)


# ============================================================
# Bivariate Gaussian NLL loss
# ============================================================

def bivariate_nll(
    params: torch.Tensor,   # (..., 5)
    target: torch.Tensor,   # (..., 2)
) -> torch.Tensor:
    """
    Negative log-likelihood of bivariate Gaussian.

    params layout: [μx, μy, log_σx, log_σy, ρ_raw]
      σx  = exp(log_σx).clamp(1e-3, 10)
      σy  = exp(log_σy).clamp(1e-3, 10)
      ρ   = tanh(ρ_raw) * 0.999  in (-1, 1)
    """
    mu_x   = params[..., 0]
    mu_y   = params[..., 1]
    log_sx = params[..., 2]
    log_sy = params[..., 3]
    rho    = torch.tanh(params[..., 4]) * 0.999

    sx = torch.exp(log_sx).clamp(1e-3, 10.0)
    sy = torch.exp(log_sy).clamp(1e-3, 10.0)

    dx = (target[..., 0] - mu_x) / sx
    dy = (target[..., 1] - mu_y) / sy

    rho2 = rho ** 2
    z    = dx ** 2 + dy ** 2 - 2.0 * rho * dx * dy
    nll  = (
        torch.log(sx) + torch.log(sy)
        + 0.5 * torch.log(1.0 - rho2 + 1e-8)
        + z / (2.0 * (1.0 - rho2 + 1e-8))
    )
    return nll


# ============================================================
# InfoVAE loss
# ============================================================

def infovae_loss(
    params_all: torch.Tensor,   # (..., T_PRED, 5, Z_DIM)
    vel_future: torch.Tensor,   # (..., T_PRED, 2)
    q_logits:   torch.Tensor,   # (..., Z_DIM)
    p_logits:   torch.Tensor,   # (..., Z_DIM)
    beta_kl:    float = BETA_KL,
    alpha_mi:   float = ALPHA_MI,
) -> torch.Tensor:
    """
    InfoVAE objective (summed over z, averaged over agents × time).

    Accepts unbatched (n, …) or batched (B, n, …) tensors.
    """
    if params_all.dim() == 5:
        B, n, T, _, Z = params_all.shape
        params_all = params_all.reshape(B * n, T, 5, Z)
        vel_future = vel_future.reshape(B * n, T, 2)
        q_logits   = q_logits.reshape(B * n, Z)
        p_logits   = p_logits.reshape(B * n, Z)
    else:
        _, T, _, Z = params_all.shape

    n_agents = params_all.shape[0]
    q_probs = torch.softmax(q_logits, dim=-1)
    p_probs = torch.softmax(p_logits, dim=-1)

    # Gaussian params are dim -2, latent Z is dim -1 → flatten (N*Z, T, 5)
    params_flat = params_all.permute(0, 3, 1, 2).reshape(n_agents * Z, T, 5)
    target_flat = (
        vel_future.unsqueeze(-1)
        .expand(-1, -1, -1, Z)
        .permute(0, 3, 1, 2)
        .reshape(n_agents * Z, T, 2)
    )
    nll = bivariate_nll(params_flat, target_flat).reshape(n_agents, Z, T)
    log_likelihood = -nll.mean(dim=2)

    recon = (q_probs * log_likelihood).sum(dim=-1).mean()

    kl = (q_probs * (
        torch.log(q_probs + 1e-8) - torch.log(p_probs + 1e-8)
    )).sum(dim=-1).mean()

    elbo = recon - beta_kl * kl

    log_q = torch.log(q_probs + 1e-8)
    e_log_q = (q_probs * log_q).sum(dim=-1).mean()

    q_bar = q_probs.mean(dim=0, keepdim=True)
    log_q_bar = torch.log(q_bar + 1e-8)
    e_log_q_bar = (q_probs * log_q_bar).sum(dim=-1).mean()

    mi = e_log_q - e_log_q_bar
    return -(elbo + alpha_mi * mi)


# ============================================================
# Training scene extraction
# ============================================================

def extract_training_scenes(
    df: pd.DataFrame,
    direction: str,
    t_obs: Optional[int] = None,
    t_pred: Optional[int] = None,
    edge_radius: Optional[float] = None,
    max_scenes: int = MAX_TRAIN_SCENES,
    seed: int = RANDOM_SEED,
) -> List[np.ndarray]:
    """
    Extract mini-scenes for Trajectron++ training.

    Each scene is an (n_agents, T_OBS + T_PRED, 2) float32 array of
    metric (x, y) positions.  At the anchor frame, agents within
    edge_radius of any neighbour are included.  Only scenes where all
    agents have a complete T_OBS + T_PRED consecutive window are kept.

    Returns a list of (n_agents, T, 2) arrays.
    """
    if t_obs is None:
        t_obs = T_OBS
    if t_pred is None:
        t_pred = T_PRED
    if edge_radius is None:
        edge_radius = EDGE_RADIUS_M

    df_dir = filter_tracks_by_coverage(df, direction, min_fraction=0.60)
    df_dir = df_dir.sort_values(
        ["run_id", "object_ID", "frame_ID"]
    ).reset_index(drop=True)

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

    vehicle_frame_pos: Dict[Tuple[int, int, int], int] = {}
    for (r, o), _frames in vehicle_frames.items():
        for idx, f in enumerate(_frames):
            vehicle_frame_pos[(int(r), int(o), int(f))] = idx

    rng    = np.random.default_rng(seed)
    scenes = []
    seen: set = set()

    for (run_id, frame_id), frame_df in df_dir.groupby(["run_id", "frame_ID"]):
        if len(scenes) >= max_scenes:
            break

        coords = frame_df[["x", "y"]].to_numpy(dtype=float)
        vids   = frame_df["object_ID"].astype(int).tolist()

        for anchor_idx, vid_anchor in enumerate(vids):
            if len(scenes) >= max_scenes:
                break

            anchor_xy = coords[anchor_idx]
            dists     = np.linalg.norm(coords - anchor_xy, axis=1)
            near      = [vids[k] for k in np.where(dists <= edge_radius)[0]]

            if len(near) < 2:
                continue

            key = (int(run_id), int(frame_id), tuple(sorted(near)))
            if key in seen:
                continue
            seen.add(key)

            agent_trajs = []
            valid = True
            for vid in near:
                frames    = vehicle_frames[(int(run_id), int(vid))]
                start_pos = vehicle_frame_pos.get(
                    (int(run_id), int(vid), int(frame_id)), -1
                )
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
                    [pos_lookup.get(
                        (int(run_id), int(vid), int(f)),
                        np.array([np.nan, np.nan], dtype=np.float32)
                    ) for f in window],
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


def compute_vel_stats(
    scenes: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and std of per-frame velocities (finite differences) across
    all training scenes for normalisation.

    Returns (mean, std) as (2,) float32 arrays.
    """
    all_vel: List[np.ndarray] = []
    for scene in scenes:
        vel = scene[:, 1:, :] - scene[:, :-1, :]   # (n, T-1, 2) in metres/frame
        all_vel.append(vel.reshape(-1, 2))
    arr  = np.concatenate(all_vel, axis=0)
    mean = arr.mean(axis=0).astype(np.float32)
    std  = arr.std(axis=0).clip(min=1e-3).astype(np.float32)
    return mean, std


# ============================================================
# Scene → tensors helper
# ============================================================

def scene_to_tensors(
    scene: np.ndarray,        # (n, T_OBS+T_PRED, 2)
    t_obs: int,
    t_pred: int,
    vel_mean: torch.Tensor,   # (2,)
    vel_std:  torch.Tensor,   # (2,)
    device:   torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert a scene array to normalised velocity tensors.

    Returns
    -------
    vel_hist   : (n, T_OBS-1, 2)  normalised history velocities
    pos_last   : (n, 2)           last observed position (shifted to origin)
    vel_future : (n, T_PRED, 2)   normalised future velocities
    pos_hist   : (n, T_OBS, 2)    shifted history positions (for pos reconstruction)
    """
    xy = torch.tensor(scene, dtype=torch.float32, device=device)   # (n, T, 2)

    pos_hist   = xy[:, :t_obs, :]    # (n, T_OBS, 2)
    pos_future = xy[:, t_obs:, :]    # (n, T_PRED, 2)

    # Shift each agent so last obs position = (0, 0)
    origin     = pos_hist[:, -1:, :]  # (n, 1, 2)
    pos_hist   = pos_hist   - origin
    pos_future = pos_future - origin

    # Finite-difference velocities
    vel_hist   = pos_hist[:, 1:, :] - pos_hist[:, :-1, :]       # (n, T_OBS-1, 2)
    vel_future = pos_future[:, 1:, :] - pos_future[:, :-1, :]   # (n, T_PRED-1, 2)

    # Pad future velocity to exactly T_PRED steps using the last available velocity
    if vel_future.shape[1] < t_pred:
        pad_len = t_pred - vel_future.shape[1]
        last_vel = vel_future[:, -1:, :]
        vel_future = torch.cat(
            [vel_future] + [last_vel] * pad_len, dim=1
        )
    else:
        vel_future = vel_future[:, :t_pred, :]

    # Normalise
    vel_hist   = (vel_hist   - vel_mean) / vel_std
    vel_future = (vel_future - vel_mean) / vel_std

    pos_last = pos_hist[:, -1, :]   # (n, 2)  = zeros after shift (good proxy)

    return vel_hist, pos_last, vel_future, pos_hist


def batch_xy_to_vel_tensors(
    xy: torch.Tensor,
    t_obs: int,
    t_pred: int,
    vel_mean: torch.Tensor,
    vel_std: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a batch of scenes (B, n, T, 2) to normalised velocity tensors."""
    pos_hist   = xy[:, :, :t_obs, :]
    pos_future = xy[:, :, t_obs:, :]
    origin     = pos_hist[:, :, -1:, :]
    pos_hist   = pos_hist - origin
    pos_future = pos_future - origin

    vel_hist   = pos_hist[:, :, 1:, :] - pos_hist[:, :, :-1, :]
    vel_future = pos_future[:, :, 1:, :] - pos_future[:, :, :-1, :]

    if vel_future.shape[2] < t_pred:
        pad_len = t_pred - vel_future.shape[2]
        vel_future = torch.cat(
            [vel_future, vel_future[:, :, -1:, :].expand(-1, -1, pad_len, -1)],
            dim=2,
        )
    else:
        vel_future = vel_future[:, :, :t_pred, :]

    vel_hist   = (vel_hist   - vel_mean) / vel_std
    vel_future = (vel_future - vel_mean) / vel_std
    pos_last   = pos_hist[:, :, -1, :]
    return vel_hist, pos_last, vel_future


def _run_batch(
    model: TrajectronPP,
    batch: torch.Tensor,
    t_obs: int,
    t_pred: int,
    vel_mean: torch.Tensor,
    vel_std: torch.Tensor,
) -> torch.Tensor:
    """Forward + InfoVAE loss for one stacked mini-batch (B, n, T, 2)."""
    vel_hist, pos_last, vel_future = batch_xy_to_vel_tensors(
        batch, t_obs, t_pred, vel_mean, vel_std,
    )
    params_all, q_logits, p_logits, _ = model(vel_hist, pos_last, vel_future)
    return infovae_loss(params_all, vel_future, q_logits, p_logits)


# ============================================================
# Training loop
# ============================================================

def train_trajectron(
    model:       TrajectronPP,
    scenes:      List[np.ndarray],
    vel_mean:    np.ndarray,
    vel_std:     np.ndarray,
    val_scenes:  Optional[List[np.ndarray]] = None,
    n_epochs:    int   = N_EPOCHS,
    lr:          float = LR,
    weight_decay: float = WEIGHT_DECAY,
    clip_grad:   float = CLIP_GRAD,
    patience:    int   = PATIENCE,
    t_obs:       int   = T_OBS,
    t_pred:      int   = T_PRED,
    batch_size:  int   = BATCH_SIZE,
    val_every:   int   = VAL_EVERY,
    use_amp:     bool  = USE_AMP,
) -> Dict[str, Any]:
    """Train Trajectron++ with batched InfoVAE loss and early stopping."""
    model.to(DEVICE)
    model.train()

    vm = torch.tensor(vel_mean, dtype=torch.float32, device=DEVICE)
    vs = torch.tensor(vel_std,  dtype=torch.float32, device=DEVICE)
    use_amp = use_amp and DEVICE.type == "cuda"

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=patience // 2, factor=0.5, min_lr=1e-5,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state    = None
    best_epoch    = 0
    no_improve    = 0
    early_stopped = False
    stop_epoch    = n_epochs
    history_epochs: List[int] = []
    history_train: List[float] = []
    history_val_epochs: List[int] = []
    history_val: List[float] = []

    scene_groups: Dict[int, List[np.ndarray]] = defaultdict(list)
    for s in scenes:
        scene_groups[s.shape[0]].append(s)
    n_agent_counts = sorted(scene_groups.keys())

    print(
        f"  Training on {len(scenes)} scenes  "
        f"(val={len(val_scenes) if val_scenes else 0})  "
        f"batch_size={batch_size}  amp={use_amp}",
        flush=True,
    )
    print(
        f"  Agent-count groups: "
        f"{[f'{k}ag×{len(v)}sc' for k, v in scene_groups.items()]}",
        flush=True,
    )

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
                    np.stack(batch_list), dtype=torch.float32, device=DEVICE,
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp,
                ):
                    loss = _run_batch(model, batch, t_obs, t_pred, vm, vs)

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                    optimizer.step()

                epoch_loss  += loss.item()
                epoch_steps += 1

        avg_train = epoch_loss / max(epoch_steps, 1)
        history_epochs.append(epoch)
        history_train.append(avg_train)

        avg_val = float("nan")
        stop_now = False
        if val_scenes and (epoch % val_every == 0 or epoch == 1):
            avg_val = _eval_loss(
                model, val_scenes, t_obs, t_pred, vm, vs, batch_size, use_amp,
            )
            scheduler.step(avg_val)
            history_val_epochs.append(epoch)
            history_val.append(avg_val)

            if avg_val < best_val_loss - 1e-5:
                best_val_loss = avg_val
                best_epoch    = epoch
                best_state    = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    early_stopped = True
                    stop_epoch    = epoch
                    print(
                        f"  Early stopping at epoch {epoch} "
                        f"(no improvement for {patience} val checks)"
                    )
                    stop_now = True

        stop_epoch = epoch

        epoch_s = time.perf_counter() - _epoch_t0
        total_s = time.perf_counter() - _train_t0
        eta_s   = (n_epochs - epoch) * epoch_s

        if epoch % 10 == 0 or epoch == 1:
            val_str = f"{avg_val:.4f}" if val_scenes and not math.isnan(avg_val) else "—"
            print(
                f"  Epoch {epoch:3d}/{n_epochs}  "
                f"train_loss={avg_train:.4f}  val_loss={val_str}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                f"epoch={epoch_s:.0f}s  elapsed={total_s:.0f}s  "
                f"ETA={eta_s/60:.0f}min",
                flush=True,
            )

        if stop_now:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    print(f"  Training done. Best val loss = {best_val_loss:.4f}")

    return {
        "epochs": history_epochs,
        "train": history_train,
        "val_epochs": history_val_epochs,
        "val": history_val,
        "best_val": best_val_loss,
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "stop_epoch": stop_epoch,
    }


@torch.no_grad()
def _eval_loss(
    model:     TrajectronPP,
    scenes:    List[np.ndarray],
    t_obs:     int,
    t_pred:    int,
    vel_mean:  torch.Tensor,
    vel_std:   torch.Tensor,
    batch_size: int = BATCH_SIZE,
    use_amp:   bool = USE_AMP,
    max_eval:  int = 200,
) -> float:
    model.eval()
    use_amp = use_amp and DEVICE.type == "cuda"
    eval_scenes = scenes[:max_eval]

    scene_groups: Dict[int, List[np.ndarray]] = defaultdict(list)
    for s in eval_scenes:
        scene_groups[s.shape[0]].append(s)

    total, count = 0.0, 0
    for n_agents, group in scene_groups.items():
        for i in range(0, len(group), batch_size):
            batch = torch.tensor(
                np.stack(group[i: i + batch_size]),
                dtype=torch.float32, device=DEVICE,
            )
            with torch.autocast(
                device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp,
            ):
                loss = _run_batch(model, batch, t_obs, t_pred, vel_mean, vel_std)
            total += loss.item()
            count += 1

    model.train()
    return total / max(count, 1)


# ============================================================
# Past-trajectory lookup
# ============================================================

def build_past_lookup(
    df: pd.DataFrame,
    t_obs: int = T_OBS,
) -> Dict[Tuple[int, int, int], np.ndarray]:
    """
    Build (run_id, object_ID, anchor_frame_ID) →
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
            start     = max(0, i - t_obs + 1)
            window_xy = np.stack([xs[start: i + 1], ys[start: i + 1]], axis=1)
            if len(window_xy) < t_obs:
                pad = np.repeat(window_xy[:1], t_obs - len(window_xy), axis=0)
                window_xy = np.concatenate([pad, window_xy], axis=0)
            lookup[(int(run_id), int(vid), int(fid))] = window_xy[:t_obs]

    return lookup


# ============================================================
# Inference: predict a scene (absolute positions)
# ============================================================

@torch.no_grad()
def predict_scene_ml(
    model:    TrajectronPP,
    obs_xy:   np.ndarray,     # (n_agents, T_OBS, 2) absolute metric positions
    t_pred:   int,
    vel_mean: np.ndarray,     # (2,)
    vel_std:  np.ndarray,     # (2,)
) -> np.ndarray:
    """
    Most-likely (ML) prediction for all agents.

    Shifts positions so last obs = origin, encodes, decodes with argmax z from
    prior, then reconstructs absolute positions.

    Returns
    -------
    pred_xy : (n_agents, t_pred, 2) absolute metric positions
    """
    model.eval()
    n = obs_xy.shape[0]

    vm = torch.tensor(vel_mean, dtype=torch.float32, device=DEVICE)
    vs = torch.tensor(vel_std,  dtype=torch.float32, device=DEVICE)

    obs_t  = torch.tensor(obs_xy, dtype=torch.float32, device=DEVICE)   # (n, T_OBS, 2)
    origin = obs_t[:, -1, :]                                             # (n, 2) anchor

    # Shift to origin
    obs_shifted = obs_t - origin.unsqueeze(1)

    # Velocity history (normalised)
    vel_hist_raw = obs_shifted[:, 1:, :] - obs_shifted[:, :-1, :]   # (n, T_OBS-1, 2)
    vel_hist     = (vel_hist_raw - vm) / vs

    pos_last = obs_shifted[:, -1, :]   # (n, 2) — should be ~zeros after shift

    # ML prediction: argmax z from prior
    pred_vel_norm = model.predict_ml(vel_hist, pos_last, t_pred)   # (n, t_pred, 2)

    # De-normalise and accumulate positions
    pred_vel_abs = pred_vel_norm * vs + vm   # (n, t_pred, 2)

    # Cumulative sum from last obs position (which was shifted to origin)
    pred_xy_shifted = torch.cumsum(pred_vel_abs, dim=1)            # (n, t_pred, 2)
    pred_xy_abs = (pred_xy_shifted + origin.unsqueeze(1)).cpu().numpy()

    return pred_xy_abs.astype(np.float32)


@torch.no_grad()
def predict_scene_sample(
    model:    TrajectronPP,
    obs_xy:   np.ndarray,     # (n_agents, T_OBS, 2)
    t_pred:   int,
    vel_mean: np.ndarray,
    vel_std:  np.ndarray,
) -> np.ndarray:
    """
    Sample one trajectory from prior.

    Returns
    -------
    pred_xy : (n_agents, t_pred, 2)
    """
    model.eval()

    vm = torch.tensor(vel_mean, dtype=torch.float32, device=DEVICE)
    vs = torch.tensor(vel_std,  dtype=torch.float32, device=DEVICE)

    obs_t  = torch.tensor(obs_xy, dtype=torch.float32, device=DEVICE)
    origin = obs_t[:, -1, :]

    obs_shifted  = obs_t - origin.unsqueeze(1)
    vel_hist_raw = obs_shifted[:, 1:, :] - obs_shifted[:, :-1, :]
    vel_hist     = (vel_hist_raw - vm) / vs
    pos_last     = obs_shifted[:, -1, :]

    pred_vel_norm  = model.predict_sample(vel_hist, pos_last, t_pred)
    pred_vel_abs   = pred_vel_norm * vs + vm
    pred_xy_shifted = torch.cumsum(pred_vel_abs, dim=1)
    pred_xy_abs    = (pred_xy_shifted + origin.unsqueeze(1)).cpu().numpy()

    return pred_xy_abs.astype(np.float32)


@torch.no_grad()
def predict_scene_best_of_n(
    model:     TrajectronPP,
    obs_xy:    np.ndarray,     # (n_agents, T_OBS, 2)
    gt_xy_fut: np.ndarray,     # (n_agents, T_PRED, 2)  for ADE scoring
    t_pred:    int,
    vel_mean:  np.ndarray,
    vel_std:   np.ndarray,
    n_samples: int = N_SAMPLES,
) -> np.ndarray:
    """
    Best-of-N prediction: sample N trajectories, return the one with minimum ADE
    vs. ground truth.

    Returns
    -------
    pred_xy : (n_agents, t_pred, 2)
    """
    best_pred = None
    best_ade  = float("inf")

    for _ in range(n_samples):
        pred = predict_scene_sample(model, obs_xy, t_pred, vel_mean, vel_std)
        ade_val = float(np.mean(np.linalg.norm(pred - gt_xy_fut, axis=-1)))
        if ade_val < best_ade:
            best_ade  = ade_val
            best_pred = pred

    return best_pred if best_pred is not None else predict_scene_ml(
        model, obs_xy, t_pred, vel_mean, vel_std
    )


# ============================================================
# Continuous-space metrics
# ============================================================

def ade(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    """Average Displacement Error (m)."""
    return float(np.mean(np.linalg.norm(pred_xy - gt_xy, axis=-1)))


def fde(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    """Final Displacement Error (m)."""
    return float(np.mean(np.linalg.norm(pred_xy[:, -1, :] - gt_xy[:, -1, :], axis=-1)))


def speed_from_xy(xy: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
    """(n, T-1) speed in m/s from (n, T, 2) position array."""
    dt = float(DT if dt is None else dt)
    return np.linalg.norm(np.diff(xy, axis=1) / dt, axis=-1)


def accel_from_xy(xy: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
    """(n, T-2) acceleration magnitude in m/s² from (n, T, 2) positions."""
    dt = float(DT if dt is None else dt)
    v = np.diff(xy, axis=1) / dt
    return np.linalg.norm(np.diff(v, axis=1) / dt, axis=-1)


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
# Per-direction evaluation pipeline
# ============================================================

def run_direction(
    direction:      str,
    df_tracks:      pd.DataFrame,
    model:          TrajectronPP,
    voronoi_lookup: VoronoiLookup,
    centroids:      np.ndarray,
    scenarios_eval: List[Dict[str, Any]],
    out_dir:        Path,
    vel_mean:       np.ndarray,
    vel_std:        np.ndarray,
    t_obs:          int = T_OBS,
    t_pred:         int = T_PRED,
    n_samples:      int = N_SAMPLES,
) -> Dict[str, Any]:
    """
    Evaluate trained Trajectron++ on the eval scenarios for one direction.

    Computes both ML and Best-of-N metrics.

    Returns a dict of aggregate metrics.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  [EVAL] Direction {direction}: {len(scenarios_eval)} scenarios")

    _eval_t0 = time.perf_counter()
    past_lookup = build_past_lookup(df_tracks, t_obs=t_obs)

    speed_err_list, accel_err_list = [], []

    rollouts: List[Dict[str, Any]] = []

    gen_cell_seqs:   List[List[int]] = []
    ref_cell_seqs:   List[List[int]] = []
    group_metric_list: List[Dict[str, float]] = []

    for scen in scenarios_eval:
        run_id   = int(scen["run_id"])
        frame_id = int(scen["frame_id"])
        vids     = [int(v) for v in scen["vehicle_ids"]]
        real_fut = scen["real_future_cells"]
        gt_xy_start = np.array(scen["positions_xy"], dtype=np.float32)   # (n, 2)
        n_agents = len(vids)

        # ── Build observed x-y history ────────────────────────────────────
        obs_xy = np.zeros((n_agents, t_obs, 2), dtype=np.float32)
        for i, vid in enumerate(vids):
            key = (run_id, vid, frame_id)
            if key in past_lookup:
                obs_xy[i] = past_lookup[key]
            else:
                obs_xy[i] = np.tile(gt_xy_start[i], (t_obs, 1))

        # ── Build ground-truth future x-y ─────────────────────────────────
        gt_xy_fut = np.zeros((n_agents, t_pred, 2), dtype=np.float32)
        df_scen = df_tracks[
            (df_tracks["run_id"] == run_id) &
            (df_tracks["object_ID"].isin(vids)) &
            (df_tracks["frame_ID"] > frame_id) &
            (df_tracks["frame_ID"] <= frame_id + t_pred)
        ].copy()

        gt_valid = True
        for i, vid in enumerate(vids):
            agent_df = df_scen[df_scen["object_ID"] == vid].sort_values("frame_ID")
            if len(agent_df) == 0:
                gt_valid = False
                break
            xy_avail = agent_df[["x", "y"]].to_numpy(dtype=np.float32)
            n_avail  = min(len(xy_avail), t_pred)
            gt_xy_fut[i, :n_avail, :] = xy_avail[:n_avail]
            if n_avail < t_pred:
                gt_xy_fut[i, n_avail:, :] = xy_avail[-1]

        if not gt_valid:
            continue

        # ── ML prediction ─────────────────────────────────────────────────
        try:
            pred_ml = predict_scene_ml(model, obs_xy, t_pred, vel_mean, vel_std)
        except Exception as exc:
            print(f"    [WARN] ML predict failed run={run_id} frame={frame_id}: {exc}")
            continue

        # ── Best-of-N (ADE used only for sample selection; not reported) ──
        try:
            pred_b20 = predict_scene_best_of_n(
                model, obs_xy, gt_xy_fut, t_pred, vel_mean, vel_std, n_samples
            )
        except Exception as exc:
            print(
                f"    [WARN] Best-of-{n_samples} predict failed "
                f"run={run_id} frame={frame_id}: {exc}"
            )
            pred_b20 = pred_ml   # fallback to ML

        # ── Continuous diagnostics (speed / accel; ADE/FDE not reported) ──
        speed_err_list.append(speed_error(pred_ml, gt_xy_fut))
        accel_err_list.append(accel_error(pred_ml, gt_xy_fut))

        # ── Project ML predictions to Voronoi cells ────────────────────────
        pred_cell_seqs: List[List[int]] = [
            voronoi_lookup.map_trajectory(pred_ml[i]) for i in range(n_agents)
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
            "run_id":            run_id,
            "frame_id":          frame_id,
            "direction":         direction,
            "vehicle_ids":       vids,
            "real_future_cells": ref_cell_seqs_scen,
            "generated_cells":   pred_cell_seqs,
            "pred_xy":           pred_ml.tolist(),
            "pred_xy_best20":    pred_b20.tolist(),
            "gt_xy":             gt_xy_fut.tolist(),
        })

    # ── Aggregate continuous metrics ───────────────────────────────────────────
    def _nanmean(lst: List[float]) -> float:
        return float(np.nanmean(lst)) if lst else float("nan")

    cont_metrics: Dict[str, Any] = {
        "speed_error": _nanmean(speed_err_list),
        "accel_error": _nanmean(accel_err_list),
        "n_scenarios": len(rollouts),
    }

    # ── Aggregate cell-based metrics ───────────────────────────────────────────
    def _mean_key(lst: List[Dict], key: str) -> float:
        vals = [m[key] for m in lst if not math.isnan(m.get(key, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    jsd_val    = compute_jsd(gen_cell_seqs, ref_cell_seqs) if gen_cell_seqs else float("nan")
    bleu_vals  = [
        max(bleu_score(g, r) for r in ref_cell_seqs)
        for g in gen_cell_seqs if g
    ] if gen_cell_seqs else []

    cell_metrics: Dict[str, Any] = {
        "eval_horizon_steps":     BENCHMARK_EVAL_HORIZON,
        "JSD":                    jsd_val,
        "BLEU_2":                 _nanmean(bleu_vals),
        "conflict_rate":          _mean_key(group_metric_list, "conflict_rate"),
        "mean_nn_distance":       _mean_key(group_metric_list, "mean_nn_distance"),
        "p10_nn_distance":        _mean_key(group_metric_list, "p10_nn_distance"),
        "avg_same_cell_conflicts": _mean_key(group_metric_list, "avg_same_cell_conflicts"),
        "mean_occ_per_cell":      _mean_key(group_metric_list, "mean_occ_per_active_cell"),
        "mean_unique_cell_ratio": _mean_key(group_metric_list, "mean_unique_cell_ratio"),
        "n_scenarios":            len(rollouts),
        "wall_time_seconds":      time.perf_counter() - _eval_t0,
    }

    dim_lookup = load_vehicle_dimension_lookup(_ROOT / "Data" / "Final_Lebanon_Data.csv")
    spatial = aggregate_rollout_spatial_metrics(rollouts, dim_lookup)
    cell_metrics.update(spatial)
    cont_metrics.update(spatial)

    try:
        traj_path = TRAJ_JSON.get(direction) if isinstance(TRAJ_JSON, dict) else None
        if traj_path is not None and Path(traj_path).exists() and load_trajectories is not None:
            tcounts = build_transition_counts(load_trajectories(Path(traj_path)))
            secondary = aggregate_rollout_secondary_metrics(rollouts, centroids, tcounts)
            cell_metrics.update(secondary)
            cont_metrics.update(secondary)
    except Exception as exc:
        print(f"  [WARN] secondary metrics skipped: {exc}")

    # ── Print summary ──────────────────────────────────────────────────────────
    print(f"\n  ── Direction {direction} results ───────────────────────────────")
    print(
        f"  Cell-based       : conflict={cell_metrics['conflict_rate']:.4f}  "
        f"mean_NN={cell_metrics['mean_nn_distance']:.2f} m  "
        f"P10_NN={cell_metrics['p10_nn_distance']:.2f} m  "
        f"same_cell={cell_metrics['avg_same_cell_conflicts']:.4f}  "
        f"BLEU-2={cell_metrics['BLEU_2']:.4f}"
    )
    if "unsupported_transition_rate" in cell_metrics:
        print(
            f"  Secondary        : R_unsup={cell_metrics.get('unsupported_transition_rate', float('nan')):.4f}  "
            f"NLL_trans={cell_metrics.get('transition_nll', float('nan')):.4f}"
        )

    # ── Save outputs ───────────────────────────────────────────────────────────
    with open(out_dir / "metrics_continuous.json", "w") as f:
        json.dump(cont_metrics, f, indent=2)
    with open(out_dir / "metrics_cell.json", "w") as f:
        json.dump(cell_metrics, f, indent=2)
    with open(out_dir / f"rollouts_direction{direction}.json", "w") as f:
        json.dump(rollouts, f, indent=2)

    return {**cont_metrics, **cell_metrics}


# ============================================================
# Device setup
# ============================================================

def _setup_device(gpu: Optional[int], force_cpu: bool) -> None:
    global DEVICE
    if force_cpu:
        DEVICE = torch.device("cpu")
        n_threads = os.cpu_count() or 1
        torch.set_num_threads(n_threads)
    elif gpu is not None:
        DEVICE = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(gpu)
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda:0")

    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def _maybe_compile(model: TrajectronPP) -> TrajectronPP:
    if DEVICE.type != "cuda" or not hasattr(torch, "compile"):
        return model
    try:
        if sys.platform == "win32":
            model = torch.compile(model, backend="aot_eager")
            print("  torch.compile enabled (aot_eager — Windows fallback)")
        else:
            model = torch.compile(model)
            print("  torch.compile enabled (inductor backend)")
    except Exception as exc:
        print(f"  torch.compile skipped ({exc})")
    return model


# ============================================================
# Training convergence plot
# ============================================================

def _save_training_convergence_figure(
    histories: Dict[str, Dict[str, Any]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Write train/val loss curves plus JSON history for Trajectron++."""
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

        ax.plot(epochs, h["train"], color=colors["train"], lw=1.8, label="Train loss")
        ax.plot(val_epochs, h["val"], color=colors["val"], lw=1.8, label="Val loss")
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
            ax.set_ylabel("InfoVAE loss (lower is better)")
        ax.legend(loc="best", framealpha=0.95, fontsize=9)

    fig.suptitle("Trajectron++ training convergence", fontsize=13, y=1.02)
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

def main(
    fast:       bool = False,
    gpu:        Optional[int] = None,
    directions: Optional[List[str]] = None,
    force_cpu:  bool = False,
) -> None:
    global N_EPOCHS, PATIENCE, MAX_TRAIN_SCENES, RUN_LABEL, OUTPUT_DIR, DEVICE, DIRECTIONS

    _setup_device(gpu, force_cpu)

    if directions is not None:
        DIRECTIONS = directions

    if fast:
        N_EPOCHS         = 30
        PATIENCE         = 5
        MAX_TRAIN_SCENES = 500
        RUN_LABEL        = "trajectron_fast"
        OUTPUT_DIR       = OUTPUT_ROOT / "benchmarks" / RUN_LABEL

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / "run_log.txt"
    tee      = _Tee(log_path)

    print("=" * 70)
    print("Trajectron++ Benchmark  (GPU-optimised)"
          + ("  [--fast mode]" if fast else ""))
    print("=" * 70)
    if DEVICE.type == "cuda":
        print(f"Device           : {DEVICE}  ({torch.cuda.get_device_name(DEVICE)})")
    else:
        print(f"Device           : {DEVICE}  ({torch.get_num_threads()} threads)")
    print(f"Directions       : {', '.join(DIRECTIONS)}")
    print(f"T_OBS / T_PRED   : {T_OBS} / {T_PRED} frames")
    print(f"N_EPOCHS         : {N_EPOCHS}  PATIENCE={PATIENCE}  "
          f"MAX_TRAIN_SCENES={MAX_TRAIN_SCENES}")
    print(f"BATCH_SIZE       : {BATCH_SIZE}  AMP={USE_AMP and DEVICE.type == 'cuda'}  "
          f"VAL_EVERY={VAL_EVERY}")
    print(f"Architecture     : NodeEnc={NODE_ENC_DIM}  EdgeEnc={EDGE_ENC_DIM}  "
          f"|Z|={Z_DIM}  GRU={GRU_DIM}")
    print(f"InfoVAE          : beta_kl={BETA_KL}  alpha_mi={ALPHA_MI}")
    print(f"Inference        : ML + Best-of-{N_SAMPLES}")
    print(f"Output           : {OUTPUT_DIR}")

    # ── Load raw tracks ────────────────────────────────────────────────────────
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

        # ── Load Voronoi tessellation ──────────────────────────────────────
        centroids, polygons, _ = load_voronoi(VORONOI_JSON[direction])
        v_lookup = VoronoiLookup(polygons, centroids)

        # ── Extract scenarios (same pool as IA-KHTM) ──────────────────────
        print(f"\n[SCENARIOS] Building scenario pool for direction {direction}...")
        t0 = time.perf_counter()
        all_scenarios = build_real_interaction_scenarios(df_all, direction)
        print(f"[SCENARIOS] {len(all_scenarios)} total  ({time.perf_counter()-t0:.1f}s)")

        train_scen, eval_scen, _ = split_ia_scenarios_train_eval(
            all_scenarios,
            direction=direction,
            log_prefix="SCENARIOS",
        )
        print(f"[SCENARIOS] train={len(train_scen)}  eval={len(eval_scen)}")

        # ── Extract training scenes from sliding windows ───────────────────
        print(f"\n[TRAIN DATA] Extracting training scenes...")
        df_dir = df_all[df_all["direction"] == direction].copy()
        train_scenes = extract_training_scenes(
            df_dir, direction, t_obs=T_OBS, t_pred=T_PRED, edge_radius=EDGE_RADIUS_M,
        )

        n_val      = max(1, len(train_scenes) // 10)
        val_scenes = train_scenes[-n_val:]
        tr_scenes  = train_scenes[:-n_val]
        print(f"  train_scenes={len(tr_scenes)}  val_scenes={len(val_scenes)}")

        # ── Velocity normalisation stats ───────────────────────────────────
        vel_mean, vel_std = compute_vel_stats(tr_scenes)
        print(f"  vel_mean={vel_mean}  vel_std={vel_std}")
        stats_path = dir_out / "vel_stats.json"
        with open(stats_path, "w") as _f:
            json.dump(
                {"vel_mean": vel_mean.tolist(), "vel_std": vel_std.tolist()}, _f, indent=2
            )
        print(f"  Velocity stats saved → {stats_path}")

        # ── Instantiate model ──────────────────────────────────────────────
        model = TrajectronPP(
            node_enc_dim   = NODE_ENC_DIM,
            edge_enc_dim   = EDGE_ENC_DIM,
            context_dim    = CONTEXT_DIM,
            future_enc_dim = FUTURE_ENC_DIM,
            z_dim          = Z_DIM,
            gru_dim        = GRU_DIM,
        ).to(DEVICE)
        model = _maybe_compile(model)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[MODEL] Trajectron++ parameters: {n_params:,}")

        # ── Train ──────────────────────────────────────────────────────────
        print(f"\n[TRAIN] Training Trajectron++ for direction {direction}...")
        t_train = time.perf_counter()
        train_histories[direction] = train_trajectron(
            model, tr_scenes, vel_mean, vel_std, val_scenes,
            n_epochs    = N_EPOCHS,
            lr          = LR,
            weight_decay = WEIGHT_DECAY,
            clip_grad   = CLIP_GRAD,
            patience    = PATIENCE,
            t_obs       = T_OBS,
            t_pred      = T_PRED,
            batch_size  = BATCH_SIZE,
        )
        print(f"  Training time: {time.perf_counter() - t_train:.1f} s")

        # Save model weights
        model_path = dir_out / f"model_{direction}.pt"
        torch.save(model.state_dict(), model_path)
        print(f"  Model saved → {model_path}")

        # ── Evaluate ───────────────────────────────────────────────────────
        metrics = run_direction(
            direction      = direction,
            df_tracks      = df_all,
            model          = model,
            voronoi_lookup = v_lookup,
            centroids      = centroids,
            scenarios_eval = eval_scen,
            out_dir        = dir_out,
            vel_mean       = vel_mean,
            vel_std        = vel_std,
            t_obs          = T_OBS,
            t_pred         = T_PRED,
            n_samples      = N_SAMPLES,
        )

        metrics["wall_time_seconds"] = time.perf_counter() - t_dir
        cell_path = dir_out / "metrics_cell.json"
        with open(cell_path, encoding="utf-8") as f:
            cell = json.load(f)
        cell["wall_time_seconds"] = metrics["wall_time_seconds"]
        with open(cell_path, "w", encoding="utf-8") as f:
            json.dump(cell, f, indent=2)

        summary["directions"][direction] = metrics

    # ── Final summary ──────────────────────────────────────────────────────────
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
        print(
            f"    conflict={m.get('conflict_rate', float('nan')):.4f}   "
            f"mean_NN={m.get('mean_nn_distance', float('nan')):.2f} m   "
            f"P10_NN={m.get('p10_nn_distance', float('nan')):.2f} m   "
            f"same_cell={m.get('avg_same_cell_conflicts', float('nan')):.4f}"
        )
        print(
            f"    BLEU-2={m.get('BLEU_2', float('nan')):.4f}   "
            f"R_unsup={m.get('unsupported_transition_rate', float('nan')):.4f}   "
            f"NLL_trans={m.get('transition_nll', float('nan')):.4f}"
        )

    if train_histories:
        png_path, pdf_path = _save_training_convergence_figure(train_histories, OUTPUT_DIR)
        print(f"\n[PLOT] Training convergence → {png_path}")
        print(f"[PLOT] Training convergence → {pdf_path}")

    print(f"\n[DONE] Results saved to {OUTPUT_DIR}")
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trajectron++ benchmark — GPU-optimised (Salzmann et al., ECCV 2020)"
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Quick run: fewer scenes and epochs "
             "(N_EPOCHS=30, PATIENCE=5, MAX_TRAIN_SCENES=500).",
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
