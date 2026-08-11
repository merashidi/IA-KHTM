"""
khtm_model.py
=============
IA-KHTM — interaction-aware Kinematic High-level Traffic Model
--------------------------------------------------------------
Uses the full extracted multi-agent scenario pool per direction before evaluation.

**Split (default):** one vehicle-level manifest drives Voronoi (train GPS only)
and SA trajectory split. IA scenarios use a **temporally blocked** 80/20 split
(per ``run_id``, cut at the 80th percentile of scenario start frames) with a
buffer of ``SCENARIO_MIN_FUTURE_STEPS`` so train/eval forecast windows do not
overlap. Manifests are created automatically by
``data_split.ensure_split_manifest()`` when missing.
Set ``KHTM_LEGACY_SPLIT=1`` or ``run_all.py --legacy-split`` for random SA
splits, all-data Voronoi, and the old random IA scenario split.
Set ``KHTM_LEGACY_IA_SPLIT=1`` to restore only the random IA scenario split.

The single-agent model combines empirical transition memory, residual sequence
history, lateral/U-turn regularization, and speed-modulated directional
persistence.

Interaction model (gap + conflict + sharing):
    w_gap, w_conflict, cell_sharing_prob

Outputs:
    khtm_outputs/direction_{A,B}/...
"""

from __future__ import annotations

import json
import math
import os
import random
import time
import warnings
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import sys

# Differential evolution uses ``workers=-1`` for single- and interaction-phase
# calibration; objectives must be top-level picklable callables (see
# ``_SingleAgentObjective`` and ``_InteractionCalibrationObjective``).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from scipy.spatial.distance import jensenshannon
from scipy.optimize import differential_evolution
from scipy.stats import wasserstein_distance


def _differential_evolution(*args, **kwargs):
    """Like scipy.optimize.differential_evolution but silences the workers/updating UserWarning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*'workers' keyword has overridden updating.*",
            category=UserWarning,
        )
        return differential_evolution(*args, **kwargs)


# ============================================================
# Paths  ← edit if your layout differs
# ============================================================

SCRIPT_DIR   = Path(__file__).resolve().parent
_SCRIPT_DIR_STR = str(SCRIPT_DIR)
# Always prepend project root so nested shims (e.g. chennai local modules)
# cannot shadow core modules in spawned DE worker processes.
while _SCRIPT_DIR_STR in sys.path:
    sys.path.remove(_SCRIPT_DIR_STR)
sys.path.insert(0, _SCRIPT_DIR_STR)
OUTPUT_ROOT  = SCRIPT_DIR / "khtm_outputs"

VORONOI_JSON = {
    "A": SCRIPT_DIR / "voronoi_cells" / "voronoi_direction_A.json",
    "B": SCRIPT_DIR / "voronoi_cells" / "voronoi_direction_B.json",
}
TRAJ_JSON = {
    "A": SCRIPT_DIR / "cell_trajectories" / "trajectories_direction_A.json",
    "B": SCRIPT_DIR / "cell_trajectories" / "trajectories_direction_B.json",
}

# Multi-agent real-scenario tracks.
# CSV or Parquet; required columns:
#   run_id, frame_ID, object_ID, direction, x, y, speed, acceleration, cell_id
RAW_TRACKS_PATH  = SCRIPT_DIR / "data" / "tracks_with_cells.csv"
SCENARIOS_ENABLE = True   # set False to skip real-scenario evaluation

# Shared RNG seed (generation, train/eval split, DE defaults must stay aligned)
RANDOM_SEED = 42

# ── Scenario extraction settings ──────────────────────────────
SCENARIO_N_AGENTS          = 7
SCENARIO_RADIUS_M          = 20.0
SCENARIO_MIN_FUTURE_STEPS  = 60
SCENARIO_MAX_FUTURE_STEPS  = 120

# Common cell-step horizon for benchmark comparison (matches T_PRED in benchmarks)
BENCHMARK_EVAL_HORIZON     = SCENARIO_MIN_FUTURE_STEPS  # 60 steps (~6 s at 10 Hz)

# use the max allowed horizon when extracting raw future windows
SCENARIO_FUTURE_HORIZON    = SCENARIO_MAX_FUTURE_STEPS

# no hard cap; take all valid scenarios (see build_real_interaction_scenarios)
SCENARIO_MAX_SCENARIOS     = None

# simulate up to the same max horizon
SCENARIO_SIM_MAX_STEPS     = SCENARIO_MAX_FUTURE_STEPS

SCENARIO_TRAIN_FRACTION    = 0.80
SCENARIO_SPLIT_SEED        = RANDOM_SEED

# IA scenario split: temporal block + gap (frames). None → SCENARIO_MIN_FUTURE_STEPS.
# Gap discards scenarios whose forecast window would reach the eval time block.
IA_SCENARIO_TIME_GAP_FRAMES: Optional[int] = None

# Optional vehicle-level split manifest (strict protocol). When active, SA and IA
# splits are derived from the same train/eval vehicle lists instead of independent
# random shuffles. Default: Lebanon manifest (auto-created via data_split.py).
import importlib.util


def _load_project_data_split():
    """Load project-root ``data_split.py`` (never the Chennai shim)."""
    path = SCRIPT_DIR / "data_split.py"
    existing = sys.modules.get("data_split")
    if existing is not None and hasattr(existing, "DEFAULT_LEBANON_CSV"):
        return existing
    spec = importlib.util.spec_from_file_location("data_split", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load data_split from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["data_split"] = mod
    spec.loader.exec_module(mod)
    return mod


_ds = _load_project_data_split()
DEFAULT_LEBANON_CSV = _ds.DEFAULT_LEBANON_CSV
DEFAULT_LEBANON_MANIFEST = _ds.DEFAULT_LEBANON_MANIFEST
ensure_split_manifest = _ds.ensure_split_manifest
strict_split_enabled = _ds.strict_split_enabled

# Source CSV for vehicle length/width lookup (tracks_with_cells has no L/W columns)
SOURCE_TRAJECTORY_CSV = DEFAULT_LEBANON_CSV

VEHICLE_SPLIT_MANIFEST_PATH: Optional[Path] = DEFAULT_LEBANON_MANIFEST

# Lebanon tracks CSV uses run_id == 1 only. Set to None for multi-run datasets.
RAW_TRACKS_RUN_ID_FILTER: Optional[int] = _ds.LEBANON_RUN_IDS[0]

# total number of scenarios to use per direction after extraction
# None = use all available scenarios (then 80/20 split on that full pool)
# None = use all available scenarios (then 80/20 split on that full pool).
SCENARIO_TOTAL_TO_USE      = None

SCENARIO_COMPRESS_DUPL     = True
SCENARIO_SMOOTH_ABA        = False  # leave False unless you know you need it

# ── Calibration parameter bounds (7 SA parameters) ──
# Phase 1: single-agent parameters
SINGLE_AGENT_PARAM_NAMES = [
    "w_R",
    "w_hist_seq",
    "w_lateral",
    "w_uturn",
    "w_inertia",
    "lambda_hist",
    "tau",
]
SINGLE_AGENT_PARAM_BOUNDS = [
    (0.5,  5.0),   # w_R         empirical transition probability
    (0.0,  3.0),   # w_hist_seq  residual sequence-history memory
    (0.0,  2.0),   # w_lateral   penalize lateral movement
    (-3.0, 0.0),   # w_uturn     penalize immediate backtracking
    (0.0,  3.0),   # w_inertia   speed-modulated directional persistence
    (0.0,  1.0),   # lambda_hist history-memory trust
    (0.5,  3.0),   # tau         softmax temperature
]

# Differential-evolution generation caps (see calibrate_single_agent / calibrate_interaction_params)
SINGLE_AGENT_CALIB_MAXITER = 120
INTERACTION_CALIB_MAXITER = 40

# Higher-order cell-sequence memory (orders 2..MAX_HISTORY_ORDER)
MAX_HISTORY_ORDER = 3
# Fixed recency weight for geometric history_dir (reservation ranking only)
HISTORY_DIR_DECAY = 0.85

# Phase 2: interaction weights + cell sharing (reservation layer)
INTERACTION_WEIGHT_NAMES = [
    "w_gap",
    "w_conflict",
]

INTERACTION_PARAM_NAMES = INTERACTION_WEIGHT_NAMES + [
    "cell_sharing_prob",
]

INTERACTION_WEIGHT_BOUNDS = [
    (0.0, 1.5),   # w_gap       nearest-neighbor spacing
    (0.0, 1.5),   # w_conflict  close-proximity conflict risk
]

INTERACTION_PARAM_BOUNDS = INTERACTION_WEIGHT_BOUNDS + [
    (0.25, 0.60),  # cell_sharing_prob
]

# All parameter names (for sensitivity plots)
ALL_PARAM_NAMES = SINGLE_AGENT_PARAM_NAMES + INTERACTION_PARAM_NAMES
ALL_PARAM_BOUNDS = SINGLE_AGENT_PARAM_BOUNDS + INTERACTION_PARAM_BOUNDS

# ── Run label / output subfolder ──────────────────────────────
# khtm_outputs/direction_A/...
RUN_LABEL = ""
PROBE_STEP           = 5    # trajectory step used for candidate-prob debug plot

# ── Generation settings ───────────────────────────────────────
N_SAMPLE_PLOTS   = 5        # single-agent trajectory plots per direction
PLOT_DPI         = 1200
PLOT_FMT         = "png"

PLOT_LOCAL_WINDOW = True
LOCAL_PAD_M       = 25.0
LOCAL_MIN_SPAN_M  = 80.0

# ── Physics / scoring constants ───────────────────────────────
KINEMATIC_NOISE_SCALE        = 0.3

OCC_REPULSION_DECAY_M        = 6.0
CLOSE_PROXIMITY_THRESHOLD_M   = 2.5
CLOSE_PROXIMITY_SCORE_PENALTY = 0.0
FUTURE_CONFLICT_BETA         = 4.0

MULTIAGENT_DEBUG_REQUIRE_UNIQUE_ORIGINS = True

# ── Phase 3: reservation-based conflict resolution ───────────
RESERVATION_MAX_CANDIDATES   = 5
RESERVATION_STAY_IS_ALLOWED  = True
RESERVATION_STAY_PENALTY     = 0.35
RESERVATION_ALT_DECAY        = 0.85
RESERVATION_FORWARD_WEIGHT   = 0.35
RESERVATION_ALIGN_WEIGHT     = 0.25
RESERVATION_OCCUPIED_PENALTY = 0.20
CELL_SHARING_PROBABILITY_A     = 0.45
CELL_SHARING_PROBABILITY_B     = 0.60

# Weak-lane interaction feature scales
INTERACTION_GAIN               = 1.0
DEFAULT_TARGET_MEDIAN_NN_M     = 5.0

# Physical interaction feature scales
CONFLICT_RISK_SCALE_M = 2.5


def zero_interaction_weights(params: Dict[str, float]) -> Dict[str, float]:
    """Return a copy with all interaction softmax weights set to zero."""
    out = dict(params)
    for k in INTERACTION_WEIGHT_NAMES:
        out[k] = 0.0
    return out


# ============================================================
# Stdout mirror → log file
# ============================================================

class _Tee:
    """Write to both stdout and a file simultaneously."""
    def __init__(self, file_path: Path):
        self._file   = open(file_path, "w", buffering=1, encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout   = self

    def write(self, data):
        try:
            self._stdout.write(data)
        except (UnicodeEncodeError, UnicodeDecodeError):
            enc  = getattr(self._stdout, "encoding", None) or "ascii"
            safe = data.encode(enc, errors="replace").decode(enc, errors="replace")
            self._stdout.write(safe)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._stdout
        self._file.close()


# ============================================================
# Data loading
# ============================================================

def load_voronoi(path: Path) -> Tuple[np.ndarray, List[np.ndarray], Tuple]:
    with open(path) as f:
        data = json.load(f)
    centroids = np.array(data["centroids"], dtype=np.float64)
    polygons  = [np.array(p, dtype=np.float64) for p in data["polygons"]]
    bbox      = tuple(data["bbox"])
    print(f"[LOAD] {path.name}: {len(polygons)} cells")
    return centroids, polygons, bbox


def load_trajectories(path: Path) -> List[dict]:
    with open(path) as f:
        records = json.load(f)
    for r in records:
        if isinstance(r["cell_sequence"], str):
            r["cell_sequence"] = [int(x) for x in r["cell_sequence"].split(",") if x]
        else:
            r["cell_sequence"] = [int(x) for x in r["cell_sequence"]]
    print(f"[LOAD] {path.name}: {len(records)} trajectories")
    return records


def load_tracks_dataframe(path: Path) -> pd.DataFrame:
    """Load raw multi-agent tracks (CSV or Parquet)."""
    suf = path.suffix.lower()
    if suf == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    if RAW_TRACKS_RUN_ID_FILTER is not None and "run_id" in df.columns:
        df = df[df["run_id"] == RAW_TRACKS_RUN_ID_FILTER].reset_index(drop=True)
    return df


# ============================================================
# Training data structures
# ============================================================


def _nested_transition_count_dict() -> defaultdict:
    """Picklable factory for outer defaultdict in transition counts (DE uses multiprocessing)."""
    return defaultdict(int)


def build_transition_counts(trajectories: List[dict]) -> Dict[int, Dict[int, int]]:
    """f_ij = number of times cell i → j observed in training data."""
    counts: Dict[int, Dict[int, int]] = defaultdict(_nested_transition_count_dict)
    for rec in trajectories:
        seq = rec["cell_sequence"]
        for i in range(len(seq) - 1):
            counts[seq[i]][seq[i + 1]] += 1
    return counts


def sanitize_transition_counts(
    transition_counts: Dict[int, Dict[int, int]],
    n_cells: int,
) -> Dict[int, Dict[int, int]]:
    """Drop origins/targets outside ``[0, n_cells)`` (stale trajectory encodings)."""
    out: Dict[int, Dict[int, int]] = {}
    for i, targets in transition_counts.items():
        ii = int(i)
        if not (0 <= ii < n_cells):
            continue
        cleaned = {
            int(j): int(c)
            for j, c in targets.items()
            if 0 <= int(j) < n_cells and int(c) > 0
        }
        if cleaned:
            out[ii] = cleaned
    return out


def sanitize_higher_order_transition_counts(
    higher_order_counts: Dict[int, Dict[Tuple[int, ...], Dict[int, int]]],
    n_cells: int,
) -> Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]:
    """Drop higher-order histories/targets that reference invalid cell IDs."""
    out: Dict[int, Dict[Tuple[int, ...], Dict[int, int]]] = {}
    for order, hist_map in higher_order_counts.items():
        cleaned_order: Dict[Tuple[int, ...], Dict[int, int]] = {}
        for hist, targets in hist_map.items():
            if any((not (0 <= int(c) < n_cells)) for c in hist):
                continue
            cleaned_tgt = {
                int(j): int(c)
                for j, c in targets.items()
                if 0 <= int(j) < n_cells and int(c) > 0
            }
            if cleaned_tgt:
                cleaned_order[tuple(int(c) for c in hist)] = cleaned_tgt
        out[int(order)] = cleaned_order
    return out


def sanitize_cell_kinematics(
    cell_kinematics: Dict[int, Dict[str, float]],
    n_cells: int,
) -> Dict[int, Dict[str, float]]:
    return {
        int(i): kin
        for i, kin in cell_kinematics.items()
        if 0 <= int(i) < n_cells
    }


def sanitize_model_graph(
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Optional[Dict[int, List[int]]] = None,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    cell_kinematics: Optional[Dict[int, Dict[str, float]]] = None,
) -> Tuple[
    Dict[int, Dict[int, int]],
    Dict[int, List[int]],
    Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]],
    Optional[Dict[int, Dict[str, float]]],
]:
    """
    Align transition / neighbor / kinematics tables to the current Voronoi size.

    Stale ``cell_trajectories`` from an older grid can reference cell IDs ≥ n_cells;
    indexing those into ``centroids`` raises IndexError during generation.
    """
    n_cells = int(len(centroids))
    tc = sanitize_transition_counts(transition_counts, n_cells)
    nbrs = build_neighbor_set(tc)
    hoc = (
        sanitize_higher_order_transition_counts(higher_order_counts, n_cells)
        if higher_order_counts is not None
        else None
    )
    kin = (
        sanitize_cell_kinematics(cell_kinematics, n_cells)
        if cell_kinematics is not None
        else None
    )
    n_oob_tgt = sum(
        1
        for targets in transition_counts.values()
        for j in targets
        if int(j) < 0 or int(j) >= n_cells
    )
    n_oob_src = sum(
        1 for i in transition_counts if int(i) < 0 or int(i) >= n_cells
    )
    if n_oob_src > 0 or n_oob_tgt > 0:
        print(
            f"[SANITIZE] Dropped out-of-range cell IDs vs Voronoi n_cells={n_cells} "
            f"(oob_origins={n_oob_src}, oob_targets={n_oob_tgt}; "
            f"origins kept={len(tc)}/{len(transition_counts)})"
        )
    return tc, nbrs, hoc, kin


def filter_neighbors_in_bounds(
    neighbors: List[int],
    n_cells: int,
    *,
    curr_cell: Optional[int] = None,
) -> List[int]:
    """Keep neighbor IDs inside the centroid array; optionally require curr_cell valid."""
    if curr_cell is not None and not (0 <= int(curr_cell) < n_cells):
        return []
    return [int(j) for j in neighbors if 0 <= int(j) < n_cells]


def build_higher_order_transition_counts(
    trajectories: List[dict],
    max_order: int = MAX_HISTORY_ORDER,
) -> Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]:
    """
    Higher-order transition counts for history-conditioned memory.

    For order m: history = (c_{t-m+1}, ..., c_t), next = c_{t+1}.
    """
    counts_by_order: Dict[int, Dict[Tuple[int, ...], Dict[int, int]]] = {
        m: defaultdict(_nested_transition_count_dict)
        for m in range(2, max_order + 1)
    }

    for rec in trajectories:
        seq = rec["cell_sequence"]
        if len(seq) < 3:
            continue

        for t in range(len(seq) - 1):
            next_cell = int(seq[t + 1])

            for m in range(2, max_order + 1):
                start = t - m + 1
                if start < 0:
                    continue

                hist = tuple(int(c) for c in seq[start:t + 1])
                counts_by_order[m][hist][next_cell] += 1

    return counts_by_order


def build_cell_kinematics(trajectories: List[dict]) -> Dict[int, Dict[str, float]]:
    """
    Pool per-cell speed/acceleration observations across all trajectories.
    Returns: {cell_idx: {mean_v, std_v, mean_a, std_a}}
    """
    speeds_by_cell: Dict[int, List[float]] = defaultdict(list)
    accels_by_cell: Dict[int, List[float]] = defaultdict(list)

    for rec in trajectories:
        for cell_str, kin in rec.get("cell_stats", {}).items():
            idx = int(cell_str)
            speeds_by_cell[idx].append(float(kin["avg_speed"]))
            accels_by_cell[idx].append(float(kin["avg_acceleration"]))

    stats: Dict[int, Dict[str, float]] = {}
    for idx in speeds_by_cell:
        spd = np.array(speeds_by_cell[idx])
        acc = np.array(accels_by_cell[idx])
        stats[idx] = {
            "mean_v": float(np.mean(spd)),
            "std_v":  float(np.std(spd) + 1e-6),
            "mean_a": float(np.mean(acc)),
            "std_a":  float(np.std(acc) + 1e-6),
        }
    return stats


def build_neighbor_set(
    transition_counts: Dict[int, Dict[int, int]],
) -> Dict[int, List[int]]:
    """Neighbors of cell i = all cells j with at least one observed i→j transition."""
    return {i: list(targets.keys()) for i, targets in transition_counts.items()}


def compute_normalization_stats(trajectories: List[dict]) -> Dict[str, float]:
    """Global min/max for speed and acceleration normalisation."""
    all_speeds, all_accels = [], []
    for rec in trajectories:
        for kin in rec.get("cell_stats", {}).values():
            all_speeds.append(float(kin["avg_speed"]))
            all_accels.append(float(kin["avg_acceleration"]))
    if not all_speeds:
        return {"v_min": 0.0, "v_max": 1.0, "a_min": -1.0, "a_max": 1.0}
    return {
        "v_min": float(np.min(all_speeds)),
        "v_max": float(np.max(all_speeds)),
        "a_min": float(np.min(all_accels)),
        "a_max": float(np.max(all_accels)),
    }


def compute_step_length_stats(
    transition_counts: Dict[int, Dict[int, int]],
    centroids: np.ndarray,
) -> Tuple[float, float]:
    """Mean and std of Euclidean step lengths over all observed transitions."""
    lengths = [
        float(np.linalg.norm(centroids[j] - centroids[i]))
        for i, targets in transition_counts.items()
        for j in targets
        if i < len(centroids) and j < len(centroids)
    ]
    if not lengths:
        return 0.0, 1.0
    arr = np.array(lengths, dtype=float)
    return float(arr.mean()), float(arr.std() + 1e-6)


def build_length_stats_by_origin(
    trajectories: List[dict],
) -> Dict[int, List[int]]:
    """Origin cell → list of observed trajectory lengths (in cells)."""
    out: Dict[int, List[int]] = defaultdict(list)
    for rec in trajectories:
        seq = rec["cell_sequence"]
        if len(seq) >= 2:
            out[seq[0]].append(len(seq))
    return out


def build_distance_stats_by_origin(
    trajectories: List[dict],
    centroids: np.ndarray,
) -> Dict[int, List[float]]:
    """Origin cell → list of observed total travel distances (metres)."""
    out: Dict[int, List[float]] = defaultdict(list)
    for rec in trajectories:
        seq = rec["cell_sequence"]
        if len(seq) < 2:
            continue
        dist = 0.0
        for i in range(len(seq) - 1):
            if seq[i] < len(centroids) and seq[i + 1] < len(centroids):
                dist += float(np.linalg.norm(centroids[seq[i + 1]] - centroids[seq[i]]))
        out[seq[0]].append(dist)
    return out


def build_origin_classes(
    trajectories: List[dict],
    centroids: np.ndarray,
    n_bins: int = 3,
) -> Dict[int, int]:
    """
    Assign each observed origin cell to one of n_bins lateral bands
    (based on centroid y-coordinate).  Used as fallback for length/distance
    statistics when a specific origin has too few observations.
    """
    origins = sorted(set(
        rec["cell_sequence"][0]
        for rec in trajectories
        if len(rec["cell_sequence"]) >= 2
    ))
    if not origins:
        return {}
    y_vals = np.array([centroids[o][1] for o in origins], dtype=float)
    bins   = np.quantile(y_vals, np.linspace(0, 1, n_bins + 1))
    cls_map: Dict[int, int] = {}
    for o in origins:
        y   = centroids[o][1]
        cls = min(n_bins - 1, int(np.searchsorted(bins[1:], y, side="right")))
        cls_map[o] = cls
    return cls_map


def build_length_stats_by_origin_class(
    trajectories: List[dict],
    origin_class_map: Dict[int, int],
) -> Dict[int, List[int]]:
    """Origin class → list of observed trajectory lengths (fallback)."""
    out: Dict[int, List[int]] = defaultdict(list)
    for rec in trajectories:
        seq = rec["cell_sequence"]
        if len(seq) >= 2:
            cls = origin_class_map.get(seq[0], 0)
            out[cls].append(len(seq))
    return out


def compute_group_centroid(current_cells: List[int], centroids: np.ndarray) -> np.ndarray:
    valid = [c for c in current_cells if c is not None and 0 <= c < len(centroids)]
    if not valid:
        return np.zeros(2, dtype=float)
    return centroids[valid].mean(axis=0)


def build_occupancy(current_cells: List[int]) -> Dict[int, int]:
    occ: Dict[int, int] = defaultdict(int)
    for c in current_cells:
        if c is not None and c >= 0:
            occ[int(c)] += 1
    return dict(occ)


# ============================================================
# Model components — math utilities
# ============================================================

def normalize_vec(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return np.zeros(2) if norm < 1e-10 else v / norm


def safe_unit_vector(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    return np.zeros_like(vec) if n < 1e-9 else vec / n


def compute_empirical_logprob(
    cell_i: int,
    neighbors: List[int],
    transition_counts: Dict[int, Dict[int, int]],
    eps: float = 1e-9,
) -> Dict[int, float]:
    """
    phi_R(i,j) = log( (f_ij + eps) / (sum_k f_ik + eps*|N(i)|) )

    Log of the smoothed empirical transition probability.
    Serves as the backbone feature: strong for frequently observed moves,
    weak (negative) for rare ones.
    """
    counts = np.array(
        [transition_counts.get(cell_i, {}).get(j, 0) for j in neighbors],
        dtype=float,
    )
    denom = counts.sum() + eps * len(neighbors)
    probs = (counts + eps) / denom
    return {j: float(np.log(p)) for j, p in zip(neighbors, probs)}


def compute_history_logprob_backoff(
    recent_cells: List[int],
    neighbors: List[int],
    transition_counts: Dict[int, Dict[int, int]],
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]],
    lambda_hist: float = 0.5,
    max_order: int = MAX_HISTORY_ORDER,
    eps: float = 1e-9,
) -> Dict[int, float]:
    """
    Backoff-smoothed higher-order transition log probability log P_hist(j).

    P_hist(j) blends first-order P_1(j | c_t) with higher-order backoff estimates.
    Callers use history_delta = log P_hist(j) - log P_1(j) so w_R and w_hist_seq
    do not double-count the same first-order transition mass.
    """
    if not recent_cells:
        return {j: math.log(1.0 / max(len(neighbors), 1)) for j in neighbors}

    current_cell = int(recent_cells[-1])

    first_counts = np.array(
        [transition_counts.get(current_cell, {}).get(j, 0) for j in neighbors],
        dtype=float,
    )
    first_denom = first_counts.sum() + eps * len(neighbors)
    p_first = {
        j: float((cnt + eps) / first_denom)
        for j, cnt in zip(neighbors, first_counts)
    }

    if higher_order_counts is None:
        return {j: float(math.log(max(p_first[j], eps))) for j in neighbors}

    max_m = min(max_order, len(recent_cells))
    p_backoff = dict(p_first)

    for m in range(2, max_m + 1):
        hist = tuple(int(c) for c in recent_cells[-m:])
        target_counts = higher_order_counts.get(m, {}).get(hist, {})
        total = float(sum(target_counts.values()))

        if total <= 0:
            continue

        data_trust = total / (total + 5.0)
        blend = lambda_hist * data_trust

        p_m_raw = {
            j: float((target_counts.get(j, 0) + eps) / (total + eps * len(neighbors)))
            for j in neighbors
        }

        p_backoff = {
            j: float(blend * p_m_raw[j] + (1.0 - blend) * p_backoff[j])
            for j in neighbors
        }

    return {j: float(math.log(max(p_backoff[j], eps))) for j in neighbors}


# ── Interaction sub-features ──────────────────────────────────

def _gather_other_positions(
    other_cells: List[int],
    centroids: np.ndarray,
) -> List[np.ndarray]:
    """Other agents' positions at the current snapshot."""
    positions: List[np.ndarray] = []

    for other_cell in other_cells:
        oi = int(other_cell)
        if 0 <= oi < len(centroids):
            positions.append(np.asarray(centroids[oi], dtype=float))

    return positions


def compute_gap_score(
    cand_xy: np.ndarray,
    other_positions: List[np.ndarray],
    target_median_nn: float,
) -> float:
    """
    Prefer a realistic target spacing (median NN from calibration scenarios).
    Returns negative squared relative deviation from the target.
    """
    if not other_positions or target_median_nn is None or target_median_nn <= 0.0:
        return 0.0
    nn_dist = min(float(np.linalg.norm(cand_xy - p)) for p in other_positions)
    rel = (nn_dist - float(target_median_nn)) / (float(target_median_nn) + 1e-6)
    return float(-rel * rel)


def compute_conflict_risk(
    cand_xy: np.ndarray,
    other_positions: List[np.ndarray],
    dist_scale: float = CONFLICT_RISK_SCALE_M,
) -> float:
    """
    Penalize candidates that are extremely close to another vehicle.

    conflict_risk = -exp(-d_NN / d_c)

    Values:
      close to -1  -> very close / high conflict risk
      close to  0  -> sufficiently far
    """
    if not other_positions:
        return 0.0

    nn_dist = min(float(np.linalg.norm(cand_xy - p)) for p in other_positions)
    return float(-np.exp(-nn_dist / max(dist_scale, 1e-6)))


# ── Feature computation ───────────────────────────────────────

def compute_features_single(
    cell_i: int,
    neighbors: List[int],
    centroids: np.ndarray,
    heading: np.ndarray,
    history_dir: np.ndarray,
    prev_cell: Optional[int],
    v_norm: float,
    a_norm: float,
    mean_step_len: float,
    std_step_len: float,
    transition_counts: Optional[Dict[int, Dict[int, int]]] = None,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    recent_cells: Optional[List[int]] = None,
    lambda_hist: float = 0.0,
    max_history_order: int = MAX_HISTORY_ORDER,
) -> Dict[int, Dict[str, float]]:
    """Single-agent features only — no occupancy, no interaction terms."""
    feats: Dict[int, Dict[str, float]] = {}
    has_heading = np.linalg.norm(heading) > 1e-10

    if (
        transition_counts is not None
        and recent_cells is not None
        and len(recent_cells) >= 2
    ):
        hist_logprob = compute_history_logprob_backoff(
            recent_cells=recent_cells,
            neighbors=neighbors,
            transition_counts=transition_counts,
            higher_order_counts=higher_order_counts,
            lambda_hist=lambda_hist,
            max_order=max_history_order,
        )
    else:
        hist_logprob = {j: 0.0 for j in neighbors}

    phi_R_first = (
        compute_empirical_logprob(cell_i, neighbors, transition_counts)
        if transition_counts is not None
        else {j: 0.0 for j in neighbors}
    )

    for j in neighbors:
        if not (0 <= int(j) < len(centroids)) or not (0 <= int(cell_i) < len(centroids)):
            continue
        move = centroids[j] - centroids[cell_i]
        u_ij = normalize_vec(move)

        directional_alignment = float(np.dot(heading, u_ij)) if has_heading else 0.0
        sin_lat = math.sqrt(max(0.0, 1.0 - directional_alignment ** 2))
        history_delta = float(hist_logprob[j] - phi_R_first[j])

        inertia_align = float(v_norm * directional_alignment)

        feats[j] = {
            "history_logprob": hist_logprob[j],
            "history_delta": history_delta,
            "lateral_penalty": -sin_lat,
            "u_turn": 1.0 if (prev_cell is not None and j == prev_cell) else 0.0,
            "inertia_align": inertia_align,
        }
    return feats


def compute_features_interaction(
    cell_i: int,
    neighbors: List[int],
    centroids: np.ndarray,
    heading: np.ndarray,
    history_dir: np.ndarray,
    prev_cell: Optional[int],
    v_norm: float,
    a_norm: float,
    mean_step_len: float,
    std_step_len: float,
    occupied_cells_now: Optional[Dict[int, int]] = None,
    other_cells: Optional[List[int]] = None,
    other_prev_cells: Optional[List[Optional[int]]] = None,
    other_speeds: Optional[List[float]] = None,
    ego_speed_mps: Optional[float] = None,
    direction_label: str = "A",
    target_median_nn: Optional[float] = None,
    cell_kinematics: Optional[Dict[int, Dict[str, float]]] = None,
    norm_stats: Optional[Dict[str, float]] = None,
    transition_counts: Optional[Dict[int, Dict[int, int]]] = None,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    recent_cells: Optional[List[int]] = None,
    lambda_hist: float = 0.0,
    max_history_order: int = MAX_HISTORY_ORDER,
) -> Dict[int, Dict[str, float]]:
    """Single-agent block plus physical multi-agent interaction features."""
    _ = (
        direction_label, occupied_cells_now, history_dir,
        other_prev_cells, other_speeds, ego_speed_mps,
        cell_kinematics, norm_stats,
    )
    feats = compute_features_single(
        cell_i, neighbors, centroids, heading, history_dir,
        prev_cell, v_norm, a_norm, mean_step_len, std_step_len,
        transition_counts=transition_counts,
        higher_order_counts=higher_order_counts,
        recent_cells=recent_cells,
        lambda_hist=lambda_hist,
        max_history_order=max_history_order,
    )

    oc = other_cells or []
    other_positions = _gather_other_positions(
        other_cells=oc,
        centroids=centroids,
    )

    if target_median_nn is None:
        target_median_nn = DEFAULT_TARGET_MEDIAN_NN_M

    for j in neighbors:
        if j not in feats:
            continue
        if not (0 <= int(j) < len(centroids)):
            continue
        cand_xy = np.asarray(centroids[j], dtype=float)

        feats[j]["gap_score"] = compute_gap_score(
            cand_xy, other_positions, float(target_median_nn),
        )

        feats[j]["conflict_risk"] = compute_conflict_risk(
            cand_xy=cand_xy,
            other_positions=other_positions,
            dist_scale=CONFLICT_RISK_SCALE_M,
        )

    return feats


def zscore_feature_dict(
    neighbors: List[int],
    feats: Dict[int, Dict[str, float]],
    keys: List[str],
) -> Dict[str, Dict[int, float]]:
    """Z-score each interaction feature across neighbor candidates."""
    out: Dict[str, Dict[int, float]] = {}
    for k in keys:
        arr = np.array([feats[j][k] for j in neighbors], dtype=float)
        mu = float(arr.mean())
        sigma = float(arr.std() + 1e-6)
        out[k] = {j: float((feats[j][k] - mu) / sigma) for j in neighbors}
    return out


def estimate_real_nn_spacing_targets(
    scenarios: List[Dict[str, Any]],
    centroids: np.ndarray,
) -> Dict[str, float]:
    """Median/mean nearest-neighbour distance from real multi-agent scenarios."""
    nn_dists: List[float] = []
    for sc in scenarios:
        real_group = sc.get("real_future_cells") or []
        if len(real_group) < 2:
            continue
        max_len = max(len(seq) for seq in real_group)
        for t in range(max_len):
            positions: List[np.ndarray] = []
            for seq in real_group:
                if t >= len(seq):
                    continue
                c = int(seq[t])
                if 0 <= c < len(centroids):
                    positions.append(np.asarray(centroids[c], dtype=float))
            if len(positions) < 2:
                continue
            for i, pi in enumerate(positions):
                others = [float(np.linalg.norm(pi - pj)) for j, pj in enumerate(positions) if j != i]
                if others:
                    nn_dists.append(min(others))

    if not nn_dists:
        return {
            "target_median_nn": DEFAULT_TARGET_MEDIAN_NN_M,
            "target_mean_nn": DEFAULT_TARGET_MEDIAN_NN_M,
        }
    arr = np.asarray(nn_dists, dtype=float)
    return {
        "target_median_nn": float(np.median(arr)),
        "target_mean_nn": float(np.mean(arr)),
    }


# ── Transition probability scorers ────────────────────────────

def apply_close_proximity_score_penalty(
    neighbors: List[int],
    cell_i: int,
    centroids: np.ndarray,
    occupied_cells_now: Optional[Dict[int, int]],
    scores: Dict[int, float],
    threshold_m: float = CLOSE_PROXIMITY_THRESHOLD_M,
    penalty: float = CLOSE_PROXIMITY_SCORE_PENALTY,
) -> None:
    """
    Subtract a fixed penalty from the score of any candidate cell whose centroid
    is within threshold_m metres of any currently occupied cell centroid.
    """
    if not occupied_cells_now:
        return
    for j in neighbors:
        if j < 0 or j >= len(centroids):
            continue
        pos_j = centroids[j]
        d_min = float("inf")
        for c, cnt in occupied_cells_now.items():
            if cnt <= 0:
                continue
            if c == cell_i and cnt <= 1:
                continue
            if c < 0 or c >= len(centroids):
                continue
            d = float(np.linalg.norm(pos_j - centroids[c]))
            if d < d_min:
                d_min = d
        if d_min < threshold_m:
            scores[j] -= penalty


def compute_transition_probs_single(
    cell_i: int,
    neighbors: List[int],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    heading: np.ndarray,
    v_norm: float,
    a_norm: float,
    prev_cell: Optional[int],
    history_dir: np.ndarray,
    params: Dict[str, float],
    mean_step_len: float = 0.0,
    std_step_len: float = 1.0,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    recent_cells: Optional[List[int]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
) -> Dict[int, float]:
    """Single-agent softmax over candidate cells."""
    if not neighbors:
        return {}

    tau   = params.get("tau", 1.0)
    w_hist = float(params.get("w_hist_seq", params.get("w_history", 0.0)))
    lam_hist = float(params.get("lambda_hist", params.get("lambda", 0.0)))
    phi_R = compute_empirical_logprob(cell_i, neighbors, transition_counts)
    feats = compute_features_single(
        cell_i, neighbors, centroids, heading, history_dir,
        prev_cell, v_norm, a_norm, mean_step_len, std_step_len,
        transition_counts=transition_counts,
        higher_order_counts=higher_order_counts,
        recent_cells=recent_cells,
        lambda_hist=lam_hist,
        max_history_order=max_history_order,
    )

    scores: Dict[int, float] = {}
    for j in neighbors:
        scores[j] = (
            params["w_R"] * phi_R[j]
            + w_hist * feats[j]["history_delta"]
            + params["w_lateral"] * feats[j]["lateral_penalty"]
            + params["w_uturn"] * feats[j]["u_turn"]
            + params["w_inertia"] * feats[j]["inertia_align"]
        )

    vals = np.array(list(scores.values()), dtype=float)
    vals -= vals.max()
    exps = np.exp(vals / max(tau, 1e-8))
    z    = exps.sum()
    if z < 1e-12:
        n = len(neighbors)
        return {j: 1.0 / n for j in neighbors}
    return {j: float(v / z) for j, v in zip(neighbors, exps)}


def compute_transition_probs_interaction(
    cell_i: int,
    neighbors: List[int],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    heading: np.ndarray,
    v_norm: float,
    a_norm: float,
    prev_cell: Optional[int],
    history_dir: np.ndarray,
    params: Dict[str, float],
    mean_step_len: float = 0.0,
    std_step_len: float = 1.0,
    occupied_cells_now: Optional[Dict[int, int]] = None,
    other_cells: Optional[List[int]] = None,
    other_prev_cells: Optional[List[Optional[int]]] = None,
    other_speeds: Optional[List[float]] = None,
    ego_speed_mps: Optional[float] = None,
    direction_label: str = "A",
    cell_kinematics: Optional[Dict[int, Dict[str, float]]] = None,
    norm_stats: Optional[Dict[str, float]] = None,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    recent_cells: Optional[List[int]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
) -> Dict[int, float]:
    """
    Interaction-aware softmax: single-agent backbone + z-scored weak-lane features.
    """
    if not neighbors:
        return {}

    tau = params.get("tau", 1.0)
    w_hist = float(params.get("w_hist_seq", params.get("w_history", 0.0)))
    lam_hist = float(params.get("lambda_hist", params.get("lambda", 0.0)))
    target_median_nn = params.get("target_median_nn", params.get("target_mean_nn"))
    phi_R = compute_empirical_logprob(cell_i, neighbors, transition_counts)
    feats = compute_features_interaction(
        cell_i, neighbors, centroids, heading, history_dir,
        prev_cell, v_norm, a_norm, mean_step_len, std_step_len,
        occupied_cells_now, other_cells, other_prev_cells,
        other_speeds=other_speeds,
        ego_speed_mps=ego_speed_mps,
        direction_label=direction_label,
        target_median_nn=target_median_nn,
        cell_kinematics=cell_kinematics,
        norm_stats=norm_stats,
        transition_counts=transition_counts,
        higher_order_counts=higher_order_counts,
        recent_cells=recent_cells,
        lambda_hist=lam_hist,
        max_history_order=max_history_order,
    )

    interaction_keys = [
        "gap_score",
        "conflict_risk",
    ]
    interaction_norm = zscore_feature_dict(neighbors, feats, interaction_keys)

    scores: Dict[int, float] = {}
    for j in neighbors:
        scores[j] = (
            params["w_R"] * phi_R[j]
            + w_hist * feats[j]["history_delta"]
            + params["w_lateral"] * feats[j]["lateral_penalty"]
            + params["w_uturn"] * feats[j]["u_turn"]
            + params["w_inertia"] * feats[j]["inertia_align"]
        )
        interaction_score = INTERACTION_GAIN * (
            params.get("w_gap", 0.0)      * interaction_norm["gap_score"][j]
            + params.get("w_conflict", 0.0) * interaction_norm["conflict_risk"][j]
        )
        scores[j] += interaction_score

    apply_close_proximity_score_penalty(
        neighbors, cell_i, centroids, occupied_cells_now, scores,
    )

    vals = np.array(list(scores.values()), dtype=float)
    vals -= vals.max()
    exps = np.exp(vals / max(tau, 1e-8))
    z = exps.sum()
    if z < 1e-12:
        n = len(neighbors)
        return {j: 1.0 / n for j in neighbors}
    return {j: float(v / z) for j, v in zip(neighbors, exps)}



# ============================================================
# History direction update
# ============================================================

def update_history_direction(
    history_dir: np.ndarray,
    prev_centroid: np.ndarray,
    curr_centroid: np.ndarray,
    lam: float,
    step: int,
) -> np.ndarray:
    """
    Recency-weighted running direction:
        d_i = normalize(lambda * d_{i-1} + (x_{c_i} - x_{c_{i-1}}))
    """
    return normalize_vec(lam * history_dir + (curr_centroid - prev_centroid))


# ============================================================
# Single-agent trajectory generation
# ============================================================

def generate_trajectory(
    origin_cell: int,
    init_speed: float,
    init_accel: float,
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    params: Dict[str, float],
    mean_step_len: float = 0.0,
    std_step_len: float = 1.0,
    max_steps: int = 200,
    rng: Optional[np.random.Generator] = None,
    lengths_by_origin: Optional[Dict[int, List[int]]] = None,
    origin_class_map: Optional[Dict[int, int]] = None,
    lengths_by_class: Optional[Dict[int, List[int]]] = None,
    distance_by_origin: Optional[Dict[int, List[float]]] = None,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
) -> List[int]:
    """
    Generate one trajectory as a sequence of cell indices.

    At each step:
      1. Look up neighbours of current cell.
      2. Compute transition scores → softmax probabilities.
      3. Sample next cell.
      4. Update heading, history direction, and motion state.
      5. Repeat until boundary, target length reached, distance cap,
         or anti-cycle trigger fires.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    # ── Sample a realistic target length ──────────────────────
    cell_lengths = (lengths_by_origin or {}).get(origin_cell, [])
    if len(cell_lengths) >= 10:
        arr = cell_lengths
    elif origin_class_map is not None and lengths_by_class is not None:
        arr = lengths_by_class.get(origin_class_map.get(origin_cell, 0), [])
    else:
        arr = cell_lengths

    target_len = max_steps
    if arr:
        target_len = max(2, min(int(rng.choice(arr)), max_steps))

    # ── Maximum plausible cumulative distance (95th percentile) ─
    max_plausible_dist = float("inf")
    if distance_by_origin is not None and origin_cell in distance_by_origin:
        vals = distance_by_origin[origin_cell]
        if vals:
            max_plausible_dist = float(np.percentile(vals, 95))

    lam   = HISTORY_DIR_DECAY
    v_min, v_max = norm_stats["v_min"], norm_stats["v_max"]
    a_min, a_max = norm_stats["a_min"], norm_stats["a_max"]

    def norm_v(v):
        return (v - v_min) / (v_max - v_min + 1e-10)

    def norm_a(a):
        return 2.0 * (a - a_min) / (a_max - a_min + 1e-10) - 1.0

    trajectory   = [origin_cell]
    prev_cell    = None
    curr_cell    = origin_cell
    heading      = np.zeros(2)
    history_dir  = np.zeros(2)
    curr_v       = init_speed
    curr_a       = init_accel
    cum_dist     = 0.0

    edge_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    visit_counts: Dict[int, int]            = defaultdict(int)
    visit_counts[origin_cell]               = 1

    for step in range(target_len - 1):
        remaining = target_len - len(trajectory)
        if remaining <= 0:
            break
        # Soft early stopping near the target
        if remaining <= 3:
            if rng.random() < {3: 0.15, 2: 0.35, 1: 0.70}.get(remaining, 0.0):
                break

        nbrs = filter_neighbors_in_bounds(
            neighbors.get(curr_cell, []),
            len(centroids),
            curr_cell=curr_cell,
        )
        if not nbrs:
            break

        probs = compute_transition_probs_single(
            cell_i=curr_cell, neighbors=nbrs, centroids=centroids,
            transition_counts=transition_counts, heading=heading,
            v_norm=norm_v(curr_v), a_norm=norm_a(curr_a),
            prev_cell=prev_cell, history_dir=history_dir, params=params,
            mean_step_len=mean_step_len, std_step_len=std_step_len,
            higher_order_counts=higher_order_counts,
            recent_cells=trajectory,
            max_history_order=max_history_order,
        )

        cells_list = list(probs.keys())
        probs_arr  = np.array([probs[j] for j in cells_list])
        probs_arr /= probs_arr.sum()
        next_cell  = int(rng.choice(cells_list, p=probs_arr))

        # Anti-cycle guards
        edge = (curr_cell, next_cell)
        edge_counts[edge] += 1
        if edge_counts[edge] >= 3:
            break
        visit_counts[next_cell] += 1
        if visit_counts[next_cell] >= 4:
            break

        prev_cent = centroids[curr_cell]
        next_cent = centroids[next_cell]
        cum_dist += float(np.linalg.norm(next_cent - prev_cent))
        if cum_dist > max_plausible_dist:
            break

        new_heading = normalize_vec(next_cent - prev_cent)
        if step == 0:
            heading     = new_heading
            history_dir = new_heading
        else:
            history_dir = update_history_direction(history_dir, prev_cent, next_cent, lam, step)
            heading     = new_heading

        kin = cell_kinematics.get(next_cell)
        if kin is not None:
            curr_v = max(0.0, float(rng.normal(kin["mean_v"], kin["std_v"] * KINEMATIC_NOISE_SCALE)))
            curr_a = float(rng.normal(kin["mean_a"], kin["std_a"] * KINEMATIC_NOISE_SCALE))

        prev_cell = curr_cell
        curr_cell = next_cell
        trajectory.append(next_cell)

    return trajectory


# ============================================================
# Multi-agent trajectory generation
# ============================================================

def other_agents_current_and_prev_cells(
    curr_cells: List[int],
    prev_cells: List[Optional[int]],
    ego_idx: int,
) -> Tuple[List[int], List[Optional[int]]]:
    other_cells: List[int] = []
    other_prev:  List[Optional[int]] = []
    for k in range(len(curr_cells)):
        if k == ego_idx:
            continue
        other_cells.append(int(curr_cells[k]))
        pv = prev_cells[k]
        other_prev.append(None if pv is None else int(pv))
    return other_cells, other_prev


def other_agents_current_prev_and_speeds(
    curr_cells: List[int],
    prev_cells: List[Optional[int]],
    speeds: List[float],
    ego_idx: int,
) -> Tuple[List[int], List[Optional[int]], List[float]]:
    other_cells, other_prev = other_agents_current_and_prev_cells(
        curr_cells, prev_cells, ego_idx,
    )
    other_speeds = [float(speeds[k]) for k in range(len(speeds)) if k != ego_idx]
    return other_cells, other_prev, other_speeds


def other_agents_cells_prev_from_trajs(
    group_trajs: List[List[int]],
    step: int,
    ego_idx: int,
) -> Tuple[List[int], List[int]]:
    """Other agents' cells at `step` and step-1, from a synchronous group trajectory record."""
    other_cells: List[int] = []
    other_prev:  List[int] = []
    for k in range(len(group_trajs)):
        if k == ego_idx:
            continue
        tr = group_trajs[k]
        if not tr:
            continue
        i_cur = min(step, len(tr) - 1)
        other_cells.append(int(tr[i_cur]))
        i_prev = min(step - 1, len(tr) - 1) if step > 0 else 0
        other_prev.append(int(tr[i_prev]))
    return other_cells, other_prev


def compute_motion_state_for_candidate(
    curr_cell: int,
    next_cell: int,
    current_heading: np.ndarray,
    current_history: np.ndarray,
    current_v: float,
    current_a: float,
    prev_cell: Optional[int],
    centroids: np.ndarray,
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    lam: float,
    step: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Recompute heading/history/v/a for a chosen next cell.
    """
    prev_cent = centroids[curr_cell]
    next_cent = centroids[next_cell]

    new_heading = normalize_vec(next_cent - prev_cent)
    new_history = (
        new_heading if step == 0
        else update_history_direction(current_history, prev_cent, next_cent, lam, step)
    )

    kin = cell_kinematics.get(next_cell)
    if kin is not None:
        new_v = max(0.0, float(rng.normal(kin["mean_v"], kin["std_v"] * KINEMATIC_NOISE_SCALE)))
        new_a = float(rng.normal(kin["mean_a"], kin["std_a"] * KINEMATIC_NOISE_SCALE))
    else:
        new_v, new_a = current_v, current_a

    return new_heading, new_history, new_v, new_a


def build_ranked_candidate_list(
    probs: Dict[int, float],
    curr_cell: int,
    centroids: np.ndarray,
    heading: np.ndarray,
    history_dir: np.ndarray,
    max_candidates: int = RESERVATION_MAX_CANDIDATES,
    allow_stay: bool = RESERVATION_STAY_IS_ALLOWED,
) -> List[Tuple[int, float]]:
    """
    Return ranked candidates as [(cell, priority_score), ...].

    Priority score is based on:
    - log probability
    - forwardness w.r.t. current heading
    - alignment with history direction
    """
    ranked: List[Tuple[int, float]] = []

    for j, p in probs.items():
        if p <= 0.0:
            continue

        move = centroids[j] - centroids[curr_cell]
        u = normalize_vec(move)

        forwardness = float(np.dot(heading, u)) if np.linalg.norm(heading) > 1e-10 else 0.0
        hist_align  = float(np.dot(history_dir, u)) if np.linalg.norm(history_dir) > 1e-10 else 0.0

        priority = (
            math.log(max(p, 1e-12))
            + RESERVATION_FORWARD_WEIGHT * forwardness
            + RESERVATION_ALIGN_WEIGHT * hist_align
        )
        ranked.append((int(j), float(priority)))

    if allow_stay:
        stay_priority = math.log(max(probs.get(curr_cell, 1e-12), 1e-12)) - RESERVATION_STAY_PENALTY
        ranked.append((int(curr_cell), float(stay_priority)))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked[:max_candidates]


def reservation_assign_next_cells(
    curr_cells: List[int],
    ranked_candidates: List[List[Tuple[int, float]]],
    centroids: np.ndarray,
    rng: np.random.Generator,
    cell_sharing_prob: float = 0.5,
) -> List[int]:
    """
    Reservation-based conflict resolution.

    Agents compete for cells.
    Winners keep the cell.
    Losers may share the cell (probabilistically) or try their next-best candidate.
    """
    n_agents = len(curr_cells)
    assigned: List[Optional[int]] = [None] * n_agents
    next_choice_idx = [0] * n_agents
    unresolved = set(range(n_agents))

    while unresolved:
        claims: Dict[int, List[Tuple[int, float]]] = defaultdict(list)

        for m in list(unresolved):
            cand_list = ranked_candidates[m]

            # Advance until a usable candidate exists
            while next_choice_idx[m] < len(cand_list):
                cell_j, base_priority = cand_list[next_choice_idx[m]]

                # Small penalty for choosing a currently occupied cell of another agent
                occupied_by_other = any(
                    (cell_j == curr_cells[k]) for k in range(n_agents) if k != m
                )
                adjusted_priority = base_priority - (
                    RESERVATION_OCCUPIED_PENALTY if occupied_by_other else 0.0
                )

                claims[cell_j].append((m, adjusted_priority))
                break

            if next_choice_idx[m] >= len(cand_list):
                # fallback: stay in place
                assigned[m] = int(curr_cells[m])

        # remove already assigned fallback agents
        unresolved = {m for m in unresolved if assigned[m] is None}
        if not unresolved:
            break

        any_progress = False

        for cell_j, contenders in claims.items():
            contenders.sort(key=lambda x: x[1], reverse=True)
            winner, _ = contenders[0]

            if assigned[winner] is None:
                assigned[winner] = int(cell_j)
                any_progress = True

            for loser, _ in contenders[1:]:
                if assigned[loser] is not None:
                    continue

                # probabilistic sharing instead of always forcing fallback
                if rng.random() < cell_sharing_prob:
                    assigned[loser] = int(cell_j)
                    any_progress = True
                else:
                    next_choice_idx[loser] += 1

        unresolved = {m for m in unresolved if assigned[m] is None}

        if not any_progress:
            # safety fallback
            for m in unresolved:
                assigned[m] = int(curr_cells[m])
            break

    return [int(c) for c in assigned]


def generate_group_trajectories(
    origin_cells: List[int],
    init_speeds: List[float],
    init_accels: List[float],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    params: Dict[str, float],
    mean_step_len: float,
    std_step_len: float,
    max_steps: int = 120,
    rng: Optional[np.random.Generator] = None,
    direction_label: str = "A",
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
) -> List[List[int]]:
    """
    Synchronous multi-agent generation with:
      Stage A — compute transition probabilities and ranked candidate lists (same snapshot).
      Stage B — reservation-based assignment (agents compete for next cells).
      Stage C — synchronous state update.

    Vehicles can still share cells; contested targets are resolved via ranked fallbacks.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    cell_sharing_prob = params.get(
        "cell_sharing_prob",
        CELL_SHARING_PROBABILITY_A if direction_label == "A" else CELL_SHARING_PROBABILITY_B,
    )

    n_agents = len(origin_cells)
    lam      = HISTORY_DIR_DECAY
    v_min, v_max = norm_stats["v_min"], norm_stats["v_max"]
    a_min, a_max = norm_stats["a_min"], norm_stats["a_max"]

    def norm_v(v):
        return (v - v_min) / (v_max - v_min + 1e-10)

    def norm_a(a):
        return 2.0 * (a - a_min) / (a_max - a_min + 1e-10) - 1.0

    trajectories = [[c] for c in origin_cells]
    curr_cells   = list(origin_cells)
    prev_cells: List[Optional[int]] = list(origin_cells)
    headings     = [np.zeros(2) for _ in range(n_agents)]
    histories    = [np.zeros(2) for _ in range(n_agents)]
    curr_vs      = list(init_speeds)
    curr_as      = list(init_accels)

    for step in range(max_steps):
        occ_now      = build_occupancy(curr_cells)
        sampled_next = [None] * n_agents
        sampled_head = [None] * n_agents
        sampled_hist = [None] * n_agents
        sampled_v    = [None] * n_agents
        sampled_a    = [None] * n_agents

        # ── Stage A: compute ranked candidates from same snapshot ─
        ranked_candidates: List[List[Tuple[int, float]]] = [[] for _ in range(n_agents)]
        probs_cache: List[Dict[int, float]] = [{} for _ in range(n_agents)]

        for m in range(n_agents):
            curr_cell = curr_cells[m]
            n_cells = len(centroids)
            nbrs = filter_neighbors_in_bounds(
                neighbors.get(curr_cell, []),
                n_cells,
                curr_cell=curr_cell,
            )

            if not nbrs:
                stay = int(curr_cell) if 0 <= int(curr_cell) < n_cells else 0
                ranked_candidates[m] = [(stay, 0.0)]
                probs_cache[m] = {stay: 1.0}
                continue

            o_cells, o_prev, o_speeds = other_agents_current_prev_and_speeds(
                curr_cells, prev_cells, curr_vs, m,
            )

            probs = compute_transition_probs_interaction(
                cell_i=curr_cell,
                neighbors=nbrs,
                centroids=centroids,
                transition_counts=transition_counts,
                heading=headings[m],
                v_norm=norm_v(curr_vs[m]),
                a_norm=norm_a(curr_as[m]),
                prev_cell=prev_cells[m],
                history_dir=histories[m],
                params=params,
                mean_step_len=mean_step_len,
                std_step_len=std_step_len,
                occupied_cells_now=occ_now,
                other_cells=o_cells,
                other_prev_cells=o_prev,
                other_speeds=o_speeds,
                ego_speed_mps=float(curr_vs[m]),
                direction_label=direction_label,
                cell_kinematics=cell_kinematics,
                norm_stats=norm_stats,
                higher_order_counts=higher_order_counts,
                recent_cells=trajectories[m],
                max_history_order=max_history_order,
            )

            probs_cache[m] = probs
            ranked_candidates[m] = build_ranked_candidate_list(
                probs=probs,
                curr_cell=curr_cell,
                centroids=centroids,
                heading=headings[m],
                history_dir=histories[m],
                max_candidates=RESERVATION_MAX_CANDIDATES,
                allow_stay=RESERVATION_STAY_IS_ALLOWED,
            )

        # ── Stage B: reservation-based conflict resolution ─────
        sampled_next = reservation_assign_next_cells(
            curr_cells=curr_cells,
            ranked_candidates=ranked_candidates,
            centroids=centroids,
            rng=rng,
            cell_sharing_prob=cell_sharing_prob,
        )

        # Recompute kinematic state for the assigned move
        for m in range(n_agents):
            curr_cell = curr_cells[m]
            next_cell = int(sampled_next[m])

            new_heading, new_history, new_v, new_a = compute_motion_state_for_candidate(
                curr_cell=curr_cell,
                next_cell=next_cell,
                current_heading=headings[m],
                current_history=histories[m],
                current_v=curr_vs[m],
                current_a=curr_as[m],
                prev_cell=prev_cells[m],
                centroids=centroids,
                cell_kinematics=cell_kinematics,
                norm_stats=norm_stats,
                lam=lam,
                step=step,
                rng=rng,
            )

            sampled_head[m] = new_heading
            sampled_hist[m] = new_history
            sampled_v[m] = new_v
            sampled_a[m] = new_a

        # ── Stage C: synchronous update ────────────────────────
        any_change = False
        for m in range(n_agents):
            prev_cells[m] = curr_cells[m]
            curr_cells[m] = int(sampled_next[m])
            headings[m]   = sampled_head[m]
            histories[m]  = sampled_hist[m]
            curr_vs[m]    = sampled_v[m]
            curr_as[m]    = sampled_a[m]
            trajectories[m].append(curr_cells[m])
            if trajectories[m][-1] != trajectories[m][-2]:
                any_change = True

        if not any_change:
            break

    return trajectories


# ============================================================
# Multi-agent group metrics
# ============================================================

def truncate_cell_trajectory(seq: List[int], horizon: int) -> List[int]:
    """Keep the first ``horizon`` cell indices (benchmark-aligned evaluation)."""
    return [int(c) for c in seq[: max(0, int(horizon))]]


def truncate_cell_trajectory_group(
    group: List[List[int]],
    horizon: Optional[int],
) -> List[List[int]]:
    """Truncate every agent trajectory in a group; ``horizon=None`` leaves unchanged."""
    if horizon is None:
        return group
    return [truncate_cell_trajectory(traj, horizon) for traj in group if traj]


def get_group_state_at_step(group_trajs: List[List[int]], step: int) -> List[int]:
    """Cell each agent occupies at the given step (hold last if trajectory ended)."""
    return [
        int(traj[step] if step < len(traj) else traj[-1])
        for traj in group_trajs if traj
    ]


def compute_group_interaction_metrics(
    group_trajs: List[List[int]],
    centroids: np.ndarray,
    ego_idx: int = 0,
) -> Dict[str, float]:
    """Compute multi-agent physical realism metrics across all time steps."""
    max_len = max(len(t) for t in group_trajs)
    same_cell_conflicts, conflict_flags = [], []
    nn_dists, ego_nn_dists = [], []
    mean_occ_per_step, unique_cell_ratios = [], []

    for k in range(max_len):
        cells_k = get_group_state_at_step(group_trajs, k)
        occ     = Counter(cells_k)

        n_conflicts = sum(v - 1 for v in occ.values() if v > 1)
        same_cell_conflicts.append(n_conflicts)
        conflict_flags.append(1 if n_conflicts > 0 else 0)
        mean_occ_per_step.append(float(np.mean(list(occ.values()))))
        unique_cell_ratios.append(len(occ) / max(len(cells_k), 1))

        pts = np.array([centroids[c] for c in cells_k], dtype=float)
        if len(pts) > 1:
            diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
            dmat = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(dmat, np.inf)
            step_nn = dmat.min(axis=1)
            nn_dists.extend(step_nn.tolist())
            ego_nn_dists.append(float(step_nn[ego_idx]))
        else:
            ego_nn_dists.append(np.nan)

    nn_arr  = np.array(nn_dists,     dtype=float) if nn_dists else np.array([np.nan])
    ego_arr = np.array(ego_nn_dists, dtype=float)

    return {
        "avg_same_cell_conflicts":  float(np.mean(same_cell_conflicts)),
        "max_same_cell_conflicts":  int(np.max(same_cell_conflicts)),
        "conflict_rate":            float(np.mean(conflict_flags)),
        "mean_nn_distance":         float(np.nanmean(nn_arr)),
        "p10_nn_distance":          float(np.nanpercentile(nn_arr, 10)),
        "min_nn_distance":          float(np.nanmin(nn_arr)),
        "ego_mean_nn_distance":     float(np.nanmean(ego_arr)),
        "ego_p10_nn_distance":      (
            float(np.nanpercentile(ego_arr[~np.isnan(ego_arr)], 10))
            if np.any(~np.isnan(ego_arr)) else float("nan")
        ),
        "mean_occ_per_active_cell": float(np.mean(mean_occ_per_step)),
        "mean_unique_cell_ratio":   float(np.mean(unique_cell_ratios)),
    }


# ============================================================
# Single-agent evaluation metrics
# ============================================================

def trajectory_to_bigrams(seq: List[int]) -> List[Tuple[int, int]]:
    return [(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]


def compute_jsd(generated: List[List[int]], reference: List[List[int]]) -> float:
    """Jensen-Shannon divergence between bigram distributions."""
    gen_counts: Dict[Tuple, int] = defaultdict(int)
    ref_counts: Dict[Tuple, int] = defaultdict(int)
    for traj in generated:
        for bg in trajectory_to_bigrams(traj):
            gen_counts[bg] += 1
    for traj in reference:
        for bg in trajectory_to_bigrams(traj):
            ref_counts[bg] += 1

    all_bigrams = sorted(set(gen_counts) | set(ref_counts))
    if not all_bigrams:
        return 1.0

    gen_vec = np.array([gen_counts[b] for b in all_bigrams], dtype=float)
    ref_vec = np.array([ref_counts[b] for b in all_bigrams], dtype=float)
    gen_vec /= (gen_vec.sum() + 1e-10)
    ref_vec /= (ref_vec.sum() + 1e-10)
    return float(jensenshannon(gen_vec, ref_vec))


def bleu_score(generated: List[int], reference: List[int], n: int = 2) -> float:
    """BLEU-n between two cell sequences."""
    def ngrams(seq, k):
        return [tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)]

    if len(generated) < n or len(reference) < n:
        return 0.0

    gen_ng = ngrams(generated, n)
    ref_ng = ngrams(reference, n)
    ref_counts: Dict[tuple, int] = defaultdict(int)
    for ng in ref_ng:
        ref_counts[ng] += 1
    match = 0
    for ng in gen_ng:
        if ref_counts[ng] > 0:
            match += 1
            ref_counts[ng] -= 1
    precision = match / (len(gen_ng) + 1e-10)
    bp        = min(1.0, len(generated) / (len(reference) + 1e-10))
    return bp * precision


def cell_transition_entropy(trajectories: List[List[int]]) -> float:
    """Mean per-cell transition entropy across all cells."""
    counts: Dict[int, Dict[int, int]] = defaultdict(_nested_transition_count_dict)
    for traj in trajectories:
        for k in range(len(traj) - 1):
            counts[traj[k]][traj[k + 1]] += 1

    total_h, n_cells = 0.0, 0
    for targets in counts.values():
        total_out = sum(targets.values())
        if total_out == 0:
            continue
        h = -sum((c / total_out) * math.log(c / total_out + 1e-10) for c in targets.values())
        total_h += h
        n_cells += 1
    return total_h / (n_cells + 1e-10)


# ============================================================
# Spatial distribution metrics (multi-agent realism)
# ============================================================

VehicleDimKey = Tuple[int, int]
DEFAULT_VEHICLE_LENGTH_M = 4.5
DEFAULT_VEHICLE_WIDTH_M = 1.8


def load_vehicle_dimension_lookup(
    csv_path: Path,
    *,
    run_col: str = "run_id",
    vehicle_col: str = "id",
    length_col: str = "length_smoothed",
    width_col: str = "width_smoothed",
    default_length: float = DEFAULT_VEHICLE_LENGTH_M,
    default_width: float = DEFAULT_VEHICLE_WIDTH_M,
) -> Dict[VehicleDimKey, Tuple[float, float]]:
    """Median length/width per (run_id, vehicle_id) from a source trajectory CSV."""
    if not csv_path.exists():
        return {}

    usecols = [c for c in (run_col, vehicle_col, length_col, width_col) if c]
    try:
        df = pd.read_csv(csv_path, usecols=usecols)
    except ValueError:
        return {}

    missing = {run_col, vehicle_col} - set(df.columns)
    if missing:
        return {}

    has_len = length_col in df.columns
    has_wid = width_col in df.columns
    if not has_len and not has_wid:
        return {}

    out: Dict[VehicleDimKey, Tuple[float, float]] = {}
    for (run_id, vid), grp in df.groupby([run_col, vehicle_col], sort=False):
        length = (
            float(pd.to_numeric(grp[length_col], errors="coerce").median())
            if has_len else default_length
        )
        width = (
            float(pd.to_numeric(grp[width_col], errors="coerce").median())
            if has_wid else default_width
        )
        if not np.isfinite(length) or length <= 0:
            length = default_length
        if not np.isfinite(width) or width <= 0:
            width = default_width
        out[(int(run_id), int(vid))] = (length, width)
    return out


def vehicle_dimensions_for_agents(
    run_id: int,
    vehicle_ids: Sequence[int],
    dim_lookup: Optional[Dict[VehicleDimKey, Tuple[float, float]]] = None,
    *,
    default_length: float = DEFAULT_VEHICLE_LENGTH_M,
    default_width: float = DEFAULT_VEHICLE_WIDTH_M,
) -> Tuple[np.ndarray, np.ndarray]:
    lengths = np.full(len(vehicle_ids), default_length, dtype=float)
    widths = np.full(len(vehicle_ids), default_width, dtype=float)
    if not dim_lookup:
        return lengths, widths
    for i, vid in enumerate(vehicle_ids):
        key = (int(run_id), int(vid))
        if key in dim_lookup:
            lengths[i], widths[i] = dim_lookup[key]
    return lengths, widths


def cell_trajectories_to_xy(
    group_trajs: Sequence[Sequence[int]],
    centroids: np.ndarray,
) -> np.ndarray:
    """Convert cell-id trajectories to centroid coordinates (n_agents, T, 2)."""
    if not group_trajs:
        return np.empty((0, 0, 2), dtype=float)
    n_agents = len(group_trajs)
    t_max = max(len(t) for t in group_trajs)
    out = np.full((n_agents, t_max, 2), np.nan, dtype=float)
    for i, traj in enumerate(group_trajs):
        for t, cell in enumerate(traj):
            out[i, t] = centroids[int(cell)]
    return out


def _as_xy_array(xy: Union[np.ndarray, Sequence]) -> np.ndarray:
    arr = np.asarray(xy, dtype=float)
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError(f"Expected (n_agents, T, 2) array, got shape {arr.shape}")
    return arr


def _pairwise_distances_step(positions: np.ndarray) -> List[float]:
    n = positions.shape[0]
    if n < 2:
        return []
    dists: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(positions[i] - positions[j]))
            dists.append(d)
    return dists


def collect_pairwise_distances(xy: np.ndarray) -> np.ndarray:
    """All pairwise distances across agents and time steps."""
    xy = _as_xy_array(xy)
    _, t_max, _ = xy.shape
    dists: List[float] = []
    for t in range(t_max):
        pts = xy[:, t, :]
        if np.any(np.isnan(pts)):
            valid = ~np.isnan(pts).any(axis=1)
            pts = pts[valid]
        if pts.shape[0] >= 2:
            dists.extend(_pairwise_distances_step(pts))
    return np.asarray(dists, dtype=float)


def collect_lateral_positions(xy: np.ndarray) -> np.ndarray:
    """All y-coordinates across agents and time."""
    xy = _as_xy_array(xy)
    y = xy[..., 1].reshape(-1)
    return y[np.isfinite(y)]


def physical_clearance_violation_rate(
    xy: np.ndarray,
    lengths: Sequence[float],
    widths: Sequence[float],
    *,
    buffer_x: float = 0.0,
    buffer_y: float = 0.0,
) -> float:
    """Fraction of (time-step, unordered pair) slots with axis-aligned clearance violation."""
    xy = _as_xy_array(xy)
    lengths = np.asarray(lengths, dtype=float)
    widths = np.asarray(widths, dtype=float)
    n_agents, t_max, _ = xy.shape
    if n_agents < 2:
        return 0.0

    violations = 0
    pair_slots = 0
    for t in range(t_max):
        pts = xy[:, t, :]
        if np.any(np.isnan(pts)):
            valid = ~np.isnan(pts).any(axis=1)
            idx = np.where(valid)[0]
            pts = pts[valid]
            L = lengths[idx]
            W = widths[idx]
        else:
            L = lengths
            W = widths

        n = pts.shape[0]
        if n < 2:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                pair_slots += 1
                dx = abs(float(pts[i, 0] - pts[j, 0]))
                dy = abs(float(pts[i, 1] - pts[j, 1]))
                min_dx = 0.5 * (L[i] + L[j]) + buffer_x
                min_dy = 0.5 * (W[i] + W[j]) + buffer_y
                if dx < min_dx and dy < min_dy:
                    violations += 1

    if pair_slots == 0:
        return 0.0
    return float(violations / pair_slots)


def pairwise_distance_w1(real_xy: np.ndarray, gen_xy: np.ndarray) -> float:
    d_real = collect_pairwise_distances(real_xy)
    d_gen = collect_pairwise_distances(gen_xy)
    if len(d_real) == 0 or len(d_gen) == 0:
        return float("nan")
    return float(wasserstein_distance(d_gen, d_real))


def lateral_position_w1(real_xy: np.ndarray, gen_xy: np.ndarray) -> float:
    y_real = collect_lateral_positions(real_xy)
    y_gen = collect_lateral_positions(gen_xy)
    if len(y_real) == 0 or len(y_gen) == 0:
        return float("nan")
    return float(wasserstein_distance(y_gen, y_real))


def lateral_position_w1_from_cell_trajectories(
    generated: Sequence[Sequence[int]],
    reference: Sequence[Sequence[int]],
    centroids: np.ndarray,
) -> float:
    """SA metric: W1 between lateral positions along cell trajectories."""
    y_gen = np.array([centroids[int(c)][1] for traj in generated for c in traj], dtype=float)
    y_ref = np.array([centroids[int(c)][1] for traj in reference for c in traj], dtype=float)
    if len(y_gen) == 0 or len(y_ref) == 0:
        return float("nan")
    return float(wasserstein_distance(y_gen, y_ref))


def compute_spatial_metrics_one_scenario(
    real_xy: np.ndarray,
    gen_xy: np.ndarray,
    lengths: Sequence[float],
    widths: Sequence[float],
    *,
    buffer_x: float = 0.0,
    buffer_y: float = 0.0,
) -> Dict[str, float]:
    return {
        "pairwise_distance_w1": pairwise_distance_w1(real_xy, gen_xy),
        "physical_clearance_violation_rate": physical_clearance_violation_rate(
            gen_xy, lengths, widths, buffer_x=buffer_x, buffer_y=buffer_y,
        ),
        "real_physical_clearance_violation_rate": physical_clearance_violation_rate(
            real_xy, lengths, widths, buffer_x=buffer_x, buffer_y=buffer_y,
        ),
    }


def aggregate_pooled_spatial_metrics(
    real_xy_list: Sequence[np.ndarray],
    gen_xy_list: Sequence[np.ndarray],
    lengths_list: Sequence[Sequence[float]],
    widths_list: Sequence[Sequence[float]],
    *,
    buffer_x: float = 0.0,
    buffer_y: float = 0.0,
) -> Dict[str, float]:
    """
    Pool all scenarios/time-steps/pairs, then compute pairwise W1 and clearance
    rates (paper-style definitions over D_real, D_gen).
    """
    if not real_xy_list or not gen_xy_list:
        return {}

    d_real_all: List[float] = []
    d_gen_all: List[float] = []
    violations = 0
    pair_slots = 0
    real_violations = 0
    real_pair_slots = 0

    for real_xy, gen_xy, lengths, widths in zip(
        real_xy_list, gen_xy_list, lengths_list, widths_list,
    ):
        d_real_all.extend(collect_pairwise_distances(real_xy).tolist())
        d_gen_all.extend(collect_pairwise_distances(gen_xy).tolist())

        L = np.asarray(lengths, dtype=float)
        W = np.asarray(widths, dtype=float)
        for xy_arr, is_gen in ((gen_xy, True), (real_xy, False)):
            arr = _as_xy_array(xy_arr)
            _, t_max, _ = arr.shape
            for t in range(t_max):
                pts = arr[:, t, :]
                valid = ~np.isnan(pts).any(axis=1)
                p = pts[valid]
                l = L[valid]
                w = W[valid]
                n = p.shape[0]
                if n < 2:
                    continue
                for i in range(n):
                    for j in range(i + 1, n):
                        if is_gen:
                            pair_slots += 1
                        else:
                            real_pair_slots += 1
                        dx = abs(float(p[i, 0] - p[j, 0]))
                        dy = abs(float(p[i, 1] - p[j, 1]))
                        min_dx = 0.5 * (l[i] + l[j]) + buffer_x
                        min_dy = 0.5 * (w[i] + w[j]) + buffer_y
                        if dx < min_dx and dy < min_dy:
                            if is_gen:
                                violations += 1
                            else:
                                real_violations += 1

    out: Dict[str, float] = {}
    if d_real_all and d_gen_all:
        out["pairwise_distance_w1"] = float(
            wasserstein_distance(np.asarray(d_gen_all), np.asarray(d_real_all))
        )
    if pair_slots > 0:
        out["physical_clearance_violation_rate"] = float(violations / pair_slots)
    if real_pair_slots > 0:
        out["real_physical_clearance_violation_rate"] = float(real_violations / real_pair_slots)
    out["n_pairwise_samples_real"] = float(len(d_real_all))
    out["n_pairwise_samples_gen"] = float(len(d_gen_all))
    return out


def aggregate_rollout_spatial_metrics(
    rollouts: Sequence[Dict[str, Any]],
    dim_lookup: Optional[Dict[VehicleDimKey, Tuple[float, float]]] = None,
    *,
    pred_key: str = "pred_xy",
    gt_key: str = "gt_xy",
    buffer_x: float = 0.0,
    buffer_y: float = 0.0,
) -> Dict[str, float]:
    """Benchmark helper: rollouts with ``pred_xy`` and ``gt_xy`` (n, T, 2) lists."""
    real_list: List[np.ndarray] = []
    gen_list: List[np.ndarray] = []
    len_list: List[np.ndarray] = []
    wid_list: List[np.ndarray] = []

    for ro in rollouts:
        if pred_key not in ro or gt_key not in ro:
            continue
        real_xy = _as_xy_array(ro[gt_key])
        gen_xy = _as_xy_array(ro[pred_key])
        run_id = int(ro.get("run_id", 1))
        vids = [int(v) for v in ro.get("vehicle_ids", list(range(real_xy.shape[0])))]
        lengths, widths = vehicle_dimensions_for_agents(run_id, vids, dim_lookup)

        if "vehicle_lengths" in ro and "vehicle_widths" in ro:
            lengths = np.asarray(ro["vehicle_lengths"], dtype=float)
            widths = np.asarray(ro["vehicle_widths"], dtype=float)

        t = min(real_xy.shape[1], gen_xy.shape[1])
        real_list.append(real_xy[:, :t, :])
        gen_list.append(gen_xy[:, :t, :])
        len_list.append(lengths)
        wid_list.append(widths)

    return aggregate_pooled_spatial_metrics(
        real_list, gen_list, len_list, wid_list,
        buffer_x=buffer_x, buffer_y=buffer_y,
    )


# ============================================================
# Secondary feasibility / kinematics metrics (not in IA objective)
# ============================================================

TRANSITION_NLL_EPS = 1e-6
LATERAL_SHIFT_M = 1.0
REVERSE_DOT_GAMMA = 0.5


def transition_support_set(
    transition_counts: Dict[int, Dict[int, int]],
) -> Set[Tuple[int, int]]:
    """E_train = {(i,j) : f_ij > 0}."""
    edges: Set[Tuple[int, int]] = set()
    for i, targets in transition_counts.items():
        for j, cnt in targets.items():
            if int(cnt) > 0:
                edges.add((int(i), int(j)))
    return edges


def empirical_transition_logprob(
    i: int,
    j: int,
    transition_counts: Dict[int, Dict[int, int]],
    *,
    eps: float = TRANSITION_NLL_EPS,
) -> float:
    """Smoothed log P_train(j|i) with Laplace over observed out-neighbors of i."""
    targets = transition_counts.get(int(i), {})
    neighbors = [int(k) for k, c in targets.items() if int(c) > 0]
    if not neighbors:
        # Unknown origin: uniform over {j} only — large NLL penalty.
        return float(math.log(eps))
    if int(j) not in neighbors:
        neighbors = neighbors + [int(j)]
    n_out = len(neighbors)
    denom = float(sum(int(targets.get(k, 0)) for k in neighbors) + eps * n_out)
    numer = float(int(targets.get(int(j), 0)) + eps)
    return float(math.log(max(numer / denom, eps)))


def _iter_cell_edges(
    cell_groups: Sequence[Sequence[Sequence[int]]],
) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for group in cell_groups:
        for seq in group:
            for t in range(len(seq) - 1):
                edges.append((int(seq[t]), int(seq[t + 1])))
    return edges


def unsupported_transition_rate(
    cell_groups: Sequence[Sequence[Sequence[int]]],
    support: Set[Tuple[int, int]],
) -> float:
    """
    R_unsup = fraction of generated (c_t, c_{t+1}) edges with f_ij = 0 under E_train.
    Lower is better.
    """
    edges = _iter_cell_edges(cell_groups)
    if not edges:
        return float("nan")
    bad = sum(1 for e in edges if e not in support)
    return float(bad / len(edges))


def empirical_transition_nll(
    cell_groups: Sequence[Sequence[Sequence[int]]],
    transition_counts: Dict[int, Dict[int, int]],
    *,
    eps: float = TRANSITION_NLL_EPS,
) -> float:
    """Mean −log P_train(c_{t+1}|c_t) over all generated transitions. Lower is better."""
    edges = _iter_cell_edges(cell_groups)
    if not edges:
        return float("nan")
    nll = [
        -empirical_transition_logprob(i, j, transition_counts, eps=eps)
        for i, j in edges
    ]
    return float(np.mean(nll))


def _centroid_steps_and_turns(
    cell_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
) -> Tuple[List[float], List[float], List[float]]:
    """Return (step lengths, turning angles |θ|, reverse indicators 0/1)."""
    steps: List[float] = []
    turns: List[float] = []
    revs: List[float] = []
    for group in cell_groups:
        for seq in group:
            if len(seq) < 2:
                continue
            dirs: List[np.ndarray] = []
            for t in range(len(seq) - 1):
                c0, c1 = int(seq[t]), int(seq[t + 1])
                if c0 < 0 or c1 < 0 or c0 >= len(centroids) or c1 >= len(centroids):
                    continue
                dxy = np.asarray(centroids[c1], dtype=float) - np.asarray(centroids[c0], dtype=float)
                length = float(np.linalg.norm(dxy))
                steps.append(length)
                if length < 1e-12:
                    dirs.append(np.zeros(2, dtype=float))
                else:
                    dirs.append(dxy / length)
            for k in range(1, len(dirs)):
                u0, u1 = dirs[k - 1], dirs[k]
                n0, n1 = float(np.linalg.norm(u0)), float(np.linalg.norm(u1))
                if n0 < 1e-12 or n1 < 1e-12:
                    continue
                dot = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
                turns.append(float(np.arccos(dot)))
                revs.append(1.0 if dot < -REVERSE_DOT_GAMMA else 0.0)
    return steps, turns, revs


def step_length_w1(
    real_groups: Sequence[Sequence[Sequence[int]]],
    gen_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
) -> float:
    """W1 between real and generated centroid step-length distributions."""
    s_real, _, _ = _centroid_steps_and_turns(real_groups, centroids)
    s_gen, _, _ = _centroid_steps_and_turns(gen_groups, centroids)
    if not s_real or not s_gen:
        return float("nan")
    return float(wasserstein_distance(np.asarray(s_gen), np.asarray(s_real)))


def turning_angle_w1(
    real_groups: Sequence[Sequence[Sequence[int]]],
    gen_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
) -> float:
    """W1 between real and generated |turning-angle| distributions."""
    _, t_real, _ = _centroid_steps_and_turns(real_groups, centroids)
    _, t_gen, _ = _centroid_steps_and_turns(gen_groups, centroids)
    if not t_real or not t_gen:
        return float("nan")
    return float(wasserstein_distance(np.asarray(t_gen), np.asarray(t_real)))


def reverse_rate_error(
    real_groups: Sequence[Sequence[Sequence[int]]],
    gen_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
) -> float:
    """|R_rev^gen − R_rev^real| with R_rev = fraction of turns with u·u_prev < −γ."""
    _, _, r_real = _centroid_steps_and_turns(real_groups, centroids)
    _, _, r_gen = _centroid_steps_and_turns(gen_groups, centroids)
    if not r_real or not r_gen:
        return float("nan")
    return float(abs(np.mean(r_gen) - np.mean(r_real)))


def _group_spread_samples(
    cell_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
    xy_groups: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> List[float]:
    """Per-(scenario, time) RMS distance of agents to their group centroid."""
    spreads: List[float] = []
    for s_idx, group in enumerate(cell_groups):
        xy = None
        if xy_groups is not None and s_idx < len(xy_groups) and xy_groups[s_idx] is not None:
            xy = _as_xy_array(xy_groups[s_idx])
        n = len(group)
        if n < 2:
            continue
        t_max = min(len(seq) for seq in group) if group else 0
        if xy is not None:
            t_max = min(t_max, int(xy.shape[1]))
        for t in range(t_max):
            if xy is not None:
                pts = xy[:, t, :]
                valid = ~np.isnan(pts).any(axis=1)
                pts = pts[valid]
            else:
                cells = [int(group[a][t]) for a in range(n)]
                pts = np.asarray([centroids[c] for c in cells], dtype=float)
            if pts.shape[0] < 2:
                continue
            mean_pt = pts.mean(axis=0)
            spreads.append(float(np.sqrt(np.mean(np.sum((pts - mean_pt) ** 2, axis=1)))))
    return spreads


def group_spread_w1(
    real_groups: Sequence[Sequence[Sequence[int]]],
    gen_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
    *,
    real_xy_groups: Optional[Sequence[Optional[np.ndarray]]] = None,
    gen_xy_groups: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> float:
    """W1 between real and generated group-spread distributions. Lower is better."""
    def _usable(groups: Optional[Sequence[Optional[np.ndarray]]]) -> Optional[Sequence[Optional[np.ndarray]]]:
        if groups is None:
            return None
        return groups if any(g is not None for g in groups) else None

    g_real = _group_spread_samples(real_groups, centroids, _usable(real_xy_groups))
    g_gen = _group_spread_samples(gen_groups, centroids, _usable(gen_xy_groups))
    if not g_real or not g_gen:
        return float("nan")
    return float(wasserstein_distance(np.asarray(g_gen), np.asarray(g_real)))


def _xy_lateral_shift_rate(
    xy_groups: Sequence[Optional[np.ndarray]],
    *,
    threshold_m: float = LATERAL_SHIFT_M,
) -> float:
    """
    Fraction of agent trajectories containing a same-sign lateral run with |Δy| ≥ threshold.
    Uses y as the lateral coordinate (Lebanon / Chennai convention).
    """
    n_agents = 0
    n_events = 0
    for xy in xy_groups:
        if xy is None:
            continue
        arr = _as_xy_array(xy)
        n, t_max, _ = arr.shape
        for a in range(n):
            ys = arr[a, :, 1]
            valid = np.isfinite(ys)
            if valid.sum() < 2:
                continue
            n_agents += 1
            yv = ys[valid]
            accum = 0.0
            sign = 0
            hit = False
            for k in range(1, len(yv)):
                dy = float(yv[k] - yv[k - 1])
                if abs(dy) < 1e-12:
                    continue
                s = 1 if dy > 0 else -1
                if sign == 0 or s == sign:
                    accum += dy
                    sign = s
                else:
                    if abs(accum) >= threshold_m:
                        hit = True
                        break
                    accum = dy
                    sign = s
            if not hit and abs(accum) >= threshold_m:
                hit = True
            if hit:
                n_events += 1
    if n_agents == 0:
        return float("nan")
    return float(n_events / n_agents)


def _cell_lateral_shift_rate(
    cell_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
    *,
    threshold_m: float = LATERAL_SHIFT_M,
) -> float:
    xy_groups: List[Optional[np.ndarray]] = []
    for group in cell_groups:
        if not group:
            continue
        xy_groups.append(cell_trajectories_to_xy(list(group), centroids))
    return _xy_lateral_shift_rate(xy_groups, threshold_m=threshold_m)


def lateral_shift_rate_error(
    real_groups: Sequence[Sequence[Sequence[int]]],
    gen_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
    *,
    real_xy_groups: Optional[Sequence[Optional[np.ndarray]]] = None,
    gen_xy_groups: Optional[Sequence[Optional[np.ndarray]]] = None,
    threshold_m: float = LATERAL_SHIFT_M,
) -> Dict[str, float]:
    """E_lat-shift = |R_lat-shift^gen − R_lat-shift^real|. Lower is better."""
    def _has_usable_xy(groups: Optional[Sequence[Optional[np.ndarray]]]) -> bool:
        if groups is None:
            return False
        return any(g is not None for g in groups)

    if _has_usable_xy(real_xy_groups):
        r_real = _xy_lateral_shift_rate(real_xy_groups, threshold_m=threshold_m)  # type: ignore[arg-type]
    else:
        r_real = _cell_lateral_shift_rate(real_groups, centroids, threshold_m=threshold_m)
    if _has_usable_xy(gen_xy_groups):
        r_gen = _xy_lateral_shift_rate(gen_xy_groups, threshold_m=threshold_m)  # type: ignore[arg-type]
    else:
        r_gen = _cell_lateral_shift_rate(gen_groups, centroids, threshold_m=threshold_m)
    out = {
        "lateral_shift_rate_real": float(r_real),
        "lateral_shift_rate_gen": float(r_gen),
    }
    if math.isnan(r_real) or math.isnan(r_gen):
        out["lateral_shift_rate_error"] = float("nan")
    else:
        out["lateral_shift_rate_error"] = float(abs(r_gen - r_real))
    return out


def aggregate_secondary_feasibility_metrics(
    real_groups: Sequence[Sequence[Sequence[int]]],
    gen_groups: Sequence[Sequence[Sequence[int]]],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    *,
    real_xy_groups: Optional[Sequence[Optional[np.ndarray]]] = None,
    gen_xy_groups: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Dict[str, float]:
    """
    Paper secondary diagnostics (independent of the IA objective):
      unsupported_transition_rate (R_unsup), transition_nll (NLL_trans).
    """
    # real_groups / centroids / *_xy_groups kept for call-site compatibility
    support = transition_support_set(transition_counts)
    return {
        "unsupported_transition_rate": unsupported_transition_rate(gen_groups, support),
        "transition_nll": empirical_transition_nll(gen_groups, transition_counts),
    }


def _pooled_secondary_metrics_for_results(
    scenario_results: List[Dict[str, Any]],
    centroids: np.ndarray,
    generated_key: str,
    transition_counts: Dict[int, Dict[int, int]],
    *,
    eval_horizon: Optional[int],
    use_continuous_xy: bool = False,
) -> Dict[str, float]:
    real_groups: List[List[List[int]]] = []
    gen_groups: List[List[List[int]]] = []
    real_xy_groups: List[Optional[np.ndarray]] = []
    gen_xy_groups: List[Optional[np.ndarray]] = []

    for item in scenario_results:
        real_cells = truncate_cell_trajectory_group(item["real_future_cells"], eval_horizon)
        gen_cells = truncate_cell_trajectory_group(item.get(generated_key, []), eval_horizon)
        if not real_cells or not gen_cells:
            continue
        # Align by min length per agent for fair W1 comparisons.
        aligned_real: List[List[int]] = []
        aligned_gen: List[List[int]] = []
        for r, g in zip(real_cells, gen_cells):
            L = min(len(r), len(g))
            if L < 2:
                continue
            aligned_real.append(r[:L])
            aligned_gen.append(g[:L])
        if len(aligned_real) < 1:
            continue
        real_groups.append(aligned_real)
        gen_groups.append(aligned_gen)
        if use_continuous_xy:
            real_xy_groups.append(
                _xy_from_scenario_item(
                    item, aligned_real, centroids, eval_horizon=eval_horizon,
                )
            )
            # KHTM rollouts are cell sequences; approximate continuous with centroids.
            gen_xy_groups.append(cell_trajectories_to_xy(aligned_gen, centroids))
        else:
            # Same Voronoi-centroid geometry on both sides for fair table comparison.
            real_xy_groups.append(None)
            gen_xy_groups.append(None)

    if not real_groups:
        return {}
    return aggregate_secondary_feasibility_metrics(
        real_groups, gen_groups, centroids, transition_counts,
        real_xy_groups=real_xy_groups, gen_xy_groups=gen_xy_groups,
    )


def aggregate_rollout_secondary_metrics(
    rollouts: Sequence[Dict[str, Any]],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    *,
    real_cells_key: str = "real_future_cells",
    gen_cells_key: str = "generated_cells",
    pred_xy_key: str = "pred_xy",
    gt_xy_key: str = "gt_xy",
    eval_horizon: Optional[int] = BENCHMARK_EVAL_HORIZON,
    use_continuous_xy: bool = False,
) -> Dict[str, float]:
    """
    Benchmark helper: secondary metrics from projected cell rollouts.

    By default ``use_continuous_xy=False`` so E_spread / E_lat-shift use
    Voronoi-centroid geometry for every model (fair vs KHTM).  Pass True to
    score continuous predictions in native metres when available.
    """
    real_groups: List[List[List[int]]] = []
    gen_groups: List[List[List[int]]] = []
    real_xy_groups: List[Optional[np.ndarray]] = []
    gen_xy_groups: List[Optional[np.ndarray]] = []

    for ro in rollouts:
        real_cells = truncate_cell_trajectory_group(
            ro.get(real_cells_key, []), eval_horizon,
        )
        gen_cells = truncate_cell_trajectory_group(
            ro.get(gen_cells_key, []), eval_horizon,
        )
        if not real_cells or not gen_cells:
            continue
        aligned_real: List[List[int]] = []
        aligned_gen: List[List[int]] = []
        for r, g in zip(real_cells, gen_cells):
            L = min(len(r), len(g))
            if L < 2:
                continue
            aligned_real.append([int(c) for c in r[:L]])
            aligned_gen.append([int(c) for c in g[:L]])
        if not aligned_real:
            continue
        real_groups.append(aligned_real)
        gen_groups.append(aligned_gen)

        if use_continuous_xy:
            gt = ro.get(gt_xy_key)
            pred = ro.get(pred_xy_key)
            if gt is not None and pred is not None:
                gt_arr = _as_xy_array(gt)
                pred_arr = _as_xy_array(pred)
                t = min(
                    gt_arr.shape[1], pred_arr.shape[1],
                    min(len(s) for s in aligned_real),
                )
                real_xy_groups.append(gt_arr[:, :t, :])
                gen_xy_groups.append(pred_arr[:, :t, :])
            else:
                real_xy_groups.append(None)
                gen_xy_groups.append(None)
        else:
            real_xy_groups.append(None)
            gen_xy_groups.append(None)

    if not real_groups:
        return {}
    return aggregate_secondary_feasibility_metrics(
        real_groups, gen_groups, centroids, transition_counts,
        real_xy_groups=real_xy_groups, gen_xy_groups=gen_xy_groups,
    )


def evaluate_single_agent(
    generated: List[List[int]],
    reference: List[List[int]],
    label: str = "",
    centroids: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """JSD, BLEU-2, and entropy for single-agent evaluation."""
    jsd = compute_jsd(generated, reference)

    ref_by_origin: Dict[int, List[List[int]]] = defaultdict(list)
    for traj in reference:
        if traj:
            ref_by_origin[traj[0]].append(traj)

    bleu_scores = []
    for traj in generated:
        if not traj:
            continue
        refs = ref_by_origin.get(traj[0], [])
        if refs:
            bleu_scores.append(max(bleu_score(traj, r, n=2) for r in refs))

    avg_bleu    = float(np.mean(bleu_scores)) if bleu_scores else 0.0
    gen_entropy = cell_transition_entropy(generated)
    ref_entropy = cell_transition_entropy(reference)

    metrics = {
        "jsd":          jsd,
        "avg_bleu_2":   avg_bleu,
        "gen_entropy":  gen_entropy,
        "ref_entropy":  ref_entropy,
        "entropy_diff": abs(gen_entropy - ref_entropy),
        "n_generated":  len(generated),
        "n_reference":  len(reference),
    }
    print(f"\n[EVAL] {label}")
    for k, v in metrics.items():
        print(f"  {k:20s} = {v:.4f}" if isinstance(v, float) else f"  {k:20s} = {v}")
    return metrics


# ============================================================
# Markov baseline
# ============================================================

def generate_trajectory_markov(
    origin_cell: int,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    max_steps: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> List[int]:
    """Pure first-order Markov baseline — empirical transition counts only.

    Stops at a dead end (no outgoing neighbours) or after ``max_steps`` transitions.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)
    trajectory = [origin_cell]
    curr_cell  = origin_cell
    for _ in range(max_steps):
        nbrs = neighbors.get(curr_cell, [])
        if not nbrs:
            break
        counts = np.array(
            [transition_counts.get(curr_cell, {}).get(j, 0) for j in nbrs], dtype=float
        )
        if counts.sum() < 1e-10:
            counts = np.ones(len(nbrs))
        probs     = counts / counts.sum()
        curr_cell = int(rng.choice(nbrs, p=probs))
        trajectory.append(curr_cell)
    return trajectory


def run_markov_baseline(
    trajectories: List[dict],
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    seed: int = RANDOM_SEED,
    label: str = "Markov Baseline",
    centroids: Optional[np.ndarray] = None,
    max_steps: int = 200,
) -> Dict[str, float]:
    """First-order Markov baseline on the eval split (pure transitions, no length model)."""
    print("\n[BASELINE] Running first-order Markov baseline...")
    rng = np.random.default_rng(seed)
    reference_seqs = [r["cell_sequence"] for r in trajectories if len(r["cell_sequence"]) >= 2]
    generated_seqs = []
    for rec in trajectories:
        seq = rec["cell_sequence"]
        if seq:
            generated_seqs.append(
                generate_trajectory_markov(
                    seq[0], transition_counts, neighbors,
                    max_steps=max_steps, rng=rng,
                )
            )
    return evaluate_single_agent(
        generated_seqs, reference_seqs, label=label, centroids=centroids,
    )


class _SingleAgentObjective:
    """Picklable callable for DE single-agent calibration.

    Top-level class so spawn-based multiprocessing (Windows, macOS Python 3.12+)
    can pickle it with ``workers=-1``.
    """

    def __init__(
        self,
        reference_seqs: List[List[int]],
        origins: List[Tuple[int, float, float]],
        centroids: np.ndarray,
        transition_counts: Dict[int, Dict[int, int]],
        neighbors: Dict[int, List[int]],
        cell_kinematics: Dict[int, Dict[str, float]],
        norm_stats: Dict[str, float],
        mean_step_len: float,
        std_step_len: float,
        n_gen_per_origin: int,
        seed: int,
        lengths_by_origin: Optional[Dict[int, List[int]]],
        origin_class_map: Optional[Dict[int, int]],
        lengths_by_class: Optional[Dict[int, List[int]]],
        distance_by_origin: Optional[Dict[int, List[float]]],
        higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]],
        max_history_order: int = MAX_HISTORY_ORDER,
    ):
        self.reference_seqs      = reference_seqs
        self.origins             = origins
        self.centroids           = centroids
        self.transition_counts   = transition_counts
        self.neighbors           = neighbors
        self.cell_kinematics     = cell_kinematics
        self.norm_stats          = norm_stats
        self.mean_step_len       = mean_step_len
        self.std_step_len        = std_step_len
        self.n_gen_per_origin    = n_gen_per_origin
        self.seed                = seed
        self.lengths_by_origin   = lengths_by_origin
        self.origin_class_map    = origin_class_map
        self.lengths_by_class    = lengths_by_class
        self.distance_by_origin  = distance_by_origin
        self.higher_order_counts = higher_order_counts
        self.max_history_order   = max_history_order

    def __call__(self, params_vec):
        pvec = np.asarray(params_vec, dtype=float)
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, *pvec.view(np.uint64).tolist()])
        )
        params = {name: float(v) for name, v in zip(SINGLE_AGENT_PARAM_NAMES, pvec)}
        params.pop("cell_sharing_prob", None)
        generated: List[List[int]] = []
        cap = min(len(self.origins), 200)
        for orig, iv, ia in self.origins[:cap]:
            for _ in range(self.n_gen_per_origin):
                traj = generate_trajectory(
                    orig, iv, ia, self.centroids, self.transition_counts, self.neighbors,
                    self.cell_kinematics, self.norm_stats, params,
                    self.mean_step_len, self.std_step_len,
                    max_steps=150, rng=rng,
                    lengths_by_origin=self.lengths_by_origin,
                    origin_class_map=self.origin_class_map,
                    lengths_by_class=self.lengths_by_class,
                    distance_by_origin=self.distance_by_origin,
                    higher_order_counts=self.higher_order_counts,
                    max_history_order=self.max_history_order,
                )
                if len(traj) >= 2:
                    generated.append(traj)

        jsd = compute_jsd(generated, self.reference_seqs)
        entropy_penalty = abs(
            cell_transition_entropy(generated) - cell_transition_entropy(self.reference_seqs)
        )
        return float(jsd + 0.5 * entropy_penalty)


# ============================================================
# Calibration
# ============================================================

def calibrate_single_agent(
    train_trajectories: List[dict],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    mean_step_len: float = 0.0,
    std_step_len: float = 1.0,
    n_gen_per_origin: int = 3,
    maxiter: int = SINGLE_AGENT_CALIB_MAXITER,
    popsize: int = 8,
    seed: int = RANDOM_SEED,
    lengths_by_origin: Optional[Dict[int, List[int]]] = None,
    origin_class_map: Optional[Dict[int, int]] = None,
    lengths_by_class: Optional[Dict[int, List[int]]] = None,
    distance_by_origin: Optional[Dict[int, List[float]]] = None,
    polish: bool = True,
    workers: int = -1,
) -> Dict[str, float]:
    """
    Calibrate single-agent parameters via differential evolution,
    minimising JSD + entropy penalty between generated and reference distributions.
    Interaction weights are forced to zero during this phase.

    ``polish``: if True, SciPy runs L-BFGS-B after DE (can be slow and prints nothing).
    """
    print("\n[CALIBRATE] Single-agent calibration (genetic algorithm)...")
    print(f"  Parameters : {SINGLE_AGENT_PARAM_NAMES}")
    print(f"  Bounds     : {SINGLE_AGENT_PARAM_BOUNDS}")
    workers_label = "all CPU cores" if workers == -1 else str(workers)
    print(f"  maxiter={maxiter}, popsize={popsize}, workers={workers} ({workers_label})")
    if polish:
        print(
            "  polish=True: after the last [DE-SA] line, SciPy runs L-BFGS-B with no "
            "progress prints (often many minutes for this objective).",
            flush=True,
        )
    else:
        print("  polish=False (DE only; no silent L-BFGS-B refinement).", flush=True)

    reference_seqs = [r["cell_sequence"] for r in train_trajectories if len(r["cell_sequence"]) >= 2]
    origins        = [(r["cell_sequence"][0], r.get("init_v", 5.0), r.get("init_a", 0.0))
                      for r in train_trajectories if len(r["cell_sequence"]) >= 2]

    higher_order_counts = build_higher_order_transition_counts(
        train_trajectories,
        max_order=MAX_HISTORY_ORDER,
    )

    objective = _SingleAgentObjective(
        reference_seqs=reference_seqs,
        origins=origins,
        centroids=centroids,
        transition_counts=transition_counts,
        neighbors=neighbors,
        cell_kinematics=cell_kinematics,
        norm_stats=norm_stats,
        mean_step_len=mean_step_len,
        std_step_len=std_step_len,
        n_gen_per_origin=n_gen_per_origin,
        seed=seed,
        lengths_by_origin=lengths_by_origin,
        origin_class_map=origin_class_map,
        lengths_by_class=lengths_by_class,
        distance_by_origin=distance_by_origin,
        higher_order_counts=higher_order_counts,
        max_history_order=MAX_HISTORY_ORDER,
    )

    _de_iter = [0]
    _de_t0   = [time.perf_counter()]
    last_convergence = [0.0]

    def _de_sa_callback(xk, convergence=0.0):
        _de_iter[0] += 1
        last_convergence[0] = float(convergence)
        elapsed = time.perf_counter() - _de_t0[0]
        print(
            f"  [DE-SA] generation {_de_iter[0]:3d}/{maxiter}  "
            f"convergence={convergence:.4f}  elapsed={elapsed:.0f}s",
            flush=True,
        )
        return False

    result = _differential_evolution(
        objective, bounds=SINGLE_AGENT_PARAM_BOUNDS,
        maxiter=maxiter, popsize=popsize, seed=seed,
        tol=1e-4, mutation=(0.5, 1.0), recombination=0.7,
        workers=workers, polish=polish,
        callback=_de_sa_callback,
    )

    best = {name: float(v) for name, v in zip(SINGLE_AGENT_PARAM_NAMES, result.x)}
    for k in INTERACTION_PARAM_NAMES:
        best.pop(k, None)
    nfev = getattr(result, "nfev", None)
    nit = getattr(result, "nit", None)
    best["de_calibration"] = {
        "final_convergence": last_convergence[0],
        "nfev": nfev,
        "nit": nit,
        "success": getattr(result, "success", None),
        "message": str(getattr(result, "message", "")),
    }
    print(
        f"\n[CALIBRATE] Done. Best JSD = {result.fun:.4f}  "
        f"convergence={last_convergence[0]:.4f}  "
        f"nfev={nfev}  nit={nit}  success={getattr(result, 'success', None)}"
    )
    _params_only = {k: v for k, v in best.items() if k != "de_calibration"}
    print(f"  Best params: {_params_only}")
    return best


def get_interaction_param_bounds(direction: str) -> List[Tuple[float, float]]:
    """Bounds for interaction calibration: w_gap, w_conflict, cell_sharing_prob."""
    _ = direction
    return interaction_calibration_bounds()


INTERACTION_BLEU_BY_DIRECTION: Dict[str, Dict[str, float]] = {
    "A": {
        "bleu_floor": 0.40,
        "bleu_floor_penalty": 4.0,
        # Soft reference, not a hard rejection threshold
        "bleu_drop_allowed": 0.04,
        "bleu_drop_penalty": 4.0,
        "bleu_objective_weight": 0.75,
    },
    "B": {
        "bleu_floor": 0.46,
        "bleu_floor_penalty": 4.0,
        # Soft reference, not a hard rejection threshold
        "bleu_drop_allowed": 0.04,
        "bleu_drop_penalty": 4.0,
        "bleu_objective_weight": 0.75,
    },
}


# Physical-score term weights (multiply raw error terms in compute_physical_error)
DEFAULT_PHYSICAL_SCORE_WEIGHTS: Dict[str, float] = {
    "e_conflict_rate": 2.0,
    "e_mean_nn": 1.0,
    "e_avg_same_cell_conflicts": 1.5,
    "e_p10_nn": 1.5,
}

def interaction_calibration_bounds() -> List[Tuple[float, float]]:
    """DE bounds for w_gap, w_conflict, cell_sharing_prob."""
    return list(INTERACTION_PARAM_BOUNDS)


def unpack_interaction_calibration_x(x: List[float]) -> Dict[str, float]:
    """Map DE vector → w_gap, w_conflict, cell_sharing_prob."""
    weights = {k: 0.0 for k in INTERACTION_WEIGHT_NAMES}
    weights["w_gap"] = float(x[0])
    weights["w_conflict"] = float(x[1])
    return {**weights, "cell_sharing_prob": float(x[2])}


def _safe_rel_error(gen_val: float, real_val: float, floor: float = 1e-6) -> float:
    """Relative error with a floor to avoid exploding when the real value is tiny."""
    return abs(float(gen_val) - float(real_val)) / max(abs(float(real_val)), floor)


def compute_physical_error(
    real: Dict[str, float],
    gen: Dict[str, float],
    score_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Physical IA error using the agreed metrics:
      conflict_rate, mean_nn_distance, avg_same_cell_conflicts, p10_nn_distance.

    ``score_weights`` maps error-term keys to multipliers, e.g.
    ``e_conflict_rate``, ``e_mean_nn``, ``e_avg_same_cell_conflicts``, ``e_p10_nn``.
    Lower physical_score is better.
    """
    w = score_weights or DEFAULT_PHYSICAL_SCORE_WEIGHTS

    e_conflict_rate = abs(gen["conflict_rate"] - real["conflict_rate"])

    e_mean_nn = _safe_rel_error(
        gen["mean_nn_distance"],
        real["mean_nn_distance"],
        floor=1.0,
    )

    e_avg_conflicts = _safe_rel_error(
        gen["avg_same_cell_conflicts"],
        real["avg_same_cell_conflicts"],
        floor=0.10,
    )

    e_p10_nn = _safe_rel_error(
        gen["p10_nn_distance"],
        real["p10_nn_distance"],
        floor=0.25,
    )

    terms = {
        "e_conflict_rate": e_conflict_rate,
        "e_mean_nn": e_mean_nn,
        "e_avg_same_cell_conflicts": e_avg_conflicts,
        "e_p10_nn": e_p10_nn,
    }
    physical_score = sum(float(w.get(k, 0.0)) * float(v) for k, v in terms.items())

    return {
        "physical_score": physical_score,
        **terms,
    }


def interaction_calibration_loss(
    evaluation: Dict[str, Any],
    direction: str,
    bleu_drop_allowed: Optional[float] = None,
    bleu_floor: Optional[float] = None,
    bleu_drop_penalty: Optional[float] = None,
    bleu_floor_penalty: Optional[float] = None,
    bleu_objective_weight: Optional[float] = None,
    physical_score_weights: Optional[Dict[str, float]] = None,
) -> float:
    """
    Physical IA calibration loss.

    Primary objective:
        weighted physical error + BLEU objective (weight 0.75) + guard penalties.

    JSD is not used in the IA calibration loss.
    """
    cfg = INTERACTION_BLEU_BY_DIRECTION.get(direction, INTERACTION_BLEU_BY_DIRECTION["A"])

    if bleu_drop_allowed is None:
        bleu_drop_allowed = cfg["bleu_drop_allowed"]
    if bleu_floor is None:
        bleu_floor = cfg["bleu_floor"]
    if bleu_drop_penalty is None:
        bleu_drop_penalty = cfg["bleu_drop_penalty"]
    if bleu_floor_penalty is None:
        bleu_floor_penalty = cfg["bleu_floor_penalty"]
    if bleu_objective_weight is None:
        bleu_objective_weight = cfg.get("bleu_objective_weight", 0.75)

    real = evaluation["real"]
    inter = evaluation["generated_with_interaction"]

    # ---- Physical component ----
    phys = compute_physical_error(
        real, inter, score_weights=physical_score_weights,
    )
    physical_score = float(phys["physical_score"])

    # ---- BLEU component ----
    bleu_inter = evaluation.get("mean_per_agent_bleu2_vs_real_with_interaction")
    bleu_no = evaluation.get("mean_per_agent_bleu2_vs_real_no_interaction")

    if bleu_inter is None or math.isnan(bleu_inter):
        bleu_inter = 0.0

    loss = physical_score

    # BLEU is now an actual calibration objective.
    loss += bleu_objective_weight * (1.0 - float(bleu_inter))

    # Soft penalty if IA damages the sharing-only baseline too much.
    if bleu_no is not None and not math.isnan(bleu_no):
        bleu_drop = float(bleu_no - bleu_inter)
        loss += bleu_drop_penalty * max(0.0, bleu_drop - bleu_drop_allowed)

    # Safety floor to avoid sequence-quality collapse.
    loss += bleu_floor_penalty * max(0.0, bleu_floor - float(bleu_inter))

    return float(loss)


class _InteractionCalibrationObjective:
    """Picklable DE objective: w_gap + w_conflict + cell_sharing_prob."""

    def __init__(
        self,
        direction: str,
        train_scenarios,
        fixed_base_params,
        centroids,
        transition_counts,
        neighbors,
        cell_kinematics,
        norm_stats,
        mean_step_len,
        std_step_len,
        max_scenarios_per_iter,
        seed,
        higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
        max_history_order: int = MAX_HISTORY_ORDER,
        bleu_loss_kwargs: Optional[Dict[str, float]] = None,
    ):
        self.direction = direction
        self.train_scenarios = train_scenarios
        self.fixed_base_params = fixed_base_params
        self.centroids = centroids
        self.transition_counts = transition_counts
        self.neighbors = neighbors
        self.cell_kinematics = cell_kinematics
        self.norm_stats = norm_stats
        self.mean_step_len = mean_step_len
        self.std_step_len = std_step_len
        self.max_scenarios_per_iter = max_scenarios_per_iter
        self.seed = seed
        self.higher_order_counts = higher_order_counts
        self.max_history_order = max_history_order
        self.bleu_loss_kwargs = dict(bleu_loss_kwargs or {})

    def __call__(self, x):
        import time as _t
        t0 = _t.perf_counter()
        x = [float(v) for v in x]
        interaction = unpack_interaction_calibration_x(x)
        csp = interaction["cell_sharing_prob"]

        scenarios = self.train_scenarios
        if (self.max_scenarios_per_iter is not None
                and len(self.train_scenarios) > self.max_scenarios_per_iter):
            iter_rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, *np.asarray(x).view(np.uint64).tolist()])
            )
            idx = iter_rng.choice(
                len(self.train_scenarios), size=self.max_scenarios_per_iter, replace=False,
            )
            scenarios = [self.train_scenarios[i] for i in idx]

        params_sharing = zero_interaction_weights(self.fixed_base_params)
        params_sharing["cell_sharing_prob"] = csp
        params_inter = {
            **self.fixed_base_params,
            **{k: interaction[k] for k in INTERACTION_WEIGHT_NAMES},
            "cell_sharing_prob": csp,
        }

        results, _ = run_model_on_real_scenarios(
            scenarios, self.centroids, self.transition_counts, self.neighbors,
            self.cell_kinematics, self.norm_stats, params_sharing, params_inter,
            self.mean_step_len, self.std_step_len,
            higher_order_counts=self.higher_order_counts,
            max_history_order=self.max_history_order,
        )
        evaluation = evaluate_scenario_results(results, self.centroids)
        loss = interaction_calibration_loss(
            evaluation, self.direction, **self.bleu_loss_kwargs,
        )

        bleu_s = evaluation.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan"))
        bleu_i = evaluation.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan"))
        bleu_drop = (
            float(bleu_s - bleu_i)
            if bleu_s == bleu_s and bleu_i == bleu_i
            else float("nan")
        )
        phys = compute_physical_error(
            evaluation["real"],
            evaluation["generated_with_interaction"],
        )
        cfg = INTERACTION_BLEU_BY_DIRECTION.get(self.direction, INTERACTION_BLEU_BY_DIRECTION["A"])
        active = "  ".join(
            f"{k}={interaction.get(k, 0.0):.3f}"
            for k in INTERACTION_WEIGHT_NAMES
            if abs(interaction.get(k, 0.0)) > 1e-12
        )
        print(
            f"    [interaction] loss={loss:.4f}  dir={self.direction}  "
            f"phys={phys['physical_score']:.4f}  "
            f"{active}  share={csp:.3f}  bleu_share={bleu_s:.3f}  bleu_ia={bleu_i:.3f}  "
            f"drop={bleu_drop:.3f}  floor={cfg['bleu_floor']:.2f}  "
            f"({_t.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        return loss


# Ablation / diagnostics: disable BLEU objective + floor/drop penalties.
NO_BLEU_SAFEGUARD_KWARGS: Dict[str, float] = {
    "bleu_objective_weight": 0.0,
    "bleu_drop_penalty": 0.0,
    "bleu_floor_penalty": 0.0,
    "bleu_floor": 0.0,
    "bleu_drop_allowed": 1.0,
}

def calibrate_interaction_params(
    direction: str,
    raw_tracks_path: Path,
    centroids: np.ndarray,
    polygons: List[np.ndarray],
    bbox: Tuple,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    fixed_base_params: Dict[str, float],
    mean_step_len: float,
    std_step_len: float,
    out_dir: Path,
    maxiter: int = INTERACTION_CALIB_MAXITER,
    popsize: int = 8,
    seed: int = RANDOM_SEED,
    max_scenarios_per_iter: Optional[int] = None,
    workers: int = -1,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
    train_trajectories: Optional[List[dict]] = None,
    vehicle_split_manifest: Optional[Union[Path, Dict[str, Any]]] = None,
    disable_bleu_safeguard: bool = False,
    params_filename: Optional[str] = None,
) -> Dict[str, float]:
    """
    Calibrate ``w_gap``, ``w_conflict``, and ``cell_sharing_prob``.

    Uses physical error + BLEU objective (weight 0.75), unless
    ``disable_bleu_safeguard=True`` (physical-only ablation).

    ``higher_order_counts`` must come from the same single-agent train split used for
    ``transition_counts``. Pass it explicitly, or supply ``train_trajectories`` to build it.
    """
    if higher_order_counts is None and train_trajectories:
        higher_order_counts = build_higher_order_transition_counts(
            train_trajectories,
            max_order=max_history_order,
        )
        print(
            f"[HISTORY] Built higher-order counts (orders 2–{max_history_order}) "
            f"from {len(train_trajectories)} train trajectories for interaction calibration."
        )
    elif higher_order_counts is None:
        print(
            "[WARN] higher_order_counts is None and train_trajectories not provided; "
            "interaction DE/eval will use first-order history only."
        )

    bounds = interaction_calibration_bounds()
    param_names = list(INTERACTION_PARAM_NAMES)
    bleu_cfg = INTERACTION_BLEU_BY_DIRECTION.get(direction, INTERACTION_BLEU_BY_DIRECTION["A"])
    bleu_loss_kwargs = dict(NO_BLEU_SAFEGUARD_KWARGS) if disable_bleu_safeguard else {}

    print(f"\n[CALIBRATE-INTERACTION] Direction {direction}  (IA-KHTM)")
    print(f"  Parameters : {param_names}")
    print(f"  Bounds     : {bounds}")
    if disable_bleu_safeguard:
        print("  BLEU cfg   : DISABLED (physical-only objective)")
    else:
        print(
            f"  BLEU cfg   : obj_weight={bleu_cfg.get('bleu_objective_weight', 0.5)}  "
            f"drop_penalty={bleu_cfg['bleu_drop_penalty']}  "
            f"allowed_drop={bleu_cfg['bleu_drop_allowed']:.3f}  "
            f"floor={bleu_cfg['bleu_floor']:.2f}"
        )
    print(f"  maxiter={maxiter}, popsize={popsize}, workers={workers}")

    print(f"[LOAD] {raw_tracks_path.name} ...")
    _t0 = time.perf_counter()
    df = load_tracks_dataframe(raw_tracks_path)
    print(f"[LOAD] {len(df):,} rows loaded  ({time.perf_counter() - _t0:.1f}s)")

    print(f"[SCENARIOS] Building scenario pool for direction {direction}...")
    scenarios_all = build_real_interaction_scenarios(
        df=df,
        direction=direction,
        n_agents=SCENARIO_N_AGENTS,
        radius_m=SCENARIO_RADIUS_M,
        future_horizon=SCENARIO_MAX_FUTURE_STEPS,
        min_future_steps=SCENARIO_MIN_FUTURE_STEPS,
        max_future_steps=SCENARIO_MAX_FUTURE_STEPS,
        max_scenarios=None,
    )

    if not scenarios_all:
        raise RuntimeError(f"No real scenarios available for direction {direction}.")

    train_scenarios, eval_scenarios, _ = split_ia_scenarios_train_eval(
        scenarios_all,
        direction=direction,
        vehicle_split_manifest=vehicle_split_manifest,
        seed=seed,
        log_prefix="SCENARIO SPLIT",
    )

    if not train_scenarios:
        raise RuntimeError(f"No training scenarios available for direction {direction}.")

    fixed_base_params = dict(fixed_base_params)
    spacing_targets = estimate_real_nn_spacing_targets(train_scenarios, centroids)
    fixed_base_params.update(spacing_targets)
    fixed_base_params.pop("target_p10_nn", None)
    print(
        f"[SPACING TARGETS] Direction {direction}: "
        f"median_nn={spacing_targets['target_median_nn']:.3f} m, "
        f"mean_nn={spacing_targets['target_mean_nn']:.3f} m"
    )

    _n_pop = popsize * len(bounds)
    print(
        f"[DE] Starting optimisation — initial population: {_n_pop} candidates "
        f"× {maxiter} max iterations ..."
    )
    _de_iter = [0]
    _de_t0 = [time.perf_counter()]

    def _de_callback(xk, convergence=0.0):
        _de_iter[0] += 1
        elapsed = time.perf_counter() - _de_t0[0]
        print(
            f"  [DE] generation {_de_iter[0]:3d}/{maxiter}  "
            f"convergence={convergence:.4f}  elapsed={elapsed:.0f}s",
            flush=True,
        )
        return False

    objective = _InteractionCalibrationObjective(
        direction=direction,
        train_scenarios=train_scenarios,
        fixed_base_params=fixed_base_params,
        centroids=centroids,
        transition_counts=transition_counts,
        neighbors=neighbors,
        cell_kinematics=cell_kinematics,
        norm_stats=norm_stats,
        mean_step_len=mean_step_len,
        std_step_len=std_step_len,
        max_scenarios_per_iter=max_scenarios_per_iter,
        seed=seed,
        higher_order_counts=higher_order_counts,
        max_history_order=max_history_order,
        bleu_loss_kwargs=bleu_loss_kwargs,
    )

    result = _differential_evolution(
        objective,
        bounds=bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        tol=1e-3,
        mutation=(0.5, 1.0),
        recombination=0.7,
        workers=workers,
        polish=False,
        callback=_de_callback,
    )
    print(
        f"[DE] Optimisation complete — best loss={result.fun:.4f}  "
        f"converged={result.success}  nfev={result.nfev}",
        flush=True,
    )

    unpacked = unpack_interaction_calibration_x(list(result.x))
    best = zero_interaction_weights(fixed_base_params)
    best.update({k: unpacked[k] for k in INTERACTION_WEIGHT_NAMES})
    best["cell_sharing_prob"] = unpacked["cell_sharing_prob"]
    best.update({
        k: fixed_base_params[k]
        for k in ("target_median_nn", "target_mean_nn")
        if k in fixed_base_params
    })

    if eval_scenarios:
        default_csp = (
            CELL_SHARING_PROBABILITY_A if direction == "A" else CELL_SHARING_PROBABILITY_B
        )
        params_sharing_eval = zero_interaction_weights(fixed_base_params)
        params_sharing_eval["cell_sharing_prob"] = best["cell_sharing_prob"]
        params_inter_eval = {**fixed_base_params, **best}

        eval_results, _ = run_model_on_real_scenarios(
            eval_scenarios, centroids, transition_counts, neighbors,
            cell_kinematics, norm_stats, params_sharing_eval, params_inter_eval,
            mean_step_len, std_step_len,
            higher_order_counts=higher_order_counts,
            max_history_order=max_history_order,
        )
        eval_metrics = evaluate_scenario_results(eval_results, centroids)

        eval_path = out_dir / f"interaction_eval_holdout_direction{direction}.json"
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_metrics, f, indent=2)

        print(f"[SAVE] Held-out interaction evaluation → {eval_path}")
        bleu = eval_metrics.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan"))
        gen = eval_metrics.get("generated_with_interaction", {})
        phys = eval_metrics.get("physical_error_with_interaction", {})
        phys_score = phys.get("physical_score", float("nan")) if isinstance(phys, dict) else float("nan")
        print(
            f"[HOLDOUT EVAL] Direction {direction}: phys={phys_score:.4f}  "
            f"BLEU-2={bleu:.4f}  "
            f"conflict={gen.get('conflict_rate', float('nan')):.4f}  "
            f"mean_NN={gen.get('mean_nn_distance', float('nan')):.3f}m"
        )

    fname = params_filename or f"interaction_params_direction{direction}.json"
    out_path = out_dir / fname
    best_interaction = {
        k: best[k] for k in INTERACTION_PARAM_NAMES if k in best
    }
    best_interaction.update({
        k: best[k] for k in ("target_median_nn", "target_mean_nn") if k in best
    })
    payload = {
        "direction": direction,
        "model": "IA-KHTM",
        "calibrated_param_names": param_names,
        "disable_bleu_safeguard": bool(disable_bleu_safeguard),
        "loss_config": (
            dict(NO_BLEU_SAFEGUARD_KWARGS) if disable_bleu_safeguard else dict(bleu_cfg)
        ),
        "best_interaction_params": best_interaction,
        "best_loss": float(result.fun),
        "nfev": int(result.nfev),
        "success": bool(result.success),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[SAVE] Interaction calibration → {out_path}")
    print(json.dumps(payload["best_interaction_params"], indent=2))

    return best


# ============================================================
# Real multi-agent scenario construction
# ============================================================

def compress_consecutive_duplicates(seq: List[int]) -> List[int]:
    if not seq:
        return []
    out = [int(seq[0])]
    for x in seq[1:]:
        if int(x) != out[-1]:
            out.append(int(x))
    return out


def smooth_short_aba_flips(seq: List[int]) -> List[int]:
    """Remove A-B-A cell oscillations caused by boundary jitter."""
    if len(seq) < 3:
        return [int(x) for x in seq]
    out = [int(x) for x in seq]
    for i in range(1, len(out) - 1):
        if out[i - 1] == out[i + 1] and out[i] != out[i - 1]:
            out[i] = out[i - 1]
    return out


def clean_real_future_sequence(
    seq: List[int],
    compress_duplicates: bool = True,
    smooth_aba: bool = False,
) -> List[int]:
    out = [int(x) for x in seq]
    if compress_duplicates:
        out = compress_consecutive_duplicates(out)
    if smooth_aba:
        out = smooth_short_aba_flips(out)
    return out


def filter_tracks_by_coverage(df: pd.DataFrame, direction: str, min_fraction: float = 0.60) -> pd.DataFrame:
    """Keep only tracks whose displacement is ≥ min_fraction of the estimated road length."""
    df_dir = df[df["direction"] == direction].copy()
    if df_dir.empty:
        return df_dir

    disp_vals, summaries = [], []
    for (run_id, vid), g in df_dir.groupby(["run_id", "object_ID"]):
        g = g.sort_values("frame_ID")
        disp = float(np.hypot(
            float(g.iloc[-1]["x"]) - float(g.iloc[0]["x"]),
            float(g.iloc[-1]["y"]) - float(g.iloc[0]["y"]),
        ))
        disp_vals.append(disp)
        summaries.append((int(run_id), int(vid), disp))

    if not disp_vals:
        return df_dir

    road_len_est = float(np.percentile(disp_vals, 90))
    min_disp     = min_fraction * road_len_est
    keep_pairs   = {(r, v) for r, v, d in summaries if d >= min_disp}

    out = df_dir[
        df_dir.apply(lambda r: (int(r["run_id"]), int(r["object_ID"])) in keep_pairs, axis=1)
    ].copy()
    print(f"[FILTER] Direction {direction}: road_len_est={road_len_est:.2f}m, "
          f"min_disp={min_disp:.2f}m, kept_tracks={len(keep_pairs)}")
    return out


def build_real_interaction_scenarios(
    df: pd.DataFrame,
    direction: str,
    n_agents: int = SCENARIO_N_AGENTS,
    radius_m: float = SCENARIO_RADIUS_M,
    future_horizon: int = SCENARIO_FUTURE_HORIZON,
    min_future_steps: int = SCENARIO_MIN_FUTURE_STEPS,
    max_future_steps: int = SCENARIO_MAX_FUTURE_STEPS,
    max_scenarios: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Extract real local n-vehicle snapshots from the raw tracks.

    Required columns: run_id, frame_ID, object_ID, direction,
                      x, y, speed, acceleration, cell_id

    Raw future windows must have length in [min_future_steps, max_future_steps]
    (before cleaning). Legacy keys frame_ID / start_speeds / start_accels are kept
    for run_model_on_real_scenarios.
    """
    if max_scenarios is None:
        max_scenarios = SCENARIO_MAX_SCENARIOS

    required = {"run_id", "frame_ID", "object_ID", "direction", "x", "y", "speed", "acceleration", "cell_id"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df_dir = filter_tracks_by_coverage(df, direction, min_fraction=0.60)
    df_dir = df_dir.sort_values(["run_id", "object_ID", "frame_ID"]).reset_index(drop=True)
    print(f"[SCENARIOS] df_dir columns: {list(df_dir.columns)}")

    # Build future lookup:
    #   - raw_future_lookup keeps the raw per-frame window length
    #   - future_lookup keeps the cleaned cell sequence for evaluation/simulation
    future_lookup: Dict[Tuple[int, int, int], List[int]] = {}
    raw_future_lookup: Dict[Tuple[int, int, int], List[int]] = {}
    xy_future_lookup: Dict[Tuple[int, int, int], List[List[float]]] = {}

    for (run_id, vid), g in df_dir.groupby(["run_id", "object_ID"]):
        g = g.sort_values("frame_ID")
        frames = g["frame_ID"].to_numpy()
        cells  = g["cell_id"].to_numpy()
        xs     = g["x"].to_numpy(dtype=float)
        ys     = g["y"].to_numpy(dtype=float)

        for idx, fr in enumerate(frames):
            raw = cells[idx: idx + max_future_steps].tolist()
            raw_future_lookup[(int(run_id), int(vid), int(fr))] = raw
            future_lookup[(int(run_id), int(vid), int(fr))] = clean_real_future_sequence(
                raw, SCENARIO_COMPRESS_DUPL, SCENARIO_SMOOTH_ABA
            )
            n_xy = min(len(frames) - idx, max_future_steps)
            xy_future_lookup[(int(run_id), int(vid), int(fr))] = [
                [float(xs[idx + k]), float(ys[idx + k])] for k in range(n_xy)
            ]

    scenarios: List[Dict[str, Any]] = []
    seen: set = set()

    for (run_id, frame_id), frame_df in df_dir.groupby(["run_id", "frame_ID"]):
        frame_df = frame_df.reset_index(drop=True)
        if len(frame_df) < n_agents:
            continue

        coords = frame_df[["x", "y"]].to_numpy(dtype=float)

        for i in range(len(frame_df)):
            anchor_xy = coords[i]
            dists     = np.linalg.norm(coords - anchor_xy, axis=1)
            idxs      = np.where(dists <= radius_m)[0]
            if len(idxs) < n_agents:
                continue

            idxs = idxs[np.argsort(dists[idxs])[:n_agents]]
            cand = frame_df.iloc[idxs].copy()

            vehicle_ids = cand["object_ID"].astype(int).tolist()
            if len(set(vehicle_ids)) != n_agents:
                continue

            sig = (int(run_id), tuple(sorted(vehicle_ids)))
            if sig in seen:
                continue

            start_cells = cand["cell_id"].astype(int).tolist()
            if any(c < 0 for c in start_cells):
                continue

            real_futures: List[List[int]] = []
            real_future_xy: List[List[List[float]]] = []
            raw_future_lengths: List[int] = []
            valid = True

            for vid in vehicle_ids:
                key = (int(run_id), int(vid), int(frame_id))

                raw_fut = raw_future_lookup.get(key)
                fut     = future_lookup.get(key)
                raw_xy  = xy_future_lookup.get(key, [])

                raw_len = len(raw_fut) if raw_fut is not None else 0

                if raw_fut is None or raw_len < min_future_steps or raw_len > max_future_steps:
                    valid = False
                    break

                if fut is None or len(fut) < 2:
                    valid = False
                    break

                real_futures.append([int(c) for c in fut])
                raw_future_lengths.append(int(raw_len))
                n_xy = min(len(raw_xy), len(fut))
                real_future_xy.append([[float(p[0]), float(p[1])] for p in raw_xy[:n_xy]])

            if not valid:
                continue

            real_starts = [traj[0] for traj in real_futures if traj]
            if real_starts != start_cells:
                print(f"[SCENARIOS WARNING] Cell mismatch — skipping. run={run_id} frame={frame_id}")
                continue

            xy = cand[["x", "y"]].to_numpy(dtype=float)
            mean_pw = float(np.mean(np.linalg.norm(
                xy[:, None, :] - xy[None, :, :], axis=-1
            )[np.triu_indices(n_agents, k=1)]))

            init_speeds = [float(v) for v in cand["speed"].tolist()]
            init_accels = [float(a) for a in cand["acceleration"].tolist()]

            scenarios.append({
                "run_id": int(run_id),
                "frame_id": int(frame_id),
                "direction": str(direction),
                "vehicle_ids": [int(v) for v in vehicle_ids],
                "start_cells": [int(c) for c in start_cells],
                "init_speeds": init_speeds,
                "init_accels": init_accels,
                "real_future_cells": real_futures,
                "real_future_xy": real_future_xy,
                "raw_future_lengths": raw_future_lengths,
                # Legacy / internal (run_model_on_real_scenarios, plots)
                "frame_ID": int(frame_id),
                "start_speeds": init_speeds,
                "start_accels": init_accels,
                "anchor_vehicle_id": int(frame_df.iloc[i]["object_ID"]),
                "positions_xy": cand[["x", "y"]].to_numpy(dtype=float).tolist(),
                "mean_pairwise_distance": mean_pw,
            })
            seen.add(sig)

            if max_scenarios is not None and len(scenarios) >= max_scenarios:
                return scenarios

    return scenarios


def load_vehicle_split_manifest(path: Union[Path, str]) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if "train_vehicles" not in manifest or "eval_vehicles" not in manifest:
        raise ValueError(f"Invalid vehicle split manifest: {path}")
    return manifest


def resolve_vehicle_split_manifest(
    override: Optional[Union[Path, str, Dict[str, Any]]] = None,
) -> Optional[Union[Path, Dict[str, Any]]]:
    """
    Return the active vehicle split manifest path/dict, or None for legacy random splits.

    Raises FileNotFoundError when strict mode is on but the manifest file is missing.
    Set ``KHTM_LEGACY_SPLIT=1`` to disable strict mode (e.g. ``run_all.py --legacy-split``).
    """
    if override is not None:
        return override
    if not strict_split_enabled():
        return None
    path = VEHICLE_SPLIT_MANIFEST_PATH
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        ensure_split_manifest(DEFAULT_LEBANON_CSV, path)
    return path


def vehicle_keys_from_manifest(manifest: Dict[str, Any]) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    train_keys = {(int(r), int(v)) for r, v in manifest["train_vehicles"]}
    eval_keys = {(int(r), int(v)) for r, v in manifest["eval_vehicles"]}
    return train_keys, eval_keys


def trajectory_vehicle_key(rec: dict) -> Tuple[int, int]:
    run_id = int(rec["run_id"])
    vid = rec.get("vehicle_id", rec.get("object_ID", rec.get("id")))
    if vid is None:
        raise KeyError("Trajectory record missing vehicle id (vehicle_id / object_ID / id)")
    return run_id, int(vid)


def split_trajectories_by_vehicle_manifest(
    trajectories: List[dict],
    manifest: Dict[str, Any],
) -> Tuple[List[dict], List[dict]]:
    train_keys, eval_keys = vehicle_keys_from_manifest(manifest)
    tr_train, tr_eval, unknown = [], [], 0
    for rec in trajectories:
        key = trajectory_vehicle_key(rec)
        if key in train_keys:
            tr_train.append(rec)
        elif key in eval_keys:
            tr_eval.append(rec)
        else:
            unknown += 1
    if unknown:
        print(
            f"[SPLIT WARN] {unknown} trajectories not in vehicle manifest "
            f"(train={len(tr_train)}, eval={len(tr_eval)})"
        )
    return tr_train, tr_eval


def select_scenarios_by_vehicle_manifest(
    scenarios_all: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Strict IA split: train scenarios use train vehicles only; eval uses eval
    vehicles only. Mixed scenarios are discarded.
    """
    train_keys, eval_keys = vehicle_keys_from_manifest(manifest)
    train_scenarios: List[Dict[str, Any]] = []
    eval_scenarios: List[Dict[str, Any]] = []
    mixed = 0
    for sc in scenarios_all:
        vids = {(int(sc["run_id"]), int(v)) for v in sc["vehicle_ids"]}
        if vids <= train_keys:
            train_scenarios.append(sc)
        elif vids <= eval_keys:
            eval_scenarios.append(sc)
        else:
            mixed += 1
    return train_scenarios, eval_scenarios, mixed


def split_scenarios_train_eval(
    scenarios: List[Dict[str, Any]],
    train_fraction: float = SCENARIO_TRAIN_FRACTION,
    seed: int = SCENARIO_SPLIT_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Random train/eval split of extracted scenarios (default 80/20).

    Kept for legacy / utility use. Prefer ``select_train_eval_scenarios`` /
    ``split_ia_scenarios_train_eval`` for the default temporally blocked IA protocol.
    """
    if not scenarios:
        return [], []

    rng = np.random.default_rng(seed)
    idx = np.arange(len(scenarios))
    rng.shuffle(idx)

    n_train = max(1, int(round(train_fraction * len(idx))))
    n_train = min(n_train, len(idx) - 1) if len(idx) > 1 else len(idx)

    train_idx = idx[:n_train]
    eval_idx  = idx[n_train:]

    train_scenarios = [scenarios[int(i)] for i in train_idx]
    eval_scenarios  = [scenarios[int(i)] for i in eval_idx]

    return train_scenarios, eval_scenarios


def ia_scenario_time_block_enabled() -> bool:
    """
    Default True. Disabled when ``KHTM_LEGACY_IA_SPLIT=1`` or ``KHTM_LEGACY_SPLIT=1``
    (full legacy protocol also restores random IA scenario splits).
    """
    if os.environ.get("KHTM_LEGACY_IA_SPLIT", "0") == "1":
        return False
    if os.environ.get("KHTM_LEGACY_SPLIT", "0") == "1":
        return False
    return True


def _scenario_forecast_end_frame(
    sc: Dict[str, Any],
    default_horizon: int,
) -> int:
    """Last frame index covered by the scenario's recorded future window."""
    start = int(sc["frame_id"])
    raws = sc.get("raw_future_lengths") or []
    if raws:
        length = int(min(int(x) for x in raws))
    else:
        length = int(default_horizon)
    length = max(1, length)
    return start + length - 1


def resolve_ia_scenario_time_gap_frames(
    gap_frames: Optional[int] = None,
) -> int:
    """Buffer (frames) between train and eval time blocks; default = eval horizon."""
    if gap_frames is not None:
        return max(0, int(gap_frames))
    if IA_SCENARIO_TIME_GAP_FRAMES is not None:
        return max(0, int(IA_SCENARIO_TIME_GAP_FRAMES))
    return max(0, int(SCENARIO_MIN_FUTURE_STEPS))


def split_scenarios_time_block(
    scenarios: List[Dict[str, Any]],
    train_fraction: float = SCENARIO_TRAIN_FRACTION,
    gap_frames: Optional[int] = None,
    default_horizon: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Temporally blocked train/eval split (per ``run_id``).

    Cut at the ``train_fraction`` quantile of scenario *start* frames. Eval =
    scenarios with start ≥ cut. Train = scenarios whose full forecast window
    ends strictly before ``cut - gap``. Scenarios in the buffer are dropped so
    train/eval windows cannot overlap.
    """
    if not scenarios:
        return [], [], {
            "mode": "time_block",
            "gap_frames": 0,
            "n_dropped": 0,
            "runs": [],
        }

    horizon = int(
        SCENARIO_MIN_FUTURE_STEPS if default_horizon is None else default_horizon
    )
    gap = resolve_ia_scenario_time_gap_frames(gap_frames)

    by_run: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for sc in scenarios:
        by_run[int(sc["run_id"])].append(sc)

    train_scenarios: List[Dict[str, Any]] = []
    eval_scenarios: List[Dict[str, Any]] = []
    run_meta: List[Dict[str, Any]] = []

    for rid in sorted(by_run):
        group = sorted(by_run[rid], key=lambda s: int(s["frame_id"]))
        starts = np.asarray([int(s["frame_id"]) for s in group], dtype=int)
        t_cut = int(np.quantile(starts, float(train_fraction)))
        boundary = t_cut - gap  # train forecast must end before this

        n_tr = n_ev = n_drop = 0
        for sc in group:
            start = int(sc["frame_id"])
            end = _scenario_forecast_end_frame(sc, horizon)
            if start >= t_cut:
                eval_scenarios.append(sc)
                n_ev += 1
            elif end < boundary:
                train_scenarios.append(sc)
                n_tr += 1
            else:
                n_drop += 1

        run_meta.append({
            "run_id": int(rid),
            "frame_range": [int(starts.min()), int(starts.max())],
            "t_cut": int(t_cut),
            "boundary": int(boundary),
            "n_pool": len(group),
            "n_train": n_tr,
            "n_eval": n_ev,
            "n_dropped_gap": n_drop,
        })

    info = {
        "mode": "time_block",
        "train_fraction": float(train_fraction),
        "gap_frames": int(gap),
        "default_horizon": int(horizon),
        "n_train": len(train_scenarios),
        "n_eval": len(eval_scenarios),
        "n_dropped": len(scenarios) - len(train_scenarios) - len(eval_scenarios),
        "runs": run_meta,
    }
    return train_scenarios, eval_scenarios, info


def select_train_eval_scenarios_random(
    scenarios_all: List[Dict[str, Any]],
    total_to_use: Optional[int] = SCENARIO_TOTAL_TO_USE,
    train_fraction: float = SCENARIO_TRAIN_FRACTION,
    seed: int = SCENARIO_SPLIT_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Legacy random shuffle + 80/20 split (optional pool cap)."""
    if not scenarios_all:
        return [], []

    scenarios_all = sorted(
        scenarios_all,
        key=lambda s: (s["run_id"], s["frame_id"], s["vehicle_ids"][0]),
    )
    rng = np.random.default_rng(seed)
    idx = np.arange(len(scenarios_all))
    rng.shuffle(idx)

    if total_to_use is not None:
        total_to_use = max(1, min(int(total_to_use), len(idx)))
        idx = idx[:total_to_use]

    n_total = len(idx)
    if n_total == 1:
        return [scenarios_all[int(idx[0])]], []

    n_train = int(round(train_fraction * n_total))
    n_train = max(1, min(n_train, n_total - 1))

    train_idx = idx[:n_train]
    eval_idx = idx[n_train:]

    train_scenarios = [scenarios_all[int(i)] for i in train_idx]
    eval_scenarios = [scenarios_all[int(i)] for i in eval_idx]
    return train_scenarios, eval_scenarios


def select_train_eval_scenarios(
    scenarios_all: List[Dict[str, Any]],
    total_to_use: Optional[int] = SCENARIO_TOTAL_TO_USE,
    train_fraction: float = SCENARIO_TRAIN_FRACTION,
    seed: int = SCENARIO_SPLIT_SEED,
    gap_frames: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Select train/eval IA scenarios.

    Default: temporally blocked 80/20 split with a forecast-horizon buffer.
    Legacy random shuffle: ``KHTM_LEGACY_IA_SPLIT=1`` or ``KHTM_LEGACY_SPLIT=1``.

    ``seed`` is unused for the time-block path (deterministic in frame order) but
    kept for API compatibility with callers/ablations.
    """
    if not scenarios_all:
        return [], []

    if not ia_scenario_time_block_enabled():
        return select_train_eval_scenarios_random(
            scenarios_all,
            total_to_use=total_to_use,
            train_fraction=train_fraction,
            seed=seed,
        )

    pool = list(scenarios_all)
    if total_to_use is not None:
        # Keep earliest scenarios by time so the temporal cut remains meaningful.
        pool = sorted(
            pool,
            key=lambda s: (int(s["run_id"]), int(s["frame_id"]), s["vehicle_ids"][0]),
        )
        pool = pool[: max(1, min(int(total_to_use), len(pool)))]

    train_scenarios, eval_scenarios, _ = split_scenarios_time_block(
        pool,
        train_fraction=train_fraction,
        gap_frames=gap_frames,
    )
    return train_scenarios, eval_scenarios


def split_ia_scenarios_train_eval(
    scenarios_all: List[Dict[str, Any]],
    *,
    direction: str,
    vehicle_split_manifest: Optional[Union[Path, str, Dict[str, Any]]] = None,
    total_to_use: Optional[int] = SCENARIO_TOTAL_TO_USE,
    train_fraction: float = SCENARIO_TRAIN_FRACTION,
    seed: int = SCENARIO_SPLIT_SEED,
    gap_frames: Optional[int] = None,
    log_prefix: str = "SCENARIO SPLIT",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[int]]:
    """
    Split IA scenarios for calibration/eval.

    Default: temporally blocked 80/20 with a buffer of one prediction horizon
    (``SCENARIO_MIN_FUTURE_STEPS``) so train/eval windows do not overlap.
    Independent of the vehicle manifest used for SA/Voronoi.

    Legacy random 80/20: set ``KHTM_LEGACY_IA_SPLIT=1`` or ``KHTM_LEGACY_SPLIT=1``.
    """
    del vehicle_split_manifest  # SA manifest does not govern IA scenario split

    if not ia_scenario_time_block_enabled():
        train_scenarios, eval_scenarios = select_train_eval_scenarios_random(
            scenarios_all,
            total_to_use=total_to_use,
            train_fraction=train_fraction,
            seed=seed,
        )
        print(
            f"[{log_prefix}] Direction {direction}: "
            f"available={len(scenarios_all)}, "
            f"requested={total_to_use if total_to_use is not None else len(scenarios_all)}, "
            f"train={len(train_scenarios)}, eval={len(eval_scenarios)} "
            f"(mode=random_legacy, split_seed={seed})"
        )
        return train_scenarios, eval_scenarios, None

    pool = list(scenarios_all)
    if total_to_use is not None:
        pool = sorted(
            pool,
            key=lambda s: (int(s["run_id"]), int(s["frame_id"]), s["vehicle_ids"][0]),
        )
        pool = pool[: max(1, min(int(total_to_use), len(pool)))]

    train_scenarios, eval_scenarios, info = split_scenarios_time_block(
        pool,
        train_fraction=train_fraction,
        gap_frames=gap_frames,
    )
    gap = info["gap_frames"]
    print(
        f"[{log_prefix}] Direction {direction}: "
        f"available={len(scenarios_all)}, "
        f"requested={total_to_use if total_to_use is not None else len(scenarios_all)}, "
        f"train={len(train_scenarios)}, eval={len(eval_scenarios)}, "
        f"dropped_gap={info['n_dropped']} "
        f"(mode=time_block, fraction={train_fraction:.2f}, gap_frames={gap})"
    )
    for run in info.get("runs", []):
        print(
            f"[{log_prefix}]   run={run['run_id']} frames={run['frame_range']} "
            f"cut={run['t_cut']} → train={run['n_train']} eval={run['n_eval']} "
            f"drop={run['n_dropped_gap']}"
        )
    return train_scenarios, eval_scenarios, None


def split_trajectories_train_eval(
    trajectories: List[dict],
    train_fraction: float = SCENARIO_TRAIN_FRACTION,
    seed: int = SCENARIO_SPLIT_SEED,
) -> Tuple[List[dict], List[dict]]:
    """
    Random train/eval split of cell-trajectory records (default 80/20, same
    fraction/seed convention as ``split_scenarios_train_eval``).

    Single-agent calibration and empirical transition statistics should use
    only the train split; KHTM vs. Markov single-agent metrics should use the
    eval split as references (with transition_counts built from train).
    """
    if not trajectories:
        return [], []

    n = len(trajectories)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    n_train = max(1, int(round(train_fraction * n)))
    if n > 1:
        n_train = min(n_train, n - 1)
    else:
        n_train = n

    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]
    tr_train = [trajectories[int(i)] for i in train_idx]
    tr_eval = [trajectories[int(i)] for i in eval_idx]
    return tr_train, tr_eval


# Shared state for ProcessPool workers in ``run_model_on_real_scenarios``.
_SCENARIO_ROLLOUT_STATE: Dict[str, Any] = {}


def _resolve_n_workers(n_workers: int) -> int:
    """``-1`` → all logical CPUs; otherwise clamp to ``[1, cpu_count]``."""
    cpu = os.cpu_count() or 1
    if n_workers is None or int(n_workers) < 0:
        return int(cpu)
    return max(1, min(int(n_workers), int(cpu)))


def _init_scenario_rollout_worker(state: Dict[str, Any]) -> None:
    global _SCENARIO_ROLLOUT_STATE
    _SCENARIO_ROLLOUT_STATE = state


def _truncate_group_traj(gen, real):
    return [g[: len(r)] if len(g) >= len(r) else g for g, r in zip(gen, real)]


def _rollout_one_real_scenario(task: Tuple[int, Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Worker: generate base / sharing / IA rollouts for one scenario."""
    s_idx, sc = task
    st = _SCENARIO_ROLLOUT_STATE
    seed_base = int(st["rng_base_seed"])
    rng_seed = seed_base + int(s_idx)
    real_future = sc["real_future_cells"]
    max_steps = int(st["max_steps"])
    max_history_order = int(st["max_history_order"])
    higher_order_counts = st["higher_order_counts"]

    t0 = time.perf_counter()
    gen_no = generate_group_trajectories(
        sc["start_cells"], sc["start_speeds"], sc["start_accels"],
        st["centroids"], st["transition_counts"], st["neighbors"],
        st["cell_kinematics"], st["norm_stats"],
        st["params_no_inter"], st["mean_step_len"], st["std_step_len"], max_steps,
        rng=np.random.default_rng(rng_seed),
        direction_label=sc["direction"],
        higher_order_counts=higher_order_counts,
        max_history_order=max_history_order,
    )
    t_no = time.perf_counter() - t0

    t0 = time.perf_counter()
    gen_inter = generate_group_trajectories(
        sc["start_cells"], sc["start_speeds"], sc["start_accels"],
        st["centroids"], st["transition_counts"], st["neighbors"],
        st["cell_kinematics"], st["norm_stats"],
        st["params_inter"], st["mean_step_len"], st["std_step_len"], max_steps,
        rng=np.random.default_rng(rng_seed),
        direction_label=sc["direction"],
        higher_order_counts=higher_order_counts,
        max_history_order=max_history_order,
    )
    t_inter = time.perf_counter() - t0

    entry: Dict[str, Any] = {
        "scenario_index": s_idx,
        "frame_ID": sc["frame_ID"],
        "run_id": sc.get("run_id"),
        "vehicle_ids": sc["vehicle_ids"],
        "real_future_cells": real_future,
        "real_future_xy": sc.get("real_future_xy"),
        "generated_no_interaction": _truncate_group_traj(gen_no, real_future),
        "generated_with_interaction": _truncate_group_traj(gen_inter, real_future),
    }

    t_base = 0.0
    params_base = st.get("params_base")
    if params_base is not None:
        t0 = time.perf_counter()
        gen_base = generate_group_trajectories(
            sc["start_cells"], sc["start_speeds"], sc["start_accels"],
            st["centroids"], st["transition_counts"], st["neighbors"],
            st["cell_kinematics"], st["norm_stats"],
            params_base, st["mean_step_len"], st["std_step_len"], max_steps,
            rng=np.random.default_rng(rng_seed),
            direction_label=sc["direction"],
            higher_order_counts=higher_order_counts,
            max_history_order=max_history_order,
        )
        t_base = time.perf_counter() - t0
        entry["generated_base"] = _truncate_group_traj(gen_base, real_future)

    timings = {
        "wall_time_seconds_base": t_base,
        "wall_time_seconds_no_interaction": t_no,
        "wall_time_seconds_with_interaction": t_inter,
    }
    return entry, timings


def run_model_on_real_scenarios(
    scenarios: List[Dict[str, Any]],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    params_no_inter: Dict[str, float],
    params_inter: Dict[str, float],
    mean_step_len: float,
    std_step_len: float,
    max_steps: int = SCENARIO_SIM_MAX_STEPS,
    params_base: Optional[Dict[str, float]] = None,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
    rng_base_seed: Optional[int] = None,
    n_workers: int = 1,
) -> List[Dict[str, Any]]:
    """
    Run base, no-interaction (sharing-only), and interaction-aware generation
    from each real scenario's start.

    params_base      — Base KHTM: no interaction scores, default (hardcoded) sharing prob.
                       If None, the 'generated_base' key is omitted from results.
    params_no_inter  — KHTM + calibrated cell sharing: no interaction scores, calibrated sharing.
    params_inter     — Full IA-KHTM: interaction scores + calibrated sharing.
    rng_base_seed    — Base for per-scenario RNGs (``seed + scenario_index``).
                       Defaults to ``RANDOM_SEED``. Used by seed-robustness analysis
                       while keeping scenarios and calibrated params fixed.
    n_workers        — Parallel scenarios across CPU cores (``-1`` = all cores).
                       Seed-robustness passes ``-1``; other callers keep serial default.
    """
    seed_base = RANDOM_SEED if rng_base_seed is None else int(rng_base_seed)
    workers = _resolve_n_workers(n_workers)
    # Cap workers by scenario count; fall back to sequential for 1 worker.
    workers = min(workers, max(1, len(scenarios)))

    state = {
        "centroids": centroids,
        "transition_counts": transition_counts,
        "neighbors": neighbors,
        "cell_kinematics": cell_kinematics,
        "norm_stats": norm_stats,
        "params_no_inter": params_no_inter,
        "params_inter": params_inter,
        "params_base": params_base,
        "mean_step_len": mean_step_len,
        "std_step_len": std_step_len,
        "max_steps": int(max_steps),
        "higher_order_counts": higher_order_counts,
        "max_history_order": int(max_history_order),
        "rng_base_seed": int(seed_base),
    }
    tasks = list(enumerate(scenarios))

    if workers <= 1:
        _init_scenario_rollout_worker(state)
        paired = [_rollout_one_real_scenario(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_scenario_rollout_worker,
            initargs=(state,),
        ) as pool:
            paired = list(pool.map(_rollout_one_real_scenario, tasks, chunksize=1))

    results = [entry for entry, _ in paired]
    t_no_total = sum(t["wall_time_seconds_no_interaction"] for _, t in paired)
    t_inter_total = sum(t["wall_time_seconds_with_interaction"] for _, t in paired)
    t_base_total = sum(t["wall_time_seconds_base"] for _, t in paired)
    timings = {
        "wall_time_seconds_base": t_base_total,
        "wall_time_seconds_no_interaction": t_no_total,
        "wall_time_seconds_with_interaction": t_inter_total,
        "wall_time_seconds_scenario_eval": t_no_total + t_inter_total + t_base_total,
        "n_workers": workers,
    }
    return results, timings


def _mean_bleu_multiagent_vs_real(
    gen_group: List[List[int]],
    real_group: List[List[int]],
    n: int = 2,
) -> float:
    bleus = []
    for g, r in zip(gen_group, real_group):
        if not g or not r:
            continue
        L = min(len(g), len(r))
        if L >= n:
            bleus.append(bleu_score(g[:L], r[:L], n=n))
    return float(np.mean(bleus)) if bleus else float("nan")


def centroid_ade_fde_group(
    gen_group: List[List[int]],
    real_group: List[List[int]],
    centroids: np.ndarray,
) -> Tuple[float, float]:
    """Cell-centroid ADE and FDE averaged over all agents in the group.

    Converts each cell index to its Voronoi centroid (x, y) and computes
    per-step Euclidean distance. ADE = mean over all steps and agents;
    FDE = distance at the last aligned step, averaged over agents.
    """
    ades, fdes = [], []
    for gen, ref in zip(gen_group, real_group):
        L = min(len(gen), len(ref))
        if L < 1:
            continue
        gen_xy = np.array([centroids[c] for c in gen[:L]])
        ref_xy = np.array([centroids[c] for c in ref[:L]])
        dists  = np.linalg.norm(gen_xy - ref_xy, axis=1)
        ades.append(float(np.mean(dists)))
        fdes.append(float(dists[-1]))
    if not ades:
        return float("nan"), float("nan")
    return float(np.mean(ades)), float(np.mean(fdes))


def _xy_from_scenario_item(
    item: Dict[str, Any],
    cell_group: List[List[int]],
    centroids: np.ndarray,
    *,
    eval_horizon: Optional[int],
) -> np.ndarray:
    """Real GPS xy when available; otherwise centroid xy from cell trajectories."""
    real_xy_raw = item.get("real_future_xy")
    if real_xy_raw and cell_group:
        n = len(cell_group)
        t_max = max(len(cell_group[i]) for i in range(n))
        if eval_horizon is not None:
            t_max = min(t_max, eval_horizon)
        out = np.full((n, t_max, 2), np.nan, dtype=float)
        for i in range(n):
            xy_i = real_xy_raw[i] if i < len(real_xy_raw) else []
            t_i = min(len(xy_i), t_max, len(cell_group[i]))
            for t in range(t_i):
                out[i, t, 0] = float(xy_i[t][0])
                out[i, t, 1] = float(xy_i[t][1])
        return out
    truncated = truncate_cell_trajectory_group(cell_group, eval_horizon)
    return cell_trajectories_to_xy(truncated, centroids)


def _pooled_spatial_metrics_for_results(
    scenario_results: List[Dict[str, Any]],
    centroids: np.ndarray,
    generated_key: str,
    *,
    eval_horizon: Optional[int],
    dim_lookup: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None,
) -> Dict[str, float]:
    if not scenario_results or len(scenario_results[0].get("vehicle_ids", [])) < 2:
        return {}

    real_list: List[np.ndarray] = []
    gen_list: List[np.ndarray] = []
    len_list: List[np.ndarray] = []
    wid_list: List[np.ndarray] = []

    for item in scenario_results:
        vids = [int(v) for v in item["vehicle_ids"]]
        if len(vids) < 2:
            continue
        run_id = int(item.get("run_id", 1))
        real_cells = truncate_cell_trajectory_group(
            item["real_future_cells"], eval_horizon,
        )
        gen_cells = truncate_cell_trajectory_group(
            item.get(generated_key, []), eval_horizon,
        )
        if not real_cells or not gen_cells:
            continue

        real_xy = _xy_from_scenario_item(
            item, real_cells, centroids, eval_horizon=eval_horizon,
        )
        gen_xy = cell_trajectories_to_xy(gen_cells, centroids)
        t = min(real_xy.shape[1], gen_xy.shape[1])
        if t < 1:
            continue
        lengths, widths = vehicle_dimensions_for_agents(run_id, vids, dim_lookup)

        real_list.append(real_xy[:, :t, :])
        gen_list.append(gen_xy[:, :t, :])
        len_list.append(lengths)
        wid_list.append(widths)

    if not real_list:
        return {}
    return aggregate_pooled_spatial_metrics(real_list, gen_list, len_list, wid_list)


def _reference_clearance_rate(
    scenario_results: List[Dict[str, Any]],
    centroids: np.ndarray,
    *,
    eval_horizon: Optional[int],
    dim_lookup: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None,
) -> Optional[float]:
    """Clearance violation rate on observed (real) multi-agent trajectories."""
    real_list: List[np.ndarray] = []
    len_list: List[np.ndarray] = []
    wid_list: List[np.ndarray] = []
    for item in scenario_results:
        vids = [int(v) for v in item.get("vehicle_ids", [])]
        if len(vids) < 2:
            continue
        run_id = int(item.get("run_id", 1))
        real_cells = truncate_cell_trajectory_group(item["real_future_cells"], eval_horizon)
        if not real_cells:
            continue
        real_xy = _xy_from_scenario_item(
            item, real_cells, centroids, eval_horizon=eval_horizon,
        )
        lengths, widths = vehicle_dimensions_for_agents(run_id, vids, dim_lookup)
        real_list.append(real_xy)
        len_list.append(lengths)
        wid_list.append(widths)
    if not real_list:
        return None
    sm = aggregate_pooled_spatial_metrics(
        real_list, real_list, len_list, wid_list,
    )
    return sm.get("real_physical_clearance_violation_rate")


def evaluate_scenario_results(
    scenario_results: List[Dict[str, Any]],
    centroids: np.ndarray,
    eval_horizon: Optional[int] = BENCHMARK_EVAL_HORIZON,
    dim_lookup: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None,
    transition_counts: Optional[Dict[int, Dict[int, int]]] = None,
) -> Dict[str, Any]:
    """Aggregate group realism metrics across all real scenarios.

    Handles two or three model outputs:
      generated_base          — Base KHTM (no interaction, default sharing prob)
      generated_no_interaction — KHTM + calibrated sharing (no interaction scores)
      generated_with_interaction — Full IA-KHTM
    The base model is optional; its keys are omitted when not present in results.

    ``eval_horizon`` (default 60) truncates real and generated cell trajectories
    to the first N steps so metrics match benchmark ``T_PRED``. Pass ``None`` for
    full-length (variable per scenario) diagnostic evaluation.
    """
    if not scenario_results:
        return {}

    has_base = "generated_base" in scenario_results[0]

    all_real, all_no, all_inter = [], [], []
    all_base: List[Dict[str, float]] = []
    bleu_no_list, bleu_inter_list, bleu_base_list = [], [], []
    _secondary_keep = ("unsupported_transition_rate", "transition_nll")

    for item in scenario_results:
        real_group = truncate_cell_trajectory_group(
            item["real_future_cells"], eval_horizon,
        )
        gen_no = truncate_cell_trajectory_group(
            item["generated_no_interaction"], eval_horizon,
        )
        gen_inter = truncate_cell_trajectory_group(
            item["generated_with_interaction"], eval_horizon,
        )

        all_real.append(compute_group_interaction_metrics(real_group, centroids))
        all_no.append(  compute_group_interaction_metrics(gen_no,     centroids))
        all_inter.append(compute_group_interaction_metrics(gen_inter, centroids))

        if has_base:
            gen_base = truncate_cell_trajectory_group(
                item.get("generated_base", gen_no), eval_horizon,
            )
            all_base.append(compute_group_interaction_metrics(gen_base, centroids))
            bb = _mean_bleu_multiagent_vs_real(gen_base, real_group)
            if not math.isnan(bb): bleu_base_list.append(bb)

        bn = _mean_bleu_multiagent_vs_real(gen_no,    real_group)
        bi = _mean_bleu_multiagent_vs_real(gen_inter, real_group)
        if not math.isnan(bn): bleu_no_list.append(bn)
        if not math.isnan(bi): bleu_inter_list.append(bi)

    def avg_dict(dicts):
        if not dicts:
            return {}
        keys = dicts[0].keys()
        out: Dict[str, Optional[float]] = {}
        for k in keys:
            vals = np.array([d[k] for d in dicts], dtype=float)
            out[k] = None if np.all(np.isnan(vals)) else float(np.nanmean(vals))
        return out

    out: Dict[str, Any] = {
        "eval_horizon_steps":             eval_horizon,
        "real":                          avg_dict(all_real),
        "generated_no_interaction":       avg_dict(all_no),
        "generated_with_interaction":     avg_dict(all_inter),
        "n_scenarios":                    len(scenario_results),
    }
    if has_base:
        out["generated_base"] = avg_dict(all_base)
    if bleu_no_list:
        out["mean_per_agent_bleu2_vs_real_no_interaction"]   = float(np.mean(bleu_no_list))
    if bleu_inter_list:
        out["mean_per_agent_bleu2_vs_real_with_interaction"] = float(np.mean(bleu_inter_list))
    if bleu_base_list:
        out["mean_per_agent_bleu2_vs_real_base"] = float(np.mean(bleu_base_list))

    if out.get("real") and out.get("generated_with_interaction"):
        out["physical_error_with_interaction"] = compute_physical_error(
            out["real"],
            out["generated_with_interaction"],
        )
    if out.get("real") and out.get("generated_no_interaction"):
        out["physical_error_no_interaction"] = compute_physical_error(
            out["real"],
            out["generated_no_interaction"],
        )

    # ── Spatial distribution metrics (pairwise W1, clearance rate) ──
    ref_clear = _reference_clearance_rate(
        scenario_results, centroids, eval_horizon=eval_horizon, dim_lookup=dim_lookup,
    )
    if ref_clear is not None and out.get("real"):
        out["real"]["physical_clearance_violation_rate"] = ref_clear

    for gen_key, prefix in (
        ("generated_no_interaction", "spatial_no_interaction"),
        ("generated_with_interaction", "spatial_with_interaction"),
        ("generated_base", "spatial_base"),
    ):
        if not scenario_results or gen_key not in scenario_results[0]:
            continue
        sm = _pooled_spatial_metrics_for_results(
            scenario_results, centroids, gen_key,
            eval_horizon=eval_horizon, dim_lookup=dim_lookup,
        )
        if not sm:
            continue
        out[prefix] = sm
        if isinstance(out.get(gen_key), dict):
            out[gen_key].update({
                "pairwise_distance_w1": sm.get("pairwise_distance_w1"),
                "physical_clearance_violation_rate": sm.get("physical_clearance_violation_rate"),
            })

    # ── Secondary feasibility metrics (paper diagnostics only) ─────────
    if transition_counts:
        for gen_key, prefix in (
            ("generated_no_interaction", "secondary_no_interaction"),
            ("generated_with_interaction", "secondary_with_interaction"),
            ("generated_base", "secondary_base"),
        ):
            if not scenario_results or gen_key not in scenario_results[0]:
                continue
            sec = _pooled_secondary_metrics_for_results(
                scenario_results, centroids, gen_key, transition_counts,
                eval_horizon=eval_horizon,
            )
            if not sec:
                continue
            sec = {k: sec[k] for k in _secondary_keep if k in sec}
            out[prefix] = sec
            if isinstance(out.get(gen_key), dict):
                out[gen_key].update(sec)

    return out


# ============================================================
# Helper utilities for multi-agent debug
# ============================================================

def estimate_heading_from_traj(traj: List[int], centroids: np.ndarray, step: int) -> np.ndarray:
    if step <= 0 or step >= len(traj):
        return np.zeros(2, dtype=float)
    return normalize_vec(centroids[traj[step]] - centroids[traj[step - 1]])


def estimate_history_from_traj(
    traj: List[int], centroids: np.ndarray, step: int, lam: float
) -> np.ndarray:
    if step <= 0 or len(traj) <= 1:
        return np.zeros(2, dtype=float)
    hist = np.zeros(2, dtype=float)
    for k in range(1, min(step + 1, len(traj))):
        if k == 1:
            hist = normalize_vec(centroids[traj[1]] - centroids[traj[0]])
        else:
            hist = update_history_direction(hist, centroids[traj[k - 1]], centroids[traj[k]], lam, k)
    return hist


def get_cell_kinematics_or_fallback(
    cell_id: int, cell_kinematics: Dict[int, Dict[str, float]], norm_stats: Dict[str, float]
) -> Tuple[float, float]:
    kin = cell_kinematics.get(cell_id)
    if kin is None:
        return 0.5, 0.5
    v_min, v_max = norm_stats["v_min"], norm_stats["v_max"]
    a_min, a_max = norm_stats["a_min"], norm_stats["a_max"]
    def safe_norm(x, lo, hi):
        return float((x - lo) / (hi - lo)) if hi > lo else 0.5
    return safe_norm(kin.get("mean_v", 0.0), v_min, v_max), safe_norm(kin.get("mean_a", 0.0), a_min, a_max)


def select_unique_nearby_seeds(
    origin_pool: List[Dict[str, float]],
    centroids: np.ndarray,
    n_agents: int,
) -> List[Dict[str, float]]:
    """Select n_agents seeds near the first seed in the pool with unique origin cells."""
    if not origin_pool:
        return []
    seed0_pt = centroids[origin_pool[0]["origin_cell"]]
    enriched = sorted(origin_pool,
                      key=lambda item: float(np.linalg.norm(centroids[item["origin_cell"]] - seed0_pt)))
    chosen, used = [], set()
    for item in enriched:
        c = int(item["origin_cell"])
        if c in used:
            continue
        chosen.append(item)
        used.add(c)
        if len(chosen) >= n_agents:
            break
    return chosen


# ============================================================
# Plotting utilities
# ============================================================

def compute_local_bbox(
    trajectories: List[List[int]],
    centroids: np.ndarray,
    full_bbox: Tuple[float, float, float, float],
    pad_m: float = LOCAL_PAD_M,
    min_span_m: float = LOCAL_MIN_SPAN_M,
) -> Tuple[float, float, float, float]:
    valid = [int(c) for traj in trajectories for c in traj if 0 <= int(c) < len(centroids)]
    if not valid:
        return full_bbox
    pts  = centroids[valid]
    xmin, xmax = float(np.min(pts[:, 0])) - pad_m, float(np.max(pts[:, 0])) + pad_m
    ymin, ymax = float(np.min(pts[:, 1])) - pad_m, float(np.max(pts[:, 1])) + pad_m
    xmid, ymid = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    xspan = max(xmax - xmin, min_span_m)
    yspan = max(ymax - ymin, min_span_m)
    fxmin, fxmax, fymin, fymax = full_bbox
    return (max(xmid - xspan / 2, fxmin), min(xmid + xspan / 2, fxmax),
            max(ymid - yspan / 2, fymin), min(ymid + yspan / 2, fymax))


def add_voronoi_background(ax, polygons: List[np.ndarray]) -> None:
    """
    Voronoi mesh under trajectories — same style for single-agent and interaction plots:
    translucent face (RGBA) and opaque dark edges so cell–cell boundaries stay visible.
    """
    bg = [MplPolygon(p, closed=True) for p in polygons]
    ax.add_collection(
        PatchCollection(
            bg,
            facecolor=(0.88, 0.88, 0.88, 0.35),
            edgecolor=(0.35, 0.35, 0.35, 1.0),
            linewidth=0.75,
            zorder=1,
        )
    )


def _paired_bleu2_trunc(gen: List[int], real: List[int], n: int = 2) -> float:
    """BLEU-n on aligned prefixes; NaN if sequences too short."""
    if not gen or not real:
        return float("nan")
    L = min(len(gen), len(real))
    if L < n:
        return float("nan")
    b = float(bleu_score(gen[:L], real[:L], n=n))
    return b


def pick_ego_two_companions_by_bleu2(
    real_group: List[List[int]],
    gen_group: List[List[int]],
    ego_idx: int = 0,
) -> Optional[Tuple[List[int], List[float], float]]:
    """
    For scenario ranking / plotting: take ``ego_idx`` plus the two *other* agents whose
    individual BLEU-2 (``gen_group`` vs ``real_group``, aligned lengths) are highest.

    Returns ``(agent_indices [ego, j1, j2], bleu2_per_agent matching order, mean_of_three)``
    or ``None`` if fewer than three agents or companions cannot be chosen.
    """
    n = len(real_group)
    if n < 3 or len(gen_group) < n:
        return None
    if ego_idx < 0 or ego_idx >= n:
        return None
    others = [j for j in range(n) if j != ego_idx]
    scored: List[Tuple[float, int]] = []
    for j in others:
        b = _paired_bleu2_trunc(gen_group[j], real_group[j], n=2)
        if math.isnan(b):
            continue
        scored.append((b, j))
    if len(scored) < 2:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)
    j1, j2 = scored[0][1], scored[1][1]
    order = [ego_idx, j1, j2]
    bleus = [_paired_bleu2_trunc(gen_group[k], real_group[k], n=2) for k in order]
    if any(math.isnan(x) for x in bleus):
        return None
    mean_b = float(np.mean(bleus))
    return (order, bleus, mean_b)


def _draw_cell_sequence_on_ax(
    ax,
    cell_seq: List[int],
    centroids: np.ndarray,
    line_color: str,
    lw: float = 2.0,
) -> None:
    """Draw polyline; **start** = red square, **end** = green circle (matches figure legend)."""
    if len(cell_seq) < 2:
        return
    path_xy = centroids[cell_seq]
    ax.plot(
        path_xy[:, 0], path_xy[:, 1],
        color=line_color, linewidth=lw, alpha=0.95, zorder=3,
    )
    ax.scatter(
        path_xy[0, 0], path_xy[0, 1],
        c="#d62728", s=30, zorder=4, marker="s", edgecolors="#8b0000", linewidths=0.6,
    )
    ax.scatter(
        path_xy[-1, 0], path_xy[-1, 1],
        c="#2ca02c", s=28, zorder=4, marker="o", edgecolors="#1b5e20", linewidths=0.6,
    )


def plot_scenario_ego_two_companions_grid(
    real_group: List[List[int]],
    gen_model: List[List[int]],
    agent_order: List[int],
    row_bleus: List[float],
    polygons: List[np.ndarray],
    centroids: np.ndarray,
    bbox: Tuple,
    save_path: Path,
    dpi: Optional[float] = None,
    ego_idx: int = 0,
    suptitle: Optional[str] = None,
) -> None:
    """
    One figure: **3 rows × 2 columns** — left column real cell sequences, right column
    modeled (``gen_model``) for the same three agents (ego + two companions).

    ``agent_order`` length 3: ``[ego_idx, j1, j2]``; ``row_bleus`` aligned BLEU-2 vs real.
    ``suptitle`` is optional; if omitted, no figure-level title is drawn (direction is in filenames).
    """
    if len(agent_order) != 3 or len(row_bleus) != 3:
        return

    trajs_for_bbox: List[List[int]] = []
    for k in agent_order:
        trajs_for_bbox.append(real_group[k])
        trajs_for_bbox.append(gen_model[k])
    if PLOT_LOCAL_WINDOW:
        xmin, xmax, ymin, ymax = compute_local_bbox(trajs_for_bbox, centroids, bbox)
    else:
        xmin, xmax, ymin, ymax = bbox

    row_line_colors = ("#000000", "#d62728", "#1f77b4")
    row_line_widths = (2.7, 2.25, 2.25)

    # ``layout="compressed"`` (mpl ≥3.7) pulls equal-aspect axes together; otherwise
    # ``adjustable="box"`` (below) is the main fix for the wide white band between columns.
    try:
        fig, axes = plt.subplots(
            3,
            2,
            figsize=(15.0, 16.0),
            sharex=True,
            sharey=True,
            layout="compressed",
        )
        _use_compressed = True
    except (TypeError, ValueError):
        fig, axes = plt.subplots(
            3,
            2,
            figsize=(15.0, 16.0),
            sharex=True,
            sharey=True,
            gridspec_kw=dict(wspace=0.0, hspace=0.08),
        )
        _use_compressed = False
    col_titles = ("Real (cells)", "KHTM-IA (cells)")

    for r in range(3):
        k = agent_order[r]
        b = row_bleus[r]
        who = "ego agent" if k == ego_idx else f"agent {k}"
        line_col = row_line_colors[r]
        lw_tr = row_line_widths[r]
        for c in range(2):
            ax = axes[r, c]
            add_voronoi_background(ax, polygons)
            seq = real_group[k] if c == 0 else gen_model[k]
            _draw_cell_sequence_on_ax(ax, seq, centroids, line_color=line_col, lw=lw_tr)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            # "box": stretch the axes rectangle to fill the subplot cell (avoids huge
            # inter-column gaps from default "datalim" equal-aspect shrink).
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.12)
            if r == 2:
                ax.set_xlabel("x (m)", fontsize=10)
            if c == 0:
                ax.set_ylabel("y (m)", fontsize=10)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=12, pad=2)
            label_txt = who if c == 0 else f"{who}  |  BLEU-2={b:.4f}"
            ax.text(
                0.02, 0.98,
                label_txt,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.78, edgecolor="0.5"),
            )

    if _use_compressed:
        try:
            fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02)
        except (AttributeError, TypeError):
            pass
    else:
        fig.subplots_adjust(
            left=0.065,
            right=0.995,
            bottom=0.085,
            top=0.97,
            wspace=0.012,
            hspace=0.06,
        )
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=0.985)

    leg_handles = [
        Line2D(
            [0], [0],
            marker="s",
            color="w",
            markerfacecolor="#d62728",
            markeredgecolor="#8b0000",
            markersize=11,
            linestyle="None",
            label="Start point (red square)",
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor="#2ca02c",
            markeredgecolor="#1b5e20",
            markersize=10,
            linestyle="None",
            label="End point (green circle)",
        ),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        ncol=2,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.045),
    )
    out_dpi = dpi if dpi is not None else min(450.0, float(PLOT_DPI))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=out_dpi, bbox_inches="tight", pad_inches=0.08)
    print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_single_trajectory(
    trajectory: List[int],
    polygons: List[np.ndarray],
    centroids: np.ndarray,
    bbox: Tuple,
    title: str,
    save_path: Optional[Path] = None,
    reference_trajectory: Optional[List[int]] = None,
    subtitle_paired_bleu2: Optional[float] = None,
) -> None:
    if len(trajectory) < 2:
        return

    fig, ax = plt.subplots(figsize=(12, 10))

    add_voronoi_background(ax, polygons)

    # Generated trajectory
    path_xy = centroids[trajectory]
    ax.plot(
        path_xy[:, 0], path_xy[:, 1],
        color="blue", linewidth=2.5, alpha=0.95, zorder=3, label="Generated"
    )
    ax.plot(
        path_xy[0, 0], path_xy[0, 1],
        "o", color="green", markersize=8, zorder=4, label="Start"
    )
    ax.plot(
        path_xy[-1, 0], path_xy[-1, 1],
        "s", color="red", markersize=8, zorder=4, label="End (gen.)"
    )

    # Real trajectory
    if reference_trajectory and len(reference_trajectory) >= 2:
        ref_xy = centroids[reference_trajectory]
        ax.plot(
            ref_xy[:, 0], ref_xy[:, 1],
            color="orange", linewidth=2.5, linestyle="--",
            alpha=0.95, zorder=2, label="Real path"
        )

    if PLOT_LOCAL_WINDOW:
        trajs = [trajectory] + ([reference_trajectory] if reference_trajectory else [])
        xmin, xmax, ymin, ymax = compute_local_bbox(trajs, centroids, bbox)
    else:
        xmin, xmax, ymin, ymax = bbox

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    if subtitle_paired_bleu2 is not None and not math.isnan(subtitle_paired_bleu2):
        ax.set_title(
            f"{title}\nPaired BLEU-2 (generated vs reference): {subtitle_paired_bleu2:.4f}",
            fontsize=10,
        )
    else:
        ax.set_title(title, fontsize=10)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_group_trajectories_with_ego(
    trajectories: List[List[int]],
    polygons: List[np.ndarray],
    centroids: np.ndarray,
    bbox: Tuple,
    ego_idx: int = 0,
    title: str = "",
    save_path: Optional[Path] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    add_voronoi_background(ax, polygons)
    cmap = plt.cm.tab10.colors
    for i, traj in enumerate(trajectories):
        if len(traj) < 2:
            continue
        pts = np.array([centroids[c] for c in traj], dtype=float)
        if i == ego_idx:
            ax.plot(pts[:, 0], pts[:, 1], "k-", linewidth=3.0, zorder=4, label=f"Ego ({i})")
            ax.scatter(pts[0, 0], pts[0, 1], s=60, marker="o", color="black", zorder=5)
            ax.scatter(pts[-1, 0], pts[-1, 1], s=70, marker="x", color="black", zorder=5)
        else:
            color = cmap[i % len(cmap)]
            ax.plot(pts[:, 0], pts[:, 1], linewidth=1.7, alpha=0.9, color=color, zorder=3, label=f"Agent {i}")
            ax.scatter(pts[0, 0], pts[0, 1], s=25, alpha=0.9, color=color, zorder=3)
    if PLOT_LOCAL_WINDOW:
        trajs_for_bbox = [t for t in trajectories if len(t) >= 2]
        if trajs_for_bbox:
            xmin, xmax, ymin, ymax = compute_local_bbox(trajs_for_bbox, centroids, bbox)
        else:
            xmin, xmax, ymin, ymax = bbox
    else:
        xmin, xmax, ymin, ymax = bbox
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="best", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.15)
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_scenario_comparison(
    real_group: List[List[int]],
    gen_no: List[List[int]],
    gen_inter: List[List[int]],
    polygons: List[np.ndarray],
    centroids: np.ndarray,
    bbox: Tuple,
    title: str,
    save_path: Optional[Path] = None,
    ego_idx: int = 0,
    bleu_caption_mode: Optional[Literal["mean", "ego"]] = None,
) -> None:
    """
    Three-panel real / no-interaction / interaction comparison.

    bleu_caption_mode:
        "mean" — middle/right panel titles include mean per-agent BLEU-2 vs real (best plot V1).
        "ego" — same panels show ego BLEU-2 vs real; label "BLEU-2 of ego vehicle vs real" (best plot V2).
        For these modes there is no ``fig.suptitle``; ``title`` (e.g. Direction A) appears only on
        the middle panel’s header, with “Real” / generated labels on the side panels.
    """
    bleu_no: Optional[float] = None
    bleu_inter: Optional[float] = None
    if bleu_caption_mode == "mean":
        bleu_no = _mean_bleu_multiagent_vs_real(gen_no, real_group, n=2)
        bleu_inter = _mean_bleu_multiagent_vs_real(gen_inter, real_group, n=2)
    elif bleu_caption_mode == "ego":

        def _ego_bleu2(gen: List[List[int]], real: List[List[int]]) -> float:
            if ego_idx >= len(gen) or ego_idx >= len(real):
                return float("nan")
            g, r = gen[ego_idx], real[ego_idx]
            if not g or not r:
                return float("nan")
            L = min(len(g), len(r))
            if L < 2:
                return float("nan")
            return float(bleu_score(g[:L], r[:L], n=2))

        bleu_no = _ego_bleu2(gen_no, real_group)
        bleu_inter = _ego_bleu2(gen_inter, real_group)

    def _fmt_bleu(b: Optional[float]) -> str:
        if b is None or math.isnan(b):
            return "n/a"
        return f"{b:.4f}"

    local_bbox = compute_local_bbox(list(real_group) + list(gen_no) + list(gen_inter),
                                    centroids, bbox) if PLOT_LOCAL_WINDOW else bbox
    fig_h = 6.5 if bleu_caption_mode in ("mean", "ego") else 6.0
    fig, axes = plt.subplots(1, 3, figsize=(18, fig_h), sharex=True, sharey=True)

    def _panel(ax, trajs, panel_title):
        add_voronoi_background(ax, polygons)
        cmap = plt.cm.tab10.colors
        for i, traj in enumerate(trajs):
            if len(traj) < 2:
                continue
            pts = np.array([centroids[c] for c in traj], dtype=float)
            if i == ego_idx:
                ax.plot(pts[:, 0], pts[:, 1], "k-", linewidth=2.8, zorder=4, label="Ego")
                ax.scatter(pts[0, 0], pts[0, 1], s=45, color="black", marker="o", zorder=5)
                ax.scatter(pts[-1, 0], pts[-1, 1], s=55, color="black", marker="x", zorder=5)
            else:
                color = cmap[i % len(cmap)]
                ax.plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=1.5, alpha=0.9, zorder=3)
                ax.scatter(pts[0, 0], pts[0, 1], s=20, color=color, zorder=4)
        xmin, xmax, ymin, ymax = local_bbox
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal"); ax.set_title(panel_title, fontsize=10)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.grid(True, alpha=0.15)

    if bleu_caption_mode == "mean":
        _panel(axes[0], real_group, "Real")
        _panel(
            axes[1],
            gen_no,
            f"{title}\nGenerated — No Interaction\nMean BLEU-2 vs real: {_fmt_bleu(bleu_no)}",
        )
        _panel(
            axes[2],
            gen_inter,
            f"Generated — With Interaction\nMean BLEU-2 vs real: {_fmt_bleu(bleu_inter)}",
        )
    elif bleu_caption_mode == "ego":
        ego_lbl = "BLEU-2 of ego vehicle vs real"
        _panel(axes[0], real_group, "Real")
        _panel(
            axes[1],
            gen_no,
            f"{title}\nGenerated — No Interaction\n{ego_lbl}: {_fmt_bleu(bleu_no)}",
        )
        _panel(
            axes[2],
            gen_inter,
            f"Generated — With Interaction\n{ego_lbl}: {_fmt_bleu(bleu_inter)}",
        )
    else:
        _panel(axes[0], real_group, "Real")
        _panel(axes[1], gen_no, "Generated — No Interaction")
        _panel(axes[2], gen_inter, "Generated — With Interaction")

    plt.tight_layout()
    if bleu_caption_mode not in ("mean", "ego"):
        fig.suptitle(title, fontsize=12)
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_ego_nn_distance(
    group_trajs_no_inter: List[List[int]],
    group_trajs_inter: List[List[int]],
    centroids: np.ndarray,
    ego_idx: int = 0,
    save_path: Optional[Path] = None,
) -> None:
    def nn_series(group_trajs):
        max_len = max(len(t) for t in group_trajs)
        vals = []
        for k in range(max_len):
            cells_k = get_group_state_at_step(group_trajs, k)
            pts_k   = np.array([centroids[c] for c in cells_k], dtype=float)
            ego_pt  = pts_k[ego_idx]
            mask    = np.ones(len(pts_k), dtype=bool)
            mask[ego_idx] = False
            others  = pts_k[mask]
            vals.append(float(np.linalg.norm(others - ego_pt, axis=1).min()) if len(others) else np.nan)
        return vals

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(nn_series(group_trajs_no_inter), label="No interaction")
    ax.plot(nn_series(group_trajs_inter),    label="With interaction")
    ax.set_xlabel("Step"); ax.set_ylabel("Ego nearest-neighbour distance (m)")
    ax.set_title("Ego NN distance over time"); ax.grid(True, alpha=0.2); ax.legend()
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_scenario_nn_distance(
    real_group: List[List[int]],
    gen_no: List[List[int]],
    gen_inter: List[List[int]],
    centroids: np.ndarray,
    ego_idx: int = 0,
    save_path: Optional[Path] = None,
) -> None:
    def nn_series(trajs):
        max_len = max(len(t) for t in trajs)
        vals = []
        for k in range(max_len):
            cells_k = [t[k] if k < len(t) else t[-1] for t in trajs]
            pts = np.array([centroids[c] for c in cells_k], dtype=float)
            if len(pts) <= 1:
                vals.append(np.nan)
                continue
            ego_pt = pts[ego_idx]
            mask   = np.ones(len(pts), dtype=bool)
            mask[ego_idx] = False
            vals.append(float(np.min(np.linalg.norm(pts[mask] - ego_pt, axis=1))))
        return vals

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(nn_series(real_group), label="Real")
    ax.plot(nn_series(gen_no),     label="No interaction")
    ax.plot(nn_series(gen_inter),  label="With interaction")
    ax.set_xlabel("Step"); ax.set_ylabel("Ego NN distance (m)")
    ax.set_title("Scenario ego NN distance"); ax.grid(True, alpha=0.2); ax.legend()
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_candidate_prob_comparison(
    probs_free: Dict[int, float],
    probs_inter: Dict[int, float],
    candidate_cells: List[int],
    save_path: Optional[Path] = None,
) -> None:
    x, w = np.arange(len(candidate_cells)), 0.38
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, [probs_free.get(c, 0.0)  for c in candidate_cells], w, label="No interaction")
    ax.bar(x + w / 2, [probs_inter.get(c, 0.0) for c in candidate_cells], w, label="With interaction")
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in candidate_cells], rotation=90)
    ax.set_xlabel("Candidate next cell"); ax.set_ylabel("Probability")
    ax.set_title("Ego next-cell probabilities"); ax.grid(True, axis="y", alpha=0.2); ax.legend()
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_conflicts_over_time(
    group_trajs_no_inter: List[List[int]],
    group_trajs_inter: List[List[int]],
    save_path: Optional[Path] = None,
) -> None:
    def conflict_series(trajs):
        return [sum(v - 1 for v in Counter(get_group_state_at_step(trajs, k)).values() if v > 1)
                for k in range(max(len(t) for t in trajs))]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(conflict_series(group_trajs_no_inter), label="No interaction")
    ax.plot(conflict_series(group_trajs_inter),    label="With interaction")
    ax.set_xlabel("Step"); ax.set_ylabel("Same-cell conflicts")
    ax.set_title("Conflicts over time"); ax.grid(True, alpha=0.2); ax.legend()
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_nn_distance_histogram(
    group_trajs_no_inter: List[List[int]],
    group_trajs_inter: List[List[int]],
    centroids: np.ndarray,
    save_path: Optional[Path] = None,
) -> None:
    def collect_nn(trajs):
        vals = []
        for k in range(max(len(t) for t in trajs)):
            pts = np.array([centroids[c] for c in get_group_state_at_step(trajs, k)], dtype=float)
            if len(pts) <= 1:
                continue
            diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
            dmat = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(dmat, np.inf)
            vals.extend(dmat.min(axis=1).tolist())
        return np.array(vals, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(collect_nn(group_trajs_no_inter), bins=25, alpha=0.6, label="No interaction", density=True)
    ax.hist(collect_nn(group_trajs_inter),    bins=25, alpha=0.6, label="With interaction", density=True)
    ax.set_xlabel("Nearest-neighbour distance (m)"); ax.set_ylabel("Density")
    ax.set_title("NN-distance distribution"); ax.grid(True, alpha=0.2); ax.legend()
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def compare_khtm_vs_markov(
    khtm_metrics: Dict[str, float],
    markov_metrics: Dict[str, float],
    save_path: Optional[Path] = None,
    dpi: Optional[float] = None,
) -> None:
    metric_labels = {
        "jsd":          "JSD (↓ better)",
        "avg_bleu_2":   "BLEU-2 (↑ better)",
        "entropy_diff": "Entropy Diff (↓ better)",
    }
    print("\n" + "=" * 55)
    print("  KHTM vs Pure Markov Baseline")
    print("=" * 55)
    for key, label in metric_labels.items():
        kv, mv = khtm_metrics.get(key, 0.0), markov_metrics.get(key, 0.0)
        if key in ("jsd", "entropy_diff"):
            winner = "KHTM" if kv < mv else ("Markov" if mv < kv else "Tie")
        else:
            winner = "KHTM" if kv > mv else ("Markov" if mv > kv else "Tie")
        print(f"  {label:<28} KHTM={kv:.4f}  Markov={mv:.4f}  → {winner}")

    keys   = list(metric_labels.keys())
    labels = [metric_labels[k] for k in keys]
    khtm_v   = [khtm_metrics.get(k, 0.0)   for k in keys]
    markov_v = [markov_metrics.get(k, 0.0) for k in keys]
    x, w = np.arange(len(keys)), 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, khtm_v,   w, label="KHTM",           color="steelblue",  alpha=0.85)
    ax.bar(x + w / 2, markov_v, w, label="Markov Baseline", color="darkorange", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("KHTM vs Pure First-Order Markov Baseline")
    ax.legend(); ax.grid(True, alpha=0.2, axis="y")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=PLOT_DPI if dpi is None else dpi, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


def plot_parameter_sensitivity(
    best_params: Dict[str, float],
    train_trajectories: List[dict],
    centroids: np.ndarray,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    mean_step_len: float = 0.0,
    std_step_len: float = 1.0,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
    save_path: Optional[Path] = None,
) -> None:
    """Show how JSD changes as each parameter varies independently (others fixed at best)."""
    reference_seqs = [r["cell_sequence"] for r in train_trajectories if len(r["cell_sequence"]) >= 2]
    origins = [(r["cell_sequence"][0], r.get("init_v", 5.0), r.get("init_a", 0.0))
               for r in train_trajectories if len(r["cell_sequence"]) >= 2][:50]
    rng     = np.random.default_rng(RANDOM_SEED)

    n_params = len(ALL_PARAM_NAMES)
    ncols, nrows = 4, int(math.ceil(n_params / 4))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for ax_idx, (pname, (pmin, pmax)) in enumerate(zip(ALL_PARAM_NAMES, ALL_PARAM_BOUNDS)):
        values, jsds = np.linspace(pmin, pmax, 10), []
        for val in values:
            params = {**best_params, pname: float(val)}
            generated = [
                traj for orig, iv, ia in origins
                for traj in [generate_trajectory(
                    orig, iv, ia, centroids, transition_counts, neighbors,
                    cell_kinematics, norm_stats, params, mean_step_len, std_step_len,
                    max_steps=100, rng=rng,
                    higher_order_counts=higher_order_counts,
                    max_history_order=max_history_order,
                )]
                if len(traj) >= 2
            ]
            jsds.append(compute_jsd(generated, reference_seqs))

        axes[ax_idx].plot(values, jsds, "b-o", markersize=4)
        axes[ax_idx].axvline(best_params.get(pname, 0.0), color="r", linestyle="--",
                             label=f"best={best_params.get(pname, 0.0):.3f}")
        axes[ax_idx].set_title(f"Parameter: {pname}")
        axes[ax_idx].set_xlabel(pname); axes[ax_idx].set_ylabel("JSD")
        axes[ax_idx].legend(fontsize=7); axes[ax_idx].grid(True, alpha=0.2)

    for j in range(n_params, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Parameter Sensitivity Analysis", fontsize=13)
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight")
        print(f"[PLOT] {save_path}")
    plt.close(fig)


# ============================================================
# Final evaluation summary (both directions)
# ============================================================

SUMMARY_METRICS = [
    "conflict_rate", "mean_nn_distance", "p10_nn_distance",
    "ego_mean_nn_distance", "mean_occ_per_active_cell",
]


def build_summary_table(eval_A: Dict[str, Any], eval_B: Dict[str, Any]) -> pd.DataFrame:
    has_base = "generated_base" in eval_A and "generated_base" in eval_B
    rows = []
    for metric in SUMMARY_METRICS:
        row = {
            "metric":          metric,
            "Real_A":          eval_A["real"][metric],
            "NoInteraction_A": eval_A["generated_no_interaction"][metric],
            "Interaction_A":   eval_A["generated_with_interaction"][metric],
            "Real_B":          eval_B["real"][metric],
            "NoInteraction_B": eval_B["generated_no_interaction"][metric],
            "Interaction_B":   eval_B["generated_with_interaction"][metric],
        }
        if has_base:
            row["BaseKHTM_A"] = eval_A["generated_base"][metric]
            row["BaseKHTM_B"] = eval_B["generated_base"][metric]
        rows.append(row)
    bleu_row = {
        "metric":          "BLEU2",
        "Real_A":          np.nan,
        "NoInteraction_A": eval_A.get("mean_per_agent_bleu2_vs_real_no_interaction", np.nan),
        "Interaction_A":   eval_A.get("mean_per_agent_bleu2_vs_real_with_interaction", np.nan),
        "Real_B":          np.nan,
        "NoInteraction_B": eval_B.get("mean_per_agent_bleu2_vs_real_no_interaction", np.nan),
        "Interaction_B":   eval_B.get("mean_per_agent_bleu2_vs_real_with_interaction", np.nan),
    }
    if has_base:
        bleu_row["BaseKHTM_A"] = eval_A.get("mean_per_agent_bleu2_vs_real_base", np.nan)
        bleu_row["BaseKHTM_B"] = eval_B.get("mean_per_agent_bleu2_vs_real_base", np.nan)
    rows.append(bleu_row)
    return pd.DataFrame(rows)


def build_error_to_real_table(eval_A: Dict[str, Any], eval_B: Dict[str, Any]) -> pd.DataFrame:
    has_base = "generated_base" in eval_A and "generated_base" in eval_B
    rows = []
    for metric in SUMMARY_METRICS:
        row = {
            "metric":                metric,
            "Error_NoInteraction_A": abs(eval_A["generated_no_interaction"][metric] - eval_A["real"][metric]),
            "Error_Interaction_A":   abs(eval_A["generated_with_interaction"][metric] - eval_A["real"][metric]),
            "Error_NoInteraction_B": abs(eval_B["generated_no_interaction"][metric] - eval_B["real"][metric]),
            "Error_Interaction_B":   abs(eval_B["generated_with_interaction"][metric] - eval_B["real"][metric]),
        }
        if has_base:
            row["Error_BaseKHTM_A"] = abs(eval_A["generated_base"][metric] - eval_A["real"][metric])
            row["Error_BaseKHTM_B"] = abs(eval_B["generated_base"][metric] - eval_B["real"][metric])
        rows.append(row)
    bleu_row = {
        "metric":                "BLEU2",
        "Error_NoInteraction_A": 1.0 - eval_A.get("mean_per_agent_bleu2_vs_real_no_interaction", 0.0),
        "Error_Interaction_A":   1.0 - eval_A.get("mean_per_agent_bleu2_vs_real_with_interaction", 0.0),
        "Error_NoInteraction_B": 1.0 - eval_B.get("mean_per_agent_bleu2_vs_real_no_interaction", 0.0),
        "Error_Interaction_B":   1.0 - eval_B.get("mean_per_agent_bleu2_vs_real_with_interaction", 0.0),
    }
    if has_base:
        bleu_row["Error_BaseKHTM_A"] = 1.0 - eval_A.get("mean_per_agent_bleu2_vs_real_base", 0.0)
        bleu_row["Error_BaseKHTM_B"] = 1.0 - eval_B.get("mean_per_agent_bleu2_vs_real_base", 0.0)
    rows.append(bleu_row)
    return pd.DataFrame(rows)


def plot_bleu_comparison(eval_A: Dict[str, Any], eval_B: Dict[str, Any], out_dir: Path) -> None:
    has_base = "mean_per_agent_bleu2_vs_real_base" in eval_A
    if has_base:
        labels = ["A — Base", "A — No Int", "A — Int", "B — Base", "B — No Int", "B — Int"]
        values = [
            eval_A.get("mean_per_agent_bleu2_vs_real_base", float("nan")),
            eval_A.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan")),
            eval_A.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan")),
            eval_B.get("mean_per_agent_bleu2_vs_real_base", float("nan")),
            eval_B.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan")),
            eval_B.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan")),
        ]
    else:
        labels = ["A — No Int", "A — Int", "B — No Int", "B — Int"]
        values = [
            eval_A.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan")),
            eval_A.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan")),
            eval_B.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan")),
            eval_B.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan")),
        ]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, values); ax.set_ylabel("BLEU-2")
    ax.set_title("BLEU-2 comparison — both directions (Base / Sharing-only / Full IA-KHTM)")
    ax.grid(True, alpha=0.25, axis="y"); plt.xticks(rotation=20)
    path = out_dir / "bleu_comparison.png"
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close(fig)
    print(f"[PLOT] {path}")


def plot_metric_comparison(
    eval_A: Dict[str, Any], eval_B: Dict[str, Any],
    metric: str, ylabel: str, out_dir: Path,
) -> None:
    has_base = "generated_base" in eval_A
    if has_base:
        labels = ["Real", "Base KHTM", "Sharing-only", "Full IA-KHTM"]
        vals_A = [
            eval_A["real"][metric],
            eval_A["generated_base"][metric],
            eval_A["generated_no_interaction"][metric],
            eval_A["generated_with_interaction"][metric],
        ]
        vals_B = [
            eval_B["real"][metric],
            eval_B["generated_base"][metric],
            eval_B["generated_no_interaction"][metric],
            eval_B["generated_with_interaction"][metric],
        ]
        x, w = np.arange(4), 0.36
    else:
        labels = ["Real", "Sharing-only", "Full IA-KHTM"]
        vals_A = [eval_A["real"][metric], eval_A["generated_no_interaction"][metric], eval_A["generated_with_interaction"][metric]]
        vals_B = [eval_B["real"][metric], eval_B["generated_no_interaction"][metric], eval_B["generated_with_interaction"][metric]]
        x, w = np.arange(3), 0.36
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, vals_A, w, label="Direction A")
    ax.bar(x + w / 2, vals_B, w, label="Direction B")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel); ax.set_title(f"{metric} — A vs B")
    ax.legend(); ax.grid(True, alpha=0.25, axis="y")
    path = out_dir / f"{metric}_comparison.png"
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close(fig)
    print(f"[PLOT] {path}")


def plot_error_to_real(error_df: pd.DataFrame, out_dir: Path) -> None:
    df = error_df.copy()
    has_base = "Error_BaseKHTM_A" in df.columns
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(13, 5))
    if has_base:
        w = 0.15
        ax.bar(x - 2.5 * w, df["Error_BaseKHTM_A"],     w, label="A — Base KHTM")
        ax.bar(x - 1.5 * w, df["Error_NoInteraction_A"], w, label="A — Sharing-only")
        ax.bar(x - 0.5 * w, df["Error_Interaction_A"],   w, label="A — Full IA-KHTM")
        ax.bar(x + 0.5 * w, df["Error_BaseKHTM_B"],     w, label="B — Base KHTM")
        ax.bar(x + 1.5 * w, df["Error_NoInteraction_B"], w, label="B — Sharing-only")
        ax.bar(x + 2.5 * w, df["Error_Interaction_B"],   w, label="B — Full IA-KHTM")
    else:
        w = 0.2
        ax.bar(x - 1.5 * w, df["Error_NoInteraction_A"], w, label="A — Sharing-only")
        ax.bar(x - 0.5 * w, df["Error_Interaction_A"],   w, label="A — Full IA-KHTM")
        ax.bar(x + 0.5 * w, df["Error_NoInteraction_B"], w, label="B — Sharing-only")
        ax.bar(x + 1.5 * w, df["Error_Interaction_B"],   w, label="B — Full IA-KHTM")
    ax.set_xticks(x); ax.set_xticklabels(df["metric"], rotation=20)
    ax.set_ylabel("Absolute error to real")
    ax.set_title("Error-to-real comparison — Base KHTM / Sharing-only / Full IA-KHTM")
    ax.legend(); ax.grid(True, alpha=0.25, axis="y")
    path = out_dir / "error_to_real.png"
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close(fig)
    print(f"[PLOT] {path}")


def _print_spatial_metrics_summary(evaluation: Dict[str, Any]) -> None:
    """Print pooled spatial + secondary feasibility metrics if present."""
    real_clear = (evaluation.get("real") or {}).get("physical_clearance_violation_rate")
    if real_clear is not None:
        print(f"  [SPATIAL] real clearance violation rate = {real_clear:.4f}")
    for label, key in (
        ("sharing-only", "spatial_no_interaction"),
        ("full IA", "spatial_with_interaction"),
        ("base", "spatial_base"),
    ):
        sm = evaluation.get(key) or {}
        if not sm:
            continue
        print(
            f"  [SPATIAL] {label}: "
            f"E_pair={sm.get('pairwise_distance_w1', float('nan')):.4f} m  "
            f"R_clear={sm.get('physical_clearance_violation_rate', float('nan')):.4f}"
        )
    for label, key in (
        ("sharing-only", "secondary_no_interaction"),
        ("full IA", "secondary_with_interaction"),
        ("base", "secondary_base"),
    ):
        sm = evaluation.get(key) or {}
        if not sm:
            continue
        print(
            f"  [SECONDARY] {label}: "
            f"R_unsup={sm.get('unsupported_transition_rate', float('nan')):.4f}  "
            f"NLL={sm.get('transition_nll', float('nan')):.4f}"
        )


def print_final_interpretation(eval_A: Dict[str, Any], eval_B: Dict[str, Any]) -> None:
    has_base = "generated_base" in eval_A

    bleu_A_base = eval_A.get("mean_per_agent_bleu2_vs_real_base", float("nan"))
    bleu_A_no   = eval_A.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan"))
    bleu_A_int  = eval_A.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan"))
    bleu_B_base = eval_B.get("mean_per_agent_bleu2_vs_real_base", float("nan"))
    bleu_B_no   = eval_B.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan"))
    bleu_B_int  = eval_B.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan"))

    print("\n" + "=" * 70)
    print("FINAL INTERPRETATION")
    print("=" * 70)
    for direction, ev, base_bleu, no, inter in [
        ("A", eval_A, bleu_A_base, bleu_A_no, bleu_A_int),
        ("B", eval_B, bleu_B_base, bleu_B_no, bleu_B_int),
    ]:
        print(f"\nDirection {direction}:")
        if has_base:
            print(f"  BLEU-2           : base={base_bleu:.4f}, sharing-only={no:.4f}, full-ia={inter:.4f}")
        else:
            print(f"  BLEU-2           : sharing-only={no:.4f}, full-ia={inter:.4f}")

        _conf_real = ev["real"]["conflict_rate"]
        _conf_no   = ev["generated_no_interaction"]["conflict_rate"]
        _conf_int  = ev["generated_with_interaction"]["conflict_rate"]
        if has_base:
            _conf_base = ev["generated_base"]["conflict_rate"]
            print(f"  conflict_rate    : real={_conf_real:.4f}, "
                  f"base={_conf_base:.4f}, sharing={_conf_no:.4f}, full-ia={_conf_int:.4f}")
        else:
            print(f"  conflict_rate    : real={_conf_real:.4f}, "
                  f"sharing={_conf_no:.4f}, full-ia={_conf_int:.4f}")

        _nn_real = ev["real"]["mean_nn_distance"]
        _nn_no   = ev["generated_no_interaction"]["mean_nn_distance"]
        _nn_int  = ev["generated_with_interaction"]["mean_nn_distance"]
        if has_base:
            _nn_base = ev["generated_base"]["mean_nn_distance"]
            print(f"  mean_nn_distance : real={_nn_real:.4f}, "
                  f"base={_nn_base:.4f}, sharing={_nn_no:.4f}, full-ia={_nn_int:.4f}")
        else:
            print(f"  mean_nn_distance : real={_nn_real:.4f}, "
                  f"sharing={_nn_no:.4f}, full-ia={_nn_int:.4f}")

        for sm_key, sm_label in (
            ("spatial_with_interaction", "IA-KHTM"),
            ("spatial_no_interaction", "sharing-only"),
        ):
            sm = ev.get(sm_key) or {}
            if sm:
                print(
                    f"  spatial ({sm_label}): "
                    f"E_pair={sm.get('pairwise_distance_w1', float('nan')):.4f} m  "
                    f"R_clear={sm.get('physical_clearance_violation_rate', float('nan')):.4f}  "
                    f"(real R_clear={(ev.get('real') or {}).get('physical_clearance_violation_rate', float('nan')):.4f})"
                )

    print(
        "\nConclusion:\n"
        "  IA-KHTM combines calibrated gap and conflict interaction features with\n"
        "  probabilistic cell sharing in the reservation layer to match real spacing\n"
        "  and close-proximity behaviour while preserving trajectory fidelity."
    )


def run_final_evaluation(results_root: Path) -> None:
    """
    Read per-direction scenario evaluation JSONs and produce the final
    summary tables and plots in results_root/final_summary/.

    Requires both Direction A and B evaluation JSONs. If either is missing,
    skip without creating an empty ``final_summary/`` folder.
    """
    eval_A_path = results_root / "direction_A" / "scenario_evaluation" / "scenario_evaluation_directionA.json"
    eval_B_path = results_root / "direction_B" / "scenario_evaluation" / "scenario_evaluation_directionB.json"

    for p in (eval_A_path, eval_B_path):
        if not p.exists():
            print(f"[FINAL EVALUATION] Missing: {p} — skipping (need both A and B).")
            return

    out_dir = results_root / "final_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[FINAL EVALUATION] Writing to {out_dir}")

    with open(eval_A_path, "r", encoding="utf-8") as f: eval_A = json.load(f)
    with open(eval_B_path, "r", encoding="utf-8") as f: eval_B = json.load(f)

    summary_df = build_summary_table(eval_A, eval_B)
    error_df   = build_error_to_real_table(eval_A, eval_B)

    summary_df.to_csv(out_dir / "summary_table.csv",     index=False)
    error_df.to_csv(  out_dir / "error_to_real_table.csv", index=False)
    print(f"[SAVE] {out_dir / 'summary_table.csv'}")
    print(f"[SAVE] {out_dir / 'error_to_real_table.csv'}")

    plot_bleu_comparison(eval_A, eval_B, out_dir)
    for metric, ylabel in [
        ("conflict_rate",            "Conflict rate"),
        ("mean_nn_distance",         "Mean NN distance (m)"),
        ("p10_nn_distance",          "p10 NN distance (m)"),
        ("ego_mean_nn_distance",     "Ego mean NN distance (m)"),
        ("mean_occ_per_active_cell", "Mean occupancy per active cell"),
    ]:
        plot_metric_comparison(eval_A, eval_B, metric, ylabel, out_dir)

    plot_error_to_real(error_df, out_dir)
    print_final_interpretation(eval_A, eval_B)


# ============================================================
# Multi-agent debug (qualitative interaction check)
# ============================================================

def run_multiagent_debug(
    direction: str,
    trajectories: List[dict],
    polygons: List[np.ndarray],
    centroids: np.ndarray,
    bbox: Tuple,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    best_params: Dict[str, float],
    mean_step_len: float,
    std_step_len: float,
    out_dir: Path,
    ego_idx: int = 0,
    n_agents: int = 7,
    interaction_params: Optional[Dict[str, float]] = None,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
) -> None:
    """
    Qualitative interaction check:
      — Generate one group without interaction and one with interaction.
      — Plot group trajectories (ego highlighted).
      — Plot ego NN-distance, conflict, and NN-histogram comparisons.
      — Plot ego candidate-probability comparison at a mid-trajectory step.
      — Save a metric summary JSON and an interaction sweep JSON.
    """
    print(f"\n[MULTIAGENT DEBUG] Direction {direction}")

    origin_pool = [
        {"origin_cell": int(rec["cell_sequence"][0]),
         "init_v": float(rec.get("init_v", 5.0)),
         "init_a": float(rec.get("init_a", 0.0))}
        for rec in trajectories if len(rec["cell_sequence"]) >= 2
    ]
    if len(origin_pool) < n_agents:
        print(f"[MULTIAGENT DEBUG] Not enough seeds ({len(origin_pool)} < {n_agents}). Skipping.")
        return

    if MULTIAGENT_DEBUG_REQUIRE_UNIQUE_ORIGINS:
        chosen = select_unique_nearby_seeds(origin_pool, centroids, n_agents)
    else:
        seed0_pt = centroids[origin_pool[0]["origin_cell"]]
        chosen = sorted(origin_pool,
                        key=lambda item: float(np.linalg.norm(centroids[item["origin_cell"]] - seed0_pt)))[:n_agents]

    if len(chosen) < n_agents:
        print(f"[MULTIAGENT DEBUG] Only {len(chosen)} unique seeds found; need {n_agents}. Skipping.")
        return

    origin_cells = [int(x["origin_cell"]) for x in chosen]
    init_speeds  = [float(x["init_v"])    for x in chosen]
    init_accels  = [float(x["init_a"])    for x in chosen]
    print(f"[MULTIAGENT DEBUG] Origin cells: {origin_cells}")

    _default_csp = CELL_SHARING_PROBABILITY_A if direction == "A" else CELL_SHARING_PROBABILITY_B
    params_base = zero_interaction_weights({
        **best_params,
        "cell_sharing_prob": _default_csp,
    })
    if interaction_params is None:
        params_in = dict(params_base)
    else:
        params_in = {**best_params, **interaction_params}

    params_no = zero_interaction_weights({
        **best_params,
        "cell_sharing_prob": float(
            (interaction_params or {}).get("cell_sharing_prob", _default_csp)
        ),
    })

    gen_kwargs = dict(
        centroids=centroids, transition_counts=transition_counts, neighbors=neighbors,
        cell_kinematics=cell_kinematics, norm_stats=norm_stats,
        mean_step_len=mean_step_len, std_step_len=std_step_len, max_steps=80,
        direction_label=direction,
        higher_order_counts=higher_order_counts,
        max_history_order=max_history_order,
    )
    rng0 = np.random.default_rng(RANDOM_SEED)
    group_no = generate_group_trajectories(origin_cells, init_speeds, init_accels, params=params_no, rng=rng0, **gen_kwargs)
    group_in = generate_group_trajectories(origin_cells, init_speeds, init_accels, params=params_in, rng=np.random.default_rng(RANDOM_SEED), **gen_kwargs)

    # ── Save raw trajectories ─────────────────────────────────
    debug_dir = out_dir / "interaction_check"
    debug_dir.mkdir(parents=True, exist_ok=True)

    with open(debug_dir / f"group_no_interaction_direction{direction}.json", "w") as f:
        json.dump(group_no, f, indent=2)
    with open(debug_dir / f"group_with_interaction_direction{direction}.json", "w") as f:
        json.dump(group_in, f, indent=2)

    # ── Trajectory plots ──────────────────────────────────────
    plot_group_trajectories_with_ego(
        group_no, polygons, centroids, bbox, ego_idx=ego_idx,
        title=f"Direction {direction} | Group trajectories | No interaction",
        save_path=debug_dir / f"group_no_interaction_direction{direction}.{PLOT_FMT}",
    )
    plot_group_trajectories_with_ego(
        group_in, polygons, centroids, bbox, ego_idx=ego_idx,
        title=f"Direction {direction} | Group trajectories | With interaction",
        save_path=debug_dir / f"group_with_interaction_direction{direction}.{PLOT_FMT}",
    )

    # ── Distance / conflict diagnostics ───────────────────────
    plot_ego_nn_distance(
        group_no, group_in, centroids, ego_idx=ego_idx,
        save_path=debug_dir / f"ego_nn_distance_direction{direction}.{PLOT_FMT}",
    )
    plot_conflicts_over_time(group_no, group_in, save_path=debug_dir / f"conflicts_over_time_direction{direction}.{PLOT_FMT}")
    plot_nn_distance_histogram(group_no, group_in, centroids, save_path=debug_dir / f"nn_histogram_direction{direction}.{PLOT_FMT}")

    # ── Candidate probability comparison ──────────────────────
    ego_traj_no = group_no[ego_idx]
    ego_traj_in = group_in[ego_idx]
    step_probe  = min(PROBE_STEP, len(ego_traj_no) - 1, len(ego_traj_in) - 1)

    if step_probe >= 1:
        ego_cell  = ego_traj_in[step_probe]
        prev_cell = ego_traj_in[step_probe - 1]
        nbrs      = neighbors.get(ego_cell, [])
        if nbrs:
            lam     = HISTORY_DIR_DECAY
            heading = estimate_heading_from_traj(ego_traj_in, centroids, step_probe)
            hist    = estimate_history_from_traj(ego_traj_in, centroids, step_probe, lam)
            v_norm, a_norm = get_cell_kinematics_or_fallback(ego_cell, cell_kinematics, norm_stats)

            cells_in = get_group_state_at_step(group_in, step_probe)
            occ_in   = build_occupancy(cells_in)
            o_cells, o_prev = other_agents_cells_prev_from_trajs(group_in, step_probe, ego_idx)

            probs_free  = compute_transition_probs_single(
                ego_cell, nbrs, centroids, transition_counts, heading,
                v_norm, a_norm, prev_cell, hist, params_no, mean_step_len, std_step_len,
                higher_order_counts=higher_order_counts,
                recent_cells=ego_traj_in[: step_probe + 1],
                max_history_order=max_history_order,
            )
            probs_inter = compute_transition_probs_interaction(
                ego_cell, nbrs, centroids, transition_counts, heading,
                v_norm, a_norm, prev_cell, hist, params_in, mean_step_len, std_step_len,
                occ_in, o_cells, o_prev,
                direction_label=direction,
                higher_order_counts=higher_order_counts,
                recent_cells=ego_traj_in[: step_probe + 1],
                max_history_order=max_history_order,
            )
            candidate_cells = sorted(set(probs_free) | set(probs_inter))
            plot_candidate_prob_comparison(
                probs_free, probs_inter, candidate_cells,
                save_path=debug_dir / f"candidate_probabilities_direction{direction}.{PLOT_FMT}",
            )
            with open(debug_dir / f"candidate_debug_direction{direction}.json", "w") as f:
                json.dump({
                    "step_probe": step_probe, "ego_idx": ego_idx,
                    "ego_cell": ego_cell, "prev_cell": prev_cell,
                    "candidate_cells": candidate_cells,
                    "probs_no_interaction":   {str(k): float(v) for k, v in probs_free.items()},
                    "probs_with_interaction": {str(k): float(v) for k, v in probs_inter.items()},
                }, f, indent=2)

    # ── Metric summary ────────────────────────────────────────
    summary = {
        "no_interaction":   compute_group_interaction_metrics(group_no, centroids, ego_idx),
        "with_interaction": compute_group_interaction_metrics(group_in, centroids, ego_idx),
    }
    with open(debug_dir / f"interaction_summary_direction{direction}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[MULTIAGENT DEBUG] Summary:")
    print(json.dumps(summary, indent=2))

    # ── Cell-sharing probability sweep ────────────────────────────────
    sweep_rows = []
    for csp in [0.45, 0.60, 0.75, 0.90]:
        g = generate_group_trajectories(
            origin_cells, init_speeds, init_accels,
            params={**best_params, "cell_sharing_prob": csp},
            rng=np.random.default_rng(RANDOM_SEED), **gen_kwargs,
        )
        m = compute_group_interaction_metrics(g, centroids)
        sweep_rows.append({"cell_sharing_prob": csp, **m})

    with open(debug_dir / f"interaction_sweep_direction{direction}.json", "w") as f:
        json.dump(sweep_rows, f, indent=2)
    print(f"[MULTIAGENT DEBUG] Outputs saved to {debug_dir}")


# ============================================================
# Per-direction real-scenario evaluation
# ============================================================

def run_scenario_evaluation_for_direction(
    direction: str,
    raw_tracks_path: Path,
    centroids: np.ndarray,
    polygons: List[np.ndarray],
    bbox: Tuple,
    transition_counts: Dict[int, Dict[int, int]],
    neighbors: Dict[int, List[int]],
    cell_kinematics: Dict[int, Dict[str, float]],
    norm_stats: Dict[str, float],
    best_params: Dict[str, float],
    mean_step_len: float,
    std_step_len: float,
    out_dir: Path,
    interaction_params: Optional[Dict[str, float]] = None,
    split_seed: int = SCENARIO_SPLIT_SEED,
    higher_order_counts: Optional[Dict[int, Dict[Tuple[int, ...], Dict[int, int]]]] = None,
    max_history_order: int = MAX_HISTORY_ORDER,
    pipeline_t0: Optional[float] = None,
    interaction_calibration_seconds: float = 0.0,
    vehicle_split_manifest: Optional[Union[Path, Dict[str, Any]]] = None,
) -> None:
    """
    Extract real multi-agent scenarios, simulate from the same cell-space starts,
    and compare group metrics between real, no-interaction, and interaction-aware.

    Primary metrics use ``BENCHMARK_EVAL_HORIZON`` (60 cell steps) for fair
    comparison with benchmark models. Full-length diagnostics are saved separately.
    Outputs are saved to out_dir/scenario_evaluation/.
    """
    print(f"\n[SCENARIO EVALUATION] Direction {direction}")

    eval_dir = out_dir / "scenario_evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    df = load_tracks_dataframe(raw_tracks_path)

    dim_lookup = load_vehicle_dimension_lookup(SOURCE_TRAJECTORY_CSV)
    if dim_lookup:
        print(f"[DIM] Vehicle L/W lookup: {len(dim_lookup):,} tracks from {SOURCE_TRAJECTORY_CSV.name}")

    scenarios_all = build_real_interaction_scenarios(
        df=df,
        direction=direction,
        n_agents=SCENARIO_N_AGENTS,
        radius_m=SCENARIO_RADIUS_M,
        future_horizon=SCENARIO_MAX_FUTURE_STEPS,
        min_future_steps=SCENARIO_MIN_FUTURE_STEPS,
        max_future_steps=SCENARIO_MAX_FUTURE_STEPS,
        max_scenarios=None,
    )

    train_scenarios, eval_scenarios, _ = split_ia_scenarios_train_eval(
        scenarios_all,
        direction=direction,
        vehicle_split_manifest=vehicle_split_manifest,
        seed=split_seed,
        log_prefix="SCENARIO EVAL SPLIT",
    )
    scenarios = eval_scenarios

    scen_path = eval_dir / f"scenarios_eval_only_direction{direction}.json"
    scen_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scen_path, "w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2)
    print(f"[SAVE] {len(scenarios)} eval-split scenarios → {scen_path}")

    if not scenarios:
        print("[SCENARIO EVALUATION] No scenarios available; skipping.")
        return

    _default_csp = CELL_SHARING_PROBABILITY_A if direction == "A" else CELL_SHARING_PROBABILITY_B
    if interaction_params is None:
        interaction_params = {"cell_sharing_prob": _default_csp}
    else:
        interaction_params = dict(interaction_params)
        interaction_params.setdefault("cell_sharing_prob", _default_csp)

    spacing = estimate_real_nn_spacing_targets(train_scenarios, centroids)
    best_params = {**best_params, **spacing}

    # ── Three model parameter sets ────────────────────────────
    # 1. Base KHTM: no interaction scores, default sharing prob.
    params_base = zero_interaction_weights({
        **best_params,
        "cell_sharing_prob": _default_csp,
    })

    # 2. Sharing-only: no interaction scores, calibrated sharing.
    params_no = zero_interaction_weights({
        **best_params,
        "cell_sharing_prob": float(interaction_params.get("cell_sharing_prob", _default_csp)),
    })

    # 3. Full IA-KHTM: calibrated interaction weights + sharing.
    print(
        f"[SCENARIO EVAL] gap={interaction_params.get('w_gap')} "
        f"conflict={interaction_params.get('w_conflict')} "
        f"share={interaction_params.get('cell_sharing_prob')}"
    )
    params_inter = {**best_params, **interaction_params}
    for k in INTERACTION_WEIGHT_NAMES:
        params_inter.setdefault(k, 0.0)

    results, scenario_timings = run_model_on_real_scenarios(
        scenarios, centroids, transition_counts, neighbors,
        cell_kinematics, norm_stats, params_no, params_inter,
        mean_step_len, std_step_len,
        params_base=params_base,
        higher_order_counts=higher_order_counts,
        max_history_order=max_history_order,
    )

    # ── Qualitative plots (first 2 scenarios) ─────────────────
    for i, item in enumerate(results[:2]):
        plot_scenario_comparison(
            item["real_future_cells"],
            item["generated_no_interaction"],
            item["generated_with_interaction"],
            polygons, centroids, bbox,
            title=f"Scenario {i} | Direction {direction}",
            save_path=eval_dir / f"scenario_comparison_{i + 1}_direction{direction}.{PLOT_FMT}",
        )
        plot_scenario_nn_distance(
            item["real_future_cells"],
            item["generated_no_interaction"],
            item["generated_with_interaction"],
            centroids,
            save_path=eval_dir / f"scenario_nn_distance_{i + 1}_direction{direction}.{PLOT_FMT}",
        )

    # ── Save rollouts ─────────────────────────────────────────
    rollout_path = eval_dir / f"rollouts_direction{direction}.json"
    with open(rollout_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVE] {len(results)} rollout bundles → {rollout_path}")

    # ── Aggregate evaluation (60-step benchmark horizon + full-length diagnostic)
    evaluation = evaluate_scenario_results(
        results, centroids, eval_horizon=BENCHMARK_EVAL_HORIZON,
        dim_lookup=dim_lookup,
        transition_counts=transition_counts,
    )
    evaluation.update(scenario_timings)
    eval_path = eval_dir / f"scenario_evaluation_direction{direction}.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(
        f"[SAVE] Evaluation ({BENCHMARK_EVAL_HORIZON}-step benchmark horizon) "
        f"→ {eval_path}"
    )

    evaluation_full = evaluate_scenario_results(
        results, centroids, eval_horizon=None,
        dim_lookup=dim_lookup,
        transition_counts=transition_counts,
    )
    eval_full_path = eval_dir / f"scenario_evaluation_direction{direction}_full_horizon.json"
    with open(eval_full_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_full, f, indent=2)
    print(f"[SAVE] Full-horizon diagnostic evaluation → {eval_full_path}")

    bleu_no = evaluation.get("mean_per_agent_bleu2_vs_real_no_interaction", float("nan"))
    bleu_int = evaluation.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan"))
    conf_real = (evaluation.get("real") or {}).get("conflict_rate", float("nan"))
    conf_no = (evaluation.get("generated_no_interaction") or {}).get(
        "conflict_rate", float("nan"),
    )
    conf_int = (evaluation.get("generated_with_interaction") or {}).get(
        "conflict_rate", float("nan"),
    )
    print(
        f"[SCENARIO EVALUATION] Direction {direction}  "
        f"BLEU-2(no_int)={bleu_no:.4f}  BLEU-2(inter)={bleu_int:.4f}  "
        f"conflict(real)={conf_real:.4f}  "
        f"conflict(no_int)={conf_no:.4f}  conflict(inter)={conf_int:.4f}"
    )
    print("[SCENARIO EVALUATION] Aggregate metrics:")
    print(json.dumps(evaluation, indent=2))
    _print_spatial_metrics_summary(evaluation)


# ============================================================
# Per-direction full pipeline
# ============================================================

# Calibration mode options:
#   "single_agent" — calibrate only the 7 single-agent parameters
#   "interaction"  — fixed SA (from calibrate_single_agent/) + interaction calib
CALIBRATION_MODE = "interaction"

_SA_FALLBACK: Dict[str, Dict[str, float]] = {
    "A": {
        "w_R": 2.7786649382691593,
        "w_hist_seq": 1.0,
        "w_lateral": 0.14619598082247176,
        "w_uturn": -1.3453273685827172,
        "w_inertia": 0.5,
        "lambda_hist": 0.5,
        "tau": 2.849764713293765,
    },
    "B": {
        "w_R": 2.7789763914936634,
        "w_hist_seq": 0.5,
        "w_lateral": 0.0003899954228598901,
        "w_uturn": -1.2083567657061045,
        "w_inertia": 0.5,
        "lambda_hist": 0.5,
        "tau": 2.807574681080213,
    },
}


def _normalize_sa_params(params: Dict[str, float]) -> Dict[str, float]:
    """Map legacy SA key aliases when loading JSON parameter files."""
    out = dict(params)
    if "w_hist_seq" not in out and "w_history" in out:
        out["w_hist_seq"] = float(out["w_history"])
    if "lambda_hist" not in out and "lambda" in out:
        out["lambda_hist"] = float(out["lambda"])
    return out


def load_single_agent_params(direction: str) -> Dict[str, float]:
    """Load calibrated SA params written by ``khtm_calibrate_single_agent.py``."""
    candidates = [
        OUTPUT_ROOT / "calibrate_single_agent"
        / f"direction_{direction}" / f"sa_params_direction{direction}.json",
        OUTPUT_ROOT / RUN_LABEL / f"direction_{direction}" / f"sa_params_direction{direction}.json",
    ]
    for path in candidates:
        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            sa = data.get("sa_params", data)
            raw = {k: float(sa[k]) for k in sa if isinstance(sa[k], (int, float))}
            params = {k: float(_normalize_sa_params(raw)[k])
                      for k in SINGLE_AGENT_PARAM_NAMES if k in _normalize_sa_params(raw)}
            print(f"[SA PARAMS] Loaded from {path}")
            return params
    print(f"[WARN] No SA params for direction {direction}; using fallback.")
    for path in candidates:
        print(f"         tried: {path}")
    return dict(_SA_FALLBACK[direction])


def load_sa_calibration_wall_time(direction: str) -> float:
    """Wall time (seconds) for ``khtm_calibrate_single_agent.py`` on this direction."""
    candidates = [
        OUTPUT_ROOT / "calibrate_single_agent"
        / f"direction_{direction}" / f"sa_params_direction{direction}.json",
        OUTPUT_ROOT / RUN_LABEL / f"direction_{direction}" / f"sa_params_direction{direction}.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        wt = data.get("wall_time_seconds")
        if wt is not None:
            return float(wt)
    return 0.0


def _attach_pipeline_wall_times(
    evaluation: Dict[str, Any],
    direction: str,
    pipeline_t0: float,
    interaction_calibration_seconds: float,
) -> None:
    """Add full-pipeline wall times (SA cal + interaction run) for comparison tables."""
    sa_wt = load_sa_calibration_wall_time(direction)
    pipeline_seconds = time.perf_counter() - pipeline_t0
    wt_no = float(evaluation.get("wall_time_seconds_no_interaction", 0.0))
    wt_ia = float(evaluation.get("wall_time_seconds_with_interaction", 0.0))

    evaluation["wall_time_seconds_sa_calibration"] = sa_wt
    evaluation["wall_time_seconds_interaction_calibration"] = interaction_calibration_seconds
    evaluation["wall_time_seconds_interaction_pipeline"] = pipeline_seconds
    evaluation["wall_time_seconds_total_ia"] = sa_wt + pipeline_seconds
    evaluation["wall_time_seconds_total_sa"] = (
        sa_wt + pipeline_seconds - interaction_calibration_seconds - wt_ia
    )
    evaluation["wall_time_seconds_no_interaction_eval"] = wt_no
    evaluation["wall_time_seconds_with_interaction_eval"] = wt_ia
    print(
        f"[TIMING] Direction {direction}: SA cal={sa_wt:.1f}s  "
        f"interaction cal={interaction_calibration_seconds:.1f}s  "
        f"pipeline={pipeline_seconds:.1f}s  "
        f"total SA-KHTM={evaluation['wall_time_seconds_total_sa']:.1f}s  "
        f"total IA-KHTM={evaluation['wall_time_seconds_total_ia']:.1f}s"
    )


def run_khtm_for_direction(
    direction: str,
    calibration_mode: str = CALIBRATION_MODE,
    manual_interaction_params: Optional[Dict[str, float]] = None,
    maxiter: Optional[int] = None,
    popsize: int = 8,
    scenario_split_seed: int = SCENARIO_SPLIT_SEED,
    max_scenarios_per_iter: Optional[int] = None,
    workers: int = -1,
    vehicle_split_manifest: Optional[Union[Path, Dict[str, Any]]] = None,
) -> None:
    """
    Full IA-KHTM pipeline for one direction (A or B).

    calibration_mode:
        ``single_agent`` — calibrate the 7 SA parameters only.
        ``interaction``  — load fixed SA params, calibrate w_gap + w_conflict + CSP (default).
    """
    print(f"\n{'=' * 65}")
    print(f"  IA-KHTM — Direction {direction}  |  mode = '{calibration_mode}'")
    print(f"{'=' * 65}")

    if calibration_mode not in ("single_agent", "interaction", "flow_gap", "full"):
        raise ValueError(
            "calibration_mode must be 'single_agent' or 'interaction'; "
            f"got '{calibration_mode}'"
        )
    if calibration_mode in ("flow_gap", "full"):
        calibration_mode = "interaction"

    if maxiter is None:
        de_maxiter = (
            SINGLE_AGENT_CALIB_MAXITER if calibration_mode == "single_agent"
            else INTERACTION_CALIB_MAXITER
        )
    else:
        de_maxiter = maxiter

    out_dir = OUTPUT_ROOT / RUN_LABEL / f"direction_{direction}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_dir = time.perf_counter()
    interaction_calibration_seconds = 0.0
    tee = _Tee(out_dir / f"run_direction{direction}.log")

    # ── Load data ─────────────────────────────────────────────
    centroids, polygons, bbox = load_voronoi(VORONOI_JSON[direction])
    trajectories              = load_trajectories(TRAJ_JSON[direction])

    # Filter: keep trajectories covering ≥ 60 % of the road length.
    if trajectories and "road_coverage_pct" in trajectories[0]:
        trajectories = [r for r in trajectories if r.get("road_coverage_pct", 0) >= 60.0]
        print(f"[FILTER] {len(trajectories)} trajectories with ≥60% road coverage retained")
    else:
        trajectories = [r for r in trajectories if len(set(r["cell_sequence"])) > 40]
        print(f"[FILTER] {len(trajectories)} trajectories with >40 unique cells retained "
              f"(fallback: road_coverage_pct not found)")

    manifest_path = resolve_vehicle_split_manifest(vehicle_split_manifest)
    if manifest_path is not None:
        manifest = (
            load_vehicle_split_manifest(manifest_path)
            if isinstance(manifest_path, (Path, str))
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
            seed=scenario_split_seed,
        )
        print(
            f"[SPLIT] Single-agent trajectories  train={len(traj_train)}  eval={len(traj_eval)}  "
            f"(fraction={SCENARIO_TRAIN_FRACTION:.2f}, seed={scenario_split_seed})"
        )
    if not traj_eval:
        print(
            "[WARN] Eval split is empty (too few trajectories after filter); "
            "single-agent metrics will use the train split only."
        )
        traj_eval = list(traj_train)

    # ── Build training structures (train split — empirical model for SA + Markov) ──
    print("\n[BUILD] Building training data structures (train split)...")
    transition_counts = build_transition_counts(traj_train)
    higher_order_counts = build_higher_order_transition_counts(
        traj_train, max_order=MAX_HISTORY_ORDER,
    )
    neighbors         = build_neighbor_set(transition_counts)
    cell_kinematics   = build_cell_kinematics(traj_train)
    transition_counts, neighbors, higher_order_counts, cell_kinematics = sanitize_model_graph(
        centroids,
        transition_counts,
        neighbors=neighbors,
        higher_order_counts=higher_order_counts,
        cell_kinematics=cell_kinematics,
    )
    norm_stats        = compute_normalization_stats(traj_train)

    # Enrich each trajectory record with its own initial kinematics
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

    single_agent_dir = out_dir / "single_agent"
    single_agent_dir.mkdir(parents=True, exist_ok=True)

    scenario_interaction_params = manual_interaction_params

    if calibration_mode == "single_agent":
        print("\n[CALIBRATION] Single-agent parameters")
        best_params = calibrate_single_agent(
            traj_train, centroids, transition_counts, neighbors,
            cell_kinematics, norm_stats, mean_step_len, std_step_len,
            maxiter=de_maxiter, popsize=popsize,
            lengths_by_origin=lengths_by_origin,
            origin_class_map=origin_class_map,
            lengths_by_class=lengths_by_class,
            distance_by_origin=distance_by_origin,
        )
        with open(single_agent_dir / f"calibrated_params_direction{direction}.json", "w") as f:
            json.dump(best_params, f, indent=2)
        sa_path = out_dir / f"sa_params_direction{direction}.json"
        with open(sa_path, "w", encoding="utf-8") as f:
            json.dump({
                "direction": direction,
                "sa_params": {k: best_params[k] for k in SINGLE_AGENT_PARAM_NAMES if k in best_params},
            }, f, indent=2)
        print(f"[SAVE] Single-agent params → {sa_path}")
    else:
        best_params = load_single_agent_params(direction)
        sa_path = out_dir / f"sa_params_direction{direction}.json"
        with open(sa_path, "w", encoding="utf-8") as f:
            json.dump({
                "direction": direction,
                "sa_params": {k: best_params[k] for k in SINGLE_AGENT_PARAM_NAMES if k in best_params},
            }, f, indent=2)

        if not RAW_TRACKS_PATH.exists():
            print(f"[CALIBRATION] Interaction skipped — raw tracks not found at {RAW_TRACKS_PATH}")
        else:
            bleu_cfg = INTERACTION_BLEU_BY_DIRECTION[direction]
            print(
                f"\n[CALIBRATION] w_gap + w_conflict + sharing  "
                f"(BLEU obj_weight={bleu_cfg.get('bleu_objective_weight', 0.75)}, "
                f"floor={bleu_cfg['bleu_floor']:.2f}, "
                f"drop_allowed={bleu_cfg['bleu_drop_allowed']:.3f})"
            )
            t_int_cal = time.perf_counter()
            scenario_interaction_params = calibrate_interaction_params(
                direction=direction,
                raw_tracks_path=RAW_TRACKS_PATH,
                centroids=centroids,
                polygons=polygons,
                bbox=bbox,
                transition_counts=transition_counts,
                neighbors=neighbors,
                cell_kinematics=cell_kinematics,
                norm_stats=norm_stats,
                fixed_base_params=best_params,
                mean_step_len=mean_step_len,
                std_step_len=std_step_len,
                out_dir=out_dir,
                maxiter=de_maxiter,
                popsize=popsize,
                seed=scenario_split_seed,
                max_scenarios_per_iter=max_scenarios_per_iter,
                workers=workers,
                higher_order_counts=higher_order_counts,
                max_history_order=MAX_HISTORY_ORDER,
                train_trajectories=traj_train,
                vehicle_split_manifest=manifest_path,
            )
            interaction_calibration_seconds = time.perf_counter() - t_int_cal

    best_params.setdefault("tau", 1.0)

    if calibration_mode == "interaction":
        run_multiagent_debug(
            direction=direction, trajectories=traj_train, polygons=polygons,
            centroids=centroids, bbox=bbox, transition_counts=transition_counts,
            neighbors=neighbors, cell_kinematics=cell_kinematics, norm_stats=norm_stats,
            best_params=best_params, mean_step_len=mean_step_len, std_step_len=std_step_len,
            out_dir=out_dir, ego_idx=0, n_agents=SCENARIO_N_AGENTS,
            interaction_params=scenario_interaction_params,
            higher_order_counts=higher_order_counts,
            max_history_order=MAX_HISTORY_ORDER,
        )

        if SCENARIOS_ENABLE:
            if RAW_TRACKS_PATH.exists():
                run_scenario_evaluation_for_direction(
                    direction=direction, raw_tracks_path=RAW_TRACKS_PATH,
                    centroids=centroids, polygons=polygons, bbox=bbox,
                    transition_counts=transition_counts, neighbors=neighbors,
                    cell_kinematics=cell_kinematics, norm_stats=norm_stats,
                    best_params=best_params, mean_step_len=mean_step_len,
                    std_step_len=std_step_len, out_dir=out_dir,
                    higher_order_counts=higher_order_counts,
                    max_history_order=MAX_HISTORY_ORDER,
                    interaction_params=scenario_interaction_params,
                    split_seed=scenario_split_seed,
                    pipeline_t0=t_dir,
                    interaction_calibration_seconds=interaction_calibration_seconds,
                    vehicle_split_manifest=manifest_path,
                )
            else:
                print(f"[SCENARIO EVALUATION] Skipped — raw tracks not found at {RAW_TRACKS_PATH}")
    else:
        print(f"[INFO] calibration_mode='{calibration_mode}' — multi-agent eval skipped.")

    # ── Single-agent generation (held-out eval trajectories only) ─────────────
    print(f"\n[GENERATE] Generating single-agent trajectories (eval split, n={len(traj_eval)})...")
    rng = np.random.default_rng(RANDOM_SEED)
    reference_seqs = [r["cell_sequence"] for r in traj_eval if len(r["cell_sequence"]) >= 2]

    generated_seqs = []
    for rec in traj_eval:
        seq = rec["cell_sequence"]
        if not seq:
            continue
        traj = generate_trajectory(
            seq[0], rec.get("init_v", 5.0), rec.get("init_a", 0.0),
            centroids, transition_counts, neighbors, cell_kinematics, norm_stats,
            best_params, mean_step_len, std_step_len, max_steps=200, rng=rng,
            lengths_by_origin=lengths_by_origin, origin_class_map=origin_class_map,
            lengths_by_class=lengths_by_class, distance_by_origin=distance_by_origin,
            higher_order_counts=higher_order_counts,
            max_history_order=MAX_HISTORY_ORDER,
        )
        generated_seqs.append(traj)

    # ── Single-agent evaluation ───────────────────────────────
    metrics = evaluate_single_agent(
        generated_seqs, reference_seqs,
        label=f"IA-KHTM Direction {direction} (single-agent eval split)",
        centroids=centroids,
    )
    with open(single_agent_dir / f"metrics_direction{direction}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    markov_metrics = run_markov_baseline(
        traj_eval, transition_counts, neighbors, centroids=centroids,
    )
    with open(single_agent_dir / f"metrics_markov_direction{direction}.json", "w") as f:
        json.dump(markov_metrics, f, indent=2)
    compare_khtm_vs_markov(
        metrics, markov_metrics,
        save_path=single_agent_dir / f"khtm_vs_markov_direction{direction}.{PLOT_FMT}",
    )

    gen_records = [{"cell_sequence": traj, "n_cells": len(traj)} for traj in generated_seqs]
    with open(single_agent_dir / f"generated_trajectories_direction{direction}.json", "w") as f:
        json.dump(gen_records, f, indent=2)
    print(f"[SAVE] {len(gen_records)} generated trajectories → {single_agent_dir}")

    # ── Sample trajectory plots ───────────────────────────────
    ref_by_origin: Dict[int, List[int]] = {}
    for rec in traj_eval:
        seq = rec["cell_sequence"]
        if seq:
            ref_by_origin.setdefault(seq[0], seq)

    plot_rng = np.random.default_rng(RANDOM_SEED)
    candidates = list(enumerate(generated_seqs))
    chosen = [candidates[k] for k in plot_rng.choice(
        len(candidates), size=min(N_SAMPLE_PLOTS, len(candidates)), replace=False
    )] if candidates else []

    traj_dir = single_agent_dir / "trajectory_plots"
    traj_dir.mkdir(parents=True, exist_ok=True)
    for i, (idx, traj) in enumerate(chosen):
        plot_single_trajectory(
            trajectory=traj, polygons=polygons, centroids=centroids, bbox=bbox,
            title=f"IA-KHTM | Dir {direction} | {len(traj)} cells",
            save_path=traj_dir / f"trajectory_{i + 1}_direction{direction}.{PLOT_FMT}",
            reference_trajectory=ref_by_origin.get(traj[0]),
        )

    # ── Parameter sensitivity ─────────────────────────────────
    plot_parameter_sensitivity(
        best_params={**best_params, **(scenario_interaction_params or {})},
        train_trajectories=traj_train,
        centroids=centroids, transition_counts=transition_counts,
        neighbors=neighbors, cell_kinematics=cell_kinematics, norm_stats=norm_stats,
        mean_step_len=mean_step_len, std_step_len=std_step_len,
        higher_order_counts=higher_order_counts,
        max_history_order=MAX_HISTORY_ORDER,
        save_path=single_agent_dir / f"parameter_sensitivity_direction{direction}.{PLOT_FMT}",
    )

    print(f"\n[DONE] Direction {direction} → {out_dir}")
    tee.close()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="IA-KHTM production pipeline.")
    parser.add_argument(
        "--mode",
        choices=["interaction", "single_agent", "flow_gap", "full"],
        default=CALIBRATION_MODE,
        help="'interaction' (default): fixed SA + calibrate w_gap, w_conflict, sharing.",
    )
    parser.add_argument("--directions", nargs="+", choices=["A", "B"], default=["A", "B"])
    parser.add_argument(
        "--maxiter",
        type=int,
        default=None,
        help=(
            "DE generation cap (overrides mode default: "
            f"SA={SINGLE_AGENT_CALIB_MAXITER}, interaction={INTERACTION_CALIB_MAXITER})."
        ),
    )
    parser.add_argument("--popsize", type=int, default=8)
    parser.add_argument("--max-scenarios-per-iter", type=int, default=None)
    parser.add_argument("--workers", type=int, default=-1)
    args = parser.parse_args()

    for _dir in args.directions:
        run_khtm_for_direction(
            _dir,
            calibration_mode=args.mode,
            maxiter=args.maxiter,
            popsize=args.popsize,
            max_scenarios_per_iter=args.max_scenarios_per_iter,
            workers=args.workers,
        )

    if args.mode in ("interaction", "flow_gap", "full"):
        run_final_evaluation(OUTPUT_ROOT / RUN_LABEL)