"""
Offline secondary feasibility metrics for comparison tables.

Cached scenario / benchmark JSONs often predate these metrics. This helper
reads them when present, otherwise recomputes from rollouts + train transitions.

Paper table metrics (lower-better; not used in the IA objective):
  unsupported_transition_rate  (R_unsup)
  transition_nll               (NLL_trans)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import khtm_model as _khtm  # noqa: E402

SECONDARY_KEYS: Tuple[str, ...] = (
    "unsupported_transition_rate",
    "transition_nll",
)

# Prefer the same per-frame cellization used for multi-agent scenarios when
# scoring R_unsup / NLL_trans (avoids traj-JSON vs tracks_with_cells mismatch).
_LEBANON_TRACKS_CANDIDATES: Tuple[Path, ...] = (
    PROJECT_ROOT / "Data" / "tracks_with_cells.csv",
    PROJECT_ROOT / "data" / "tracks_with_cells.csv",
    Path(getattr(_khtm, "RAW_TRACKS_PATH", PROJECT_ROOT / "data" / "tracks_with_cells.csv")),
)


def _resolve_tracks_path(explicit: Optional[Path] = None) -> Optional[Path]:
    if explicit is not None and Path(explicit).is_file():
        return Path(explicit)
    for p in _LEBANON_TRACKS_CANDIDATES:
        if p.is_file():
            return p
    return None


def build_transition_counts_from_tracks(
    tracks_path: Path,
    *,
    direction: str,
    train_vehicle_ids: Optional[Set[Tuple[int, int]]] = None,
) -> Dict[int, Dict[int, int]]:
    """
    Compressed cell-transition counts from per-frame track ``cell_id``.

    Matches scenario ``real_future_cells`` construction (consecutive duplicate
    compression). When ``train_vehicle_ids`` is given as ``{(run_id, object_ID)}``,
    only those vehicles contribute to E_train.
    """
    usecols = ["run_id", "object_ID", "frame_ID", "direction", "cell_id"]
    df = pd.read_csv(tracks_path, usecols=usecols)
    df = df[df["direction"].astype(str) == str(direction)].copy()
    if df.empty:
        return {}

    counts: Dict[int, Dict[int, int]] = defaultdict(_khtm._nested_transition_count_dict)
    for (run_id, vid), g in df.groupby(["run_id", "object_ID"], sort=False):
        key = (int(run_id), int(vid))
        if train_vehicle_ids is not None and key not in train_vehicle_ids:
            continue
        g = g.sort_values("frame_ID")
        seq = [int(c) for c in g["cell_id"].tolist()]
        if len(seq) < 2:
            continue
        comp = [seq[0]]
        for c in seq[1:]:
            if c != comp[-1]:
                comp.append(c)
        for i in range(len(comp) - 1):
            counts[comp[i]][comp[i + 1]] += 1
    return counts

# Map multi-agent table labels → KHTM rollout / eval keys
KHTM_VARIANT_KEYS = {
    "SA-KHTM": ("generated_base", "secondary_base"),
    "SA+Sharing": ("generated_no_interaction", "secondary_no_interaction"),
    "IA-KHTM": ("generated_with_interaction", "secondary_with_interaction"),
}


def _nan() -> float:
    return float("nan")


def extract_secondary(d: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Return secondary metrics if *d* already contains them."""
    if not isinstance(d, dict):
        return None
    if "unsupported_transition_rate" not in d:
        return None
    out: Dict[str, float] = {}
    for k in SECONDARY_KEYS:
        v = d.get(k)
        try:
            out[k] = float(v) if v is not None else _nan()
        except (TypeError, ValueError):
            out[k] = _nan()
    return out


def _load_json(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class SecondaryMetricCache:
    """Lazy cache for centroids, train transition counts, and rematerialized metrics."""

    def __init__(
        self,
        *,
        voronoi_paths: Dict[str, Path],
        traj_paths: Dict[str, Path],
        eval_horizon: Optional[int] = None,
        tracks_path: Optional[Path] = None,
        prefer_tracks_for_support: bool = True,
    ) -> None:
        self.voronoi_paths = {str(k): Path(v) for k, v in voronoi_paths.items()}
        self.traj_paths = {str(k): Path(v) for k, v in traj_paths.items()}
        self.tracks_path = _resolve_tracks_path(tracks_path)
        self.prefer_tracks_for_support = bool(prefer_tracks_for_support)
        self.eval_horizon = (
            int(eval_horizon)
            if eval_horizon is not None
            else int(_khtm.BENCHMARK_EVAL_HORIZON)
        )
        self._centroids: Dict[str, np.ndarray] = {}
        self._tcounts: Dict[str, Dict[int, Dict[int, int]]] = {}
        self._support_source: Dict[str, str] = {}
        self._khtm_cache: Dict[Tuple[str, str, str], Dict[str, float]] = {}
        self._bench_cache: Dict[Tuple[str, str], Dict[str, float]] = {}

    def centroids(self, direction: str) -> np.ndarray:
        d = str(direction)
        if d not in self._centroids:
            path = self.voronoi_paths[d]
            cents, _, _ = _khtm.load_voronoi(path)
            self._centroids[d] = cents
        return self._centroids[d]

    def transition_counts(self, direction: str) -> Dict[int, Dict[int, int]]:
        """
        E_train for R_unsup / NLL_trans.

        Prefer compressed transitions from ``tracks_with_cells`` (same cellization
        as multi-agent scenarios), restricted to SA train vehicles. Fall back to
        traj-JSON ``cell_sequence`` counts when tracks are unavailable.
        """
        d = str(direction)
        if d not in self._tcounts:
            traj_path = self.traj_paths[d]
            trajectories = _khtm.load_trajectories(traj_path)
            train, _ = _khtm.split_trajectories_train_eval(trajectories)
            train_vids = {
                (int(t["run_id"]), int(t["vehicle_id"]))
                for t in train
                if "run_id" in t and "vehicle_id" in t
            }

            used = "traj_json_train"
            counts: Dict[int, Dict[int, int]] = {}
            if self.prefer_tracks_for_support and self.tracks_path is not None:
                counts = build_transition_counts_from_tracks(
                    self.tracks_path,
                    direction=d,
                    train_vehicle_ids=train_vids or None,
                )
                n_edges = sum(len(v) for v in counts.values())
                if n_edges > 0:
                    used = f"tracks_train:{self.tracks_path.name}"
                else:
                    counts = {}

            if not counts:
                counts = _khtm.build_transition_counts(train)
                used = "traj_json_train"

            self._tcounts[d] = counts
            self._support_source[d] = used
            print(
                f"[SECONDARY] Dir {d}: E_train source = {used} "
                f"(states={len(counts)}, "
                f"edges={sum(len(v) for v in counts.values())})"
            )
        return self._tcounts[d]

    def for_khtm(
        self,
        sc: Optional[Dict[str, Any]],
        label: str,
        *,
        direction: str,
        direction_base: Path,
    ) -> Dict[str, float]:
        empty = {k: _nan() for k in SECONDARY_KEYS}
        keys = KHTM_VARIANT_KEYS.get(label)
        if keys is None:
            return empty
        gen_key, sec_prefix = keys

        if isinstance(sc, dict):
            hit = extract_secondary(sc.get(sec_prefix))
            if hit is None:
                hit = extract_secondary(sc.get(gen_key))
            if hit is not None:
                return hit

        cache_key = (str(direction_base), str(direction), gen_key)
        if cache_key in self._khtm_cache:
            return self._khtm_cache[cache_key]

        rollout_path = (
            direction_base / "scenario_evaluation" / f"rollouts_direction{direction}.json"
        )
        rollouts = _load_json(rollout_path)
        if not isinstance(rollouts, list) or not rollouts:
            self._khtm_cache[cache_key] = empty
            return empty

        try:
            sec = _khtm._pooled_secondary_metrics_for_results(
                rollouts,
                self.centroids(direction),
                gen_key,
                self.transition_counts(direction),
                eval_horizon=self.eval_horizon,
            )
        except Exception as exc:
            print(f"  [WARN] secondary recompute failed ({label} {direction}): {exc}")
            sec = {}
        out = {k: float(sec.get(k, _nan())) for k in SECONDARY_KEYS}
        self._khtm_cache[cache_key] = out
        return out

    def for_benchmark(
        self,
        cell: Optional[Dict[str, Any]],
        *,
        direction: str,
        results_root: Path,
        folder: str,
        folder_aliases: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> Dict[str, float]:
        empty = {k: _nan() for k in SECONDARY_KEYS}
        hit = extract_secondary(cell)
        if hit is not None:
            return hit

        names: List[str] = [folder]
        if folder_aliases:
            names.extend(list(folder_aliases.get(folder, ())))
        cache_key = (str(results_root), folder, str(direction))
        if cache_key in self._bench_cache:
            return self._bench_cache[cache_key]

        rollouts = None
        for name in names:
            for variant in (name, f"{name}_fast"):
                p = (
                    results_root
                    / "benchmarks"
                    / variant
                    / f"direction_{direction}"
                    / f"rollouts_direction{direction}.json"
                )
                rollouts = _load_json(p)
                if isinstance(rollouts, list) and rollouts:
                    break
            if isinstance(rollouts, list) and rollouts:
                break

        if not isinstance(rollouts, list) or not rollouts:
            self._bench_cache[cache_key] = empty
            return empty

        try:
            sec = _khtm.aggregate_rollout_secondary_metrics(
                rollouts,
                self.centroids(direction),
                self.transition_counts(direction),
                eval_horizon=self.eval_horizon,
            )
        except Exception as exc:
            print(f"  [WARN] secondary recompute failed ({folder} {direction}): {exc}")
            sec = {}
        out = {k: float(sec.get(k, _nan())) for k in SECONDARY_KEYS}
        self._bench_cache[cache_key] = out
        return out


def lebanon_cache() -> SecondaryMetricCache:
    return SecondaryMetricCache(
        voronoi_paths={k: Path(v) for k, v in _khtm.VORONOI_JSON.items()},
        traj_paths={k: Path(v) for k, v in _khtm.TRAJ_JSON.items()},
        tracks_path=_resolve_tracks_path(),
        prefer_tracks_for_support=True,
    )


def chennai_cache(work_dir: Path, eval_horizon: Optional[int] = None) -> SecondaryMetricCache:
    work_dir = Path(work_dir)
    vor = work_dir / "voronoi_cells" / "voronoi_direction_A.json"
    traj = work_dir / "cell_trajectories" / "trajectories_direction_A.json"
    tracks = work_dir / "tracks_with_cells.csv"
    return SecondaryMetricCache(
        voronoi_paths={"A": vor, "B": vor},
        traj_paths={"A": traj, "B": traj},
        tracks_path=tracks if tracks.is_file() else None,
        prefer_tracks_for_support=True,
        eval_horizon=eval_horizon,
    )
