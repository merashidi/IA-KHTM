from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread
import pandas as pd
from scipy.spatial import Voronoi
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

"""
BEV trajectory → DBSCAN → Voronoi pipeline.

Primary schema (e.g. Final_Lebanon_Data.csv): merged multi-run table with positions in
meters (xloc_kf, yloc_kf), time in seconds (time), direction via lane_kf (1=A, 2=B),
optional run_id, and track id (id).

Reference PNGs: use mask_extent_* or mask_world_top_left_xy_* + mask_meters_per_pixel_xy_*
when the image is not already in the same metre frame as the trajectories (see IngestionConfig).
"""


# ============================================================
# Configuration
# ============================================================

@dataclass
class IngestionConfig:
    root_dir: str

    # File extensions to search
    allowed_extensions: Tuple[str, ...] = (".csv", ".txt")

    # If set, only load files whose stem (name without extension) exactly matches one of these.
    # Leave as None to load all files with allowed_extensions.
    include_filenames: Optional[Tuple[str, ...]] = None

    # Preferred BEV coordinate columns (units: meters)
    x_candidates: Tuple[str, ...] = ("xloc_kf", "x_center", "x", "X", "pos_x", "easting")
    y_candidates: Tuple[str, ...] = ("yloc_kf", "y_center", "y", "Y", "pos_y", "northing")

    # Track / time column
    # When time_is_seconds=True, the chosen column is interpreted as seconds (float).
    # When False, it is frame index (int) and fps applies for temporal subsampling.
    track_id_candidates: Tuple[str, ...] = ("id", "object_ID", "track_id", "vehicle_id", "object_id")
    frame_candidates: Tuple[str, ...] = (
        "time", "t", "timestamp", "time_s", "time_sec",       # seconds-based (new)
        "frame_ID", "frame_id", "frame", "timestep", "time_index",  # frame-based (legacy)
    )

    # --- Column-based direction splitting (new) ---
    # When True, direction is taken from lane_col (e.g. lane_kf on merged CSVs).
    # When False, direction is inferred from the file path (legacy multi-file layout).
    use_lane_col_for_direction: bool = True
    lane_col_candidates: Tuple[str, ...] = ("lane_kf", "lane", "direction", "dir")
    lane_a_values: Tuple = (1, "1")   # values in lane_col that mean Direction A
    lane_b_values: Tuple = (2, "2")   # values in lane_col that mean Direction B

    # Run/dataset identifier column (replaces multiple files per direction)
    run_id_candidates: Tuple[str, ...] = ("run_id", "run", "dataset_id", "session_id")
    # If set, keep only rows whose run_id column value is in this tuple
    run_id_filter: Optional[Tuple[int, ...]] = (1,)

    # Optional filters
    inside_polygon_col: Optional[str] = "inside_po_bool"   # use if present
    inside_polygon_true_values: Tuple = (True, "TRUE", "True", "true", 1)

    class_col: Optional[str] = "class"
    allowed_classes: Optional[Tuple[int, ...]] = None
    # Example if you want only cars:
    # allowed_classes = (1,)

    # --- Filename-based direction inference (legacy, used when use_lane_col_for_direction=False) ---
    direction_a_patterns: Tuple[str, ...] = (
        "direction_a", "dir_a", "dira", "a_", "_a", "bound_a",
        "eastbound", "eb", "northbound", "nb", "ascending", "upstream"
    )
    direction_b_patterns: Tuple[str, ...] = (
        "direction_b", "dir_b", "dirb", "b_", "_b", "bound_b",
        "westbound", "wb", "southbound", "sb", "descending", "downstream"
    )

    # Manual mapping override (legacy):
    # If a file path contains one of these keys, it is assigned directly.
    manual_direction_map: Optional[Dict[str, str]] = None

    # Plot sampling
    plot_max_points: int = 50000
    random_seed: int = 42

    # Plot export (high quality – save when you close the window to match what you see)
    plot_save_dir: Optional[str] = None  # if set, save plots to this directory
    plot_dpi: int = 300  # DPI for saved images (higher = sharper file)
    plot_format: str = "png"  # "png", "pdf", or "svg"
    plot_figsize: Tuple[float, float] = (10.0, 10.0)  # figure size in inches (window and saved file)

    # Optional background image per direction; set path to None to disable.
    mask_image_dir_A: Optional[str] = None
    mask_image_dir_B: Optional[str] = None
    # Small shift of the *registered* mask in the same units as xloc_kf/yloc_kf (meters).
    # Not for converting pixels→meters (use mask_extent_* or pixel registration below).
    mask_offset_x_A: float = -10
    mask_offset_y_A: float = -20
    mask_offset_x_B: float = 0.0
    mask_offset_y_B: float = -10
    # If set, the PNG is drawn to this world rectangle (xmin, xmax, ymin, ymax) in meters — same frame as trajectories.
    # Use when the raster was exported in pixel indices but you know the real-world corners (e.g. from GIS / BEV calibration).
    mask_extent_A: Optional[Tuple[float, float, float, float]] = None
    mask_extent_B: Optional[Tuple[float, float, float, float]] = None
    # Alternative: register the PNG pixel grid to meters. With origin="upper", (x,y) is the world position of the
    # top-left pixel; meters_per_pixel is (Δx per column to the right, Δy magnitude per row downward; world y decreases per row).
    mask_world_top_left_xy_A: Optional[Tuple[float, float]] = None
    mask_meters_per_pixel_xy_A: Optional[Tuple[float, float]] = None
    mask_world_top_left_xy_B: Optional[Tuple[float, float]] = None
    mask_meters_per_pixel_xy_B: Optional[Tuple[float, float]] = None

    # Subsampling before DBSCAN: choose one of "temporal" or "grid" (mutually exclusive)
    # "temporal": keep N samples per second per trajectory
    #   - frame-based data: keep frames 0, fps//samples_per_second, 2*(fps//samples_per_second), ...
    #   - seconds-based data: bin time into 1/samples_per_second intervals, keep one per bin per track
    # "grid": use grid-based density-preserving downsampling (works for both unit types)
    subsample_mode: str = "grid"  # "temporal" | "grid"
    fps: int = 30  # frames per second in the dataset (used for frame-based temporal mode only)
    frames_per_second: int = 1  # samples to keep per second (temporal mode)
    time_is_seconds: bool = True  # True = time column is seconds (float); False = frame index (int)


# ============================================================
# Data classes
# ============================================================

@dataclass
class TrajectoryFile:
    path: Path
    direction: str          # "A", "B", or "column" (when direction comes from lane_col)
    df: pd.DataFrame
    x_col: str
    y_col: str
    track_col: str
    frame_col: str  # time or frame column name (seconds if time_is_seconds=True on ingest)
    lane_col: Optional[str] = None    # column name for direction (e.g. "lane_kf"), or None
    run_id_col: Optional[str] = None  # column name for run/dataset ID, or None


@dataclass
class DirectionData:
    direction: str
    files: List[TrajectoryFile]
    points: np.ndarray
    n_trajectories: int
    n_points: int
    min_x: float
    max_x: float
    min_y: float
    max_y: float


# ============================================================
# Utility functions
# ============================================================

def normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def extent_from_points(points: np.ndarray, pad_ratio: float = 0.02) -> Optional[Tuple[float, float, float, float]]:
    """Return (xmin, xmax, ymin, ymax) with a small padding."""
    if points is None or points.size == 0:
        return None
    xmin = float(points[:, 0].min())
    xmax = float(points[:, 0].max())
    ymin = float(points[:, 1].min())
    ymax = float(points[:, 1].max())
    pad = pad_ratio * max(xmax - xmin, ymax - ymin)
    return (xmin - pad, xmax + pad, ymin - pad, ymax + pad)


def mask_imshow_extent(
    img: np.ndarray,
    points_xmin: float,
    points_xmax: float,
    points_ymin: float,
    points_ymax: float,
    extent_xyxy: Optional[Tuple[float, float, float, float]],
    top_left_xy: Optional[Tuple[float, float]],
    meters_per_pixel_xy: Optional[Tuple[float, float]],
    offset_x: float,
    offset_y: float,
) -> Tuple[float, float, float, float]:
    """
    Matplotlib imshow extent as (left, right, bottom, top) in the same world units as trajectories.

    Priority:
      1) extent_xyxy = (xmin, xmax, ymin, ymax) — full image maps to this rectangle (+ offset).
      2) top_left_xy + meters_per_pixel_xy — top-left pixel at (x,y); each column +sx m; each row down −sy m (y up).
      3) Else stretch the image to the point-cloud axis-aligned bounds (+ offset).
    """
    ox, oy = offset_x, offset_y
    if extent_xyxy is not None:
        xm0, xm1, ym0, ym1 = extent_xyxy
        return (xm0 + ox, xm1 + ox, ym0 + oy, ym1 + oy)
    if top_left_xy is not None and meters_per_pixel_xy is not None:
        h, w = int(img.shape[0]), int(img.shape[1])
        ax0, ay0 = top_left_xy
        sx, sy = meters_per_pixel_xy
        left = ax0 + ox
        right = ax0 + float(w) * sx + ox
        bottom = ay0 - float(h) * sy + oy
        top = ay0 + oy
        return (left, right, bottom, top)
    return (
        points_xmin + ox,
        points_xmax + ox,
        points_ymin + oy,
        points_ymax + oy,
    )


def find_first_existing_column(df: pd.DataFrame, candidates: Tuple[str, ...], required: bool = True) -> Optional[str]:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    if required:
        raise ValueError(f"None of the candidate columns were found: {candidates}. Available columns: {list(df.columns)}")
    return None


def infer_direction(path: Path, cfg: IngestionConfig) -> str:
    path_norm = normalize_text(str(path))

    # 1) Manual override
    if cfg.manual_direction_map:
        for key, val in cfg.manual_direction_map.items():
            if normalize_text(key) in path_norm:
                if val not in {"A", "B"}:
                    raise ValueError(f"manual_direction_map value must be 'A' or 'B', got {val}")
                return val

    # 2) Pattern inference
    a_hits = sum(1 for pat in cfg.direction_a_patterns if normalize_text(pat) in path_norm)
    b_hits = sum(1 for pat in cfg.direction_b_patterns if normalize_text(pat) in path_norm)

    if a_hits > b_hits and a_hits > 0:
        return "A"
    if b_hits > a_hits and b_hits > 0:
        return "B"

    raise ValueError(
        f"Could not infer direction for file:\n  {path}\n"
        f"Please set manual_direction_map in the config."
    )


def read_table_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix == ".txt":
        # Try common delimiters
        for sep in [",", "\t", r"\s+"]:
            try:
                df = pd.read_csv(path, sep=sep, engine="python")
                if df.shape[1] >= 4:
                    return df
            except Exception:
                continue
        raise ValueError(f"Could not parse text file: {path}")

    raise ValueError(f"Unsupported file type: {path}")


def validate_and_standardize(
    df: pd.DataFrame, cfg: IngestionConfig
) -> Tuple[pd.DataFrame, str, str, str, str, Optional[str], Optional[str]]:
    """Returns (df, x_col, y_col, track_col, frame_col, lane_col, run_id_col)."""
    x_col = find_first_existing_column(df, cfg.x_candidates, required=True)
    y_col = find_first_existing_column(df, cfg.y_candidates, required=True)
    track_col = find_first_existing_column(df, cfg.track_id_candidates, required=True)
    frame_col = find_first_existing_column(df, cfg.frame_candidates, required=True)

    # Optional: lane/direction column and run_id column
    lane_col = find_first_existing_column(df, cfg.lane_col_candidates, required=False)
    run_id_col = find_first_existing_column(df, cfg.run_id_candidates, required=False)

    work = df.copy()

    # Optional filter: run_id whitelist
    if run_id_col is not None and cfg.run_id_filter is not None:
        work = work[work[run_id_col].isin(cfg.run_id_filter)]

    # Optional filter: inside polygon / inside road area
    if cfg.inside_polygon_col and cfg.inside_polygon_col in work.columns:
        work = work[work[cfg.inside_polygon_col].isin(cfg.inside_polygon_true_values)]

    # Optional filter: allowed classes
    if cfg.class_col and cfg.allowed_classes is not None and cfg.class_col in work.columns:
        work = work[work[cfg.class_col].isin(cfg.allowed_classes)]

    # Keep only essential columns
    keep_cols = [track_col, frame_col, x_col, y_col]
    if lane_col is not None:
        keep_cols.append(lane_col)
    if run_id_col is not None:
        keep_cols.append(run_id_col)
    if cfg.class_col and cfg.class_col in work.columns:
        keep_cols.append(cfg.class_col)
    if cfg.inside_polygon_col and cfg.inside_polygon_col in work.columns:
        keep_cols.append(cfg.inside_polygon_col)

    work = work[keep_cols].copy()

    # Numeric coercion
    for c in [track_col, frame_col, x_col, y_col]:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    work = work.dropna(subset=[track_col, frame_col, x_col, y_col])

    # Sort time order within each trajectory
    work = work.sort_values([track_col, frame_col]).reset_index(drop=True)

    return work, x_col, y_col, track_col, frame_col, lane_col, run_id_col


def discover_files(
    root_dir: str,
    allowed_extensions: Tuple[str, ...],
    include_filenames: Optional[Tuple[str, ...]] = None,
) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root}")

    files = []
    for ext in allowed_extensions:
        files.extend(root.rglob(f"*{ext}"))

    files = [f for f in files if f.is_file()]

    if include_filenames is not None:
        files = [f for f in files if f.stem in include_filenames]

    if not files:
        raise FileNotFoundError(f"No files found in {root} with extensions {allowed_extensions}")

    return sorted(files)


# ============================================================
# Core ingestion pipeline
# ============================================================

class BEVTrajectoryIngestor:
    def __init__(self, cfg: IngestionConfig):
        self.cfg = cfg

    def load_files(self) -> List[TrajectoryFile]:
        paths = discover_files(self.cfg.root_dir, self.cfg.allowed_extensions, self.cfg.include_filenames)
        traj_files: List[TrajectoryFile] = []

        for path in paths:
            try:
                raw_df = read_table_file(path)
                clean_df, x_col, y_col, track_col, frame_col, lane_col, run_id_col = \
                    validate_and_standardize(raw_df, self.cfg)

                if clean_df.empty:
                    print(f"[WARN] Empty after filtering: {path}")
                    continue

                # Determine direction source
                if self.cfg.use_lane_col_for_direction and lane_col is not None:
                    direction = "column"  # direction will be split row-wise in build_direction_data
                    info = f"direction=column({lane_col})"
                else:
                    direction = infer_direction(path, self.cfg)
                    info = f"direction={direction}"

                if run_id_col:
                    n_runs = int(clean_df[run_id_col].nunique())
                    run_info = f" | {run_id_col} (runs={n_runs})"
                else:
                    run_info = ""
                traj_files.append(
                    TrajectoryFile(
                        path=path,
                        direction=direction,
                        df=clean_df,
                        x_col=x_col,
                        y_col=y_col,
                        track_col=track_col,
                        frame_col=frame_col,
                        lane_col=lane_col,
                        run_id_col=run_id_col,
                    )
                )
                print(f"[OK] Loaded {path.name} | {info}{run_info} | rows={len(clean_df)}")

            except Exception as e:
                print(f"[SKIP] {path} -> {e}")

        if not traj_files:
            raise RuntimeError("No valid trajectory files were loaded.")

        return traj_files

    @staticmethod
    def count_unique_trajectories(files: List[TrajectoryFile]) -> int:
        total = 0
        for tf in files:
            total += tf.df[tf.track_col].nunique()
        return total

    @staticmethod
    def aggregate_points(files: List[TrajectoryFile]) -> np.ndarray:
        arrays = []
        for tf in files:
            arr = tf.df[[tf.x_col, tf.y_col]].to_numpy(dtype=float)
            if arr.size > 0:
                arrays.append(arr)

        if not arrays:
            return np.empty((0, 2), dtype=float)

        return np.vstack(arrays)

    def build_direction_data(self, traj_files: List[TrajectoryFile]) -> Dict[str, DirectionData]:
        out = {}

        for direction in ["A", "B"]:
            lane_vals = self.cfg.lane_a_values if direction == "A" else self.cfg.lane_b_values

            arrays: List[np.ndarray] = []
            n_trajectories = 0
            files_for_dir: List[TrajectoryFile] = []

            for tf in traj_files:
                if tf.direction == "column" and tf.lane_col is not None:
                    # New: split rows by lane_col value
                    mask = tf.df[tf.lane_col].isin(lane_vals)
                    sub = tf.df.loc[mask]
                    if len(sub) == 0:
                        continue
                    arr = sub[[tf.x_col, tf.y_col]].to_numpy(dtype=float)
                    arrays.append(arr)
                    n_trajectories += int(sub[tf.track_col].nunique())
                    files_for_dir.append(tf)
                else:
                    # Legacy: direction assigned per file
                    if tf.direction != direction:
                        continue
                    arr = tf.df[[tf.x_col, tf.y_col]].to_numpy(dtype=float)
                    if arr.size > 0:
                        arrays.append(arr)
                        n_trajectories += int(tf.df[tf.track_col].nunique())
                        files_for_dir.append(tf)

            points = np.vstack(arrays) if arrays else np.empty((0, 2), dtype=float)

            if points.size == 0:
                out[direction] = DirectionData(
                    direction=direction,
                    files=files_for_dir,
                    points=np.empty((0, 2), dtype=float),
                    n_trajectories=0,
                    n_points=0,
                    min_x=np.nan,
                    max_x=np.nan,
                    min_y=np.nan,
                    max_y=np.nan,
                )
                continue

            out[direction] = DirectionData(
                direction=direction,
                files=files_for_dir,
                points=points,
                n_trajectories=n_trajectories,
                n_points=len(points),
                min_x=float(points[:, 0].min()),
                max_x=float(points[:, 0].max()),
                min_y=float(points[:, 1].min()),
                max_y=float(points[:, 1].max()),
            )

        return out


# ============================================================
# Visualization + reporting
# ============================================================

def print_direction_summary(dd: DirectionData) -> None:
    print("\n" + "=" * 60)
    print(f"Direction {dd.direction}")
    print("=" * 60)
    print(f"Files loaded       : {len(dd.files)}")
    for tf in dd.files:
        print(f"  - {tf.path}")
    print(f"Trajectories       : {dd.n_trajectories}")
    print(f"Total points       : {dd.n_points}")
    print(f"x range            : [{dd.min_x:.3f}, {dd.max_x:.3f}]")
    print(f"y range            : [{dd.min_y:.3f}, {dd.max_y:.3f}]")
    print(f"points array shape : {dd.points.shape}")


def plot_points(
    points: np.ndarray,
    title: str,
    max_points: int = 50000,
    seed: int = 42,
    save_path: Optional[Path] = None,
    dpi: int = 300,
    fmt: str = "png",
    figsize: Tuple[float, float] = (10.0, 10.0),
    bg_image_path: Optional[str] = None,
    mask_offset_x: float = 0.0,
    mask_offset_y: float = 0.0,
    mask_extent: Optional[Tuple[float, float, float, float]] = None,
    mask_world_top_left_xy: Optional[Tuple[float, float]] = None,
    mask_meters_per_pixel_xy: Optional[Tuple[float, float]] = None,
) -> None:
    if points.size == 0:
        print(f"[WARN] No points to plot for {title}")
        return

    rng = np.random.default_rng(seed)
    if len(points) > max_points:
        idx = rng.choice(len(points), size=max_points, replace=False)
        pts = points[idx]
    else:
        pts = points

    # Always compute data range (needed for image extent AND axis limits)
    xmin, xmax = float(points[:, 0].min()), float(points[:, 0].max())
    ymin, ymax = float(points[:, 1].min()), float(points[:, 1].max())

    fig, ax = plt.subplots(figsize=figsize)

    raster_extent: Optional[Tuple[float, float, float, float]] = None
    if bg_image_path is not None:
        path = Path(bg_image_path)
        if path.exists():
            img = imread(path)
            raster_extent = mask_imshow_extent(
                img,
                xmin,
                xmax,
                ymin,
                ymax,
                mask_extent,
                mask_world_top_left_xy,
                mask_meters_per_pixel_xy,
                mask_offset_x,
                mask_offset_y,
            )
            ax.imshow(img, extent=raster_extent, origin="upper", zorder=0, alpha=0.6)
        else:
            print(f"[WARN] Background image not found: {path}")

    ax.scatter(pts[:, 0], pts[:, 1], s=1, alpha=0.35, zorder=2)
    if raster_extent is not None:
        ix0, ix1, iy0, iy1 = raster_extent
        ax.set_xlim(min(xmin, ix0), max(xmax, ix1))
        ax.set_ylim(min(ymin, iy0), max(ymax, iy1))
    else:
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
    ax.set_title(title)
    ax.set_xlabel("x (BEV)")
    ax.set_ylabel("y (BEV)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()

    if save_path is not None:
        def _on_close(event):
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight", format=fmt)
            print(f"[SAVED] {save_path}")

        fig.canvas.mpl_connect("close_event", _on_close)
    plt.show()


def plot_both_directions(
    dirA: np.ndarray,
    dirB: np.ndarray,
    max_points: int = 50000,
    seed: int = 42,
    save_path: Optional[Path] = None,
    dpi: int = 300,
    fmt: str = "png",
) -> None:
    rng = np.random.default_rng(seed)

    def sample_points(points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return points
        if len(points) > max_points:
            idx = rng.choice(len(points), size=max_points, replace=False)
            return points[idx]
        return points

    A = sample_points(dirA)
    B = sample_points(dirB)

    plt.figure(figsize=(9, 8))
    if A.size > 0:
        plt.scatter(A[:, 0], A[:, 1], s=1, alpha=0.35, label="Direction A")
    if B.size > 0:
        plt.scatter(B[:, 0], B[:, 1], s=1, alpha=0.35, label="Direction B")

    plt.title("BEV points by direction")
    plt.xlabel("x (BEV)")
    plt.ylabel("y (BEV)")
    plt.axis("equal")
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight", format=fmt)
        print(f"[SAVED] {save_path}")
    plt.show()


# ============================================================
# Public pipeline function
# ============================================================

def prepare_points_for_dbscan(cfg: IngestionConfig) -> Tuple[np.ndarray, np.ndarray, Dict[str, DirectionData]]:
    ingestor = BEVTrajectoryIngestor(cfg)
    traj_files = ingestor.load_files()
    direction_data = ingestor.build_direction_data(traj_files)

    dirA = direction_data["A"]
    dirB = direction_data["B"]

    print_direction_summary(dirA)
    print_direction_summary(dirB)

    # For DBSCAN: use full points, or temporally subsampled (mutually exclusive with grid downsampling)
    if getattr(cfg, "subsample_mode", "grid") == "temporal":
        fps = getattr(cfg, "fps", 30)
        frames_per_second = getattr(cfg, "frames_per_second", 1)
        time_is_seconds = getattr(cfg, "time_is_seconds", False)
        traj_filtered = temporal_subsample_traj_files(traj_files, fps, frames_per_second, time_is_seconds)
        direction_data_for_dbscan = ingestor.build_direction_data(traj_filtered)
        points_dirA = direction_data_for_dbscan["A"].points.astype(np.float64)
        points_dirB = direction_data_for_dbscan["B"].points.astype(np.float64)
        mode_str = f"seconds-based (bin={1/frames_per_second:.2f}s)" if time_is_seconds else f"frame-based (fps={fps})"
        print(f"\n[TEMPORAL] {mode_str}, {frames_per_second} sample(s)/s. Points for DBSCAN: A={len(points_dirA):,}, B={len(points_dirB):,}")
    else:
        points_dirA = dirA.points.astype(np.float64)
        points_dirB = dirB.points.astype(np.float64)

    save_dir = Path(cfg.plot_save_dir) if cfg.plot_save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    dpi = cfg.plot_dpi
    fmt = cfg.plot_format
    figsize = cfg.plot_figsize

    # ---- Direction A and B: BEV point plots ----
    plot_points(
        dirA.points,
        "Direction A - extracted BEV points (no mask)",
        cfg.plot_max_points,
        cfg.random_seed,
        save_path=save_dir / ("direction_A_points_no_mask." + fmt) if save_dir else None,
        dpi=dpi,
        fmt=fmt,
        figsize=figsize,
        bg_image_path=None,
    )
    plot_points(
        dirA.points,
        "Direction A - extracted BEV points",
        cfg.plot_max_points,
        cfg.random_seed,
        save_path=save_dir / ("direction_A_points_mask." + fmt) if save_dir else None,
        dpi=dpi,
        fmt=fmt,
        figsize=figsize,
        bg_image_path=getattr(cfg, "mask_image_dir_A", None),
        mask_offset_x=getattr(cfg, "mask_offset_x_A", 0.0),
        mask_offset_y=getattr(cfg, "mask_offset_y_A", 0.0),
        mask_extent=getattr(cfg, "mask_extent_A", None),
        mask_world_top_left_xy=getattr(cfg, "mask_world_top_left_xy_A", None),
        mask_meters_per_pixel_xy=getattr(cfg, "mask_meters_per_pixel_xy_A", None),
    )
    plot_points(
        dirB.points,
        "Direction B - extracted BEV points (no mask)",
        cfg.plot_max_points,
        cfg.random_seed,
        save_path=save_dir / ("direction_B_points_no_mask." + fmt) if save_dir else None,
        dpi=dpi,
        fmt=fmt,
        figsize=figsize,
        bg_image_path=None,
    )
    plot_points(
        dirB.points,
        "Direction B - extracted BEV points",
        cfg.plot_max_points,
        cfg.random_seed,
        save_path=save_dir / ("direction_B_points_mask." + fmt) if save_dir else None,
        dpi=dpi,
        fmt=fmt,
        figsize=figsize,
        bg_image_path=getattr(cfg, "mask_image_dir_B", None),
        mask_offset_x=getattr(cfg, "mask_offset_x_B", 0.0),
        mask_offset_y=getattr(cfg, "mask_offset_y_B", 0.0),
        mask_extent=getattr(cfg, "mask_extent_B", None),
        mask_world_top_left_xy=getattr(cfg, "mask_world_top_left_xy_B", None),
        mask_meters_per_pixel_xy=getattr(cfg, "mask_meters_per_pixel_xy_B", None),
    )

    return points_dirA, points_dirB, direction_data


# ============================================================
# Step D: DBSCAN -> centroids -> Voronoi -> plot on BEV mask/map
# ============================================================


@dataclass
class DBSCANResult:
    direction: str
    eps: float
    min_samples: int
    labels: np.ndarray                 # label per input point
    n_clusters: int                    # excluding noise (-1)
    n_noise: int
    centroids: np.ndarray              # (K,2) float array
    centroid_cluster_sizes: np.ndarray  # (K,) int


def debug_density(
    points: np.ndarray,
    eps: float,
    sample_n: int = 20_000,
    seed: int = 42,
) -> None:
    """Print neighbor-count stats in eps-radius for tuning DBSCAN (eps, min_samples)."""
    if len(points) == 0:
        return
    rng = np.random.default_rng(seed)
    n = min(sample_n, len(points))
    idx = rng.choice(len(points), size=n, replace=False)
    P = points[idx]

    nn = NearestNeighbors(radius=eps, algorithm="kd_tree")
    nn.fit(P)
    neigh = nn.radius_neighbors(P, return_distance=False)
    counts = np.array([len(x) for x in neigh])

    print(f"      [DENSITY] eps={eps} | neighbor count stats on {len(P):,} pts")
    print(
        "        min:", counts.min(),
        "median:", int(np.median(counts)),
        "p90:", int(np.percentile(counts, 90)),
        "p99:", int(np.percentile(counts, 99)),
        "max:", counts.max(),
    )
    if counts.max() < 50:
        print("        (Hint: if max is small, min_samples may be too high; try lower min_samples or larger eps.)")


def temporal_subsample_traj_files(
    traj_files: List[TrajectoryFile],
    fps: int,
    frames_per_second: int,
    time_is_seconds: bool = False,
) -> List[TrajectoryFile]:
    """
    Keep N samples per second from each trajectory.

    Frame-based (time_is_seconds=False):
        period = fps // frames_per_second; keep rows where frame % period == 0.
        E.g. fps=30, frames_per_second=1 -> keep frames 0, 30, 60, ...

    Seconds-based (time_is_seconds=True):
        bin_width = 1.0 / frames_per_second seconds; keep the first row per
        (track_id, bin) so dense data is thinned to at most frames_per_second
        samples/second per trajectory.
        E.g. frames_per_second=1 -> one sample per second per vehicle.
    """
    if frames_per_second <= 0:
        raise ValueError(f"frames_per_second must be >= 1, got {frames_per_second}")
    if not time_is_seconds and frames_per_second > fps:
        raise ValueError(f"frames_per_second must be <= fps={fps}, got {frames_per_second}")

    out: List[TrajectoryFile] = []
    for tf in traj_files:
        df = tf.df.copy()

        if time_is_seconds:
            # Bin continuous time into intervals of width 1/frames_per_second seconds
            bin_width = 1.0 / frames_per_second
            df["_time_bin"] = (df[tf.frame_col] / bin_width).astype(np.int64)
            # Keep first occurrence per (track_id, time_bin)
            df_filtered = (
                df.sort_values([tf.track_col, tf.frame_col])
                .drop_duplicates(subset=[tf.track_col, "_time_bin"], keep="first")
                .drop(columns=["_time_bin"])
                .reset_index(drop=True)
            )
        else:
            period = fps // frames_per_second
            frame_vals = df[tf.frame_col].astype(int)
            df_filtered = df.loc[(frame_vals % period) == 0].reset_index(drop=True)

        out.append(
            TrajectoryFile(
                path=tf.path,
                direction=tf.direction,
                df=df_filtered,
                x_col=tf.x_col,
                y_col=tf.y_col,
                track_col=tf.track_col,
                frame_col=tf.frame_col,
                lane_col=tf.lane_col,
                run_id_col=tf.run_id_col,
            )
        )
    return out


def grid_downsample(
    points: np.ndarray,
    cell: float = 50.0,
    max_per_cell: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """Downsample by grid cells to preserve local density (keeps dense areas, caps per cell)."""
    if len(points) == 0:
        return points
    rng = np.random.default_rng(seed)
    gx = np.floor(points[:, 0] / cell).astype(np.int64)
    gy = np.floor(points[:, 1] / cell).astype(np.int64)
    key = (gx << 32) | (gy & 0xFFFFFFFF)

    out_idx = []
    for k in np.unique(key):
        idx = np.where(key == k)[0]
        if len(idx) > max_per_cell:
            idx = rng.choice(idx, size=max_per_cell, replace=False)
        out_idx.append(idx)
    out_idx = np.concatenate(out_idx)
    return points[out_idx]


def run_dbscan_and_centroids(
    points: np.ndarray,
    direction: str,
    eps: float,
    min_samples: int,
    max_points: Optional[int] = 80_000,
    subsample_seed: int = 42,
    use_grid_downsample: bool = True,
    downsample_cell: float = 50.0,
    downsample_max_per_cell: int = 50,
    use_grid_centroids_only: bool = False,
) -> DBSCANResult:
    """
    Either run DBSCAN and take cluster centroids as Voronoi sites, or (when
    use_grid_centroids_only=True) skip DBSCAN and use grid-downsampled points
    directly as sites. eps/min_samples are kept in DBSCANResult for API compatibility.

    Grid path: always applies grid_downsample to the full cloud, then optional
    random cap at max_points (Voronoi with millions of sites is impractical).
    """
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"[{direction}] points must be Nx2, got {points.shape}")

    if len(points) == 0:
        return DBSCANResult(
            direction=direction, eps=eps, min_samples=min_samples,
            labels=np.array([], dtype=int),
            n_clusters=0, n_noise=0,
            centroids=np.empty((0, 2), dtype=float),
            centroid_cluster_sizes=np.array([], dtype=int),
        )

    if use_grid_centroids_only:
        if not use_grid_downsample:
            raise ValueError(
                "use_grid_centroids_only=True requires use_grid_downsample=True"
            )
        work = grid_downsample(
            points,
            cell=downsample_cell,
            max_per_cell=downsample_max_per_cell,
            seed=subsample_seed,
        )
        print(
            f"      [GRID] Downsampled {len(points):,} -> {len(work):,} points "
            f"(cell={downsample_cell}, max_per_cell={downsample_max_per_cell})."
        )
        if max_points is not None and len(work) > max_points:
            rng = np.random.default_rng(subsample_seed + 1)
            idx = rng.choice(len(work), size=max_points, replace=False)
            work = work[idx]
            print(f"      [GRID] Capped to {len(work):,} sites (max_points={max_points}).")
        work = np.asarray(work, dtype=np.float64)
        n_sites = len(work)
        print(f"      [GRID] Using {n_sites:,} grid points as Voronoi sites (no DBSCAN).")
        return DBSCANResult(
            direction=direction,
            eps=eps,
            min_samples=min_samples,
            labels=np.zeros(n_sites, dtype=int),
            n_clusters=n_sites,
            n_noise=0,
            centroids=work,
            centroid_cluster_sizes=np.ones(n_sites, dtype=int),
        )

    work = points
    if max_points is not None and len(points) > max_points:
        if use_grid_downsample:
            work = grid_downsample(
                points,
                cell=downsample_cell,
                max_per_cell=downsample_max_per_cell,
                seed=subsample_seed,
            )
            print(f"      [DBSCAN] Grid downsampled {len(points):,} -> {len(work):,} points (cell={downsample_cell}, max_per_cell={downsample_max_per_cell}).")
        if len(work) > max_points:
            rng = np.random.default_rng(subsample_seed + 1)
            idx = rng.choice(len(work), size=max_points, replace=False)
            work = work[idx]
            print(f"      [DBSCAN] Capped to {len(work):,} points to avoid memory issues.")

    n_pts = len(work)
    print(f"      [DBSCAN] Direction {direction}: clustering {n_pts:,} points (eps={eps}, min_samples={min_samples})...")

    debug_density(work, eps, sample_n=min(20_000, n_pts), seed=subsample_seed)

    t0 = time.perf_counter()
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(work)

    elapsed = time.perf_counter() - t0
    print(f"      [DBSCAN] Done in {elapsed:.1f} s. Computing centroids...")

    # Compute centroids for clusters (exclude noise = -1)
    unique = np.unique(labels)
    unique = unique[unique != -1]

    centroids = []
    sizes = []
    for lab in unique:
        pts = work[labels == lab]
        centroids.append(pts.mean(axis=0))
        sizes.append(len(pts))

    centroids = np.array(centroids, dtype=float) if centroids else np.empty((0, 2), dtype=float)
    sizes = np.array(sizes, dtype=int) if sizes else np.array([], dtype=int)

    print(f"      [DBSCAN] Centroids done: {len(unique)} clusters.")

    n_noise = int(np.sum(labels == -1))
    return DBSCANResult(
        direction=direction,
        eps=eps,
        min_samples=min_samples,
        labels=labels,
        n_clusters=len(unique),
        n_noise=n_noise,
        centroids=centroids,
        centroid_cluster_sizes=sizes,
    )


def voronoi_finite_polygons_2d(vor: Voronoi, radius: Optional[float] = None):
    """
    Reconstruct infinite Voronoi regions into finite regions.
    Returns (regions, vertices) where regions is list of indices into vertices.
    """
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        # np.ptp: NumPy 2 removed ndarray.ptp(); axis=0 → max(x-range, y-range) for finite Voronoi
        radius = float(np.ptp(vor.points, axis=0).max() * 2)

    # Map ridge vertices to ridges
    all_ridges: Dict[int, List[Tuple[int, int, int]]] = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    # Reconstruct each region
    for p1, region_idx in enumerate(vor.point_region):
        vertices = vor.regions[region_idx]
        if all(v >= 0 for v in vertices):
            new_regions.append(vertices)
            continue

        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v1 >= 0 and v2 >= 0:
                continue
            t = vor.points[p2] - vor.points[p1]
            t = t / np.linalg.norm(t)
            n = np.array([-t[1], t[0]])

            midpoint = (vor.points[p1] + vor.points[p2]) / 2
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v1 if v1 >= 0 else v2] + direction * radius

            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)

        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = [v for _, v in sorted(zip(angles, new_region))]

        new_regions.append(new_region)

    return new_regions, np.asarray(new_vertices)


def clip_polygon_to_bbox(poly: np.ndarray, bbox: Tuple[float, float, float, float]) -> np.ndarray:
    """
    poly: (N,2)
    bbox: (xmin, xmax, ymin, ymax)
    returns clipped polygon (M,2) possibly empty
    """
    xmin, xmax, ymin, ymax = bbox

    def clip_edge(points, inside_fn, intersect_fn):
        if len(points) == 0:
            return points
        out = []
        prev = points[-1]
        prev_in = inside_fn(prev)
        for curr in points:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    out.append(intersect_fn(prev, curr))
                out.append(curr)
            elif prev_in:
                out.append(intersect_fn(prev, curr))
            prev, prev_in = curr, curr_in
        return np.array(out, dtype=float)

    def intersect(p1, p2, x=None, y=None):
        dx, dy = (p2 - p1)
        if x is not None:
            if abs(dx) < 1e-12:
                return p1
            t = (x - p1[0]) / dx
            return p1 + t * (p2 - p1)
        if y is not None:
            if abs(dy) < 1e-12:
                return p1
            t = (y - p1[1]) / dy
            return p1 + t * (p2 - p1)
        return p1

    p = np.array(poly, dtype=float)

    p = clip_edge(p, lambda pt: pt[0] >= xmin, lambda a, b: intersect(a, b, x=xmin))
    p = clip_edge(p, lambda pt: pt[0] <= xmax, lambda a, b: intersect(a, b, x=xmax))
    p = clip_edge(p, lambda pt: pt[1] >= ymin, lambda a, b: intersect(a, b, y=ymin))
    p = clip_edge(p, lambda pt: pt[1] <= ymax, lambda a, b: intersect(a, b, y=ymax))

    if p.size == 0:
        return np.empty((0, 2), dtype=float)
    return p


def compute_voronoi_polygons(
    centroids: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Compute Voronoi diagram from centroids and clip each region to bbox.
    Returns (polygon list, centroids_aligned) with len(polygons) == len(centroids_aligned)
    (only sites whose clipped region has >= 3 vertices are kept).
    """
    if centroids.shape[0] < 2:
        return [], np.empty((0, 2), dtype=float)
    vor = Voronoi(centroids)
    regions, vertices = voronoi_finite_polygons_2d(vor, radius=None)
    polygons: List[np.ndarray] = []
    aligned: List[np.ndarray] = []
    for i, region in enumerate(regions):
        poly = vertices[region]
        poly = clip_polygon_to_bbox(poly, bbox)
        if len(poly) >= 3:
            polygons.append(poly)
            aligned.append(centroids[i])
    return polygons, np.asarray(aligned, dtype=float)


def filter_large_polygons(
    polygons: List[np.ndarray],
    centroids: np.ndarray,
    max_area_multiplier: float = 10.0,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove Voronoi cells whose area is much larger than the median cell area.
    These are often fan/spike cells at the road boundary with no nearby neighbors.
    max_area_multiplier: remove cells with area > median * this value.
    """
    if len(polygons) == 0:
        return [], np.empty((0, 2), dtype=float)
    if len(polygons) != len(centroids):
        raise ValueError(
            f"polygons ({len(polygons)}) and centroids ({len(centroids)}) must align"
        )

    areas: List[float] = []
    for poly in polygons:
        if len(poly) >= 3:
            x, y = poly[:, 0], poly[:, 1]
            area = 0.5 * abs(
                np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))
            )
            areas.append(float(area))
        else:
            areas.append(0.0)

    areas_arr = np.array(areas, dtype=float)
    positive = areas_arr[areas_arr > 0]
    if positive.size == 0:
        return polygons, centroids

    median_area = float(np.median(positive))
    if not np.isfinite(median_area) or median_area <= 0:
        return polygons, centroids

    max_area = median_area * max_area_multiplier
    keep = areas_arr <= max_area
    filtered_polygons = [p for p, k in zip(polygons, keep) if k]
    filtered_centroids = centroids[keep]

    n_removed = int(np.sum(~keep))
    print(
        f"      [FILTER] Removed {n_removed} large fan cells "
        f"(median area={median_area:.1f}, threshold={max_area:.1f})"
    )

    return filtered_polygons, filtered_centroids


def export_voronoi_to_npz(
    centroids: np.ndarray,
    polygons: List[np.ndarray],
    direction: str,
    bbox: Tuple[float, float, float, float],
    out_path: Path,
) -> None:
    """
    Save Voronoi result for use in other scripts (NumPy format).
    Load in another script::
        data = np.load(out_path, allow_pickle=True)
        centroids = data['centroids']   # (K, 2)
        polygons = data['polygons']     # (K,) object array of (N_i, 2) arrays
        bbox = tuple(data['bbox'])
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    polygons_arr = np.empty(len(polygons), dtype=object)
    polygons_arr[:] = list(polygons)
    np.savez(
        out_path,
        centroids=centroids,
        polygons=polygons_arr,
        bbox=np.array(bbox, dtype=float),
        direction=direction,
    )
    print(f"[EXPORT] Voronoi data (NPZ): {out_path}")


def export_voronoi_to_json(
    centroids: np.ndarray,
    polygons: List[np.ndarray],
    direction: str,
    bbox: Tuple[float, float, float, float],
    out_path: Path,
) -> None:
    """
    Save Voronoi result for use in other scripts (JSON format, human-readable).
    Load in another script::
        with open(out_path) as f:
            data = json.load(f)
        centroids = np.array(data['centroids'])
        polygons = [np.array(p) for p in data['polygons']]
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "direction": direction,
        "bbox": list(bbox),
        "centroids": centroids.tolist(),
        "polygons": [p.tolist() for p in polygons],
        "n_cells": len(polygons),
    }
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[EXPORT] Voronoi data (JSON): {out_path}")


def _draw_bev_raster(
    ax,
    img: np.ndarray,
    extent: Tuple[float, float, float, float],
    alpha: float = 0.6,
) -> None:
    """Draw mask/satellite raster; extent is (left, right, bottom, top) in world units."""
    ax.imshow(img, extent=extent, origin="upper", zorder=0, alpha=alpha)


def plot_voronoi_on_bev(
    points: np.ndarray,
    centroids: np.ndarray,
    title: str,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    show_points: bool = False,
    point_alpha: float = 0.05,
    centroid_size: float = 25,
    polygon_alpha: float = 0.25,
    save_path: Optional[Path] = None,
    dpi: int = 300,
    fmt: str = "png",
    bg_image_path: Optional[str] = None,
    mask_offset_x: float = 0.0,
    mask_offset_y: float = 0.0,
    mask_extent: Optional[Tuple[float, float, float, float]] = None,
    mask_world_top_left_xy: Optional[Tuple[float, float]] = None,
    mask_meters_per_pixel_xy: Optional[Tuple[float, float]] = None,
    polygons_override: Optional[List[np.ndarray]] = None,
) -> None:
    """bbox: clipping bbox (xmin, xmax, ymin, ymax). If None, uses points range with padding.
    If polygons_override is set, draw these clipped polygons (e.g. after area filter) instead
    of recomputing Voronoi from centroids."""
    if bbox is None:
        xmin, ymin = np.min(points, axis=0)
        xmax, ymax = np.max(points, axis=0)
        pad = 0.05 * max(xmax - xmin, ymax - ymin)
        bbox = (xmin - pad, xmax + pad, ymin - pad, ymax + pad)

    use_precomputed = polygons_override is not None
    if not use_precomputed and centroids.shape[0] < 2:
        print(f"[WARN] Not enough centroids for Voronoi ({centroids.shape[0]}).")
        return
    if use_precomputed and len(polygons_override) == 0:
        print("[WARN] No polygons to plot (polygons_override is empty); showing map only.")

    regions: Optional[List] = None
    vertices: Optional[np.ndarray] = None
    if not use_precomputed:
        vor = Voronoi(centroids)
        regions, vertices = voronoi_finite_polygons_2d(vor, radius=None)

    plt.figure(figsize=(10, 10))
    ax = plt.gca()

    xmin_pts = float(points[:, 0].min()) if points.size > 0 else bbox[0]
    xmax_pts = float(points[:, 0].max()) if points.size > 0 else bbox[1]
    ymin_pts = float(points[:, 1].min()) if points.size > 0 else bbox[2]
    ymax_pts = float(points[:, 1].max()) if points.size > 0 else bbox[3]

    raster_extent: Optional[Tuple[float, float, float, float]] = None
    if bg_image_path is not None:
        p = Path(bg_image_path)
        if p.exists():
            img = imread(str(p))
            raster_extent = mask_imshow_extent(
                img,
                xmin_pts,
                xmax_pts,
                ymin_pts,
                ymax_pts,
                mask_extent,
                mask_world_top_left_xy,
                mask_meters_per_pixel_xy,
                mask_offset_x,
                mask_offset_y,
            )
            _draw_bev_raster(ax, img, raster_extent)

    if show_points and points.size > 0:
        ax.scatter(points[:, 0], points[:, 1], s=1, alpha=point_alpha, zorder=2)

    if use_precomputed and polygons_override:
        for poly in polygons_override:
            if len(poly) >= 3:
                ax.fill(
                    poly[:, 0],
                    poly[:, 1],
                    alpha=polygon_alpha,
                    edgecolor="k",
                    linewidth=0.8,
                    zorder=3,
                )
    else:
        assert regions is not None and vertices is not None
        for region in regions:
            poly = vertices[region]
            poly = clip_polygon_to_bbox(poly, bbox)
            if len(poly) >= 3:
                ax.fill(poly[:, 0], poly[:, 1], alpha=polygon_alpha, edgecolor="k", linewidth=0.8, zorder=3)

    # Centroids not plotted — cells only
    ax.set_title(title)
    ax.set_xlabel("x (BEV)")
    ax.set_ylabel("y (BEV)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)
    if raster_extent is not None:
        ix0, ix1, iy0, iy1 = raster_extent
        ax.set_xlim(min(bbox[0], ix0), max(bbox[1], ix1))
        ax.set_ylim(min(bbox[2], iy0), max(bbox[3], iy1))
    else:
        ax.set_xlim(bbox[0], bbox[1])
        ax.set_ylim(bbox[2], bbox[3])
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight", format=fmt)
        print(f"[SAVED] {save_path} (dpi={dpi})")
    plt.show()


def stepD_dbscan_voronoi_for_direction(
    points: np.ndarray,
    direction: str,
    eps: float,
    min_samples: int,
    show_points: bool = False,
    max_points_for_dbscan: Optional[int] = 80_000,
    use_grid_downsample: bool = True,
    downsample_cell: float = 50.0,
    downsample_max_per_cell: int = 50,
    save_path: Optional[Path] = None,
    save_path_mask: Optional[Path] = None,
    save_dpi: int = 1200,
    save_fmt: str = "png",
    export_npz_path: Optional[Path] = None,
    export_json_path: Optional[Path] = None,
    bg_image_path: Optional[str] = None,
    mask_offset_x: float = 0.0,
    mask_offset_y: float = 0.0,
    mask_extent: Optional[Tuple[float, float, float, float]] = None,
    mask_world_top_left_xy: Optional[Tuple[float, float]] = None,
    mask_meters_per_pixel_xy: Optional[Tuple[float, float]] = None,
    use_grid_centroids_only: bool = False,
    voronoi_max_area_multiplier: float = 10.0,
) -> DBSCANResult:
    """
    Full D pipeline for one direction.
    max_points_for_dbscan: cap points before DBSCAN / grid sites (None = no limit).
    use_grid_downsample: grid thinning before DBSCAN, or sole site generator if use_grid_centroids_only.
    voronoi_max_area_multiplier: drop clipped Voronoi cells with area > median * this (boundary fans).
    export_npz_path / export_json_path: if set, save Voronoi centroids + polygons.
    """
    res = run_dbscan_and_centroids(
        points, direction, eps, min_samples,
        max_points=max_points_for_dbscan,
        use_grid_downsample=use_grid_downsample,
        downsample_cell=downsample_cell,
        downsample_max_per_cell=downsample_max_per_cell,
        use_grid_centroids_only=use_grid_centroids_only,
    )
    print("\n" + "-" * 60)
    if use_grid_centroids_only:
        print(
            f"Direction {direction} | Voronoi sites = grid points "
            f"(cell={downsample_cell} m, max_per_cell={downsample_max_per_cell})"
        )
    else:
        print(f"Direction {direction} | DBSCAN eps={eps} min_samples={min_samples}")
    print(f"Clusters (no-noise): {res.n_clusters}")
    print(f"Noise points       : {res.n_noise}")
    print(f"Centroids shape    : {res.centroids.shape}")

    bbox = extent_from_points(points, pad_ratio=0.02)
    if bbox is None:
        bbox = (0.0, 1.0, 0.0, 1.0)

    # Drop oversized clipped cells (boundary fans); use surviving sites for plots/export.
    polygons_export, centroids_voronoi = compute_voronoi_polygons(res.centroids, bbox)
    polygons_export, centroids_voronoi = filter_large_polygons(
        polygons_export,
        centroids_voronoi,
        max_area_multiplier=voronoi_max_area_multiplier,
    )

    _vor_title = (
        f"Direction {direction}: Voronoi from grid sites ({downsample_cell:g} m)"
        if use_grid_centroids_only
        else f"Direction {direction}: Voronoi from DBSCAN centroids"
    )
    plot_voronoi_on_bev(
        points=points,
        centroids=centroids_voronoi,
        title=_vor_title,
        bbox=bbox,
        show_points=show_points,
        save_path=save_path,
        dpi=save_dpi,
        fmt=save_fmt,
        polygons_override=polygons_export,
    )

    if bg_image_path is not None:
        plot_voronoi_on_bev(
            points=points,
            centroids=centroids_voronoi,
            title=(
                f"Direction {direction}: Voronoi grid ({downsample_cell:g} m, mask)"
                if use_grid_centroids_only
                else f"Direction {direction}: Voronoi (with mask)"
            ),
            bbox=bbox,
            show_points=show_points,
            save_path=save_path_mask,
            dpi=save_dpi,
            fmt=save_fmt,
            bg_image_path=bg_image_path,
            mask_offset_x=mask_offset_x,
            mask_offset_y=mask_offset_y,
            mask_extent=mask_extent,
            mask_world_top_left_xy=mask_world_top_left_xy,
            mask_meters_per_pixel_xy=mask_meters_per_pixel_xy,
            polygons_override=polygons_export,
        )

    # Export Voronoi data (same filtered polygons + sites as plots)
    if export_npz_path is not None or export_json_path is not None:
        if export_npz_path is not None:
            export_voronoi_to_npz(
                centroids_voronoi, polygons_export, direction, bbox, export_npz_path
            )
        if export_json_path is not None:
            export_voronoi_to_json(
                centroids_voronoi, polygons_export, direction, bbox, export_json_path
            )

    return res


# ============================================================
# Example usage
# ============================================================

if __name__ == "__main__":
    import argparse

    from data_split import (
        DEFAULT_LEBANON_CSV,
        DEFAULT_LEBANON_MANIFEST,
        LEBANON_RUN_IDS,
        ensure_split_manifest,
        extract_bev_points,
        filter_dataframe_run_ids,
        load_split_manifest,
        strict_split_enabled,
    )

    _parser = argparse.ArgumentParser(description="Build Lebanon Voronoi grid (Directions A & B).")
    _parser.add_argument(
        "--legacy-all-data",
        action="store_true",
        help="Build Voronoi from all GPS points (pre-strict protocol).",
    )
    _cli = _parser.parse_args()

    _script_dir = Path(__file__).resolve().parent
    # Final_Lebanon_Data.csv: four source datasets merged; lane_kf ∈ {1,2} → A/B;
    # run_id ∈ {1,2}; xloc_kf/yloc_kf in meters; time in seconds.
    _data_root = _script_dir / "Data"

    _plots_dir = _script_dir / "voronoi_plots" / "voronoi_discretization"
    _results_dir = _script_dir / "voronoi_cells"  # Voronoi export (NPZ, JSON)

    # Subsampling before DBSCAN: "temporal" (≤N samples per second per track) or "grid" (density-preserving)
    SUBSAMPLE_MODE = "grid"   # "temporal" | "grid"
    FRAMES_PER_SECOND = 1     # temporal mode: target samples per second (time binned in seconds)

    _train_only = strict_split_enabled() and not _cli.legacy_all_data

    cfg = IngestionConfig(
        root_dir=str(_data_root),
        include_filenames=("Final_Lebanon_Data",),  # single merged CSV; omit to load all *.csv in Data/
        run_id_filter=LEBANON_RUN_IDS,  # run_id=1 only — matches tracks_with_cells / VDraft
        plot_save_dir=str(_plots_dir),
        plot_dpi=300,
        plot_format="png",
        subsample_mode=SUBSAMPLE_MODE,
        frames_per_second=FRAMES_PER_SECOND,
        mask_image_dir_A=str(_script_dir / "Data" / "Ref_Image_Direction_A.png"),
        mask_image_dir_B=str(_script_dir / "Data" / "Ref_Image_Direction_B.png"),
        # Trajectories are in metres; reference PNGs are often still in pixel/GIS space.
        # Default: stretch each PNG to the point-cloud bbox (good only if image already matches BEV).
        # If the map sits in the wrong place, set either:
        #   mask_extent_A=(xmin, xmax, ymin, ymax)  # metres, corners of the full raster in BEV frame
        # or: mask_world_top_left_xy_A=(x0, y0), mask_meters_per_pixel_xy_A=(sx, sy)
        # Do not use mask_offset_* to convert pixels→metres — offsets are small nudges in metres only.
        # Uncomment to filter by vehicle class:
        # allowed_classes=(1,),
    )

    if _train_only:
        ensure_split_manifest(DEFAULT_LEBANON_CSV, DEFAULT_LEBANON_MANIFEST)
        _manifest = load_split_manifest(DEFAULT_LEBANON_MANIFEST)
        _df = filter_dataframe_run_ids(pd.read_csv(DEFAULT_LEBANON_CSV), LEBANON_RUN_IDS)
        points_dirA = extract_bev_points(
            _df, lane_values=(1,), train_only_manifest=_manifest, run_id_filter=LEBANON_RUN_IDS,
        )
        points_dirB = extract_bev_points(
            _df, lane_values=(2,), train_only_manifest=_manifest, run_id_filter=LEBANON_RUN_IDS,
        )
        print(
            f"\n[STRICT] Voronoi sites from train vehicles only "
            f"(manifest: {DEFAULT_LEBANON_MANIFEST.name}, run_id={list(LEBANON_RUN_IDS)})"
        )
        print(f"  Points for Voronoi: A={len(points_dirA):,}, B={len(points_dirB):,}")
        # BEV plots / direction summaries use the same run_id filter via cfg.run_id_filter
        _, _, direction_data = prepare_points_for_dbscan(cfg)
    else:
        if _cli.legacy_all_data:
            print("\n[WARN] --legacy-all-data: Voronoi uses all GPS points")
        points_dirA, points_dirB, direction_data = prepare_points_for_dbscan(cfg)

    print("\nReturned arrays:")
    print("points_dirA:", points_dirA.shape, points_dirA.dtype)
    print("points_dirB:", points_dirB.shape, points_dirB.dtype)

    # ----------------------------
    # Step D: Voronoi sites (grid or DBSCAN)
    # ----------------------------
    # USE_GRID_CENTROIDS_ONLY: True → skip DBSCAN; each occupied grid cell contributes one site
    # (actual trajectory point). ~(# sites) ≈ road area / cell^2 with max_per_cell=1.
    # False → DBSCAN centroids as sites (eps / min_samples then matter).
    USE_GRID_CENTROIDS_ONLY = True

    # When USE_GRID_CENTROIDS_ONLY is True, eps/min_samples are unused (kept for DBSCANResult API).
    EPS_A = 5.0
    MIN_SAMPLES_A = 2
    EPS_B = 5.0
    MIN_SAMPLES_B = 2

    MAX_POINTS_FOR_DBSCAN = 200_000
    #DOWNSAMPLE_CELL_A = 7   # Direction A
    DOWNSAMPLE_CELL_A = 8   # Direction A  ← sensitivity analysis optimum
    #DOWNSAMPLE_CELL_B = 9   # Direction B
    DOWNSAMPLE_CELL_B = 8   # Direction B  ← sensitivity analysis optimum
    DOWNSAMPLE_MAX_PER_CELL = 1

    _use_grid = SUBSAMPLE_MODE == "grid"
    # Cap Voronoi sites whenever we grid-downsample for Step D or use grid-only sites.
    _max_pts = MAX_POINTS_FOR_DBSCAN if (_use_grid or USE_GRID_CENTROIDS_ONLY) else None
    # Grid-site Voronoi always needs grid downsampling on the full point cloud.
    _step_use_grid_downsample = True if USE_GRID_CENTROIDS_ONLY else _use_grid

    VORONOI_SAVE_DPI = 1200
    VORONOI_SAVE_FMT = "png"
    EXPORT_VORONOI_DATA = True

    resA = stepD_dbscan_voronoi_for_direction(
        points=points_dirA,
        direction="A",
        eps=EPS_A,
        min_samples=MIN_SAMPLES_A,
        show_points=False,
        max_points_for_dbscan=_max_pts,
        use_grid_downsample=_step_use_grid_downsample,
        downsample_cell=DOWNSAMPLE_CELL_A,
        downsample_max_per_cell=DOWNSAMPLE_MAX_PER_CELL,
        use_grid_centroids_only=USE_GRID_CENTROIDS_ONLY,
        save_path=_plots_dir / f"voronoi_direction_A.{VORONOI_SAVE_FMT}",
        save_path_mask=_plots_dir / f"voronoi_direction_A_mask.{VORONOI_SAVE_FMT}",
        save_dpi=VORONOI_SAVE_DPI,
        save_fmt=VORONOI_SAVE_FMT,
        export_npz_path=_results_dir / "voronoi_direction_A.npz" if EXPORT_VORONOI_DATA else None,
        export_json_path=_results_dir / "voronoi_direction_A.json" if EXPORT_VORONOI_DATA else None,
        bg_image_path=cfg.mask_image_dir_A,
        mask_offset_x=cfg.mask_offset_x_A,
        mask_offset_y=cfg.mask_offset_y_A,
        mask_extent=cfg.mask_extent_A,
        mask_world_top_left_xy=cfg.mask_world_top_left_xy_A,
        mask_meters_per_pixel_xy=cfg.mask_meters_per_pixel_xy_A,
    )

    resB = stepD_dbscan_voronoi_for_direction(
        points=points_dirB,
        direction="B",
        eps=EPS_B,
        min_samples=MIN_SAMPLES_B,
        show_points=False,
        max_points_for_dbscan=_max_pts,
        use_grid_downsample=_step_use_grid_downsample,
        downsample_cell=DOWNSAMPLE_CELL_B,
        downsample_max_per_cell=DOWNSAMPLE_MAX_PER_CELL,
        use_grid_centroids_only=USE_GRID_CENTROIDS_ONLY,
        save_path=_plots_dir / f"voronoi_direction_B.{VORONOI_SAVE_FMT}",
        save_path_mask=_plots_dir / f"voronoi_direction_B_mask.{VORONOI_SAVE_FMT}",
        save_dpi=VORONOI_SAVE_DPI,
        save_fmt=VORONOI_SAVE_FMT,
        export_npz_path=_results_dir / "voronoi_direction_B.npz" if EXPORT_VORONOI_DATA else None,
        export_json_path=_results_dir / "voronoi_direction_B.json" if EXPORT_VORONOI_DATA else None,
        bg_image_path=cfg.mask_image_dir_B,
        mask_offset_x=cfg.mask_offset_x_B,
        mask_offset_y=cfg.mask_offset_y_B,
        mask_extent=cfg.mask_extent_B,
        mask_world_top_left_xy=cfg.mask_world_top_left_xy_B,
        mask_meters_per_pixel_xy=cfg.mask_meters_per_pixel_xy_B,
    )