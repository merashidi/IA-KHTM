"""
trajectory_voronoi.py
=====================
Maps each vehicle trajectory to an ordered sequence of Voronoi cells, then:
  - Saves ALL trajectories (as deduplicated cell-index sequences) to JSON + CSV.
  - Saves up to 10 randomly chosen trajectories per direction (seed=42) with >=60% road coverage,
    as high-DPI PNGs (no GUI), with:
      * Faded background cells
      * Trajectory cells coloured by visit order (early=blue → late=red)

Requires the Voronoi JSON files produced by the main pipeline:
    results/voronoi_direction_A.json
    results/voronoi_direction_B.json
And the original data CSV:
    Data/Final_Lebanon_Data.csv

Directory layout assumed (same as the main pipeline):
    <script_dir>/
        Data/
            Final_Lebanon_Data.csv
            Ref_Image_Direction_A.png   (optional)
            Ref_Image_Direction_B.png   (optional)
        results/
            voronoi_direction_A.json
            voronoi_direction_B.json
        plots/                          (created automatically)
        cell_trajectories/     (created automatically – output)
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # no GUI windows; figures only saved to disk

from data_split import LEBANON_RUN_IDS, filter_dataframe_run_ids
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

# ============================================================
# Configuration  ← edit these paths if your layout differs
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

DATA_CSV        = SCRIPT_DIR / "Data" / "Final_Lebanon_Data.csv"
VORONOI_JSON_A  = SCRIPT_DIR / "voronoi_cells" / "voronoi_direction_A.json"
VORONOI_JSON_B  = SCRIPT_DIR / "voronoi_cells" / "voronoi_direction_B.json"
BG_IMAGE_A      = SCRIPT_DIR / "Data" / "Ref_Image_Direction_A.png"   # set to None to skip
BG_IMAGE_B      = SCRIPT_DIR / "Data" / "Ref_Image_Direction_B.png"   # set to None to skip

OUTPUT_DIR      = SCRIPT_DIR / "cell_trajectories"
PLOTS_DIR       = SCRIPT_DIR / "voronoi_plots" / "trajectory_samples"

# Column names in the CSV
COL_ID      = "id"
COL_TIME    = "time"
COL_X       = "xloc_kf"
COL_Y       = "yloc_kf"
COL_LANE    = "lane_kf"   # 1 = Direction A, 2 = Direction B
COL_RUN     = "run_id"
COL_SPEED   = "speed_kf"
COL_ACCEL   = "acceleration_kf"

LANE_A_VALUES = (1,)   # lane_kf values that mean Direction A
LANE_B_VALUES = (2,)   # lane_kf values that mean Direction B

# Plotting
N_PLOT_PER_DIRECTION = 10
MIN_UNIQUE_CELLS_TO_PLOT = 40  # legacy; plots use road_coverage_pct >= 60% instead
RANDOM_SEED          = 42
PLOT_DPI             = 600  # high-res PNG (use 1200 for print if needed)
PLOT_FMT             = "png"
PLOT_FIGSIZE         = (12, 12)

# ============================================================
# Voronoi loading
# ============================================================

def load_voronoi_json(path: Path) -> Tuple[np.ndarray, List[np.ndarray], Tuple]:
    """
    Returns
    -------
    centroids : (K, 2) float64
    polygons  : list of K arrays, each (N_i, 2) float64
    bbox      : (xmin, xmax, ymin, ymax)
    """
    with open(path) as f:
        data = json.load(f)
    centroids = np.array(data["centroids"], dtype=np.float64)
    polygons  = [np.array(p, dtype=np.float64) for p in data["polygons"]]
    bbox      = tuple(data["bbox"])          # (xmin, xmax, ymin, ymax)
    print(f"[LOAD] {path.name}: {len(polygons)} cells, bbox={bbox}")
    return centroids, polygons, bbox


# ============================================================
# Fast point-in-polygon via bounding-box pre-filter + ray-cast
# ============================================================

def _poly_bbox(poly: np.ndarray) -> Tuple[float, float, float, float]:
    return (poly[:, 0].min(), poly[:, 0].max(),
            poly[:, 1].min(), poly[:, 1].max())


def _point_in_poly(px: float, py: float, poly: np.ndarray) -> bool:
    """Ray-casting algorithm. poly is (N,2)."""
    n = len(poly)
    inside = False
    x, y = px, py
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


class VoronoiLookup:
    """
    Given a list of Voronoi polygons, finds which cell index contains a query point.
    Uses per-cell bounding-box pre-filtering then ray-casting.
    Falls back to nearest centroid if no polygon claims the point.
    """

    def __init__(self, polygons: List[np.ndarray], centroids: np.ndarray):
        self.polygons  = polygons
        self.centroids = centroids
        # Pre-compute bounding boxes for fast rejection
        self.bboxes = np.array([_poly_bbox(p) for p in polygons], dtype=np.float64)
        # (K, 4): xmin, xmax, ymin, ymax

    def query(self, x: float, y: float) -> int:
        """Return cell index (0-based). Returns -1 if point is outside all cells."""
        bx = self.bboxes
        # Vectorised bbox filter
        candidates = np.where(
            (x >= bx[:, 0]) & (x <= bx[:, 1]) &
            (y >= bx[:, 2]) & (y <= bx[:, 3])
        )[0]

        for idx in candidates:
            if _point_in_poly(x, y, self.polygons[idx]):
                return int(idx)

        # Fallback: nearest centroid
        if len(self.centroids) == 0:
            return -1
        dists = np.sum((self.centroids - np.array([x, y])) ** 2, axis=1)
        return int(np.argmin(dists))

    def query_batch(self, xy: np.ndarray) -> np.ndarray:
        """xy: (N,2). Returns (N,) int array of cell indices."""
        out = np.empty(len(xy), dtype=np.int64)
        for i, (x, y) in enumerate(xy):
            out[i] = self.query(float(x), float(y))
        return out


# ============================================================
# Trajectory extraction & cell mapping
# ============================================================

def extract_trajectories(df: pd.DataFrame, lane_values: tuple) -> Dict[Tuple, pd.DataFrame]:
    """
    Returns dict keyed by (run_id, vehicle_id) → sorted sub-DataFrame.
    Filters by lane_values.
    """
    sub = df[df[COL_LANE].isin(lane_values)].copy()
    sub = sub.sort_values([COL_RUN, COL_ID, COL_TIME])
    trajs: Dict[Tuple, pd.DataFrame] = {}
    for (run_id, veh_id), grp in sub.groupby([COL_RUN, COL_ID], sort=False):
        trajs[(int(run_id), int(veh_id))] = grp.reset_index(drop=True)
    return trajs


def map_trajectory_to_cells(
    traj_df: pd.DataFrame,
    lookup: VoronoiLookup,
) -> Tuple[List[int], Dict[int, dict]]:
    """
    Returns
    -------
    deduped : deduplicated consecutive list of cell indices.
              E.g. [3, 3, 5, 5, 5, 7] → [3, 5, 7]
    cell_stats : dict mapping cell_idx → {"avg_speed": float, "avg_acceleration": float}
                 Averaged over ALL timesteps assigned to that cell (across all visits).
    """
    xy = traj_df[[COL_X, COL_Y]].to_numpy(dtype=np.float64)
    raw_cells = lookup.query_batch(xy)

    if len(raw_cells) == 0:
        return [], {}

    speed = traj_df[COL_SPEED].to_numpy(dtype=np.float64)
    accel = traj_df[COL_ACCEL].to_numpy(dtype=np.float64)

    # Deduplicate consecutive
    deduped = [int(raw_cells[0])]
    for c in raw_cells[1:]:
        if c != deduped[-1]:
            deduped.append(int(c))

    # Accumulate kinematics per cell (all timesteps, all visits)
    cell_speeds = defaultdict(list)
    cell_accels = defaultdict(list)
    for i, c in enumerate(raw_cells):
        cell_speeds[int(c)].append(speed[i])
        cell_accels[int(c)].append(accel[i])

    # Only keep stats for cells that appear in the deduplicated sequence
    cell_stats: Dict[int, dict] = {}
    for c in set(deduped):
        cell_stats[c] = {
            "avg_speed":        round(float(np.mean(cell_speeds[c])), 6),
            "avg_acceleration": round(float(np.mean(cell_accels[c])), 6),
        }

    return deduped, cell_stats


# ============================================================
# Export helpers
# ============================================================

def save_results_json(
    records: List[dict],
    out_path: Path,
) -> None:
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"[SAVE] JSON → {out_path}  ({len(records)} trajectories)")


def save_results_csv(
    records: List[dict],
    out_path: Path,
) -> None:
    """
    One row per (trajectory, cell step).
    Columns: direction, run_id, vehicle_id, n_cells, step, cell_idx,
             avg_speed, avg_acceleration
    avg_speed / avg_acceleration are averaged over all timesteps the vehicle
    spent in that cell (across all visits if the cell was revisited).
    """
    rows = []
    for r in records:
        stats = r.get("cell_stats", {})
        for step, cell_idx in enumerate(r["cell_sequence"]):
            s = stats.get(str(cell_idx), {})
            rows.append({
                "direction":       r["direction"],
                "run_id":          r["run_id"],
                "vehicle_id":      r["vehicle_id"],
                "n_cells":         r["n_cells"],
                "step":            step + 1,
                "cell_idx":        cell_idx,
                "avg_speed":       s.get("avg_speed",        np.nan),
                "avg_acceleration": s.get("avg_acceleration", np.nan),
            })
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[SAVE] CSV  → {out_path}  ({len(rows)} rows, one per trajectory-cell step)")


# ============================================================
# Plotting
# ============================================================

def _build_patch_collection(polygons: List[np.ndarray], **kwargs) -> PatchCollection:
    patches = [MplPolygon(p, closed=True) for p in polygons]
    return PatchCollection(patches, **kwargs)


def plot_trajectory_cells(
    traj_key: Tuple,
    cell_sequence: List[int],
    traj_df: pd.DataFrame,
    all_polygons: List[np.ndarray],
    bbox: Tuple,
    direction: str,
    save_path: Optional[Path] = None,
    bg_image_path: Optional[Path] = None,
) -> None:
    """
    Plot one trajectory as a sequence of coloured Voronoi cells.
    - Background: all cells faded grey
    - Trajectory cells: coloured blue→red by visit order
    """
    run_id, veh_id = traj_key
    n_steps = len(cell_sequence)

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    # --- Background raster ---
    if bg_image_path is not None and Path(bg_image_path).exists():
        from matplotlib.image import imread
        img = imread(str(bg_image_path))
        xmin, xmax, ymin, ymax = bbox
        ax.imshow(img, extent=(xmin, xmax, ymin, ymax), origin="upper", zorder=0, alpha=0.4)

    # --- All cells faded ---
    bg_patches = [MplPolygon(p, closed=True) for p in all_polygons]
    bg_col = PatchCollection(bg_patches, facecolor="lightgrey", edgecolor="white",
                              linewidth=0.3, alpha=0.4, zorder=1)
    ax.add_collection(bg_col)

    # --- Trajectory cells coloured by visit order ---
    cmap = cm.get_cmap("RdYlBu_r")   # blue (early) → red (late)
    for step, cell_idx in enumerate(cell_sequence):
        if cell_idx < 0 or cell_idx >= len(all_polygons):
            continue
        colour = cmap(step / max(n_steps - 1, 1))
        poly = all_polygons[cell_idx]
        patch = MplPolygon(poly, closed=True)
        pc = PatchCollection([patch], facecolor=[colour], edgecolor="black",
                              linewidth=0.8, alpha=0.75, zorder=2)
        ax.add_collection(pc)
        # Step number label at centroid
        cx, cy = poly.mean(axis=0)
        ax.text(cx, cy, str(step + 1), fontsize=5, ha="center", va="center",
                color="black", zorder=3, fontweight="bold")

    # --- Actual trajectory line ---
    xs = traj_df[COL_X].to_numpy()
    ys = traj_df[COL_Y].to_numpy()
    ax.plot(xs, ys, color="white", linewidth=2.5, alpha=1.0, zorder=4)
    ax.plot(xs, ys, color="black", linewidth=1.0, alpha=0.9, zorder=4, linestyle="--")
    ax.plot(xs[0],  ys[0],  "go", markersize=8, zorder=5, label="Start")
    ax.plot(xs[-1], ys[-1], "rs", markersize=8, zorder=5, label="End")

    # --- Colorbar ---
    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=1, vmax=n_steps))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Visit order (cell step)", fontsize=8)

    xmin, xmax, ymin, ymax = bbox
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"Direction {direction} | run={run_id} | vehicle={veh_id} | "
        f"{n_steps} unique cells",
        fontsize=10,
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.15)
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=PLOT_DPI, bbox_inches="tight", format=PLOT_FMT)
        print(f"[PLOT] {save_path}")
    plt.close(fig)


# ============================================================
# Per-direction pipeline
# ============================================================

def process_direction(
    direction: str,
    voronoi_json: Path,
    df: pd.DataFrame,
    lane_values: tuple,
    bg_image_path: Optional[Path],
    output_dir: Path,
    plots_dir: Path,
) -> List[dict]:
    print(f"\n{'='*60}")
    print(f"Processing Direction {direction}")
    print(f"{'='*60}")

    # 1. Load Voronoi
    centroids, polygons, bbox = load_voronoi_json(voronoi_json)
    lookup = VoronoiLookup(polygons, centroids)

    # 2. Extract trajectories
    trajs = extract_trajectories(df, lane_values)
    print(f"[INFO] {len(trajs)} trajectories found for Direction {direction}")

    # 3. Map each trajectory to cell sequence
    t0 = time.perf_counter()
    records = []
    for key, traj_df in trajs.items():
        run_id, veh_id = key
        cell_seq, cell_stats = map_trajectory_to_cells(traj_df, lookup)
        records.append({
            "direction":     direction,
            "run_id":        run_id,
            "vehicle_id":    veh_id,
            "n_points":      len(traj_df),
            "n_cells":       len(cell_seq),
            "cell_sequence": cell_seq,
            "cell_stats":    {str(k): v for k, v in cell_stats.items()},
        })

    elapsed = time.perf_counter() - t0
    print(f"[INFO] Cell mapping done in {elapsed:.1f}s for {len(records)} trajectories")

    # ── Compute displacement and road coverage for each trajectory ──────
    # displacement_m: Euclidean distance from centroid of first cell to
    #                 centroid of last cell (works for diagonal roads).
    # road_coverage_pct: displacement as % of L_road, where L_road is the
    #                    90th-percentile displacement across all trajectories
    #                    (robust estimate of a full road traverse).
    displacements = []
    for rec in records:
        seq = rec["cell_sequence"]
        if len(seq) >= 2:
            c_start = centroids[seq[0]]
            c_end   = centroids[seq[-1]]
            d = float(np.linalg.norm(c_end - c_start))
        else:
            d = 0.0
        displacements.append(d)

    disp_arr = np.array(displacements, dtype=float)
    L_road   = float(np.percentile(disp_arr[disp_arr > 0], 90)) if np.any(disp_arr > 0) else 1.0
    print(f"[INFO] Road length estimate (90th pct displacement): {L_road:.1f} m")

    for rec, d in zip(records, displacements):
        rec["displacement_m"]      = round(d, 3)
        rec["road_coverage_pct"]   = round(100.0 * d / L_road, 2)

    # 4. Save all results
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results_json(records, output_dir / f"trajectories_direction_{direction}.json")
    save_results_csv(records,  output_dir / f"trajectories_direction_{direction}.csv")

    # 5. Plot N random trajectories (only those with >=60% road coverage)
    rng = np.random.default_rng(RANDOM_SEED)
    plot_candidates = [
        i for i, r in enumerate(records)
        if r.get("road_coverage_pct", 0) >= 60.0
    ]
    if not plot_candidates:
        print(
            f"\n[PLOT] No trajectories with >=60% road coverage "
            f"for Direction {direction}; skipping plots."
        )
    else:
        k = min(N_PLOT_PER_DIRECTION, len(plot_candidates))
        plot_indices = rng.choice(np.array(plot_candidates, dtype=np.int64), size=k, replace=False)
        print(
            f"\n[PLOT] Plotting {len(plot_indices)} random trajectories "
            f"(from {len(plot_candidates)} with >=60% road coverage) "
            f"for Direction {direction}..."
        )

        for idx in plot_indices:
            rec = records[idx]
            key = (rec["run_id"], rec["vehicle_id"])
            traj_df = trajs[key]
            save_path = (
                plots_dir /
                f"dir{direction}_run{rec['run_id']}_veh{rec['vehicle_id']}.{PLOT_FMT}"
            )
            plot_trajectory_cells(
                traj_key      = key,
                cell_sequence = rec["cell_sequence"],
                traj_df       = traj_df,
                all_polygons  = polygons,
                bbox          = bbox,
                direction     = direction,
                save_path     = save_path,
                bg_image_path = bg_image_path,
            )

    return records


# ============================================================
# Main
# ============================================================

def main():
    print("[START] Loading data CSV...")
    df = pd.read_csv(DATA_CSV)
    df[COL_LANE] = pd.to_numeric(df[COL_LANE], errors="coerce")
    df[COL_RUN]  = pd.to_numeric(df[COL_RUN],  errors="coerce")
    df[COL_ID]   = pd.to_numeric(df[COL_ID],   errors="coerce")
    df[COL_TIME] = pd.to_numeric(df[COL_TIME],  errors="coerce")
    df = df.dropna(subset=[COL_ID, COL_TIME, COL_X, COL_Y, COL_LANE, COL_SPEED, COL_ACCEL])
    n_before = len(df)
    df = filter_dataframe_run_ids(df, LEBANON_RUN_IDS, run_col=COL_RUN)
    print(
        f"[INFO] Loaded {len(df):,} rows, {df[COL_ID].nunique()} unique vehicles "
        f"(run_id in {list(LEBANON_RUN_IDS)}; {n_before:,} -> {len(df):,} rows)"
    )

    all_records = []

    records_A = process_direction(
        direction      = "A",
        voronoi_json   = VORONOI_JSON_A,
        df             = df,
        lane_values    = LANE_A_VALUES,
        bg_image_path  = BG_IMAGE_A if BG_IMAGE_A.exists() else None,
        output_dir     = OUTPUT_DIR,
        plots_dir      = PLOTS_DIR,
    )
    all_records.extend(records_A)

    records_B = process_direction(
        direction      = "B",
        voronoi_json   = VORONOI_JSON_B,
        df             = df,
        lane_values    = LANE_B_VALUES,
        bg_image_path  = BG_IMAGE_B if BG_IMAGE_B.exists() else None,
        output_dir     = OUTPUT_DIR,
        plots_dir      = PLOTS_DIR,
    )
    all_records.extend(records_B)

    # Combined export
    save_results_json(all_records, OUTPUT_DIR / "trajectories_all_directions.json")
    save_results_csv(all_records,  OUTPUT_DIR / "trajectories_all_directions.csv")

    print(f"\n[DONE] All outputs saved to: {OUTPUT_DIR}")
    print(f"[DONE] Plots saved to:        {PLOTS_DIR}")


if __name__ == "__main__":
    main()