"""
prepare_chennai_dataset.py
==========================
Convert the Chennai mixed-traffic Excel files into a single CSV compatible with
the IA-KHTM pipeline (same schema as Final_Lebanon_Data.csv).

The Chennai recordings cover one road section observed from upstream; all rows
are assigned to a single flow direction (lane_kf = 1 → Direction A in the
pipeline). Build Voronoi cells from this file only — Direction B will be empty.

Source files (expected in Data/):
    ChennaiTrajectoryData2.45-3.00PM.xlsx
    ChennaiTrajectoryData3.00-3.15PM.xlsx

Output:
    Data/Final_Chennai_Data.csv
    Data/Final_Chennai_Data_manifest.json

Per the data description (Kanagaraj et al., TRB 2015), rows with Flag != 0 are
overlap-corrected and excluded by default.

Usage
-----
    python chennai/prepare_chennai_dataset.py
    python chennai/prepare_chennai_dataset.py --keep-flagged
    python chennai/prepare_chennai_dataset.py --output Data/Final_Chennai_Data.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "Data"

DEFAULT_INPUT_FILES: Tuple[str, ...] = (
    "ChennaiTrajectoryData2.45-3.00PM.xlsx",
    "ChennaiTrajectoryData3.00-3.15PM.xlsx",
)
DEFAULT_OUTPUT_CSV = DATA_DIR / "Final_Chennai_Data.csv"
DEFAULT_MANIFEST = DATA_DIR / "Final_Chennai_Data_manifest.json"

# Chennai vehicle type codes (PDF legend)
VEHICLE_TYPE_NAMES: Dict[int, str] = {
    1: "motorcycle",
    2: "car",
    3: "bus",
    4: "truck",
    5: "light_commercial_vehicle",
    6: "auto_rickshaw",
}

# Single-direction label for the IA-KHTM pipeline (lane_kf = 1 → Direction A)
SINGLE_DIRECTION_LANE_KF = 1

# Column rename map: normalized lower-case source header → internal name
_COLUMN_ALIASES: Dict[str, str] = {
    "vehicle number": "vehicle_number",
    "vehicle type": "vehicle_type",
    "time (sec)": "time",
    "length (m)": "length_m",
    "width (m)": "width_m",
    "length": "length_m",
    "width": "width_m",
    "long distance (m)": "long_distance_m",
    "long speed (m/sec)": "long_speed_mps",
    "long acc (m/sec2)": "long_acc_mps2",
    "lat distance (m)": "lat_distance_m",
    "lat speed (m/sec)": "lat_speed_mps",
    "lat acc (m/sec2)": "lat_acc_mps2",
    "flag": "flag",
}


def recompute_kinematics_from_positions(
    df: pd.DataFrame,
    *,
    id_cols: Tuple[str, ...] = ("run_id", "id"),
    x_col: str = "xloc_kf",
    y_col: str = "yloc_kf",
    t_col: str = "time",
) -> pd.DataFrame:
    """
    Replace speed/acceleration with values consistent with (x, y, time).

    The raw Chennai Excel ``long speed`` / ``lat speed`` fields are systematically
    ~0.5× |Δxy|/Δt versus the distance columns.  Downstream models that mix
    geometric ADE with speed-column velocities then under-travel badly.
    """
    out = df.copy()
    n = len(out)
    speed = np.zeros(n, dtype=float)
    accel = np.zeros(n, dtype=float)
    lat_speed = np.zeros(n, dtype=float)
    lat_acc = np.zeros(n, dtype=float)
    long_speed = np.zeros(n, dtype=float)
    long_acc = np.zeros(n, dtype=float)

    for _, grp in out.groupby(list(id_cols), sort=False):
        idx = grp.index.to_numpy()
        if len(idx) == 0:
            continue
        g = out.loc[idx].sort_values(t_col)
        sorted_idx = g.index.to_numpy()
        t = g[t_col].to_numpy(dtype=float)
        x = g[x_col].to_numpy(dtype=float)
        y = g[y_col].to_numpy(dtype=float)
        m = len(sorted_idx)
        if m == 1:
            continue

        dt = np.diff(t)
        dt = np.where(dt > 1e-9, dt, np.nan)
        vx = np.diff(x) / dt
        vy = np.diff(y) / dt
        # Finite mid-edge velocities; fill ends by nearest edge.
        vx = np.where(np.isfinite(vx), vx, 0.0)
        vy = np.where(np.isfinite(vy), vy, 0.0)

        vx_pt = np.empty(m, dtype=float)
        vy_pt = np.empty(m, dtype=float)
        vx_pt[0] = vx[0]
        vy_pt[0] = vy[0]
        vx_pt[-1] = vx[-1]
        vy_pt[-1] = vy[-1]
        if m > 2:
            vx_pt[1:-1] = 0.5 * (vx[:-1] + vx[1:])
            vy_pt[1:-1] = 0.5 * (vy[:-1] + vy[1:])

        spd = np.sqrt(vx_pt ** 2 + vy_pt ** 2)
        # Longitudinal ≈ x-component for this road frame; lateral ≈ y-component.
        ax_pt = np.zeros(m, dtype=float)
        ay_pt = np.zeros(m, dtype=float)
        if m >= 2:
            dvx = np.diff(vx_pt)
            dvy = np.diff(vy_pt)
            dtc = np.diff(t)
            dtc = np.where(dtc > 1e-9, dtc, np.nan)
            ax_e = np.where(np.isfinite(dtc), dvx / dtc, 0.0)
            ay_e = np.where(np.isfinite(dtc), dvy / dtc, 0.0)
            ax_pt[0] = ax_e[0]
            ay_pt[0] = ay_e[0]
            ax_pt[-1] = ax_e[-1]
            ay_pt[-1] = ay_e[-1]
            if m > 2:
                ax_pt[1:-1] = 0.5 * (ax_e[:-1] + ax_e[1:])
                ay_pt[1:-1] = 0.5 * (ay_e[:-1] + ay_e[1:])

        speed[sorted_idx] = spd
        long_speed[sorted_idx] = vx_pt
        lat_speed[sorted_idx] = vy_pt
        long_acc[sorted_idx] = ax_pt
        lat_acc[sorted_idx] = ay_pt
        accel[sorted_idx] = np.sqrt(ax_pt ** 2 + ay_pt ** 2) * np.sign(ax_pt + 1e-12)

    out["speed_kf"] = speed
    out["acceleration_kf"] = long_acc  # longitudinal accel in road frame
    if "lat_speed_kf" in out.columns:
        out["lat_speed_kf"] = lat_speed
    if "lat_acc_kf" in out.columns:
        out["lat_acc_kf"] = lat_acc
    # Keep raw Excel kinematics for audit if present as input columns renamed later.
    return out


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_ALIASES:
            mapping[col] = _COLUMN_ALIASES[key]
        else:
            mapping[col] = key.replace(" ", "_")
    return df.rename(columns=mapping)


def _required_columns() -> List[str]:
    return [
        "vehicle_number",
        "vehicle_type",
        "time",
        "length_m",
        "width_m",
        "long_distance_m",
        "long_speed_mps",
        "long_acc_mps2",
        "lat_distance_m",
        "lat_speed_mps",
        "lat_acc_mps2",
        "flag",
    ]


def load_chennai_excel(path: Path, run_id: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    raw = pd.read_excel(path)
    df = _normalize_columns(raw)

    missing = set(_required_columns()) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}; got {list(df.columns)}")

    df = df[_required_columns()].copy()
    df["run_id"] = int(run_id)
    df["source_file"] = path.name
    return df


def build_pipeline_csv(
    input_files: List[Path],
    keep_flagged: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    frames: List[pd.DataFrame] = []
    per_file_stats: List[Dict] = []

    for run_id, path in enumerate(input_files, start=1):
        part = load_chennai_excel(path, run_id=run_id)
        n_raw = len(part)
        n_flagged = int((part["flag"] != 0).sum())

        if not keep_flagged:
            part = part[part["flag"] == 0].copy()

        part = part.sort_values(["vehicle_number", "time"]).reset_index(drop=True)
        frames.append(part)

        per_file_stats.append(
            {
                "file": path.name,
                "run_id": run_id,
                "rows_raw": n_raw,
                "rows_flagged": n_flagged,
                "rows_kept": len(part),
                "unique_vehicles": int(part["vehicle_number"].nunique()),
                "time_min_s": float(part["time"].min()),
                "time_max_s": float(part["time"].max()),
            }
        )

    merged = pd.concat(frames, ignore_index=True)

    # Map to Lebanon-compatible schema for build_voronoi_grid / encode_cell_trajectories.
    out = pd.DataFrame(
        {
            "id": merged["vehicle_number"].astype(int),
            "time": merged["time"].astype(float),
            "xloc_kf": merged["long_distance_m"].astype(float),
            "yloc_kf": merged["lat_distance_m"].astype(float),
            "lane_kf": SINGLE_DIRECTION_LANE_KF,
            # Temporarily keep Excel kinematics; overwritten by geometric recompute below.
            "speed_kf": merged["long_speed_mps"].astype(float),
            "acceleration_kf": merged["long_acc_mps2"].astype(float),
            "length_smoothed": merged["length_m"].astype(float),
            "width_smoothed": merged["width_m"].astype(float),
            "class": merged["vehicle_type"].astype(int),
            "run_id": merged["run_id"].astype(int),
            "lat_speed_kf": merged["lat_speed_mps"].astype(float),
            "lat_acc_kf": merged["lat_acc_mps2"].astype(float),
            "source_file": merged["source_file"],
            "speed_kf_excel": merged["long_speed_mps"].astype(float),
            "acceleration_kf_excel": merged["long_acc_mps2"].astype(float),
        }
    )

    out = out.sort_values(["run_id", "id", "time"]).reset_index(drop=True)
    out = recompute_kinematics_from_positions(out)

    # Basic validation
    invalid_class = sorted(set(out["class"].unique()) - set(VEHICLE_TYPE_NAMES))
    if invalid_class:
        raise ValueError(f"Unexpected vehicle type codes: {invalid_class}")

    dts = out.groupby(["run_id", "id"])["time"].diff().dropna()
    dts = dts[(dts > 0) & np.isfinite(dts)]
    median_dt = float(dts.median()) if not dts.empty else float("nan")

    manifest = {
        "dataset": "Chennai mixed traffic (Kanagaraj et al., TRB 2015)",
        "direction_mode": "single",
        "pipeline_direction": "A",
        "lane_kf": SINGLE_DIRECTION_LANE_KF,
        "coordinate_frame": {
            "xloc_kf": "longitudinal distance from upstream end (m)",
            "yloc_kf": "lateral distance from left roadway edge (m)",
        },
        "sampling_hz": round(1.0 / median_dt, 3) if np.isfinite(median_dt) and median_dt > 0 else None,
        "median_dt_s": median_dt,
        "keep_flagged_rows": keep_flagged,
        "vehicle_type_map": VEHICLE_TYPE_NAMES,
        "input_files": per_file_stats,
        "totals": {
            "rows": int(len(out)),
            "unique_vehicles": int(out.groupby(["run_id", "id"]).ngroups),
            "runs": int(out["run_id"].nunique()),
            "x_range_m": [float(out["xloc_kf"].min()), float(out["xloc_kf"].max())],
            "y_range_m": [float(out["yloc_kf"].min()), float(out["yloc_kf"].max())],
            "class_counts": {
                VEHICLE_TYPE_NAMES[int(k)]: int(v)
                for k, v in out["class"].value_counts().sort_index().items()
            },
        },
        "notes": [
            "Vehicle IDs are not matched across the two Excel files; run_id disambiguates tracks.",
            "All rows use lane_kf=1 so Voronoi should be built for Direction A only.",
            "Chennai is sampled at 2 Hz; adjust TIME_SCALE / scenario horizons before training.",
            "speed_kf / acceleration_kf are recomputed from (xloc_kf, yloc_kf, time); "
            "Excel long/lat speed columns are retained as *_excel for audit "
            "(they disagree with positions by ~2×).",
        ],
    }
    return out, manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare Chennai trajectory Excel files for IA-KHTM.")
    p.add_argument(
        "--input-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing the Chennai .xlsx files (default: Data/).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path (default: Data/Final_Chennai_Data.csv).",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Output manifest JSON path.",
    )
    p.add_argument(
        "--keep-flagged",
        action="store_true",
        help="Keep overlap-corrected rows (Flag 1–7). Default: drop them.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_files = [args.input_dir / name for name in DEFAULT_INPUT_FILES]

    print("Preparing Chennai dataset for IA-KHTM")
    print(f"  Input dir : {args.input_dir}")
    print(f"  Files     : {', '.join(p.name for p in input_files)}")
    print(f"  Direction : single (lane_kf={SINGLE_DIRECTION_LANE_KF} → pipeline Direction A)")
    print(f"  Flagged   : {'keep' if args.keep_flagged else 'drop (recommended)'}")

    df, manifest = build_pipeline_csv(input_files, keep_flagged=args.keep_flagged)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[SAVE] {args.output}")
    print(f"[SAVE] {args.manifest}")
    print(f"[ROWS] {len(df):,}")
    print(f"[VEHICLES] {manifest['totals']['unique_vehicles']:,}  (run_id + id)")
    print(f"[SAMPLING] median Δt = {manifest['median_dt_s']:.3f} s  (~{manifest['sampling_hz']} Hz)")
    print(
        f"[EXTENT] x = {manifest['totals']['x_range_m'][0]:.1f}–{manifest['totals']['x_range_m'][1]:.1f} m, "
        f"y = {manifest['totals']['y_range_m'][0]:.1f}–{manifest['totals']['y_range_m'][1]:.1f} m"
    )
    print("\nVehicle mix:")
    for vtype, count in manifest["totals"]["class_counts"].items():
        print(f"  {vtype}: {count:,}")
    print("\nNext step: python run_all_chennai.py  (default 5 m cell size, Direction A)")


if __name__ == "__main__":
    main()
