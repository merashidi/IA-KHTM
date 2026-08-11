from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from data_split import LEBANON_RUN_IDS, filter_dataframe_run_ids


SCRIPT_DIR = Path(__file__).resolve().parent

RAW_CSV = SCRIPT_DIR / "data" / "Final_Lebanon_Data.csv"
OUT_CSV = SCRIPT_DIR / "data" / "tracks_with_cells.csv"

VORONOI_JSON = {
    "A": SCRIPT_DIR / "voronoi_cells" / "voronoi_direction_A.json",
    "B": SCRIPT_DIR / "voronoi_cells" / "voronoi_direction_B.json",
}

TIME_SCALE = 10.0  # frame_ID = round(time * 10), since data is ~10 Hz


def load_voronoi_lookup(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    centroids = np.array(data["centroids"], dtype=float)
    polygons = [np.array(p, dtype=float) for p in data["polygons"]]
    paths = [MplPath(poly) for poly in polygons]
    bboxes = []
    for poly in polygons:
        xmin = float(np.min(poly[:, 0]))
        xmax = float(np.max(poly[:, 0]))
        ymin = float(np.min(poly[:, 1]))
        ymax = float(np.max(poly[:, 1]))
        bboxes.append((xmin, xmax, ymin, ymax))
    return centroids, paths, bboxes


def find_cell(x: float, y: float, centroids, paths, bboxes) -> int:
    pt = (float(x), float(y))

    for idx, (path, bb) in enumerate(zip(paths, bboxes)):
        xmin, xmax, ymin, ymax = bb
        if x < xmin or x > xmax or y < ymin or y > ymax:
            continue
        if path.contains_point(pt):
            return idx

    # fallback: nearest centroid
    d = np.linalg.norm(centroids - np.array([x, y], dtype=float), axis=1)
    return int(np.argmin(d))


def infer_direction_per_track(df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer direction from overall x-motion of each vehicle track.
    If x decreases overall -> A, else B.
    Change A/B labels here if needed.
    """
    summary = (
        df.groupby(["run_id", "object_ID"], as_index=False)
          .agg(first_x=("x", "first"), last_x=("x", "last"))
    )

    summary["direction"] = np.where(
        summary["last_x"] < summary["first_x"],
        "A",
        "B",
    )

    return df.merge(
        summary[["run_id", "object_ID", "direction"]],
        on=["run_id", "object_ID"],
        how="left"
    )


def main():
    print(f"[READ] {RAW_CSV}")
    df = pd.read_csv(RAW_CSV)

    required = {"id", "time", "xloc_kf", "yloc_kf", "speed_kf", "acceleration_kf", "run_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in raw CSV: {missing}")

    df = df.rename(columns={
        "id": "object_ID",
        "xloc_kf": "x",
        "yloc_kf": "y",
        "speed_kf": "speed",
        "acceleration_kf": "acceleration",
    }).copy()

    df["object_ID"] = df["object_ID"].astype(int)
    df["run_id"] = df["run_id"].astype(int)
    n_before = len(df)
    df = filter_dataframe_run_ids(df, LEBANON_RUN_IDS)
    print(f"[FILTER] run_id in {list(LEBANON_RUN_IDS)}: {n_before:,} -> {len(df):,} rows retained")
    df["time"] = df["time"].astype(float)
    df["x"] = df["x"].astype(float)
    df["y"] = df["y"].astype(float)
    df["speed"] = df["speed"].astype(float)
    df["acceleration"] = df["acceleration"].astype(float)

    df = df.sort_values(["run_id", "object_ID", "time"]).reset_index(drop=True)

    # Make frame_ID from time
    df["frame_ID"] = np.round(df["time"] * TIME_SCALE).astype(int)

    # Infer direction
    df = infer_direction_per_track(df)

    # Load Voronoi lookups
    cent_A, paths_A, bboxes_A = load_voronoi_lookup(VORONOI_JSON["A"])
    cent_B, paths_B, bboxes_B = load_voronoi_lookup(VORONOI_JSON["B"])

    # Map rows to cell_id
    cell_ids = []
    for i, row in df.iterrows():
        if row["direction"] == "A":
            cell_ids.append(find_cell(row["x"], row["y"], cent_A, paths_A, bboxes_A))
        else:
            cell_ids.append(find_cell(row["x"], row["y"], cent_B, paths_B, bboxes_B))

        if i > 0 and i % 50000 == 0:
            print(f"[MAP] {i:,} rows processed")

    df["cell_id"] = np.array(cell_ids, dtype=int)

    out = df[[
        "frame_ID",
        "object_ID",
        "direction",
        "x",
        "y",
        "speed",
        "acceleration",
        "cell_id",
        "run_id",
        "time",
    ]].copy()

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    print(f"[SAVE] {OUT_CSV}")
    print(out.head())
    print(f"[ROWS] {len(out):,}")


if __name__ == "__main__":
    main()