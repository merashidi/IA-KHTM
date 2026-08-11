"""
data_split.py
=============
Vehicle-level train/eval split utilities (strict protocol).

Master split unit: ``(run_id, vehicle_id)``. Voronoi sites and SA trajectories
are derived from one manifest. IA scenarios use a separate temporally blocked
split by default (see ``khtm_model.split_ia_scenarios_train_eval``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_LEBANON_CSV = SCRIPT_DIR / "Data" / "Final_Lebanon_Data.csv"
DEFAULT_LEBANON_MANIFEST = SCRIPT_DIR / "Data" / "Final_Lebanon_Data_split_manifest.json"
DEFAULT_CHENNAI_CSV = SCRIPT_DIR / "Data" / "Final_Chennai_Data.csv"
DEFAULT_CHENNAI_MANIFEST = SCRIPT_DIR / "Data" / "Final_Chennai_Data_split_manifest.json"

DEFAULT_TRAIN_FRACTION = 0.80
DEFAULT_SEED = 42
VehicleKey = Tuple[int, int]

# Lebanon pipeline uses the first recording session only (matches tracks_with_cells).
LEBANON_RUN_IDS: Tuple[int, ...] = (1,)


def lebanon_run_ids_for_csv(csv_path: Path) -> Optional[Tuple[int, ...]]:
    """Return run_id whitelist for Lebanon CSVs; None for multi-run datasets (e.g. Chennai)."""
    if csv_path.resolve() == DEFAULT_LEBANON_CSV.resolve():
        return LEBANON_RUN_IDS
    if csv_path.name.startswith("Final_Lebanon_Data"):
        return LEBANON_RUN_IDS
    return None


def filter_dataframe_run_ids(
    df: pd.DataFrame,
    run_ids: Optional[Tuple[int, ...]],
    *,
    run_col: str = "run_id",
) -> pd.DataFrame:
    """Keep only rows whose run_col value is in *run_ids* (no-op when run_ids is None)."""
    if run_ids is None or run_col not in df.columns:
        return df
    out = df.loc[df[run_col].isin(run_ids)].reset_index(drop=True)
    return out


def strict_split_enabled() -> bool:
    """Return False when ``KHTM_LEGACY_SPLIT=1`` (old random SA / all-data Voronoi / random IA)."""
    return os.environ.get("KHTM_LEGACY_SPLIT", "0") != "1"


def vehicle_key(run_id: int, vehicle_id: int) -> VehicleKey:
    return (int(run_id), int(vehicle_id))


def keys_from_pairs(pairs: Iterable[Iterable[int]]) -> Set[VehicleKey]:
    return {vehicle_key(r, v) for r, v in pairs}


def manifest_path_for_csv(csv_path: Path) -> Path:
    return csv_path.with_name(f"{csv_path.stem}_split_manifest.json")


def load_split_manifest(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if "train_vehicles" not in manifest or "eval_vehicles" not in manifest:
        raise ValueError(f"Invalid split manifest (missing train/eval lists): {path}")
    return manifest


def train_vehicle_keys(manifest: Dict[str, Any]) -> Set[VehicleKey]:
    return keys_from_pairs(manifest["train_vehicles"])


def eval_vehicle_keys(manifest: Dict[str, Any]) -> Set[VehicleKey]:
    return keys_from_pairs(manifest["eval_vehicles"])


def create_vehicle_split_manifest(
    df: pd.DataFrame,
    *,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    seed: int = DEFAULT_SEED,
    run_col: str = "run_id",
    vehicle_col: str = "id",
    dataset: str = "dataset",
    direction: str = "both",
) -> Dict[str, Any]:
    """Build an 80/20 vehicle-level split manifest from unique (run_id, id) tracks."""
    if run_col not in df.columns or vehicle_col not in df.columns:
        raise ValueError(f"DataFrame must contain {run_col!r} and {vehicle_col!r}")

    vehicles = (
        df[[run_col, vehicle_col]]
        .drop_duplicates()
        .astype({run_col: int, vehicle_col: int})
        .sort_values([run_col, vehicle_col])
        .reset_index(drop=True)
    )
    keys = [vehicle_key(r, v) for r, v in zip(vehicles[run_col], vehicles[vehicle_col])]
    if not keys:
        raise ValueError("No vehicles found for split.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))

    n_train = max(1, int(round(train_fraction * len(keys))))
    if len(keys) > 1:
        n_train = min(n_train, len(keys) - 1)

    train_keys = {keys[int(i)] for i in perm[:n_train]}
    eval_keys = {keys[int(i)] for i in perm[n_train:]}

    return {
        "schema_version": 1,
        "protocol": "vehicle_level_strict_ia",
        "dataset": dataset,
        "direction": direction,
        "train_fraction": train_fraction,
        "seed": seed,
        "run_col": run_col,
        "vehicle_col": vehicle_col,
        "n_vehicles_total": len(keys),
        "n_train": len(train_keys),
        "n_eval": len(eval_keys),
        "train_vehicles": [list(k) for k in sorted(train_keys)],
        "eval_vehicles": [list(k) for k in sorted(eval_keys)],
    }


def save_split_manifest(manifest: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return path


def trajectory_vehicle_key(rec: dict) -> VehicleKey:
    run_id = int(rec["run_id"])
    vid = rec.get("vehicle_id", rec.get("object_ID", rec.get("id")))
    if vid is None:
        raise KeyError("Trajectory record missing vehicle id (vehicle_id / object_ID / id)")
    return vehicle_key(run_id, int(vid))


def split_trajectories_by_manifest(
    trajectories: List[dict],
    manifest: Dict[str, Any],
) -> Tuple[List[dict], List[dict]]:
    train_keys = train_vehicle_keys(manifest)
    eval_keys = eval_vehicle_keys(manifest)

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
            f"[SPLIT WARN] {unknown} trajectories not in manifest "
            f"(train={len(tr_train)}, eval={len(tr_eval)})"
        )
    return tr_train, tr_eval


def split_scenarios_by_manifest(
    scenarios: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    train_keys = train_vehicle_keys(manifest)
    eval_keys = eval_vehicle_keys(manifest)

    train_scenarios: List[Dict[str, Any]] = []
    eval_scenarios: List[Dict[str, Any]] = []
    mixed = 0

    for sc in scenarios:
        vids = {vehicle_key(int(sc["run_id"]), int(v)) for v in sc["vehicle_ids"]}
        if vids <= train_keys:
            train_scenarios.append(sc)
        elif vids <= eval_keys:
            eval_scenarios.append(sc)
        else:
            mixed += 1

    return train_scenarios, eval_scenarios, mixed


def filter_dataframe_train_vehicles(
    df: pd.DataFrame,
    manifest: Dict[str, Any],
    *,
    run_col: str = "run_id",
    vehicle_col: str = "id",
) -> pd.DataFrame:
    train_keys = train_vehicle_keys(manifest)
    keys = df.apply(
        lambda r: vehicle_key(int(r[run_col]), int(r[vehicle_col])),
        axis=1,
    )
    return df.loc[keys.isin(train_keys)].reset_index(drop=True)


def extract_bev_points(
    df: pd.DataFrame,
    *,
    lane_col: str = "lane_kf",
    lane_values: Tuple[int, ...] = (1,),
    x_col: str = "xloc_kf",
    y_col: str = "yloc_kf",
    run_col: str = "run_id",
    vehicle_col: str = "id",
    run_id_filter: Optional[Tuple[int, ...]] = None,
    train_only_manifest: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Extract (N, 2) BEV points for Voronoi site generation."""
    work = filter_dataframe_run_ids(df.copy(), run_id_filter, run_col=run_col)
    if lane_col in work.columns:
        work = work[work[lane_col].isin(lane_values)]

    if train_only_manifest is not None:
        work = filter_dataframe_train_vehicles(
            work, train_only_manifest, run_col=run_col, vehicle_col=vehicle_col
        )

    for col in (x_col, y_col):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[x_col, y_col])
    if work.empty:
        return np.empty((0, 2), dtype=np.float64)
    return work[[x_col, y_col]].to_numpy(dtype=np.float64)


def ensure_split_manifest(
    csv_path: Path,
    manifest_path: Optional[Path] = None,
    *,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    seed: int = DEFAULT_SEED,
    direction: str = "both",
    force: bool = False,
) -> Path:
    """
    Return path to the vehicle split manifest, creating it from *csv_path* if missing.

    Called automatically by ``run_all.py``, ``build_voronoi_grid.py``, ``khtm_model``,
    and the Chennai tools so you do not need a separate split step in normal use.
    """
    if not strict_split_enabled():
        raise RuntimeError("ensure_split_manifest() requires strict split mode (not legacy).")

    out = manifest_path or manifest_path_for_csv(csv_path)
    if out.exists() and not force:
        return out

    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot create split manifest — CSV missing: {csv_path}")

    run_id_filter = lebanon_run_ids_for_csv(csv_path)
    df = pd.read_csv(csv_path)
    if run_id_filter is not None:
        n_before = len(df)
        df = filter_dataframe_run_ids(df, run_id_filter)
        print(
            f"[SPLIT] Lebanon run_id filter {list(run_id_filter)}: "
            f"{n_before:,} -> {len(df):,} rows"
        )

    manifest = create_vehicle_split_manifest(
        df,
        train_fraction=train_fraction,
        seed=seed,
        dataset=csv_path.stem,
        direction=direction,
    )
    if run_id_filter is not None:
        manifest["run_id_filter"] = list(run_id_filter)
    save_split_manifest(manifest, out)
    print("Vehicle-level split manifest")
    print(f"  Input   : {csv_path}")
    print(f"  Output  : {out}")
    print(f"  Protocol: {manifest['protocol']}")
    print(
        f"  Vehicles: total={manifest['n_vehicles_total']:,}  "
        f"train={manifest['n_train']:,}  eval={manifest['n_eval']:,}  "
        f"(fraction={train_fraction}, seed={seed})"
    )
    return out


def _parse_cli_args() -> "argparse.Namespace":
    import argparse

    p = argparse.ArgumentParser(
        description="Create or refresh the vehicle-level train/eval split manifest.",
    )
    p.add_argument(
        "--dataset",
        choices=("lebanon", "chennai"),
        default=None,
        help="Shortcut: lebanon → Final_Lebanon_Data.csv, chennai → Final_Chennai_Data.csv.",
    )
    p.add_argument(
        "--input", type=Path, default=None,
        help="Trajectory CSV (default: Lebanon or --dataset).",
    )
    p.add_argument(
        "--output", type=Path, default=None,
        help="Manifest JSON (default: <input_stem>_split_manifest.json).",
    )
    p.add_argument(
        "--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION,
        help="Train vehicle fraction (default 0.8).",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default 42).")
    p.add_argument(
        "--direction", type=str, default="both",
        help="Metadata label (use 'A' for single-direction Chennai).",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Overwrite an existing manifest.",
    )
    args = p.parse_args()

    if args.dataset == "chennai":
        args.input = args.input or DEFAULT_CHENNAI_CSV
        if args.direction == "both":
            args.direction = "A"
    else:
        args.input = args.input or DEFAULT_LEBANON_CSV

    return args


def main() -> None:
    args = _parse_cli_args()
    out = args.output or manifest_path_for_csv(args.input)
    ensure_split_manifest(
        args.input,
        out,
        train_fraction=args.train_fraction,
        seed=args.seed,
        direction=args.direction,
        force=args.force,
    )


if __name__ == "__main__":
    main()
