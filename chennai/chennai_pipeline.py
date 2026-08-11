"""
chennai_pipeline.py
====================
Shared Chennai pipeline steps: Voronoi → trajectories → tracks → KHTM.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from chennai_config import (
    CHENNAI_TIME_SCALE_HZ,
    DATA_CSV,
    DEFAULT_IA_MAXITER,
    DEFAULT_MAX_SCENARIOS_PER_ITER,
    DEFAULT_POPSIZE,
    DEFAULT_SA_MAXITER,
    DIRECTION,
    LANE_VALUES,
    DOWNSAMPLE_MAX_PER_CELL,
    PROJECT_ROOT,
    SPLIT_MANIFEST,
    apply_chennai_khtm_constants,
    chennai_khtm_root,
    ensure_chennai_manifest,
    extract_bev_points,
    load_split_manifest,
    load_khtm_module,
    patch_khtm_paths,
    pipeline_complete,
    khtm_complete,
)

_cache: Dict[str, object] = {}


def configure_runtime(
    *,
    train_only_voronoi: bool = True,
    use_vehicle_split: bool = True,
) -> None:
    _cache["train_only_voronoi"] = train_only_voronoi
    _cache["use_vehicle_split"] = use_vehicle_split


def clear_data_cache() -> None:
    for key in ("df", "points_A_train", "points_A_all", "khtm_mod"):
        _cache.pop(key, None)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except Exception:
        sys.modules.pop(name, None)
        raise
    mod.plt.show = lambda: None  # type: ignore[method-assign]
    return mod


def _get_voronoi_mod():
    if "voronoi_mod" not in _cache:
        _cache["voronoi_mod"] = _load_module(
            "build_voronoi_grid", PROJECT_ROOT / "build_voronoi_grid.py",
        )
    return _cache["voronoi_mod"]


def _get_traj_mod():
    if "traj_mod" not in _cache:
        _cache["traj_mod"] = _load_module(
            "encode_cell_trajectories", PROJECT_ROOT / "encode_cell_trajectories.py",
        )
    return _cache["traj_mod"]


def _get_khtm_mod():
    if "khtm_mod" not in _cache:
        sys.modules.pop("khtm_model", None)
        mod = load_khtm_module(reset=True)
        _cache["khtm_mod"] = mod
    return _cache["khtm_mod"]


def _get_dataframe() -> pd.DataFrame:
    if "df" in _cache:
        return _cache["df"]  # type: ignore[return-value]

    print("\n[INIT] Loading Chennai CSV...")
    if not DATA_CSV.exists():
        raise FileNotFoundError(
            f"{DATA_CSV} not found — run chennai/prepare_chennai_dataset.py first."
        )
    traj_mod = _get_traj_mod()
    df = pd.read_csv(DATA_CSV)
    for col in [
        traj_mod.COL_LANE, traj_mod.COL_RUN, traj_mod.COL_ID,
        traj_mod.COL_TIME, traj_mod.COL_SPEED, traj_mod.COL_ACCEL,
        traj_mod.COL_X, traj_mod.COL_Y,
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[
        traj_mod.COL_ID, traj_mod.COL_TIME, traj_mod.COL_X, traj_mod.COL_Y,
        traj_mod.COL_LANE, traj_mod.COL_SPEED, traj_mod.COL_ACCEL,
    ])
    _cache["df"] = df
    print(
        f"[INIT] DataFrame cached: {len(df):,} rows, "
        f"{df.groupby([traj_mod.COL_RUN, traj_mod.COL_ID]).ngroups:,} tracks, "
        f"runs={sorted(df[traj_mod.COL_RUN].unique().tolist())}"
    )
    return df


def _get_raw_points_a(*, train_only: bool = True) -> np.ndarray:
    cache_key = "points_A_train" if train_only else "points_A_all"
    if cache_key in _cache:
        return _cache[cache_key]  # type: ignore[return-value]

    df = _get_dataframe()
    if train_only:
        ensure_chennai_manifest()
        manifest = load_split_manifest(SPLIT_MANIFEST)
        points = extract_bev_points(df, train_only_manifest=manifest)
        print(f"[INIT] Train-only BEV points cached: {len(points):,}")
    else:
        mod = _get_voronoi_mod()
        cfg = mod.IngestionConfig(
            root_dir=str(PROJECT_ROOT / "Data"),
            include_filenames=("Final_Chennai_Data",),
            run_id_filter=None,
            subsample_mode="grid",
            plot_save_dir=None,
            mask_image_dir_A=None,
            mask_image_dir_B=None,
        )
        points_A, _, _ = mod.prepare_points_for_dbscan(cfg)
        points = points_A
        print(f"[INIT] All-data BEV points cached: A={len(points):,} (legacy)")

    _cache[cache_key] = points
    return points


def init_data(*, train_only_voronoi: bool = True) -> None:
    configure_runtime(train_only_voronoi=train_only_voronoi)
    _get_raw_points_a(train_only=train_only_voronoi)
    _get_dataframe()


def run_voronoi(cell_size: int, work_dir: Path) -> bool:
    out_json = work_dir / "voronoi_cells" / f"voronoi_direction_{DIRECTION}.json"
    if out_json.exists():
        print(f"  [SKIP] Voronoi exists: {out_json.relative_to(PROJECT_ROOT)}")
        return True

    print(f"\n  [CELL {cell_size} m] Building Voronoi (downsample_cell={cell_size})...")
    t0 = time.perf_counter()
    mod = _get_voronoi_mod()
    points = _get_raw_points_a(train_only=_cache.get("train_only_voronoi", True))

    plots_dir = work_dir / "voronoi_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    mod.stepD_dbscan_voronoi_for_direction(
        points=points,
        direction=DIRECTION,
        eps=5.0,
        min_samples=2,
        show_points=False,
        max_points_for_dbscan=200_000,
        use_grid_downsample=True,
        downsample_cell=float(cell_size),
        downsample_max_per_cell=DOWNSAMPLE_MAX_PER_CELL,
        use_grid_centroids_only=True,
        save_path=plots_dir / f"voronoi_direction_{DIRECTION}.png",
        save_path_mask=None,
        save_dpi=150,
        save_fmt="png",
        export_npz_path=None,
        export_json_path=out_json,
        voronoi_max_area_multiplier=10.0,
    )
    print(f"  [CELL {cell_size} m] Voronoi done in {time.perf_counter() - t0:.1f}s")
    return out_json.exists()


def run_trajectory_mapping(cell_size: int, work_dir: Path) -> bool:
    out_json = work_dir / "cell_trajectories" / f"trajectories_direction_{DIRECTION}.json"
    if out_json.exists():
        print(f"  [SKIP] Trajectories exist: {out_json.relative_to(PROJECT_ROOT)}")
        return True

    voronoi_json = work_dir / "voronoi_cells" / f"voronoi_direction_{DIRECTION}.json"
    if not voronoi_json.exists():
        print(f"  [ERROR] Missing Voronoi JSON: {voronoi_json}")
        return False

    print(f"\n  [CELL {cell_size} m] Encoding cell trajectories...")
    t0 = time.perf_counter()
    traj_mod = _get_traj_mod()
    traj_mod.process_direction(
        direction=DIRECTION,
        voronoi_json=voronoi_json,
        df=_get_dataframe(),
        lane_values=LANE_VALUES,
        bg_image_path=None,
        output_dir=work_dir / "cell_trajectories",
        plots_dir=work_dir / "voronoi_plots" / "trajectory_samples",
    )
    print(f"  [CELL {cell_size} m] Trajectory encoding done in {time.perf_counter() - t0:.1f}s")
    return out_json.exists()


def _load_voronoi_lookup(path: Path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    centroids = np.array(data["centroids"], dtype=float)
    polygons = [np.array(p, dtype=float) for p in data["polygons"]]
    paths = [MplPath(poly) for poly in polygons]
    bboxes = []
    for poly in polygons:
        bboxes.append((
            float(np.min(poly[:, 0])), float(np.max(poly[:, 0])),
            float(np.min(poly[:, 1])), float(np.max(poly[:, 1])),
        ))
    return centroids, paths, bboxes


def _find_cell(x: float, y: float, centroids, paths, bboxes) -> int:
    for idx, (path, bb) in enumerate(zip(paths, bboxes)):
        xmin, xmax, ymin, ymax = bb
        if x < xmin or x > xmax or y < ymin or y > ymax:
            continue
        if path.contains_point((x, y)):
            return idx
    d = np.linalg.norm(centroids - np.array([x, y]), axis=1)
    return int(np.argmin(d))


def build_tracks_with_cells(cell_size: int, work_dir: Path) -> bool:
    out_csv = work_dir / "tracks_with_cells.csv"
    if out_csv.exists():
        print(f"  [SKIP] tracks_with_cells exists: {out_csv.relative_to(PROJECT_ROOT)}")
        return True

    voronoi_json = work_dir / "voronoi_cells" / f"voronoi_direction_{DIRECTION}.json"
    if not voronoi_json.exists():
        print(f"  [ERROR] Missing Voronoi JSON: {voronoi_json}")
        return False

    print(f"\n  [CELL {cell_size} m] Building tracks_with_cells.csv...")
    t0 = time.perf_counter()
    df = _get_dataframe().copy()
    df = df.rename(columns={
        "id": "object_ID",
        "xloc_kf": "x",
        "yloc_kf": "y",
        "speed_kf": "speed",
        "acceleration_kf": "acceleration",
    })
    df["object_ID"] = df["object_ID"].astype(int)
    df["run_id"] = df["run_id"].astype(int)
    df = df.sort_values(["run_id", "object_ID", "time"]).reset_index(drop=True)

    # Ensure speed/accel match positions (Excel long-speed is ~0.5× |Δxy|/Δt).
    from prepare_chennai_dataset import recompute_kinematics_from_positions
    kin = recompute_kinematics_from_positions(
        df.rename(columns={"object_ID": "id", "x": "xloc_kf", "y": "yloc_kf"}),
        id_cols=("run_id", "id"),
        x_col="xloc_kf",
        y_col="yloc_kf",
        t_col="time",
    )
    df["speed"] = kin["speed_kf"].to_numpy(dtype=float)
    df["acceleration"] = kin["acceleration_kf"].to_numpy(dtype=float)

    df["frame_ID"] = np.round(df["time"] * CHENNAI_TIME_SCALE_HZ).astype(int)
    df["direction"] = DIRECTION

    centroids, paths, bboxes = _load_voronoi_lookup(voronoi_json)
    cell_ids = [
        _find_cell(float(row["x"]), float(row["y"]), centroids, paths, bboxes)
        for _, row in df.iterrows()
    ]
    df["cell_id"] = np.array(cell_ids, dtype=int)

    out = df[[
        "frame_ID", "object_ID", "direction", "x", "y",
        "speed", "acceleration", "cell_id", "run_id", "time",
    ]].copy()
    out.to_csv(out_csv, index=False)
    print(
        f"  [CELL {cell_size} m] Saved {len(out):,} rows → "
        f"{out_csv.relative_to(PROJECT_ROOT)} ({time.perf_counter() - t0:.1f}s)"
    )
    return True


def _khtm_output_paths(work_dir: Path) -> tuple[Path, Path]:
    root = chennai_khtm_root(work_dir)
    sa_metrics = (
        root / f"direction_{DIRECTION}"
        / "single_agent" / f"metrics_direction{DIRECTION}.json"
    )
    ia_eval = (
        root / f"direction_{DIRECTION}"
        / "scenario_evaluation" / f"scenario_evaluation_direction{DIRECTION}.json"
    )
    return sa_metrics, ia_eval


def run_khtm_pipeline(
    cell_size: int,
    work_dir: Path,
    *,
    sa_only: bool = False,
    sa_maxiter: int = DEFAULT_SA_MAXITER,
    ia_maxiter: int = DEFAULT_IA_MAXITER,
    popsize: int = DEFAULT_POPSIZE,
    max_scenarios_per_iter: int = DEFAULT_MAX_SCENARIOS_PER_ITER,
    run_final_eval: bool = True,
) -> bool:
    sa_metrics, ia_eval = _khtm_output_paths(work_dir)
    if sa_metrics.exists() and (sa_only or ia_eval.exists()):
        print(f"  [SKIP] KHTM outputs exist for cell_size={cell_size}")
        return True

    khtm = _get_khtm_mod()
    patch_khtm_paths(
        khtm, work_dir,
        use_vehicle_split=_cache.get("use_vehicle_split", True),
    )
    apply_chennai_khtm_constants(khtm)

    if not (work_dir / "tracks_with_cells.csv").exists():
        print("  [ERROR] tracks_with_cells.csv missing")
        return False

    try:
        if not sa_metrics.exists():
            print(f"\n  [CELL {cell_size} m] SA-KHTM calibration (maxiter={sa_maxiter})...")
            khtm.run_khtm_for_direction(
                DIRECTION,
                calibration_mode="single_agent",
                maxiter=sa_maxiter,
                popsize=popsize,
            )

        if not sa_only and not ia_eval.exists():
            print(f"\n  [CELL {cell_size} m] IA-KHTM calibration + scenario evaluation (maxiter={ia_maxiter})...")
            khtm.run_khtm_for_direction(
                DIRECTION,
                calibration_mode="interaction",
                maxiter=ia_maxiter,
                popsize=popsize,
                max_scenarios_per_iter=max_scenarios_per_iter,
            )
            if run_final_eval:
                # A+B cross-direction summary only; Chennai is Direction A only.
                print("  [SKIP] final_summary (requires Directions A and B)")
    except Exception:
        traceback.print_exc()
        return False

    return khtm_complete(work_dir, sa_only=sa_only)


def run_data_pipeline(
    cell_size: int,
    work_dir: Path,
    *,
    force: bool = False,
) -> bool:
    """Voronoi + trajectories + tracks_with_cells."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if not force and pipeline_complete(work_dir):
        print(f"  [SKIP] Data pipeline complete: {work_dir.relative_to(PROJECT_ROOT)}")
        return True

    for step_fn in (run_voronoi, run_trajectory_mapping, build_tracks_with_cells):
        if not step_fn(cell_size, work_dir):
            return False
    return pipeline_complete(work_dir)


def run_full_pipeline(
    cell_size: int,
    work_dir: Path,
    *,
    sa_only: bool = False,
    force: bool = False,
    sa_maxiter: int = DEFAULT_SA_MAXITER,
    ia_maxiter: int = DEFAULT_IA_MAXITER,
    popsize: int = DEFAULT_POPSIZE,
    max_scenarios_per_iter: int = DEFAULT_MAX_SCENARIOS_PER_ITER,
    run_final_eval: bool = True,
) -> bool:
    """Full Chennai pipeline for one cell size."""
    if force and work_dir.exists():
        import shutil
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if not run_data_pipeline(cell_size, work_dir, force=force):
        return False
    return run_khtm_pipeline(
        cell_size, work_dir,
        sa_only=sa_only,
        sa_maxiter=sa_maxiter,
        ia_maxiter=ia_maxiter,
        popsize=popsize,
        max_scenarios_per_iter=max_scenarios_per_iter,
        run_final_eval=run_final_eval,
    )


def extract_metrics(cell_size: int, work_dir: Path, *, sa_only: bool = False) -> Optional[dict]:
    """Extract summary metrics from a completed run."""
    voronoi_json = work_dir / "voronoi_cells" / f"voronoi_direction_{DIRECTION}.json"
    traj_json = work_dir / "cell_trajectories" / f"trajectories_direction_{DIRECTION}.json"
    sa_metrics_json, ia_eval_json = _khtm_output_paths(work_dir)

    required = [voronoi_json, traj_json, sa_metrics_json]
    if not sa_only:
        required.append(ia_eval_json)
    missing = [p for p in required if not p.exists()]
    if missing:
        for p in missing:
            print(f"  [WARN] Missing: {p.relative_to(PROJECT_ROOT)}")
        return None

    with open(voronoi_json, encoding="utf-8") as f:
        n_cells = len(json.load(f)["polygons"])
    with open(traj_json, encoding="utf-8") as f:
        traj_records = json.load(f)

    total_trans = intrazonal = 0
    origin_counts: Dict[int, int] = defaultdict(int)
    for rec in traj_records:
        seq = rec.get("cell_sequence", [])
        for k in range(len(seq) - 1):
            total_trans += 1
            if seq[k + 1] == seq[k]:
                intrazonal += 1
            origin_counts[seq[k]] += 1
    intrazonal_rate = intrazonal / total_trans if total_trans > 0 else 0.0
    avg_fij = total_trans / len(origin_counts) if origin_counts else 0.0

    total_points = sum(r.get("n_points", 0) for r in traj_records)
    total_cells_visited = sum(r.get("n_cells", 0) for r in traj_records)
    cpt = total_cells_visited / total_points if total_points > 0 else 0.0

    coverages = [
        r.get("road_coverage_pct") for r in traj_records
        if r.get("road_coverage_pct") is not None
    ]
    mean_coverage = float(np.mean(coverages)) if coverages else float("nan")
    pct_above_60 = (
        100.0 * sum(1 for c in coverages if c >= 60.0) / len(coverages)
        if coverages else float("nan")
    )

    with open(sa_metrics_json, encoding="utf-8") as f:
        sa = json.load(f)
    jsd = float(sa.get("jsd", float("nan")))
    avg_bleu_2 = float(sa.get("avg_bleu_2", float("nan")))
    gen_ent = float(sa.get("gen_entropy", float("nan")))
    ref_ent = float(sa.get("ref_entropy", float("nan")))
    ent_diff = (
        ref_ent - gen_ent
        if np.isfinite(gen_ent) and np.isfinite(ref_ent) else float("nan")
    )

    row: dict = {
        "cell_size": cell_size,
        "direction": DIRECTION,
        "n_cells": n_cells,
        "intrazonal_rate": round(intrazonal_rate, 6),
        "avg_fij": round(avg_fij, 4),
        "cpt": round(cpt, 6),
        "mean_coverage_pct": round(mean_coverage, 2),
        "pct_trajs_above_60": round(pct_above_60, 2),
        "sa_jsd": round(jsd, 6),
        "sa_bleu_2": round(avg_bleu_2, 6),
        "entropy_diff": round(ent_diff, 6),
    }

    if not sa_only and ia_eval_json.exists():
        with open(ia_eval_json, encoding="utf-8") as f:
            ia = json.load(f)
        real = ia.get("real") or {}
        gen_ia = ia.get("generated_with_interaction") or {}
        spatial_ia = ia.get("spatial_with_interaction") or {}
        row.update({
            "n_scenarios": int(ia.get("n_scenarios", 0)),
            "ia_bleu_2": round(float(ia.get("mean_per_agent_bleu2_vs_real_with_interaction", float("nan"))), 6),
            "ia_conflict_rate": round(float(gen_ia.get("conflict_rate", float("nan"))), 6),
            "real_conflict_rate": round(float(real.get("conflict_rate", float("nan"))), 6),
            "ia_mean_nn_m": round(float(gen_ia.get("mean_nn_distance", float("nan"))), 4),
            "ia_pairwise_w1": round(float(spatial_ia.get("pairwise_distance_w1", float("nan"))), 6),
            "ia_clearance_rate": round(float(spatial_ia.get("physical_clearance_violation_rate", float("nan"))), 6),
            "real_clearance_rate": round(float(real.get("physical_clearance_violation_rate", float("nan"))), 6),
        })

    return row
