"""
chennai_config.py
=================
Shared Chennai dataset constants, path layout, and khtm_model patching.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_root_data_split():
    """Import project-root ``data_split.py`` (avoid any local ``data_split`` shadowing)."""
    name = "_project_data_split"
    if name in sys.modules:
        return sys.modules[name]
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "data_split.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    sys.modules[name] = mod
    return mod


_ds = _load_root_data_split()


def ensure_root_data_split() -> Any:
    """Register project-root ``data_split`` as ``sys.modules['data_split']``."""
    sys.modules["data_split"] = _ds
    return _ds


DEFAULT_CHENNAI_CSV = _ds.DEFAULT_CHENNAI_CSV
DEFAULT_CHENNAI_MANIFEST = _ds.DEFAULT_CHENNAI_MANIFEST
ensure_split_manifest = _ds.ensure_split_manifest
extract_bev_points = _ds.extract_bev_points
load_split_manifest = _ds.load_split_manifest
strict_split_enabled = _ds.strict_split_enabled

CHENNAI_DIR = SCRIPT_DIR
DATA_CSV = DEFAULT_CHENNAI_CSV
SPLIT_MANIFEST = DEFAULT_CHENNAI_MANIFEST
DIRECTION = "A"
LANE_VALUES = (1,)

PRODUCTION_DIR = CHENNAI_DIR / "production"
SENSITIVITY_DIR = CHENNAI_DIR / "sensitivity_results"
VORONOI_CELLS_DIR = CHENNAI_DIR / "voronoi_cells"

# Model / benchmark / analysis outputs (pipeline intermediates stay under production/)
KHTM_OUTPUTS_CHENNAI = PROJECT_ROOT / "khtm_outputs" / "chennai"

# Grid step sizes (m) — Chennai road ~242 m × 11 m
DEFAULT_CELL_SIZE = 5  # canonical production / KHTM grid step
SWEEP_CELL_SIZES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)  # explicit sweeps only
DEFAULT_CELL_SIZES: Tuple[int, ...] = (DEFAULT_CELL_SIZE,)  # default single-size run
DOWNSAMPLE_MAX_PER_CELL = 1

# DE settings (match khtm_model: SA=120, IA=40)
DEFAULT_SA_MAXITER = 120
DEFAULT_IA_MAXITER = 40
DEFAULT_MAXITER = DEFAULT_IA_MAXITER  # backward compat for --maxiter (= IA only)
DEFAULT_POPSIZE = 8
DEFAULT_MAX_SCENARIOS_PER_ITER = 40

# Chennai 2 Hz → scenario horizons in cell steps (~same wall-clock as Lebanon 60/120 @ 10 Hz)
CHENNAI_TIME_SCALE_HZ = 2.0
CHENNAI_DT_S = 1.0 / CHENNAI_TIME_SCALE_HZ
CHENNAI_SCENARIO_MIN_STEPS = 12   # ~6 s @ 2 Hz
CHENNAI_SCENARIO_MAX_STEPS = 24   # ~12 s @ 2 Hz
CHENNAI_EVAL_HORIZON = 12         # ~6 s eval horizon

# Multi-agent scenario extraction (road ~220 m × 11 m; narrower local radius than Lebanon)
CHENNAI_SCENARIO_N_AGENTS = 7
CHENNAI_SCENARIO_RADIUS_M = 14.0

# Benchmark observation window (~5 s history @ 2 Hz; Lebanon uses T_OBS=20 @ 10 Hz ≈ 2 s)
CHENNAI_BENCHMARK_T_OBS = 10
CHENNAI_BENCHMARK_T_PRED = CHENNAI_EVAL_HORIZON

INTRAZONAL_THRESHOLD = 0.15
PLOT_DPI = 200

_PIPELINE_SENTINELS = (
    "voronoi_cells/voronoi_direction_A.json",
    "cell_trajectories/trajectories_direction_A.json",
    "tracks_with_cells.csv",
)


def cell_work_dir(cell_size: int, *, layout: str = "production") -> Path:
    """Return working directory for a cell size."""
    if layout == "production":
        return PRODUCTION_DIR
    if layout == "sensitivity":
        return SENSITIVITY_DIR / f"cell_{cell_size}"
    if layout == "voronoi_only":
        return VORONOI_CELLS_DIR / f"cell_{cell_size}"
    raise ValueError(f"Unknown layout: {layout}")


def pipeline_sentinels(work_dir: Path) -> Tuple[Path, ...]:
    return tuple(work_dir / rel for rel in _PIPELINE_SENTINELS)


def pipeline_complete(work_dir: Path) -> bool:
    return all(p.exists() for p in pipeline_sentinels(work_dir))


def chennai_khtm_root(work_dir: Path) -> Path:
    """Return KHTM/benchmark/analysis output root for a Chennai work directory.

    Production writes to ``khtm_outputs/chennai/``. Sensitivity (and other)
    work dirs keep outputs under ``<work_dir>/khtm_outputs/``.
    """
    if work_dir.resolve() == PRODUCTION_DIR.resolve():
        return KHTM_OUTPUTS_CHENNAI
    return work_dir / "khtm_outputs"


def khtm_complete(work_dir: Path, *, sa_only: bool = False) -> bool:
    root = chennai_khtm_root(work_dir)
    sa_metrics = (
        root / f"direction_{DIRECTION}"
        / "single_agent" / f"metrics_direction{DIRECTION}.json"
    )
    ia_eval = (
        root / f"direction_{DIRECTION}"
        / "scenario_evaluation" / f"scenario_evaluation_direction{DIRECTION}.json"
    )
    if not sa_metrics.exists():
        return False
    return sa_only or ia_eval.exists()


def ensure_chennai_manifest() -> Path:
    ensure_split_manifest(DATA_CSV, SPLIT_MANIFEST, direction=DIRECTION)
    return SPLIT_MANIFEST


def apply_chennai_khtm_constants(khtm: Any) -> None:
    khtm.SCENARIO_MIN_FUTURE_STEPS = CHENNAI_SCENARIO_MIN_STEPS
    khtm.SCENARIO_MAX_FUTURE_STEPS = CHENNAI_SCENARIO_MAX_STEPS
    khtm.SCENARIO_FUTURE_HORIZON = CHENNAI_SCENARIO_MAX_STEPS
    khtm.SCENARIO_SIM_MAX_STEPS = CHENNAI_SCENARIO_MAX_STEPS
    khtm.SCENARIO_N_AGENTS = CHENNAI_SCENARIO_N_AGENTS
    khtm.SCENARIO_RADIUS_M = CHENNAI_SCENARIO_RADIUS_M
    khtm.BENCHMARK_EVAL_HORIZON = CHENNAI_EVAL_HORIZON
    patch_khtm_scenario_builder(khtm)


def chennai_scenario_kwargs(khtm: Any) -> Dict[str, Any]:
    """Keyword args for ``build_real_interaction_scenarios`` (explicit — fn defaults are fixed at import)."""
    return {
        "n_agents": int(khtm.SCENARIO_N_AGENTS),
        "radius_m": float(khtm.SCENARIO_RADIUS_M),
        "future_horizon": int(khtm.SCENARIO_MAX_FUTURE_STEPS),
        "min_future_steps": int(khtm.SCENARIO_MIN_FUTURE_STEPS),
        "max_future_steps": int(khtm.SCENARIO_MAX_FUTURE_STEPS),
    }


def patch_khtm_scenario_builder(khtm: Any) -> None:
    """Ensure bare ``build_real_interaction_scenarios(df, dir)`` calls use Chennai horizons/spatial params."""
    if getattr(khtm, "_chennai_scenario_builder_patched", False):
        return
    _orig = khtm.build_real_interaction_scenarios

    def _build(df, direction, **kwargs):
        merged = {**chennai_scenario_kwargs(khtm), **kwargs}
        return _orig(df, direction, **merged)

    khtm.build_real_interaction_scenarios = _build
    khtm._chennai_scenario_builder_patched = True


def patch_khtm_paths(
    khtm: Any,
    work_dir: Path,
    *,
    use_vehicle_split: bool = True,
) -> None:
    vor = work_dir / "voronoi_cells" / f"voronoi_direction_{DIRECTION}.json"
    traj = work_dir / "cell_trajectories" / f"trajectories_direction_{DIRECTION}.json"
    khtm.OUTPUT_ROOT = chennai_khtm_root(work_dir)
    khtm.RUN_LABEL = ""
    khtm.VORONOI_JSON = {"A": vor, "B": vor}
    khtm.TRAJ_JSON = {"A": traj, "B": traj}
    khtm.RAW_TRACKS_PATH = work_dir / "tracks_with_cells.csv"
    khtm.RAW_TRACKS_RUN_ID_FILTER = None
    if use_vehicle_split and strict_split_enabled() and SPLIT_MANIFEST.exists():
        khtm.VEHICLE_SPLIT_MANIFEST_PATH = SPLIT_MANIFEST
    else:
        khtm.VEHICLE_SPLIT_MANIFEST_PATH = None
    khtm.SOURCE_TRAJECTORY_CSV = DATA_CSV


def load_khtm_module(*, reset: bool = True) -> Any:
    """Load khtm_model with Chennai scenario horizons applied."""
    if reset:
        sys.modules.pop("khtm_model", None)
    ensure_root_data_split()
    spec = importlib.util.spec_from_file_location(
        "khtm_model", PROJECT_ROOT / "khtm_model.py",
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["khtm_model"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    mod.plt.show = lambda: None  # type: ignore[method-assign]
    apply_chennai_khtm_constants(mod)
    return mod


def get_patched_khtm(work_dir: Path, *, use_vehicle_split: bool = True) -> Any:
    khtm = load_khtm_module(reset=True)
    patch_khtm_paths(khtm, work_dir, use_vehicle_split=use_vehicle_split)
    return khtm


def pick_best_cell_size_from_summary(
    summary_csv: Optional[Path] = None,
) -> Optional[int]:
    """Pick cell size with lowest SA JSD among intrazonal-OK rows."""
    path = summary_csv or (SENSITIVITY_DIR / "sensitivity_summary.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty or "sa_jsd" not in df.columns:
        return None
    valid = df.dropna(subset=["sa_jsd"])
    if "intrazonal_rate" in valid.columns:
        ok = valid[valid["intrazonal_rate"] < INTRAZONAL_THRESHOLD]
        if not ok.empty:
            valid = ok
    best = valid.loc[valid["sa_jsd"].idxmin()]
    return int(best["cell_size"])


def promote_cell_size(
    cell_size: int,
    *,
    source_dir: Optional[Path] = None,
    dest_dir: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Copy a completed sensitivity run into the canonical production folder."""
    import shutil

    src = source_dir or (SENSITIVITY_DIR / f"cell_{cell_size}")
    dst = dest_dir or PRODUCTION_DIR
    if not pipeline_complete(src):
        raise FileNotFoundError(
            f"Incomplete pipeline outputs under {src} — run the sweep for cell_size={cell_size} first."
        )
    if dst.exists():
        if not force:
            if pipeline_complete(dst):
                print(f"[PROMOTE] Production folder already complete: {dst}")
                return dst
            raise FileExistsError(
                f"{dst} exists but is incomplete — use --force-pipeline to replace."
            )
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"[PROMOTE] cell_size={cell_size} m  {src.relative_to(PROJECT_ROOT)} → {dst.relative_to(PROJECT_ROOT)}")
    return dst
