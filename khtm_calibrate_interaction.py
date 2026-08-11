"""
khtm_calibrate_interaction.py
==============================
Run the IA-KHTM pipeline: calibrate interaction weights on multi-agent scenarios
using a random 80/20 scenario split (default). SA/Voronoi use the vehicle
manifest unless ``KHTM_LEGACY_SPLIT=1`` / ``run_all.py --legacy-split``.

Delegates to ``khtm_model.py``.  Single-agent parameters are loaded from
``khtm_outputs/calibrate_single_agent/`` (run ``khtm_calibrate_single_agent.py``
first if needed).

Outputs
-------
    khtm_outputs/direction_{A,B}/...
    khtm_outputs/final_summary/

Usage
-----
    python khtm_calibrate_interaction.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("khtm_model", _HERE / "khtm_model.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["khtm_model"] = _mod
_spec.loader.exec_module(_mod)

MAXITER = _mod.INTERACTION_CALIB_MAXITER
POPSIZE = 8
MAX_SCENARIOS_PER_ITER = 40

if __name__ == "__main__":
    manifest_path = _mod.resolve_vehicle_split_manifest()
    if manifest_path is not None:
        print(f"[SPLIT] Using vehicle manifest: {manifest_path}")

    for direction in ("A", "B"):
        _mod.run_khtm_for_direction(
            direction,
            calibration_mode="interaction",
            maxiter=MAXITER,
            popsize=POPSIZE,
            max_scenarios_per_iter=MAX_SCENARIOS_PER_ITER,
            vehicle_split_manifest=manifest_path,
        )
    out = _mod.OUTPUT_ROOT / _mod.RUN_LABEL if _mod.RUN_LABEL else _mod.OUTPUT_ROOT
    _mod.run_final_evaluation(out)
