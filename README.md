# IA-KHTM — Interaction-Aware Kinematic-Historic Transition Model

Code companion to:

> M. E. Rashidi, W. Sleiman, P. Beigi, M. S. Khoueiry, and S. Hamdar,
> “An Interaction-Aware Kinematic-Historic Transition Model for Weak-Lane
> Multi-Agent Trajectory Generation,”
> *IEEE Transactions on Intelligent Transportation Systems*, 2026.

IA-KHTM is an interpretable two-stage stochastic framework for **short-horizon
weak-lane multi-agent trajectory generation**. It combines data-adaptive Voronoi
discretization, single-agent movement-history and kinematic terms (SA-KHTM), and
interaction-aware synchronous multi-agent rollout (gap realism, close-proximity
control, and probabilistic cell sharing).

The repository reproduces the Lebanon (Directions A/B) and Chennai experiments,
including calibration, benchmarks (SDP, Social LSTM, Trajectron++), ablation,
comparison tables, and seed-robustness analysis.

---

## Table of Contents

- [Citation](#citation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Pipeline Scripts](#pipeline-scripts)
- [Model & Runners](#model--runners)
- [Benchmarks](#benchmarks)
- [Analysis](#analysis)
- [Data](#data)
- [Outputs](#outputs)
- [Dependencies](#dependencies)
- [License](#license)
- [References](#references)

---

## Citation

If you use this code or the IA-KHTM methodology, please cite the paper
(preferred) and this repository. Machine-readable metadata is in
[`CITATION.cff`](CITATION.cff); BibTeX is in [`CITATION.bib`](CITATION.bib).

```bibtex
@article{rashidi2026iakhtm,
  title   = {An Interaction-Aware Kinematic-Historic Transition Model for Weak-Lane Multi-Agent Trajectory Generation},
  author  = {Rashidi, Mohammad Emad and Sleiman, Wissam and Beigi, Pedram and Khoueiry, Michel S. and Hamdar, Samer},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  year    = {2026}
}
```

Benchmark methods used for comparison should be cited separately — see
[References](#references). Do **not** redistribute third-party PDF copies in
this repository; link to the publisher / DOI instead.

---

## Quick Start

### Recommended — single command

```bash
# Lebanon: KHTM → Benchmarks → Analysis (pipeline auto-skipped if outputs exist)
python run_all.py --skip-pipeline

# Faster ML benchmarks (Social LSTM + Trajectron++)
python run_all.py --skip-pipeline --lstm-fast

# GPU for Social LSTM + Trajectron++
python run_all.py --skip-pipeline --lstm-gpu 0

# Include Chennai (external validation) then Lebanon
python run_all.py --with-chennai --skip-pipeline

# Chennai only
python run_all.py --only chennai
# or: python run_all_chennai.py

# Re-run only one stage
python run_all.py --only khtm
python run_all.py --only benchmarks
python run_all.py --only analysis

# Keep going even if a stage fails
python run_all.py --skip-pipeline --continue-on-error
```

### Manual step-by-step (Lebanon)

```bash
# Stage 1 — Pipeline (build data structures)
python build_voronoi_grid.py
python build_tracks_with_cells.py
python encode_cell_trajectories.py

# Stage 2 — KHTM calibration
python khtm_calibrate_single_agent.py
python khtm_calibrate_interaction.py

# Stage 3 — Benchmarks
python Benchmarks/benchmark_self_driven_particle_calibrated.py
python Benchmarks/benchmark_social_lstm.py
python Benchmarks/benchmark_trajectron.py

# Stage 4 — Analysis
python Analysis/ablation_table.py
python Analysis/create_comparison_tables.py
python Analysis/seed_robustness.py
```

---

## Project Structure

```
.
├── LICENSE / CITATION.cff / CITATION.bib
├── requirements.txt
├── run_all.py                         # Master runner (Lebanon; optional Chennai)
├── run_all_chennai.py                 # Chennai-only orchestrator
├── data_split.py                      # Vehicle-level manifests + split helpers
│
├── build_voronoi_grid.py              # Pipeline 1 — grid-site Voronoi (δ = 8 m)
├── build_tracks_with_cells.py         # Pipeline 2 — GPS → cell_id
├── encode_cell_trajectories.py        # Pipeline 3 — cell sequences
│
├── khtm_model.py                      # Core IA-KHTM library
├── khtm_calibrate_single_agent.py     # SA-KHTM DE calibration
├── khtm_calibrate_interaction.py      # IA-KHTM DE calibration
│
├── Benchmarks/
│   ├── benchmark_self_driven_particle_calibrated.py   # SDP / MTM [1]
│   ├── benchmark_social_lstm.py                       # Social LSTM [2]
│   └── benchmark_trajectron.py                        # Trajectron++ [3]
│
├── Analysis/
│   ├── ablation_table.py              # Leave-one-out (paper Table VII)
│   ├── create_comparison_tables.py    # Paper tables (CSV + LaTeX)
│   ├── seed_robustness.py             # Seeds 42–51 (paper Tables V–VI)
│   └── secondary_table_metrics.py     # R_unsup / NLL_trans helpers
│
├── chennai/                           # Chennai prepare / pipeline / analysis shims
├── Data/                              # Raw CSVs + split manifests + ref images
├── voronoi_cells/                     # Lebanon Voronoi JSON + NPZ
├── cell_trajectories/                 # Encoded Lebanon trajectories
└── khtm_outputs/                      # All calibration, benchmark, analysis outputs
    └── chennai/                       # Chennai outputs
```

---

## Pipeline Scripts

### `build_voronoi_grid.py`

Reads `Data/Final_Lebanon_Data.csv` (run_id = 1 by default). Under the strict
protocol, Voronoi **sites are built from training vehicles only** (see
`data_split.py`). Occupied bins of an auxiliary square grid (side length
**δ = 8 m**) each contribute one site; a Voronoi tessellation is then clipped
and filtered. Directions A (`lane_kf=1`) and B (`lane_kf=2`) are processed
independently. (DBSCAN remains available as a legacy option; production runs
use grid sites, matching the paper.)

**Outputs:**
```
voronoi_cells/voronoi_direction_{A,B}.{json,npz}
voronoi_plots/voronoi_discretization/
```

### `build_tracks_with_cells.py`

Joins the raw trajectory CSV with the Voronoi geometry and adds a `cell_id`
column to every GPS sample.

**Output:** `Data/tracks_with_cells.csv` (also mirrored under `data/` if present)

### `encode_cell_trajectories.py`

Maps each vehicle GPS track to a visited-cell sequence (consecutive duplicate
labels removed) with coverage and speed/acceleration summaries. Single-agent
evaluation retains trajectories with **≥ 60%** estimated road-length coverage.

**Outputs:**
```
cell_trajectories/trajectories_direction_{A,B}.{json,csv}
```

### `data_split.py`

Strict evaluation protocol helpers:

- **Vehicle-level** 80/20 manifest for Voronoi construction and SA trajectories
  (`Data/Final_*_Data_split_manifest.json`).
- **Temporally blocked** 80/20 IA scenario split (cut at the 80th percentile of
  scenario start frames) with a one-horizon buffer so train/eval forecast
  windows do not overlap.

Set `KHTM_LEGACY_SPLIT=1` (or `run_all.py --legacy-split`) for the older random
protocol. Set `KHTM_LEGACY_IA_SPLIT=1` to restore only the random IA split.

---

## Model & Runners

### `run_all.py` — Master Runner

```
Stage 0  Chennai    — optional (--with-chennai / --only chennai)
Stage 1  Pipeline   — Voronoi, tracks with cells, encoded trajectories
Stage 2  KHTM       — SA calibration, then IA calibration
Stage 3  Benchmarks — SDP + Social LSTM + Trajectron++
Stage 4  Analysis   — ablation, comparison tables, seed robustness
```

| Flag | Effect |
|---|---|
| `--skip-pipeline` | Skip Stage 1 (auto-skipped if sentinel files exist) |
| `--skip-khtm` | Skip Stage 2 |
| `--skip-sa-calibration` | Reuse existing SA params |
| `--skip-benchmarks` | Skip Stage 3 |
| `--skip-analysis` | Skip Stage 4 |
| `--only STAGE` | `pipeline`, `khtm`, `benchmarks`, `analysis`, or `chennai` |
| `--with-chennai` | Run Chennai before Lebanon |
| `--lstm-fast` | Fast mode for Social LSTM and Trajectron++ |
| `--lstm-gpu ID` | CUDA device for ML benchmarks |
| `--lstm-direction A\|B\|both` | Limit ML benchmarks to one direction |
| `--legacy-split` | Legacy random SA / all-data Voronoi protocol |
| `--continue-on-error` | Continue after a failed step |
| `--force-pipeline` | Rebuild Stage 1 even if outputs exist |

**Log:** `khtm_outputs/run_all.log`

### `khtm_model.py` — Core Library

Imported by runners, benchmarks, and analysis (not intended as a CLI entrypoint).

**SA-KHTM parameters:** `w_R`, `w_hist_seq`, `w_lateral`, `w_uturn`, `w_inertia`,
`lambda_hist`, `tau`  
**IA-KHTM parameters:** `w_gap`, `w_conflict`, `cell_sharing_prob` (`p_share`)

Multi-agent scenarios: **7 agents**, **20 m** radius, source windows of
**60–120** frames. Evaluation horizon: **60** transition steps (Lebanon,
~6 s at 10 Hz) and **12** steps (Chennai, ~6 s at 2 Hz).

**Main outputs:** `khtm_outputs/direction_{A,B}/`

### `khtm_calibrate_single_agent.py`

Differential evolution minimizing **JSD + 0.5 × |ΔEntropy|** on the train
split (paper Eq. 12).

**Output:** `khtm_outputs/calibrate_single_agent/direction_{A,B}/sa_params_direction{X}.json`

### `khtm_calibrate_interaction.py`

Fixes SA params, then calibrates IA weights on the multi-agent **train**
scenarios. Objective: physical-interaction error + BLEU-2 terms with
sharing-drop and BLEU floor guards (paper Eqs. 19–20;
`ω_B = 0.75`, floors 0.40 / 0.46 for Lebanon A / B).

**Outputs:** `khtm_outputs/direction_{A,B}/`, `khtm_outputs/final_summary/`

---

## Benchmarks

All multi-agent benchmarks share the **same temporally blocked scenario pool**
as IA-KHTM (`build_real_interaction_scenarios` →
`split_ia_scenarios_train_eval`). Continuous model outputs are projected onto
the fixed Voronoi cells (point-in-polygon, nearest-centroid fallback) with
consecutive duplicate labels removed.

Please cite the original benchmark papers when reporting comparisons
([References](#references)).

### Reported metrics (paper)

| Setting | Paper tables | Metrics |
|---|---|---|
| Single-agent | Table III | JSD ↓, BLEU-2 ↑, \|ΔH\| ↓ |
| Calibrated params | Table IV | SA + IA parameter vectors |
| Multi-agent (Lebanon) | Table V | CSR, Mean NN, P10 NN, same-cell, BLEU-2, R_unsup, NLL_trans (SA/IA as mean ± std over seeds 42–51) |
| Multi-agent (Chennai) | Table VI | Same columns |
| Ablation | Table VII | Physical columns + E_phys + BLEU-2 |

R_unsup / NLL_trans are **feasibility diagnostics** (not IA objective terms).
ADE / FDE are **not** primary paper metrics (may still appear in diagnostic CSVs).

### `Benchmarks/benchmark_self_driven_particle_calibrated.py` — SDP Model

Physics-based mixed-traffic / self-driven particle model of Kanagaraj & Treiber
[1], with train-only DE calibration (60 train scenarios) of MTM / car-following
scales against the same physical-interaction error used for IA-KHTM.

```bash
python Benchmarks/benchmark_self_driven_particle_calibrated.py --de-workers -1
```

**Output:** `khtm_outputs/benchmarks/self_driven_particle/`

### `Benchmarks/benchmark_social_lstm.py` — Social LSTM

Social LSTM [2] with social pooling and bivariate Gaussian output.
Deterministic Gaussian-mean rollout is used for evaluation. Default training:
batch size 64, learning rate \(10^{-4}\), max 500 epochs, early-stopping patience 15.

```bash
python Benchmarks/benchmark_social_lstm.py
python Benchmarks/benchmark_social_lstm.py --fast
python Benchmarks/benchmark_social_lstm.py --gpu 0
```

**Output:** `khtm_outputs/benchmarks/social_lstm/` (or `social_lstm_fast/` with `--fast`)

### `Benchmarks/benchmark_trajectron.py` — Trajectron++

Trajectron++-style graph / CVAE baseline [3]: batched scene-graph training,
InfoVAE loss, mixed precision on CUDA. Evaluation uses the most-likely latent
mean rollout (not best-of-K). Same default training schedule as Social LSTM.

```bash
python Benchmarks/benchmark_trajectron.py
python Benchmarks/benchmark_trajectron.py --fast
python Benchmarks/benchmark_trajectron.py --gpu 0 --direction A
```

**Output:** `khtm_outputs/benchmarks/trajectron/` (or `trajectron_fast/` with `--fast`)

---

## Analysis

Requires calibrated parameter JSON from Stage 2 and, for rollout-based scripts,
saved evaluation rollouts under `khtm_outputs/`.

```
khtm_outputs/calibrate_single_agent/direction_{X}/sa_params_direction{X}.json
khtm_outputs/direction_{X}/interaction_params_direction{X}.json
khtm_outputs/direction_{X}/scenario_evaluation/rollouts_direction{X}.json
```

### `Analysis/ablation_table.py`

Fixed-parameter IA leave-one-out on the held-out eval split (paper **Table VII**):
SA-KHTM, without gap, without proximity, without sharing, and Full IA-KHTM.
Also writes SA leave-one-out and a \(p_{\mathrm{share}}\) sensitivity sweep.

**Output:** `khtm_outputs/Analysis/ablation/`

### `Analysis/create_comparison_tables.py`

Builds CSV + LaTeX comparison tables for single-agent and multi-agent settings
(paper Tables III / V style columns).

**Output:** `khtm_outputs/comparison_tables/`

### `Analysis/seed_robustness.py`

Fixed calibrated params and eval scenarios; varies only the rollout RNG seed
(**42–51**) for SA-KHTM and IA-KHTM (paper Tables V–VI).

**Output:** `khtm_outputs/Analysis/seed_robustness/`

### `Analysis/secondary_table_metrics.py`

Resolves **R_unsup** and **NLL_trans** from cached eval JSONs or rollouts.

Chennai counterparts live under `chennai/` and write to
`khtm_outputs/chennai/`.

---

## Data

Raw trajectory CSVs are **not** shipped in this repository. The two sites are
handled separately:

### Lebanon (primary study site)

Lebanon trajectory data will be published with a **separate companion paper**.
When that paper and its data release are available, this section will be updated
with the citation and download link. Until then, for access inquiries contact
the corresponding author: Mohammad Emad Rashidi (`m.rashidi@gwu.edu`).

Split manifests and reference images **are** tracked here so the train/eval
protocol stays fixed.

### Chennai (external validation)

Chennai is a **different**, previously published mixed-traffic dataset used only
for external validation. Please cite:

> V. Kanagaraj, G. Asaithambi, T. Toledo, and T.-C. Lee, “Trajectory data and
> flow characteristics of mixed traffic,” *Transportation Research Record*,
> no. 2491, pp. 1–11, 2015.
> (Also listed as [Reference 4](#references).)

Obtain / redistribute that data according to the original authors’ terms; this
repository only tracks the processed-file layout and split manifest used in our
experiments.

### Expected local layout

```
Data/
├── Final_Lebanon_Data.csv                 # Lebanon BEV trajectories (~10 Hz)
├── Final_Lebanon_Data_split_manifest.json # Tracked — vehicle-level train/eval keys
├── Final_Chennai_Data.csv                 # Chennai mixed traffic (~2 Hz)
├── Final_Chennai_Data_split_manifest.json # Tracked
├── Ref_Image_Direction_A.png              # Tracked
├── Ref_Image_Direction_B.png              # Tracked
└── tracks_with_cells.csv                  # Generated by build_tracks_with_cells.py
```

**Directions (Lebanon):** A (`lane_kf=1`), B (`lane_kf=2`), modeled independently.

---

## Outputs

Local runs write the full tree under `khtm_outputs/` (including large rollouts).
For GitHub we track only a **thin reproducibility slice**: calibrated parameter
JSONs, compact metrics, comparison tables, and ablation / seed-robustness
summaries. Rollouts, plots, and logs stay local (see `.gitignore`).

```
khtm_outputs/
├── calibrate_single_agent/direction_{A,B}/   # sa_params + SA metrics  ✓ tracked
├── direction_{A,B}/                          # IA params + eval summaries ✓
│   └── scenario_evaluation/rollouts_*.json   # large — local only
├── final_summary/                            # CSV summaries ✓
├── benchmarks/.../metrics_cell.json          # ✓ (rollouts local only)
├── Analysis/{ablation,seed_robustness}/      # ✓
├── comparison_tables/                        # ✓
└── chennai/                                  # same policy
```

---

## Dependencies

**Python 3.9+**

| Package | Version | Used by |
|---------|---------|---------|
| numpy | 2.4.3 | All stages |
| scipy | 1.17.1 | KHTM, analysis |
| pandas | 3.0.1 | Pipeline, KHTM, benchmarks, analysis |
| matplotlib | 3.10.8 | Plots |
| scikit-learn | 1.8.0 | Voronoi utilities |
| Pillow | 12.1.1 | Image backend |
| torch | 2.11.0 | Social LSTM and Trajectron++ only |

```bash
# CPU
pip install torch==2.11.0

# CUDA example (12.1)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Skip PyTorch if you only run KHTM, the SDP benchmark, and analysis.

---

## License

This software is released under the [MIT License](LICENSE).
Copyright © 2026 Mohammad Emad Rashidi, Wissam Sleiman, Pedram Beigi,
Michel S. Khoueiry, and Samer Hamdar.

The associated IEEE article remains under IEEE copyright; this license covers
the software in this repository only.

---

## References

### Benchmark methods

Cite these works when you use or discuss the corresponding benchmark
implementations. `CITATION.cff` / `CITATION.bib` are reserved for **this**
project (IA-KHTM).

1. **SDP / mixed-traffic self-driven particle model**  
   V. Kanagaraj and M. Treiber, “Self-driven particle model for mixed traffic
   and other disordered flows,” *Physica A: Statistical Mechanics and its
   Applications*, vol. 509, pp. 1–11, 2018.
   [https://doi.org/10.1016/j.physa.2018.05.086](https://doi.org/10.1016/j.physa.2018.05.086)

2. **Social LSTM**  
   A. Alahi, K. Goel, V. Ramanathan, A. Robicquet, L. Fei-Fei, and S. Savarese,
   “Social LSTM: Human trajectory prediction in crowded spaces,” in *Proc. IEEE
   Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 961–971.
   [https://doi.org/10.1109/CVPR.2016.110](https://doi.org/10.1109/CVPR.2016.110)

3. **Trajectron++**  
   T. Salzmann, B. Ivanovic, P. Chakravarty, and M. Pavone, “Trajectron++:
   Dynamically-feasible trajectory forecasting with heterogeneous data,” in
   *Proc. European Conference on Computer Vision (ECCV)*, 2020.
   [https://doi.org/10.1007/978-3-030-58523-5_40](https://doi.org/10.1007/978-3-030-58523-5_40)

### Datasets

4. **Chennai mixed-traffic trajectories** (external validation)  
   V. Kanagaraj, G. Asaithambi, T. Toledo, and T.-C. Lee, “Trajectory data
   and flow characteristics of mixed traffic,” *Transportation Research Record*,
   no. 2491, pp. 1–11, 2015.

5. **Lebanon trajectories** — to be cited via the companion data paper when
   published (see [Data](#data)).
