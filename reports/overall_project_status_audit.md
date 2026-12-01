# EASTKB Project — Complete Current Status & Frontend Synchronization Audit

**Project Location:** `C:\Users\HP\dmassignment`  
**Audit Date:** 2026-12-01  
**Audit Mode:** Strictly Read-Only (zero source edits, zero checkpoint edits, zero training runs)

---

## 1. Executive Summary

The EASTKB project has a **working PyTorch/CUDA training and inference backend** (`eas.py`, `stfe.py`, `trkb.py`, `eastkb_system.py`, `smd_pipeline.py`, `train_smd.py`) that has been trained sequentially on SMD `machine-1-1` up to **100 total epochs** (`smoke5` → `ep40` → `ep100`). However:

1. **Model Validation Status:** As documented in [`reports/epoch40_epoch100_three_issue_forensic_audit.md`](file:///c:/Users/HP/dmassignment/reports/epoch40_epoch100_three_issue_forensic_audit.md), the Epoch-100 model **has NOT reproduced the intended EASTKB behavior**. All three Knowledge Bases collapsed in attention (`eff_slots`: Normal `1.29`, Abnormal `2.51`, General `1.00`), `AdaptiveFusion` saturates to route EAS-abnormal queries to General KB slot `#85` (`β = 0.995`), and `STFE` collapses intra-window temporal variance `1,102×` while `stfe.fusion` attenuates the TS pathway by `97.4%`. Earlier test-set inspections (`smoke5`, `ep40`, `ep100` post-training printouts, and `dashboard_service.py` inference) are **exploratory only**.
2. **Frontend/Dashboard Synchronization Status:** The Streamlit dashboard ([`app.py`](file:///c:/Users/HP/dmassignment/app.py) + [`dashboard_service.py`](file:///c:/Users/HP/dmassignment/dashboard_service.py)) is **severely out of sync** with the project:
   - Its default checkpoint (`checkpoints/eastkb_smd_machine-1-1/`) is **labeled "Epoch 23"** in `app.py`, but the actual file on disk is a **1-epoch legacy checkpoint** (`completed_epochs=1`, `best_loss=12.7883`) overwritten in git commit `02c3852`.
   - It **does not expose `smoke5`, `ep40`, or `ep100`** in `CHECKPOINT_CHOICES`.
   - Multiple pages display **hardcoded Epoch-23 / legacy metrics** (`"0.5417"` AUROC, `"0.0000"` F1, `"after 23 epochs"`, `"Epochs 1–23"`, `"Normal KB and Abnormal KB attention remained uniform"`) that contradict both the loaded Epoch-1 file and Epoch-100 reality.
   - `page_training_evaluation()` **ignores** the sidebar checkpoint selector and always loads `DEFAULT_HISTORY_JSON` (1 epoch) and `DEFAULT_LOSS_PLOT`, while omitting `train_balance`, `train_align`, and all 6 entropy metrics.

---

## 2. Overall Project Completion Status

| Workstream | Status | Notes |
| :--- | :---: | :--- |
| **Environment & CUDA Setup (`.venv`)** | **Complete** | Python `3.12.6`, `torch 2.14.1+cu126`, RTX 4050 GPU verified. |
| **SMD `machine-1-1` Data Pipeline** | **Complete** | Official `OmniAnomaly` files in `data/SMD/`; 80/20 split, train-only normalization, `28,479 × 38`. |
| **Core Model & Training Pipeline** | **Implemented, Unvalidated** | Runs end-to-end on CUDA (`~13.3 s/epoch`), but exhibits 3 verified failure modes at Ep 100. |
| **Checkpoints (`smoke5`, `ep40`, `ep100`)** | **Complete** | All 3 experiment directories intact and loadable. |
| **Forensic Audit (`ep40` vs `ep100`)** | **Complete** | Consolidated in `reports/epoch40_epoch100_three_issue_forensic_audit.md`. |
| **Unit Test Suite (`pytest`)** | **47 / 48 Passing** | 1 test (`test_full_training_graph_gradient_participation`) fails on CUDA due to CPU tensor in test; **0 dashboard tests**. |
| **Streamlit Dashboard (`app.py`)** | **Outdated / Desynced** | Runs syntactically (`Streamlit 1.67.0`), but points to Epoch-1 legacy dir, hardcodes Ep-23 text, and omits `ep100` & forensic findings. |
| **Multi-Dataset Support (`MSL`, `SWaT`, `UCR`, `AIOps`, `ASD`)** | **Placeholder Only** | Listed in `DATASET_REGISTRY` as `Not yet integrated / not evaluated`; no data loaders or checkpoints exist. |

---

## 3. Project Architecture and File Structure

### 3.1 Major Directories & Entry Points
- **Application Entry Point (Dashboard):** [`app.py`](file:///c:/Users/HP/dmassignment/app.py) (Streamlit monolith; imports [`dashboard_service.py`](file:///c:/Users/HP/dmassignment/dashboard_service.py) directly in-process—no separate HTTP/FastAPI backend).
- **Training Entry Point:** [`train_smd.py`](file:///c:/Users/HP/dmassignment/train_smd.py) (CLI trainer for SMD `machine-1-1`).
- **`data/SMD/`:** `train/`, `test/`, `test_label/` (from `OmniAnomaly/ServerMachineDataset`, gitignored).
- **`checkpoints/`:**
  - `eastkb_smd_machine-1-1_smoke5/` (Epochs 1–5)
  - `eastkb_smd_machine-1-1_ep40/` (Epochs 6–40)
  - `eastkb_smd_machine-1-1_ep100/` (Epochs 41–100 — **latest**)
  - `eastkb_smd_machine-1-1/` (Overwritten to Epoch 1 in commit `02c3852` — **stale default target of dashboard**)
  - `eastkb_best_machine-1-1.pt` (1.08 MB legacy Epoch-1 checkpoint), `task588_interrupted_history.{csv,json}` (archived 14-epoch run).
- **`reports/`:** `eastkb_ep100_diagnostic/` (6 PNGs + JSON + `diagnostic_report.md`) and `epoch40_epoch100_three_issue_forensic_audit.md`.
- **`.venv/`:** Isolated Python `3.12.6` environment with CUDA PyTorch and dashboard packages.
- **`temp_omni/`:** Empty uninitialized git submodule (`Subproject commit 7fb0e0a`) — **obsolete/unused**.

### 3.2 Python Modules Classification

| File | Purpose | Status |
| :--- | :--- | :--- |
| [`eas.py`](file:///c:/Users/HP/dmassignment/eas.py) | Enhanced Anomaly Simulation (`EASConfig`, `EnhancedAnomalySimulation`) | **Active** — used in training & validation |
| [`stfe.py`](file:///c:/Users/HP/dmassignment/stfe.py) | Dual-path Spatio-Temporal Feature Extraction (`STFE`) | **Active** — used in training & inference |
| [`trkb.py`](file:///c:/Users/HP/dmassignment/trkb.py) | Triplet Knowledge Base, `AdditiveSimilarity`, `AdaptiveFusion`, losses, `anomaly_score` | **Active** — used in training & inference |
| [`eastkb_system.py`](file:///c:/Users/HP/dmassignment/eastkb_system.py) | `EASTKBSystemConfig`, `CompleteEASTKB`, `EASTKBTrainer` | **Active** — main orchestrator |
| [`smd_pipeline.py`](file:///c:/Users/HP/dmassignment/smd_pipeline.py) | SMD loader, 80/20 split, train-only scaling, sliding windows | **Active** — used by `train_smd.py` & `dashboard_service.py` |
| [`train_smd.py`](file:///c:/Users/HP/dmassignment/train_smd.py) | CLI training, validation calibration, post-training eval & plot | **Active** — main training entry point |
| [`dashboard_service.py`](file:///c:/Users/HP/dmassignment/dashboard_service.py) | In-process data/checkpoint/inference service for `app.py` | **Active, Desynced** — points to stale Epoch-1 paths |
| [`app.py`](file:///c:/Users/HP/dmassignment/app.py) | 5-page Streamlit UI | **Active, Outdated** — hardcoded Ep-23 text & stale defaults |
| [`eastkb.py`](file:///c:/Users/HP/dmassignment/eastkb.py) | Standalone early course re-implementation (`Config`, `Detector`, `sliding_windows`, `point_adjust`, `precision_recall_f1`) | **Partially Legacy** — `sliding_windows`, `point_adjust`, `precision_recall_f1` are imported by `smd_pipeline.py`/`train_smd.py`/`dashboard_service.py`; `Detector` class is unused by main pipeline |
| [`run_smd.py`](file:///c:/Users/HP/dmassignment/run_smd.py), [`run_demo.py`](file:///c:/Users/HP/dmassignment/run_demo.py) | Early scripts calling legacy `eastkb.Detector` | **Obsolete / Legacy** |
| [`explain_project.py`](file:///c:/Users/HP/dmassignment/explain_project.py), [`inspect_asd.py`](file:///c:/Users/HP/dmassignment/inspect_asd.py), [`draw_stfe_diagram.py`](file:///c:/Users/HP/dmassignment/draw_stfe_diagram.py), [`visualize_eas.py`](file:///c:/Users/HP/dmassignment/visualize_eas.py) | Standalone educational/inspection/diagram scripts | **Auxiliary / One-off utilities** |
| `test_*.py` (6 files) | 48 unit/integration tests | **Active** (47 pass, 1 CUDA test-bug fail) |

---

## 4. Backend Implementation Status

| Component | Implemented Functionality | Integrated in Main Pipeline? | Used in Training? | Used in Inference (`score_batch`)? | Known Gaps / Issues |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`eas.py`** | Intercept, quadratic+Gaussian disturbance, refactor (`S1–S6`) | Yes | Yes | No | CPU `torch.Generator` loop (`~47 ms/batch`); not used in inference. |
| **`stfe.py`** | `TemporalSpatialEncoder`, `SpatialTemporalEncoder`, `fusion` | Yes | Yes | Yes | At Ep 100, `intra_win_var` collapses `1,102×` and `fusion` attenuates TS path by `97.4%`. |
| **`trkb.py`** | 3 KBs (`300×128`), `AdditiveSimilarity`, `AdaptiveFusion`, 6 loss terms, `anomaly_score` | Yes | Yes | Partial (`anomaly_score` uses `self.normal` only) | `L_spar` > `L_balance` causes 1-slot collapse; `AdaptiveFusion` bypassed in `anomaly_score()`. |
| **`eastkb_system.py`** | `EASTKBTrainer.fit`, checkpointing, `STOP` flag, `_calibrate_score_statistics` | Yes | Yes | Yes | Works reliably on CUDA & CPU; `test_full_training_graph_gradient_participation` fails on CUDA due to test bug. |
| **`smd_pipeline.py`** | `load_smd_dataset` (`28,479×38`, 80/20 split, zero-var clamp) | Yes | Yes | Yes | Only `SMD` (`machine-1-1`) is implemented; `MSL`, `SWaT`, `UCR`, `AIOps`, `ASD` have no loaders. |
| **`dashboard_service.py`** | Checkpoint inspection, inference, `extract_kb_explorer_data`, history loading | Yes (for `app.py`) | No | Yes | Hardcodes `DEFAULT_CHECKPOINT_DIR = checkpoints/eastkb_smd_machine-1-1`; no experiment discovery; no STFE temporal diagnostics; no HTTP API. |

---

## 5. Training and Checkpoint Status

Inspected directly via `torch.load(..., map_location="cpu", weights_only=False)`:

| Directory / File | Status | `completed_epochs` | `best_epoch` / `best_loss` | Config Flags (`norm_repr`, `cross_cls`, `lam_bal`, `lam_align`) | Used by Frontend? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `checkpoints/eastkb_smd_machine-1-1_ep100/eastkb_best_machine-1-1.pt` | **Latest Completed** | **100** | `100` / **`0.3319`** | `True, True, 0.5, 1.0` | **NO** |
| `checkpoints/eastkb_smd_machine-1-1_ep100/eastkb_latest_machine-1-1.pt` | **Latest Completed** | **100** | `100` / `0.3319` | `True, True, 0.5, 1.0` | **NO** |
| `checkpoints/eastkb_smd_machine-1-1_ep40/eastkb_best_machine-1-1.pt` | Completed (intermediate) | 40 | `40` / `4.5864` | `True, True, 0.5, 1.0` | **NO** |
| `checkpoints/eastkb_smd_machine-1-1_smoke5/eastkb_best_machine-1-1.pt` | Completed (smoke) | 5 | `5` / `10.7873` | `True, True, 0.5, 1.0` | **NO** |
| `checkpoints/eastkb_smd_machine-1-1/eastkb_best_machine-1-1.pt` | **Stale / Overwritten** | **1** | `1` / `12.7883` | `None, None, None, None` | **YES (Default!)** |
| `checkpoints/eastkb_smd_machine-1-1/eastkb_latest_machine-1-1.pt` | **Stale / Overwritten** | **1** | `1` / `12.7883` | `None, None, None, None` | **YES (2nd choice)** |
| `checkpoints/eastkb_best_machine-1-1.pt` | Legacy | 1 | `1` / `None` | `None, None, None, None` | **YES (3rd choice)** |

* **Checkpoint Loading & Inference Compatibility:** Verified via `dashboard_service.py` that `ep100/eastkb_best_machine-1-1.pt` **loads and runs cleanly** (`run_smd_inference`: exploratory Raw AUROC `0.6478`, Raw F1 `0.4129`, PA F1 `0.6056` at $\xi=3.0$; `extract_kb_explorer_data`: `Normal H=0.2465`, `Abnormal H=2.7550`, `General H=7.4e-20`). The backend code works with `ep100`—the failure is strictly that `app.py` and `dashboard_service.py` still point to the old Epoch-1 directory and hardcode Epoch-23 text.

---

## 6. Forensic Investigation Status

[`reports/epoch40_epoch100_three_issue_forensic_audit.md`](file:///c:/Users/HP/dmassignment/reports/epoch40_epoch100_three_issue_forensic_audit.md) is complete and verified. **None** of its Epoch-100 findings are represented in the frontend:
- The dashboard does **not** mention TrKB 3-KB attention collapse (`Normal=1.29`, `Abnormal=2.51`, `General=1.00` effective slots at Ep 100); instead `app.py:935-937` states Normal and Abnormal KB attention remained uniform.
- The dashboard does **not** explain AdaptiveFusion gate saturation (`100%` tokens $>0.95$, routing abnormal inputs to General `#85`).
- The dashboard has **no** STFE temporal collapse metrics (`intra_win_var` `1,102×` drop, `stfe.fusion` `97.4%` TS suppression).
- The dashboard states `"Experimental"` (which is appropriately cautious for Ep 23), **but** displays hardcoded `"0.5417"` AUROC and `"F1 = 0.0000"` rather than dynamic status, and does not distinguish exploratory test-set inspection from unbiased final evaluation.

---

## 7. Frontend Page-by-Page Status (`app.py`)

| Page | Current Display | Data Source | Dynamic vs. Hardcoded | Reflects Ep 100? | Interactive Controls |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Sidebar** | Dataset (`SMD` + 5 unintegrated), Checkpoint (`Epoch 23` x2, `Epoch 1`), `Epochs: 1 / 100` | `DATASET_REGISTRY`, `CHECKPOINT_CHOICES`, `inspect_checkpoint_summary` | Labels hardcoded to `"Epoch 23"`; metrics dynamic from Epoch-1 file | **No** | `selectbox` works for the 3 listed checkpoints only |
| **A. Overview** | Header, Experimental banner (`0.5417`, `0.0000`, `23 epochs`), 4 metric cards, pipeline diagram, table, 4 nav buttons | `ckpt_summary` + hardcoded strings (`app.py:362-402`) | **Mostly hardcoded** (`"0.5417"`, `"90m CPU budget"`, `"F1 = 0.0000"`, `"23 epochs"`) | **No** | Nav buttons (`st.rerun()`) work |
| **B. Anomaly Detection** | Experimental banner (`0.0000 F1` hardcoded), range presets, score/sensor radios, `xi` slider, 5 metrics, 3 Plotly charts, threshold & confusion tables | `cached_smd_inference()` (real inference on selected ckpt) + hardcoded banner (`app.py:499`) | Charts/tables dynamic (on Epoch-1 default); banner text hardcoded | **No** (runs Ep-1 by default) | Presets, radios, `xi` slider, sensor multiselect work |
| **C. Model Architecture** | Pipeline HTML, 8-row shape table, 2 static PNGs (`stfe_architecture.png`, `eas_visualizations.png`) | Static HTML/list + root PNGs | **Static**; table row 8 still says `"4-Term Objective"` omitting `L_balance`, `L_align`, unit norm, cross-query `L_cls` | **No** | None |
| **D. Training & Evaluation** | Subtitle `"Epochs 1–23"`, 4 metrics, `task-588` overlay checkbox, 2 loss plots, history table, threshold table, score histogram, 2 static PNGs | `load_training_history()` (always `DEFAULT_HISTORY_JSON` = **1 row**!), `cached_smd_inference()`, `DEFAULT_LOSS_PLOT`, `DIAGNOSIS_PLOT` | History **ignores** selected ckpt; plots **omit** `train_balance`, `train_align`, `h_tok_*`, `h_marg_*`; histogram checkbox hardcodes `"excludes 8 boundary spikes up to 9.20"` | **No** | `show_archived` and `zoom_interior` checkboxes work |
| **E. Knowledge Base Explorer** | 4 metrics, hardcoded `"General collapsed, Normal/Abnormal uniform"` banner, 300-slot attention bars, gate/logit table, norm histogram, 2D PCA | `cached_kb_explorer()` (`extract_kb_explorer_data`) + hardcoded banner (`app.py:935-937`) | Charts dynamic (for selected ckpt); banner hardcoded & false for Ep 100 and Ep 1 | **No** | `sample_type` radio works |

---

## 8. Backend–Frontend Data Flow

```text
checkpoints/eastkb_smd_machine-1-1/ (EPOCH 1, STALE)
   ├── training_history.json (1 row) ──► load_training_history() ──► Page D (ignores sidebar ckpt!)
   ├── training_loss_curves.png      ──► DEFAULT_LOSS_PLOT       ──► Page D (ignores sidebar ckpt!)
   └── eastkb_best_machine-1-1.pt    ──► CHECKPOINT_CHOICES      ──► Pages A, B, D, E (mislabeled "Epoch 23")

checkpoints/eastkb_smd_machine-1-1_ep100/ (EPOCH 100, LATEST)
   └── [COMPLETELY DISCONNECTED FROM app.py AND dashboard_service.py]

reports/epoch40_epoch100_three_issue_forensic_audit.md
   └── [COMPLETELY DISCONNECTED FROM app.py AND dashboard_service.py]
```

---

## 9. Outdated or Incorrect Frontend Information (Cataloged Issues)

### Issue-01 — Default Checkpoint Points to Overwritten Epoch-1 Run (Mislabeled "Epoch 23")
- **Severity:** **Critical**
- **Affected:** `dashboard_service.py:22-27`, `dashboard_service.py:65`, `app.py:199-203`
- **Evidence:** `DEFAULT_BEST_CHECKPOINT` loads `checkpoints/eastkb_smd_machine-1-1/eastkb_best_machine-1-1.pt` (`completed_epochs=1`, `best_loss=12.7883`), while `app.py:200-201` labels it `"Epoch 23"` and `DATASET_REGISTRY["SMD"].status_label` says `"Epoch 23 Checkpoint"`.
- **Expected:** Default to or dynamically discover `ep100`, `ep40`, `smoke5`, and accurately read epoch count from checkpoint metadata.
- **Actual:** Displays `1 / 100` epochs under an `"Epoch 23"` label and runs Epoch-1 inference (`AUROC = 0.4582`).
- **Recommended Correction:** Add dynamic experiment/checkpoint discovery in `dashboard_service.py` (scanning `checkpoints/*/`), default to `ep100`, and generate labels dynamically from checkpoint `completed_epochs`.

### Issue-02 — Hardcoded Legacy Metrics & Text on Overview and Anomaly Detection Pages
- **Severity:** **Critical**
- **Affected:** `app.py:362-366`, `app.py:380`, `app.py:393`, `app.py:401`, `app.py:499`
- **Evidence:** Hardcodes `"0.5417"` AUROC, `"F1 = 0.0000 at xi in [1.5, 3.0]"`, `"after 23 epochs"`, `"Stopped via STOP flag within 90m CPU budget"`.
- **Expected:** Compute metrics dynamically from the active checkpoint/inference results and reflect RTX 4050 CUDA Epoch-100 status.
- **Actual:** Contradicts both the loaded Epoch-1 checkpoint (`0.4582`) and Epoch-100 (`0.6478` exploratory AUROC, `0.4129` Raw F1).
- **Recommended Correction:** Bind Overview cards and banners to `ckpt_summary` and `cached_smd_inference()` (or cached summary) without hardcoded numbers.

### Issue-03 — Training & Evaluation Page Ignores Selected Checkpoint
- **Severity:** **High**
- **Affected:** `app.py:786`, `app.py:792`, `app.py:886`, `dashboard_service.py:164-166`
- **Evidence:** `page_training_evaluation()` calls `load_training_history()` with default arguments (`DEFAULT_HISTORY_JSON`) and displays `DEFAULT_LOSS_PLOT` regardless of `selected_ckpt_path`, while subtitle claims `"Epochs 1–23"`.
- **Expected:** Resolve `training_history.json`, `training_history.csv`, and `training_loss_curves.png` from `selected_ckpt_path.parent`.
- **Actual:** Always shows the 1-epoch history from `checkpoints/eastkb_smd_machine-1-1/`.
- **Recommended Correction:** Pass `selected_ckpt_path.parent / "training_history.json"` (and `.csv` / `.png`) into `load_training_history()`.

### Issue-04 — KB Explorer Banner Hardcodes False Attention State
- **Severity:** **High**
- **Affected:** `app.py:934-941`
- **Evidence:** Banner claims `"General KB collapsed onto a single slot ... while Normal KB and Abnormal KB attention remained uniform"`.
- **Expected:** Banner should reflect the actual entropies of the loaded checkpoint (e.g., at Ep 100 all 3 KBs collapsed: `Normal=0.25`, `Abnormal=2.75`/`0.92`, `General=0.00`).
- **Actual:** Hardcoded text contradicts the actual entropy numbers printed inside the very same banner!
- **Recommended Correction:** Compute collapse/uniform status dynamically from `kb["entropies"]` and `kb["entropies"]["max_uniform"]`.

### Issue-05 — Missing Balance, Alignment, and Entropy Plots in Training & Evaluation
- **Severity:** **High**
- **Affected:** `app.py:822-831`
- **Evidence:** `fig_comp` only traces `train_spar`, `train_cont`, `train_cls`, `train_div`. `ep100/training_history.json` also contains `train_balance`, `train_align`, `h_tok_nor/abn/gen`, `h_marg_nor/abn/gen`.
- **Expected:** Display all active loss components and KB entropy trajectories (`h_tok_*`, `h_marg_*`) so Ep 40 → Ep 100 collapse is visible.
- **Actual:** `L_balance`, `L_align`, and all 6 entropy curves are invisible in the UI.
- **Recommended Correction:** Add `train_balance` and `train_align` (when present) to component plot and add a dedicated KB Entropy Trajectory chart (`h_tok_*` & `h_marg_*`).

### Issue-06 — Outdated Model Architecture Table & Histogram Caption
- **Severity:** **Medium**
- **Affected:** `app.py:761`, `app.py:851`, `app.py:890`
- **Evidence:** `app.py:761` still lists `"4-Term Objective ... lambdas = (0.5, 1.0, 0.5, 1.0)"` (omitting `L_balance`, `L_align`, unit normalization, cross-query `L_cls`, `step_score_mean` calibration). `app.py:851` hardcodes `"excludes 8 boundary spikes up to 9.20"` (pre-calibration legacy artifact). `app.py:890` displays root `anomaly_diagnosis_plots.png` (pre-fix artifact) without labeling it as historical.
- **Expected:** Accurate architecture description matching `trkb.py` / `eastkb_system.py`, dynamic histogram range caption, and clear historical labeling for root PNGs.
- **Actual:** Outdated descriptions from before `MINIMAL_FIX_PLAN.md` and `ep100`.
- **Recommended Correction:** Update `arch_rows` in `app.py:753-762`, compute max spike dynamically in `app.py:851`, and label historical PNGs clearly.

---

## 10. Missing or Incomplete Features

- **Issue-07 (High):** **No STFE Temporal Representation Diagnostics in Frontend** (`app.py`, `dashboard_service.py`) — No view shows STFE `intra_win_var` (`1,102×` drop), `adj_cos` (`0.999945`), or `stfe.fusion` TS vs ST attenuation.
- **Issue-08 (High):** **No Forensic Audit / Project Status Integration** (`app.py`) — `reports/epoch40_epoch100_three_issue_forensic_audit.md` and the distinction between exploratory test evaluation vs. unvalidated model are not surfaced in the UI.
- **Issue-09 (Medium):** **No Dashboard / Service Unit Tests** — 0 tests cover `app.py` or `dashboard_service.py`.
- **Issue-10 (Low):** **Unintegrated Datasets (`MSL`, `SWaT`, `UCR`, `AIOps`, `ASD`)** — Intentionally marked `Not yet integrated / not evaluated` in `DATASET_REGISTRY`; no data files or loaders exist.

---

## 11. Application Startup and Runtime Status

- **Backend Architecture:** In-process Python module (`dashboard_service.py` imported by `app.py`). There is **no** separate FastAPI/Flask server and **no** `/health` HTTP endpoint.
- **Exact Frontend Startup Command (from `C:\Users\HP\dmassignment`):**
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py
  ```
- **Environment & Dependencies:** `.venv` (`Python 3.12.6`, `torch 2.14.1+cu126`, `streamlit 1.67.0`, `plotly 7.2.0`, `pandas 3.1.2`, `numpy 2.5.5`, `matplotlib 3.11.2`, `scikit-learn 1.9.1`).
- **Expected Port:** `8501` (Streamlit default; `.streamlit/config.toml` sets `headless = true` and dark theme).
- **Current Runtime Status:** No Streamlit process is currently running on port `8501`. `py_compile` passed on both `app.py` and `dashboard_service.py`, and `dashboard_service` functions executed cleanly without runtime errors on `DEFAULT_BEST`, `DEFAULT_LATEST`, `LEGACY_1EPOCH`, and `EP100_BEST`.

---

## 12. Bugs and Technical Issues

- **Issue-11 (Medium):** **Unit Test `test_full_training_graph_gradient_participation` Fails on CUDA** (`test_eastkb_system.py:30-42`) — Creates `EASTKBTrainer(cfg)` (defaults to `cuda`) and passes CPU `torch.randn(4, 16, 38)` to `model.forward_loss(...)` without `.to(trainer.device)`, causing `RuntimeError` (`47 passed, 1 failed` in `pytest`).
- **Issue-12 (Low):** **Unnecessary Test-Label Usage Note in `dashboard_service.py:380`** — `extract_kb_explorer_data` uses `ds.test_labels` to select anomaly-containing test windows for visualization in KB Explorer. While read-only, this should be clearly labeled as exploratory visualization only (or optionally use EAS-perturbed validation windows instead to avoid touching `test_labels`).
- **Issue-13 (Low):** **Empty `temp_omni/` Submodule & Legacy Scripts** — `temp_omni/` is an empty git submodule; `run_demo.py`, `run_smd.py` reference legacy `eastkb.Detector`.

---

## 13. Recommended Work Remaining

1. **Synchronize Dashboard (`dashboard_service.py` & `app.py`) to Actual Experiments:** Add experiment discovery (`ep100`, `ep40`, `smoke5`), bind `page_training_evaluation` to the selected experiment's history/plots, remove all hardcoded Epoch-23/AUROC/F1 strings, add `L_balance`/`L_align`/entropy charts, and surface the Epoch-100 forensic limitations + exploratory test-set disclaimer.
2. **Add STFE & Gate Diagnostic Panels to Dashboard:** Expose `intra_win_var`, `adj_cos`, `eff_slots`, and saturated `AdaptiveFusion` routing statistics on validation data.
3. **Fix CUDA Test & Add Dashboard Service Tests:** Move tensors `.to(trainer.device)` in `test_eastkb_system.py:36`, and add non-UI pytest coverage for `dashboard_service.py`.
4. **Scientific / Model Fixes (Separate Future Phase):** Address the 3 forensic root causes (`L_balance` vs `L_spar`, `General KB` sink, `STFE` temporal collapse) in a controlled 10-epoch ablation before any new full run.

---

## 14. Prioritized Action Lists & Final Completion Checklist

### P0 — Must Fix (Broken Synchronization / Fundamentally Incorrect Displays)
1. **Issue-01 (Complexity: Low–Medium):** Replace stale `DEFAULT_CHECKPOINT_DIR` (`checkpoints/eastkb_smd_machine-1-1` = Epoch 1) and `"Epoch 23"` labels with dynamic experiment discovery (`ep100`, `ep40`, `smoke5`) defaulting to `ep100`.
2. **Issue-02 (Complexity: Low):** Remove hardcoded `"0.5417"` AUROC, `"0.0000"` F1, `"23 epochs"`, and `"90m CPU budget"` strings from Overview and Anomaly Detection; render dynamically from active checkpoint/inference.
3. **Issue-03 (Complexity: Low):** Bind `page_training_evaluation()` history JSON/CSV and `training_loss_curves.png` to the currently selected checkpoint's directory.
4. **Issue-04 (Complexity: Low):** Replace hardcoded `"Normal KB and Abnormal KB attention remained uniform"` banner in KB Explorer with dynamic entropy-based status.

### P1 — Should Fix (Missing Integrations, Outdated Visuals, Test Bug)
5. **Issue-05 (Complexity: Low–Medium):** Add `train_balance`, `train_align`, `h_tok_*`, and `h_marg_*` plots to Training & Evaluation.
6. **Issue-06 (Complexity: Low):** Update Model Architecture table (include `L_balance`, `L_align`, unit normalization, cross-query `L_cls`, `step_score_mean`), dynamic histogram zoom text, and historical labels on root PNGs.
7. **Issue-07 & Issue-08 (Complexity: Medium):** Add validation-only STFE temporal diagnostics (`intra_win_var`, `adj_cos`) and surface Epoch-100 forensic limitations + exploratory test-set warning in the UI.
8. **Issue-11 (Complexity: Low):** Fix `test_full_training_graph_gradient_participation` in `test_eastkb_system.py` for CUDA devices.

### P2 — Optional Improvements
9. **Issue-09 (Complexity: Medium):** Add unit tests for `dashboard_service.py` (checkpoint discovery, `ep100` summary/history loading).
10. **Issue-12 (Complexity: Low):** Option in KB Explorer to inspect EAS-perturbed validation windows instead of `test_labels`-indexed test windows.
11. **Issue-13 (Complexity: Low):** Clean up empty `temp_omni/` submodule and archive/document legacy `run_demo.py`/`run_smd.py`.
12. **Issue-10 (Complexity: High):** Integrate additional paper datasets (`MSL`, `SWaT`, `UCR`, `AIOps`, `ASD`) once SMD model behavior is fixed.

### Final Completion Checklist
- [x] CUDA `.venv` and official SMD `machine-1-1` dataset verified
- [x] Training completed through Epoch 100 (`ep100`)
- [x] Epoch 40 vs. Epoch 100 forensic audit completed
- [x] Complete project & frontend synchronization audit completed
- [ ] P0/P1 dashboard synchronization fixes applied
- [ ] CUDA unit test fix + dashboard tests added
- [ ] Model-level fixes for the 3 forensic failure modes designed and validated

