# EASTKB Final Project Verification Report (No Training)

**Project Location:** `C:\Users\HP\dmassignment`  
**Verification Date:** 2026-12-01  
**Mode:** Read-only verification of models/checkpoints (no training, no architecture/hyperparameter edits, no checkpoint modifications).

---

## 1. Executive Summary

All three local benchmarks (**SMD**, **ASD**, and **AIOps**) have verified local datasets, passing pipeline scripts, loadable 100-epoch checkpoints, and working Streamlit dashboard integration across all five pages (`Overview`, `Anomaly Detection`, `Model Architecture`, `Training & Evaluation`, and `Knowledge Base Explorer`) as verified via `streamlit.testing.v1.AppTest` and direct backend service execution.

Two items are explicitly flagged as **not fully passing / not completed**:
1. **`pytest` full suite (`47 passed, 1 failed`):** `test_eastkb_system.py::test_full_training_graph_gradient_participation` fails on CUDA-enabled machines because `EASTKBTrainer(cfg)` places the model on `cuda:0` while the test creates `x_norm` on CPU.
2. **Live Chrome UI inspection:** The Streamlit server started cleanly on `http://localhost:8502`, but the Chrome DevTools MCP connection could not attach (`DevToolsActivePort` not found because remote debugging is not enabled in Chrome). All UI pages were verified programmatically via `AppTest` instead.

---

## 2. Test Suite Verification

### 2.1 Dataset Pipeline & Forward Tests
All standalone dataset and forward-pass tests exited with code `0`:
- `.\.venv\Scripts\python.exe test_asd_pipeline.py` — **PASSED** (`omi-7`, `omi-8`, `omi-9`: `(8640, 19)` train / `(6912, 19)` train split / `(1728, 19)` val split / `(4320, 19)` test; `(863, 16, 19)` / `(215, 16, 19)` / `(539, 16, 19)` windows; `3`, `5`, `8` anomaly segments respectively).
- `.\.venv\Scripts\python.exe test_aiops_pipeline.py` — **PASSED** (KPI `da10a69f-d836-3baa-ad40-3e548ecf1fbd`: `8,487` train -> `6,790` train split / `1,697` val split / `8,784` test; `(848, 16, 1)` / `(212, 16, 1)` / `(1097, 16, 1)` windows; `13` anomaly segments).
- `.\.venv\Scripts\python.exe test_aiops_forward.py` — **PASSED** (batch `(32, 16, 1)` -> STFE `(32, 16, 128)`, finite multi-term losses and entropies, anomaly score `(32, 16)`).

### 2.2 Complete `pytest` Suite (`.\.venv\Scripts\python.exe -m pytest -v`)
- **Result:** **47 passed, 1 failed** (48 collected, `26.06s`).
- **Passing files:** `test_eas.py` (7/7), `test_eastkb.py` (8/8), `test_smd_pipeline.py` (7/7), `test_stfe.py` (7/7), `test_trkb.py` (11/11), `test_eastkb_system.py` (7/8).
- **Investigated failure:** `test_eastkb_system.py::test_full_training_graph_gradient_participation`
  - **Error:** `RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cpu, different from other tensors on cuda:0`
  - **Root cause:** `EASTKBSystemConfig` defaults `device` to `"cuda"` when CUDA is available, whereas [`test_eastkb_system.py:32-36`](file:///c:/Users/HP/dmassignment/test_eastkb_system.py#L32-L36) instantiates `EASTKBSystemConfig(slots=30, d_model=16, c_dim=32, heads=4, batch_size=4)` without `device="cpu"` and creates `x_norm = torch.randn(4, 16, 38)` on CPU.

---

## 3. Dataset Preprocessing, Configuration, Checkpoint & Inference Verification

Verified directly via [`dashboard_service.py`](file:///c:/Users/HP/dmassignment/dashboard_service.py) without modifying checkpoints or running training:

| Dataset | Entity / Machine | Default Discovered Checkpoint | Epochs / Best Val Loss | Verified Config (`n_vars`, `win`, `stride`, `heads`, `c_dim`, `bs`) | Split Sizes (`train`, `val`, `test`) | Exploratory AUROC / Raw F1@3 / PA F1@3 | Validation KB Entropies (`Gen`, `Nor`, `Abn`) | Validation STFE (`adj_cos`, `intra_var`, `ts/st`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMD** | `machine-1-1` | `checkpoints/eastkb_smd_machine-1-1_ep100` (5 exps total) | `100` / `0.3319` | `38, 16, 4, 16, 128, 128` | `22783, 5696, 28479` | `0.6478` / `0.4129` / `0.6056` | `0.000, 0.247, 2.755` | `0.9999, 0.000401, 0.54%` |
| **ASD** | `omi-7` | `outputs/ASD_GPU/omi-7/seed_42` (2 exps total) | `100` / `8.7123` | `19, 16, 8, 4, 128, 128` | `6912, 1728, 4320` | `0.6090` / `0.3429` / `0.8571` | `2.306, 5.701, 5.704` | `0.5521, 0.386910, 48.24%` |
| **ASD** | `omi-8` | `outputs/ASD_GPU/omi-8/seed_42` (1 exp) | `100` / `8.7116` | `19, 16, 8, 4, 128, 128` | `6912, 1728, 4320` | `0.8799` / `0.1756` / `0.8426` | `2.306, 5.701, 5.704` | `0.5535, 0.383638, 48.16%` |
| **ASD** | `omi-9` | `outputs/ASD_GPU/omi-9/seed_42` (1 exp) | `100` / `8.7116` | `19, 16, 8, 4, 128, 128` | `6912, 1728, 4320` | `0.8608` / `0.3508` / `0.8414` | `2.307, 5.701, 5.704` | `0.5505, 0.385279, 48.32%` |
| **AIOps** | `da10a69f-d836-3baa-ad40-3e548ecf1fbd` | `outputs/AIOps/first_kpi/seed_48` (10 seeds total) | `100` / `2.0173` | `1, 16, 8, 4, 128, 32` | `6790, 1697, 8784` | `0.9793` / `0.2025` / `0.2077` | `0.036, 5.685, 5.695` | `0.9581, 0.142383, 18.28%` |

- **Preprocessing checks:**
  - SMD uses train-only z-score standardization (`80/20` chronological split, zero-variance clamping).
  - ASD preserves original `[0, 1]` scaling (`train_split_scaled` verified in `[0.0, 1.0]`, `80/20` chronological split).
  - AIOps uses train-only z-score standardization (`6,790 / 1,697 / 8,784` splits, `tables==3.11.1` installed in `.venv` for HDF5 reading, files located at `data/AIOps/phase2_train.csv` and `data/AIOps/phase2_ground_truth.hdf`).

---

## 4. Path, File & Dashboard Label Checks

- **Referenced asset paths in `dashboard_service.py`:** All 8 checked paths (`DEFAULT_BEST_CHECKPOINT`, `DEFAULT_HISTORY_JSON`, `DEFAULT_HISTORY_CSV`, `DEFAULT_LOSS_PLOT`, `DIAGNOSIS_PLOT`, `STFE_DIAGRAM`, `EAS_PLOT`, `ARCHIVED_TASK588_CSV`) exist on disk (`exists=True`).
- **Outdated label scan:** Searching `app.py` and `dashboard_service.py` for legacy hardcoded text (`0.5417`, `23 epochs`, `90m CPU`, `Epochs 1-23`, `Epochs 1–23`) returned **0 matches**.
- **Dashboard verification (`AppTest` + `py_compile`):**
  - `.\.venv\Scripts\python.exe -m py_compile dashboard_service.py app.py` — **PASSED**.
  - `streamlit.testing.v1.AppTest` verified all 5 pages (`Overview`, `Anomaly Detection`, `Model Architecture`, `Training & Evaluation`, `Knowledge Base Explorer`) with **zero exceptions** on:
    - **SMD** (`ep100` default and switching to `ep40`),
    - **ASD** (`omi-7`, `ASD_GPU/omi-7/seed_42`),
    - **AIOps** (`da10a69f-d836-3baa-ad40-3e548ecf1fbd`, `AIOps/first_kpi/seed_48`),
    - **UCR** (unintegrated benchmark banner).
- **Live Streamlit Server & Browser Limitation:**
  - `.\.venv\Scripts\streamlit.exe run app.py --server.port 8502 --server.headless true` started cleanly (`Uvicorn server started on :::8502`).
  - Interactive Chrome inspection via `chrome_devtools` MCP was **blocked** because Chrome remote debugging (`DevToolsActivePort`) was not enabled in the user's browser.

---

## 5. Limitations & Remaining Work

1. **Unintegrated Paper Benchmarks:** `MSL`, `SWaT`, and `UCR` remain `Not yet integrated / not evaluated` in [`dashboard_service.py`](file:///c:/Users/HP/dmassignment/dashboard_service.py) (no local data, loaders, or checkpoints).
2. **SMD Representation & Detection Limitations:** As documented in [`reports/epoch40_epoch100_three_issue_forensic_audit.md`](file:///c:/Users/HP/dmassignment/reports/epoch40_epoch100_three_issue_forensic_audit.md), SMD `machine-1-1` exhibits TrKB slot collapse, AdaptiveFusion gate saturation, and STFE temporal collapse (`adj_cos=0.9999`, `intra_var=0.000401`, `TS/ST=0.54%`); test metrics shown in the dashboard are exploratory only.
3. **CUDA Test Fix Pending:** [`test_eastkb_system.py:30-42`](file:///c:/Users/HP/dmassignment/test_eastkb_system.py#L30-L42) needs `device="cpu"` (or tensor `.to(trainer.device)`) to pass on GPU machines.
4. **Optional Live Browser Check:** Open `http://localhost:8501` (or launch `.\.venv\Scripts\streamlit.exe run app.py`) in Chrome for visual inspection if desired.
5. **Documentation Updated:** [`README.md`](file:///c:/Users/HP/dmassignment/README.md) Sections 9.3, 11, and 12 were updated to reflect the verified status of SMD, ASD, and AIOps.

