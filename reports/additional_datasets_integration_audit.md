# EASTKB — ASD and AIOps Existing Implementation Audit (Read-Only)

**Project Location:** `C:\Users\HP\dmassignment`  
**Audit Date:** 2026-12-01  
**Audit Mode:** Strictly Read-Only (zero source edits, zero dataset downloads, zero training)

---

## 1. Comparison Table

| Dataset | Dataset Files | Loader | Preprocessing | Training | Checkpoint | Inference | Evaluation | Dashboard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMD** (`machine-1-1`) | **Present** (`data/SMD/` — all 28 machines) | **Yes** ([`smd_pipeline.py`](file:///c:/Users/HP/dmassignment/smd_pipeline.py)) | **Yes** (train-only z-score, zero-var clamp, 80/20, `w=16, s=4`) | **Yes** ([`train_smd.py`](file:///c:/Users/HP/dmassignment/train_smd.py)) | **Yes** (`checkpoints/eastkb_smd_machine-1-1_{smoke5,ep40,ep100}/`) | **Yes** (`EASTKBTrainer.score_series`) | **Yes** (`train_smd.py` + `dashboard_service.py`) | **Integrated** (`ep100` discovered; Phase 2+ page updates pending) |
| **ASD** (`omi-7`, `omi-8`, `omi-9`) | **Missing locally** (`data/ASD/*.pkl` not in `data/`) | **Yes** ([`asd_pipeline.py`](file:///c:/Users/HP/dmassignment/asd_pipeline.py)) | **Yes** (preserves `[0,1]` scaling, 80/20, `w=16, s=8`, 19 vars) | **Yes** ([`train_asd.py`](file:///c:/Users/HP/dmassignment/train_asd.py)) | **Yes** (`outputs/ASD/` & `outputs/ASD_GPU/omi-{7,8,9}/seed_42/`, **100 epochs**) | **Yes** (`EASTKBTrainer.score_series` in `train_asd.py` + saved `test_predictions.csv`) | **Yes** (`train_asd.py` + saved `evaluation_results.json`, `all_results.json`) | **Not Connected** (`DATASET_REGISTRY["ASD"].integrated=False`; `outputs/` not scanned) |
| **AIOps** | **Missing locally** (`data/AIOps/` does not exist) | **No** | **No** | **No** | **No** | **No** | **No** | **Placeholder Only** (`DATASET_REGISTRY["AIOps"]` only) |

---

## 2. Detailed Verification & Classification

### A. ASD (`omi-7`, `omi-8`, `omi-9`)
* **Classification:** **Backend implemented and trained (with saved 100-epoch checkpoints & results), but local dataset files (`data/ASD/`) need downloading/copying and Streamlit dashboard integration is missing.**
* **Evidence Found:**
  1. **Dataset files:** `data/` currently contains **only** `data/SMD/` (`data/` is gitignored in `.gitignore`). `data/ASD/omi-{7,8,9}_{train,test,test_label}.pkl` are **not present** on this laptop.
  2. **Loader & Preprocessing ([`asd_pipeline.py`](file:///c:/Users/HP/dmassignment/asd_pipeline.py)):** Implements `load_asd_dataset(machine, data_dir=Path("data/ASD"), val_ratio=0.2, window=16, stride=8)` returning `ASDDataset` (matching `SMDDataset`'s exact field interface). Validates `19` features, NaN/Inf, binary labels, `[0, 1]` range (preserves original `[0, 1]` scaling without re-normalizing), 80/20 chronological split, sliding windows (`stride=8`), full test coverage, and `find_anomaly_segments`.
  3. **Inspection & Pipeline Test:** [`inspect_asd.py`](file:///c:/Users/HP/dmassignment/inspect_asd.py) and [`test_asd_pipeline.py`](file:///c:/Users/HP/dmassignment/test_asd_pipeline.py) (`omi-7`, `omi-8`, `omi-9`).
  4. **Training, Compatibility, Inference & Evaluation ([`train_asd.py`](file:///c:/Users/HP/dmassignment/train_asd.py)):** Fully compatible with `EASTKBSystemConfig` and `EASTKBTrainer` (`n_vars=19, window=16, stride=8, heads=4, epsilon=5, d_dims=15, slots=300, c_dim=128, batch_size=128, lr=1e-4, epochs=100, early_stopping=True, patience=10`). Runs `trainer.fit(...)`, `trainer.score_series(...)`, 3-sigma thresholding (`3.0`), raw and point-adjusted metrics, and writes `test_predictions.csv`, `evaluation_results.json`, and `all_results.json`.
  5. **Saved Checkpoints & Outputs:**
     - `outputs/ASD/omi-7/seed_42/checkpoints/eastkb_best_omi-7.pt` (Epoch 100, `best_loss=8.6652`)
     - `outputs/ASD_GPU/omi-7/seed_42/checkpoints/eastkb_best_omi-7.pt` (Epoch 100, `best_loss=8.7123`, Raw F1 `0.3429`, PA F1 `0.8571`)
     - `outputs/ASD_GPU/omi-8/seed_42/checkpoints/eastkb_best_omi-8.pt` (Epoch 100, `best_loss=8.7116`, Raw F1 `0.1756`, PA F1 `0.8426`)
     - `outputs/ASD_GPU/omi-9/seed_42/checkpoints/eastkb_best_omi-9.pt` (Epoch 100, `best_loss=8.7116`, Raw F1 `0.3508`, PA F1 `0.8414`)
     - All 4 inspected `.pt` files have `completed_epochs=100`, `best_epoch=100`, `step_score_mean` calibrated, `lambda_balance=0.5`, `lambda_align=1.0`.
  6. **Dashboard Integration (`dashboard_service.py`, `app.py`):** **Missing.** `DATASET_REGISTRY["ASD"]` ([`dashboard_service.py:128-142`](file:///c:/Users/HP/dmassignment/dashboard_service.py#L128-L142)) has `integrated=False, machines=[]`; `discover_experiments()` only scans `checkpoints/` (missing `outputs/ASD*`); `load_smd_and_trainer()` hardcodes `load_smd_dataset()`.

### B. AIOps
* **Classification:** **Not implemented** (only a `DatasetSpec` placeholder in `DATASET_REGISTRY["AIOps"]` and a pending note in `README.md`).
* **Evidence Found:**
  1. `data/AIOps/` does not exist.
  2. Searching all `*.py` files for `aiops` / `aiop` returns **only** [`dashboard_service.py:115-116`](file:///c:/Users/HP/dmassignment/dashboard_service.py#L115-L116) (`DATASET_REGISTRY["AIOps"]`).
  3. Zero AIOps loader, preprocessing, training, evaluation, or test files exist; zero AIOps checkpoints or outputs exist.
  4. [`README.md:429-433, 482, 509-511`](file:///c:/Users/HP/dmassignment/README.md#L429-L433) explicitly states: *"The AIOps dataset is currently being inspected and prepared. The dedicated AIOps preprocessing and training scripts will be documented..."* and *"Pipeline and experiments pending"*.

---

## 3. Direct Answers to Your 5 Questions

1. **Do I need to download ASD?**
   - **Yes, to run `test_asd_pipeline.py`, `train_asd.py`, or live dashboard inference/KB Explorer on ASD**, because `data/ASD/` (`omi-{7,8,9}_{train,test,test_label}.pkl`) is not on disk (only `data/SMD/` is present). However, you **do not** need to retrain ASD—your friend's 100-epoch checkpoints (`outputs/ASD_GPU/omi-{7,8,9}/seed_42/`) and saved test predictions/metrics (`test_predictions.csv`, `evaluation_results.json`) are already in the repo.
2. **Do I need to download AIOps?**
   - **Yes, if you plan to build and run the AIOps pipeline**—neither the AIOps dataset files nor any AIOps loader/training code exists yet. (You do **not** need it to run SMD or ASD.)
3. **Is my friend's implementation already complete?**
   - **For ASD:** **Backend pipeline, training, evaluation, and 100-epoch GPU checkpoints (`omi-7`, `omi-8`, `omi-9`) are complete.** Only the local `data/ASD/*.pkl` files and Streamlit dashboard wiring are missing.
   - **For AIOps:** **No**—no loader, preprocessing, training script, or checkpoints exist yet.
4. **What exact steps are required to run each dataset?**
   - **ASD:**
     1. Place the 9 official ASD `.pkl` files (`omi-{7,8,9}_{train,test,test_label}.pkl`) into `C:\Users\HP\dmassignment\data\ASD\`.
     2. Verify with `.\.venv\Scripts\python.exe test_asd_pipeline.py`.
     3. *(Optional, only if retraining)* `.\.venv\Scripts\python.exe train_asd.py --machines all --seeds 42 --output outputs/ASD_GPU`.
     4. *(To view in Streamlit)* Connect `asd_pipeline.py` and `outputs/ASD_GPU/` in `dashboard_service.py` and `app.py`.
   - **AIOps:**
     1. Obtain the AIOps KPI dataset into `data/AIOps/`.
     2. Implement an `aiops_pipeline.py` (univariate, `n_vars=1, window=16, stride=8, d_model=32, c_dim=64, heads=4` per `DATASET_REGISTRY` / paper spec) and `train_aiops.py`.
     3. Train checkpoints and integrate into `dashboard_service.py`.
5. **What is missing from the dashboard?**
   - `DATASET_REGISTRY["ASD"]` needs `integrated=True` and `machines=["omi-7", "omi-8", "omi-9"]`.
   - `dashboard_service.py` needs to discover checkpoints under `outputs/ASD*/` (in addition to `checkpoints/`), filter discovered experiments by selected dataset/machine, and dispatch `load_asd_dataset(...)` when `dataset_name == "ASD"`.
   - Note: `ASDDataset` already exposes the exact same fields as `SMDDataset` (`val_windows`, `val_starts`, `val_split_raw`, `test_windows`, `test_starts`, `test_raw`, `test_labels`, `anomaly_segments`), so `run_smd_inference()` and `extract_kb_explorer_data()` in `dashboard_service.py` can work with `ASDDataset` with minimal dataset-dispatch changes once `data/ASD/` is present!

