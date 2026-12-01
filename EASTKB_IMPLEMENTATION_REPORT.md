# EASTKB End-to-End System Implementation Report

**System:** Complete Integrated EASTKB Architecture  
**Pipeline:** Validated SMD Dataset $\to$ Enhanced Anomaly Simulation (EAS) $\to$ Parallel STFE $\to$ Triplet Contrastive Knowledge Base (TrKB) $\to$ Anomaly Scoring & Thresholding  
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base* — Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Implementation Files:** [`eastkb_system.py`](file:///c:/Users/shram/Downloads/eastkb_project/eastkb_system.py), [`train_smd.py`](file:///c:/Users/shram/Downloads/eastkb_project/train_smd.py), [`test_eastkb_system.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_eastkb_system.py)  
**Checkpoint Directory:** [`checkpoints/eastkb_smd_machine-1-1`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1)  
**Date:** December 2026  

---

## 1. Executive Summary

The complete end-to-end EASTKB architecture was trained on the real Server Machine Dataset (SMD `machine-1-1`) using the paper's architecture and optimization hyperparameters, resumed from the verified 1-epoch checkpoint [`checkpoints/eastkb_best_machine-1-1.pt`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_best_machine-1-1.pt) and stopped gracefully via the `STOP` flag file after **23 completed epochs** within a **90-minute CPU training budget** (100 epochs were not completed).

All core architectural modules participate actively in the executed training graph:
1. **Validated SMD Dataset Pipeline ([`smd_pipeline.py`](file:///c:/Users/shram/Downloads/eastkb_project/smd_pipeline.py)):** Chronological 80/20 train/val partition, train-only standardization, zero-variance protection for constant sensors, and sliding windows ($L=16, s=4$).
2. **Enhanced Anomaly Simulation ([`eas.py`](file:///c:/Users/shram/Downloads/eastkb_project/eas.py)):** Intercepts exogenous segments, injects nonlinear quadratic disturbance $S_{tr} = \varphi(p \cdot t + q \cdot t^2) + N_G$ on $d = 5$ randomly selected dimensions, and refactors into source windows across all 6 anomaly classes.
3. **Spatio-Temporal Feature Extraction ([`stfe.py`](file:///c:/Users/shram/Downloads/eastkb_project/stfe.py)):** Parallel Temporal-Spatial (TS) and Spatial-Temporal (ST) Transformer encoders ($D_{\text{model}} = 64, h = 16$), fused to $C = 128$.
4. **Triplet Contrastive Knowledge Base ([`trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py)):** Three independent memory matrices ($\Pi^{gen}, \Pi^{nor}, \Pi^{abn} \in \mathbb{R}^{300 \times 128}$), additive similarity with Bahdanau $\tanh$ activation, adaptive fusion gating, and the 4-term objective (Eq. 27).

The complete regression test suite comprising **42 automated tests** passes (`42 passed in 7.97s`), including per-epoch checkpointing, stop-flag graceful termination, and checkpoint resume verification.

---

## 2. Pre-Training Checkpoint Compatibility & Provenance

Before starting training, [`checkpoints/eastkb_best_machine-1-1.pt`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_best_machine-1-1.pt) (1-epoch pre-run checkpoint, `1,133,635` bytes) was verified against `CompleteEASTKB` and `EASTKBSystemConfig`:
- **Model Parameters:** All `64` tensors in `model_state_dict` matched `CompleteEASTKB` (`strict=True` load returned `<All keys matched successfully>`, zero missing keys, zero unexpected keys, zero shape mismatches).
- **Configuration Alignment:** Matched all SMD hyperparameters (`n_vars=38`, `window=16`, `stride=4`, `d_model=64`, `heads=16`, `slots=300`, `c_dim=128`, `lr=0.0001`, `batch_size=128`, `lambdas=(0.5, 1.0, 0.5, 1.0)`), differing only in `epochs` (`1` vs `100`).
- **Legacy Metadata Handling:** Because the 1-epoch legacy checkpoint did not contain `optimizer_state_dict`, `best_loss`, or `completed_epochs`, `EASTKBTrainer.load_checkpoint` inferred `completed_epochs=1`, `best_epoch=1`, and `best_loss=12.7883` from `history` and initialized Adam moments fresh at Epoch 2.
- **Preservation of Prior Artifacts:**
  - [`checkpoints/eastkb_best_machine-1-1.pt`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_best_machine-1-1.pt) was preserved untouched.
  - Earlier interrupted run (`task-588`, Epochs 1–14, whose RAM weights were not saved by pre-edit code and were **not** used) remains separately archived as logs/history only in [`task588_interrupted_history.json`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/task588_interrupted_history.json) and [`task588_interrupted_history.csv`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/task588_interrupted_history.csv).

---

## 3. SMD Experimental Configuration

All parameters follow Table 1 and Section 4.1.3 of the research paper:

- **Dataset:** SMD `machine-1-1` (`N = 38` sensors; Train split: `5,693` windows / `22,783` timestamps; Val split: `1,421` windows / `5,696` timestamps; Test set: `7,117` windows / `28,479` timestamps, `2,694` anomalous points / `9.46%` across `8` segments).
- **Window & Stride:** $L = 16, s = 4$.
- **STFE Architecture:** $D_{\text{model}} = 64$, Attention heads $h = 16$, Layers $H = 1$, Dropout $= 0.1$, Output $C = 128$.
- **TrKB Architecture:** Slots $S = 300$ per KB ($\Pi^{gen}, \Pi^{nor}, \Pi^{abn}$), Feature dimension $C = 128$, Contrastive temperature $\tau = 0.5$.
- **EAS Hyperparameters:** Trend parameter $\varphi = 1.0$, Min segment length $\varepsilon = 10$, Perturbed dimensions $d = 5$, Noise std $= 0.1$.
- **Optimization:** Adam optimizer, Learning rate $\eta = 1 \times 10^{-4}$, Batch size $B = 128$, Patience $= 5$, Max epochs $= 100$ (90-minute CPU time budget), Seed $= 42$, Device $= \text{cpu}$.
- **Loss Weights:** $\lambda_1 = 0.5$ (sparsity), $\lambda_2 = 1.0$ (contrastive), $\lambda_3 = 0.5$ (diversity), $\lambda_4 = 1.0$ (classification).

---

## 4. Training Execution & Per-Epoch Loss Trajectory (Epochs 1–23)

Execution command:
```powershell
.venv\Scripts\python.exe -u train_smd.py --epochs 100 --patience 5 --batch-size 128 --lr 0.0001 --slots 300 --checkpoint-dir checkpoints/eastkb_smd_machine-1-1 --resume checkpoints/eastkb_best_machine-1-1.pt
```
Training resumed at Epoch 2 and stopped gracefully after Epoch 23 upon detecting [`checkpoints/eastkb_smd_machine-1-1/STOP`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1/STOP) (~82.5 minutes elapsed in the session, total epoch compute `5,193.7s` across Epochs 1–23). Both `latest` and `best` checkpoints reached Epoch 23 (`best_val_loss = 9.4170`).

| Epoch | Duration (s) | Total Train Loss | $L_{\text{spar}}$ (Eq. 19) | $L_{\text{contrast}}$ (Eq. 20) | $L_{\text{diversity}}$ (Eq. 21) | $L_{\text{cls}}$ (Eq. 26) | Val Total Loss |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 287.6 | 12.7914 | 11.407 | 6.399 | -0.001 | 0.690 | 12.7883 |
| 2 | 204.1 | 12.7842 | 11.406 | 6.398 | -0.001 | 0.684 | 12.7809 |
| 3 | 237.2 | 12.7764 | 11.405 | 6.398 | -0.001 | 0.677 | 12.7714 |
| 4 | 252.4 | 12.7652 | 11.402 | 6.398 | -0.003 | 0.668 | 12.7575 |
| 5 | 235.4 | 12.7439 | 11.387 | 6.400 | -0.012 | 0.657 | 12.7202 |
| 6 | 207.1 | 12.6546 | 11.282 | 6.407 | -0.073 | 0.643 | 12.5444 |
| 7 | 201.6 | 12.4092 | 10.964 | 6.411 | -0.221 | 0.627 | 12.2803 |
| 8 | 210.5 | 12.1913 | 10.659 | 6.401 | -0.295 | 0.609 | 12.1009 |
| 9 | 211.1 | 11.9653 | 10.270 | 6.395 | -0.307 | 0.589 | 11.7979 |
| 10 | 213.2 | 11.5857 | 9.555 | 6.395 | -0.310 | 0.568 | 11.3416 |
| 11 | 208.0 | 11.0562 | 8.546 | 6.396 | -0.316 | 0.545 | 10.6883 |
| 12 | 214.6 | 10.3139 | 7.108 | 6.397 | -0.324 | 0.524 | 9.9620 |
| 13 | 211.2 | 9.7360 | 5.996 | 6.394 | -0.326 | 0.507 | 9.6036 |
| 14 | 213.2 | 9.5987 | 5.766 | 6.388 | -0.327 | 0.491 | 9.5793 |
| 15 | 212.7 | 9.5734 | 5.738 | 6.392 | -0.328 | 0.477 | 9.5545 |
| 16 | 337.5 | 9.5536 | 5.727 | 6.391 | -0.328 | 0.463 | 9.5488 |
| 17 | 316.4 | 9.5374 | 5.721 | 6.391 | -0.329 | 0.450 | 9.5153 |
| 18 | 213.7 | 9.5116 | 5.718 | 6.380 | -0.329 | 0.437 | 9.5080 |
| 19 | 223.7 | 9.4982 | 5.715 | 6.381 | -0.329 | 0.424 | 9.4788 |
| 20 | 219.5 | 9.4920 | 5.713 | 6.389 | -0.329 | 0.411 | 9.4822 |
| 21 | 209.3 | 9.4715 | 5.712 | 6.381 | -0.329 | 0.399 | 9.4504 |
| 22 | 200.3 | 9.4570 | 5.711 | 6.379 | -0.329 | 0.387 | 9.4473 |
| 23 | 193.9 | 9.4249 | 5.710 | 6.360 | -0.329 | 0.375 | **9.4170** |

### Saved Training Artifacts
- **Latest Checkpoint (Epoch 23):** [`checkpoints/eastkb_smd_machine-1-1/eastkb_latest_machine-1-1.pt`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1/eastkb_latest_machine-1-1.pt) (`3,417,315` bytes)
- **Best Validation Checkpoint (Epoch 23):** [`checkpoints/eastkb_smd_machine-1-1/eastkb_best_machine-1-1.pt`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1/eastkb_best_machine-1-1.pt) (`3,416,787` bytes)
- **Training History (JSON & CSV):** [`training_history.json`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1/training_history.json), [`training_history.csv`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1/training_history.csv)
- **Loss Curves Figure:** [`training_loss_curves.png`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1/training_loss_curves.png)

---

## 5. Mathematical Loss Behavior Analysis

1. **Classification Loss ($L_{\text{cls}}: 0.690 \to 0.375$):**
   - At Epoch 1 initialization, linear classification logits are near `0.0`, yielding $\text{BCEWithLogits}(0, y) = \ln(2) \approx 0.6931$.
   - Because `lr = 1e-4` and total gradient norm is initially dominated by `L_spar` (`11.407`) and `L_contrast` (`6.399`), `L_cls` drops smoothly across every epoch (`0.690` $\to$ `0.375`), confirming that the Normal branch ($\Pi^{nor} + \Pi^{gen}, y=0$) and Abnormal branch ($\Pi^{abn} + \Pi^{gen}, y=1$) actively separate normal windows from EAS-simulated anomalies.
2. **Negative Diversity Loss ($L_{\text{diversity}}: -0.001 \to -0.329$):**
   - Equation 21 defines $\mathcal{L}_{\text{diversity}} = -\frac{1}{S}\sum_{i=1}^{S} \operatorname{Var}_{j\neq i}(\tanh(\operatorname{add}(\pi_i, \pi_j)))$.
   - Since variance is non-negative, $-\operatorname{Var}(\cdot) \le 0$ is mathematically guaranteed. Minimizing this negative loss maximizes prototype dispersion across all $S=300$ slots while $\tanh$ bounds the variance magnitude (`-0.329` plateau from Epoch 17 onward).
3. **Sparsity Loss ($L_{\text{spar}}: 11.407 \to 5.710$):**
   - Each branch sums entropy from specific and general KBs ($h_{\text{spec}} + h_{\text{gen}}$). Initial uniform attention over $S=300$ slots gives $2 \ln(300) \approx 11.4076$. By Epoch 23, `L_spar` halved to `5.710` ($\approx 2.855$ nats per KB), reflecting selective prototype activation.

---

## 6. Post-Training Evaluation (No Test-Label Tuning)

Validation calibration was performed strictly on normal validation windows (`ds.val_windows`) using the Epoch 23 best checkpoint:
- **Validation Calibrated Statistics:** $\mu_{\text{val}} = 10.2714$, $\sigma_{\text{val}} = 0.4329$
- **Validation Normalized Score Quantiles (`[0%, 50%, 90%, 95%, 99%, 99.7%, 100%]`):** `[-3.4172, 0.1078, 1.1089, 1.1219, 1.1506, 1.1742, 8.9907]`

**Test Set Evaluation (`28,479` timestamps, `2,694` anomalous points across `8` segments):**
- **Test Normalized Score Distribution:** `min = -3.3989`, `max = 9.2035`, `mean = 0.0466`
  - Normal test points (`y = 0`): `mean = 0.0439`, `std = 0.9935`, `min = -3.3989`, `max = 9.2035`
  - Anomaly test points (`y = 1`): `mean = 0.0723`, `std = 0.9886`, `min = -1.6534`, `max = 1.4264`
- **Threshold Results ($\xi \in \{1.5, 2.0, 2.5, 3.0\}$):**

| Threshold $\xi$ | Raw Precision | Raw Recall | Raw F1 | Point-Adjusted Precision | Point-Adjusted Recall | Point-Adjusted F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.5` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `2.0` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `2.5` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `3.0` (Paper 3-Sigma Eq. 29) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Diagnostic Explanation of Test Scores (Observed Facts)
1. **Why Precision/Recall/F1 equaled `0.0000` at $\xi \ge 1.5$:** Across all `28,479` test points, only `8` timestamps had normalized score $> 1.5$ (`6` timestamps $> 3.0$), all `8` lying in `y = 0` normal regions (`0` anomalous points exceeded `1.4264`). Meanwhile, `val_scores` exhibited a heavy positive outlier tail (`99.7%` quantile `= 1.1742`, `max = 8.9907`) that inflated $\sigma_{\text{val}} = 0.4329$.
2. **Underlying Euclidean Distance Behavior (`Score(z_t)` Eq. 28):** Raw nearest-neighbor Euclidean distances to $\Pi^{nor}$ were `10.2904` (normal test mean) vs. `10.3027` (anomalous test mean), yielding raw test AUROC `= 0.5417`. Two structural factors account for this at Epoch 23:
   - The 4-term objective (Eq. 27) optimizes **additive attention** (`AdditiveSimilarity`), contrastive separation, slot diversity, and linear classification logits on $Z_{\text{fused}}$, with **no L2 pull term** aligning $Z_{\text{normal}}$ (Transformer LayerNorm scale $\|\mathbf{z}_t\|_2 \approx \sqrt{128} \approx 11.3$) with $\Pi^{nor}$ (`mean slot norm = 1.21`) in Euclidean space used by Eq. 28.
   - Training stopped at Epoch 23 (of 100 max) due to the 90-minute CPU time budget while all loss terms were still actively descending (`train_cls = 0.375`, `val_loss = 9.4170`). Per project requirements, no architectural modifications were made to alter metrics.

---

## 7. Complete Repository Regression Results

Command executed after all code edits:
```powershell
.venv\Scripts\python.exe -m pytest -v --tb=short
```
**Output:** `42 passed in 7.97s`
- `test_eas.py`: `7 passed`
- `test_eastkb.py`: `8 passed`
- `test_eastkb_system.py`: `5 passed` (including `test_per_epoch_checkpoint_stop_flag_and_resume`)
- `test_smd_pipeline.py`: `7 passed`
- `test_stfe.py`: `7 passed`
- `test_trkb.py`: `8 passed`
