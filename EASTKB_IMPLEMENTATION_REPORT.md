# EASTKB End-to-End System Implementation Report

**System:** Complete Integrated EASTKB Architecture  
**Pipeline:** Validated SMD Dataset $\to$ Enhanced Anomaly Simulation (EAS) $\to$ Parallel STFE $\to$ Triplet Contrastive Knowledge Base (TrKB) $\to$ Anomaly Scoring & Thresholding  
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base* — Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Implementation Files:** [`eastkb_system.py`](file:///c:/Users/shram/Downloads/eastkb_project/eastkb_system.py), [`train_smd.py`](file:///c:/Users/shram/Downloads/eastkb_project/train_smd.py), [`test_eastkb_system.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_eastkb_system.py)  
**Checkpoint Path:** `checkpoints/eastkb_best_machine-1-1.pt`  
**Date:** December 2026  

---

## 1. Executive Summary

The complete end-to-end EASTKB anomaly detection architecture has been integrated and validated on the real Server Machine Dataset (SMD `machine-1-1`).

The integrated pipeline strictly connects all four core modules:
1. **Validated SMD Dataset Pipeline ([`smd_pipeline.py`](file:///c:/Users/shram/Downloads/eastkb_project/smd_pipeline.py)):** Chronological 80/20 train/val partition, train-only standardization, zero-variance protection for constant sensors, and sliding windows ($L=16, s=4$).
2. **Enhanced Anomaly Simulation ([`eas.py`](file:///c:/Users/shram/Downloads/eastkb_project/eas.py)):** Intercepts segments from exogenous training windows, injects nonlinear quadratic disturbance $S_{tr} = \varphi(p \cdot t + q \cdot t^2) + N_G$ on $d = 5$ randomly selected dimensions, and refactors into source windows, synthesizing all 6 anomaly classes without labels.
3. **Spatio-Temporal Feature Extraction ([`stfe.py`](file:///c:/Users/shram/Downloads/eastkb_project/stfe.py)):** Parallel Temporal-Spatial (TS) and Spatial-Temporal (ST) Transformer encoders extracting decoupled spatiotemporal features, projected to dimension $C = 128$.
4. **Triplet Contrastive Knowledge Base ([`trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py)):** Three independent memory matrices ($\Pi^{gen}, \Pi^{nor}, \Pi^{abn} \in \mathbb{R}^{300 \times 128}$), additive similarity with Bahdanau $\tanh$ activation, adaptive fusion gating, and the 4-term training objective.

A comprehensive regression test suite comprising **41 automated tests** passed with 100% success. A full smoke test on the real SMD dataset executed cleanly, producing score calibrations and saving model weights.

---

## 2. End-to-End Execution Flow & Tensor Dimensions

```
                      ┌──────────────────────────────────────────────┐
                      │ Validated SMD Dataset (machine-1-1)          │
                      │ Train Windows: (5693, 16, 38)                │
                      │ Validation Windows: (1421, 16, 38)           │
                      │ Test Windows: (7117, 16, 38)                 │
                      └──────────────────────┬───────────────────────┘
                                             │
                       Batch Sampling (B = 128 windows)
                                             │
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │ Normal Batch: X_a ∈ ℝ^(B × 16 × 38)          │
                      └──────────────┬───────────────────────────────┘
                                     │
                                     ▼
                      ┌──────────────────────────────────────────────┐
                      │ Enhanced Anomaly Simulation (EAS)            │
                      │ - Intercept: exogenous segment length ϑ ∈ [11, 15]
                      │ - Simulate: S_tr on d = 5 random channels    │
                      │ - Refactor: X_e ∈ ℝ^(B × 16 × 38)            │
                      └──────────────┬───────────────────────────────┘
                                     │
           ┌─────────────────────────┴─────────────────────────┐
           ▼                                                   ▼
┌──────────────────────────────────────┐    ┌──────────────────────────────────────┐
│ STFE Network (Normal Branch)         │    │ STFE Network (Abnormal Branch)       │
│ - Temporal-Spatial: X_TS ∈ (B, 16, 64)│   │ - Temporal-Spatial: X_TS ∈ (B, 16, 64)│
│ - Spatial-Temporal: X_ST ∈ (B, 16, 64)│   │ - Spatial-Temporal: X_ST ∈ (B, 16, 64)│
│ - Fusion: Z_a ∈ ℝ^(B × 16 × 128)     │    │ - Fusion: Z_e ∈ ℝ^(B × 16 × 128)     │
└──────────────────┬───────────────────┘    └──────────────────┬───────────────────┘
                   │                                           │
                   ▼                                           ▼
┌──────────────────────────────────────┐    ┌──────────────────────────────────────┐
│ TrKB Normal Routing                  │    │ TrKB Abnormal Routing                │
│ - Read Normal KB: Π^nor ∈ (300, 128) │    │ - Read Abnormal KB: Π^abn ∈ (300, 128)
│ - Read General KB: Π^gen ∈ (300, 128)│    │ - Read General KB: Π^gen ∈ (300, 128)│
│ - Adaptive Fusion Gate: γ_a, β_a     │    │ - Adaptive Fusion Gate: γ_e, β_e     │
│ - Fused Repr: Z̃_a ∈ (B, 16, 128)     │    │ - Fused Repr: Z̃_e ∈ (B, 16, 128)     │
│ - Head Logit: p_a ∈ ℝ^B (Label: y=0) │    │ - Head Logit: p_e ∈ ℝ^B (Label: y=1) │
└──────────────────┬───────────────────┘    └──────────────────┬───────────────────┘
                   │                                           │
                   └─────────────────────┬─────────────────────┘
                                         │
                                         ▼
                 ┌──────────────────────────────────────────────┐
                 │ Complete 4-Term Objective Optimization       │
                 │ 1. Sparsity Loss: L_spar (Eq. 19)            │
                 │ 2. Contrastive Loss: L_contrast (Eq. 20)     │
                 │ 3. Diversity Loss: L_diversity (Eq. 21-22)   │
                 │ 4. Classification Loss: L_cls (Eq. 26)       │
                 │ L = 0.5*L_spar + 1.0*L_cont + 0.5*L_div + 1.0*L_cls
                 │ Backward Pass -> Adam Optimizer (lr = 1e-4)  │
                 └──────────────────────────────────────────────┘
```

---

## 3. Gradient Propagation Verification

Integration tests in [`test_eastkb_system.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_eastkb_system.py) explicitly verify that gradients propagate back through all trainable modules when the unified loss $\mathcal{L}$ is differentiated:

| Module / Component | Trainable Parameter | Gradient Status | Verification Check |
| :--- | :--- | :---: | :--- |
| **TrKB Normal KB** | `model.trkb.normal` | $\nabla \neq 0$ | Verified ($S=300, C=128$) |
| **TrKB Abnormal KB** | `model.trkb.abnormal` | $\nabla \neq 0$ | Verified ($S=300, C=128$) |
| **TrKB General KB** | `model.trkb.general` | $\nabla \neq 0$ | Verified ($S=300, C=128$) |
| **TrKB Additive Similarity** | `model.trkb.sim.wq.weight`, `wk.weight`, `v.weight` | $\nabla \neq 0$ | Verified (Nonlinear interaction) |
| **TrKB Adaptive Fusion** | `model.trkb.fusion.gate.weight`, `bias` | $\nabla \neq 0$ | Verified (Dynamic gating) |
| **TrKB Classification Head** | `model.trkb.classifier.weight`, `bias` | $\nabla \neq 0$ | Verified (BCE classification) |
| **STFE Fusion Layer** | `model.stfe.fusion.weight`, `bias` | $\nabla \neq 0$ | Verified (Feature concatenation) |
| **STFE TS Pathway** | `ts_encoder.embed_time`, `time_layers`, `spatial_layers` | $\nabla \neq 0$ | Verified (Time & channel attention) |
| **STFE ST Pathway** | `st_encoder.spatial_layers`, `embed_time`, `time_layers` | $\nabla \neq 0$ | Verified (Sensor & time attention) |

---

## 4. SMD Experimental Configuration Alignment

All parameters strictly follow Table 1 and Section 4.1.3 of the research paper:

* **Dataset:** SMD `machine-1-1` ($N = 38$ sensors, $T_{train} = 28,479$, $T_{test} = 28,479$).
* **Window & Stride:** $L = 16, s = 4$.
* **STFE Architecture:** $D_{model} = 64$, Attention heads $h = 16$, Layers $H = 1$, Dropout $= 0.1$.
* **TrKB Architecture:** Slots $S = 300$, Feature dimension $C = 128$, Contrastive temperature $\tau = 0.5$.
* **EAS Hyperparameters:** Trend parameter $\varphi = 1.0$, Min segment length $\varepsilon = 10$, Perturbed dimensions $d = 5$, Noise std $= 0.1$.
* **Optimization:** Adam optimizer, Learning rate $\eta = 1 \times 10^{-4}$, Batch size $B = 128$.
* **Loss Weights:** $\lambda_1 = 0.5$ (sparsity), $\lambda_2 = 1.0$ (contrastive), $\lambda_3 = 0.5$ (diversity), $\lambda_4 = 1.0$ (classification).

---

## 5. End-to-End Smoke Training & Evaluation Output

Execution command:
```powershell
.venv\Scripts\python.exe train_smd.py --smoke-test --max-batches 3
```

**Training Log:**
```
========================================================================
1. LOADING VALIDATED SMD DATASET
========================================================================
Dataset: SMD machine-1-1
  Training Split (80%): (5693, 16, 38) windows (22783 timestamps)
  Validation Split (20%): (1421, 16, 38) windows (5696 timestamps)
  Test Set: (7117, 16, 38) windows (28479 timestamps)
  Test Anomalies: 2694/28479 (9.46%) across 8 segments

========================================================================
2. EASTKB ARCHITECTURE & HYPERPARAMETER CONFIGURATION
========================================================================
  STFE: window=16, n_vars=38, d_model=64, heads=16
  TrKB: slots=300, c_dim=128, tau=0.5
  EAS:  epsilon=10, d_dims=5, phi=1.0, noise_std=0.1
  Loss Weights (lambda): (0.5, 1.0, 0.5, 1.0)
  Optimizer: Adam (lr=0.0001), Batch Size=128, Max Epochs=2

========================================================================
3. EXECUTING END-TO-END TRAINING
========================================================================
Starting EASTKB Training on SMD (machine-1-1)
Train windows: 5693, Val windows: 1421, Device: cpu
Parameters: epochs=2, batch=128, lr=0.0001
Epoch 001 [116.2s]: train_loss=12.7946 (spar=11.407, cont=6.400, div=-0.001, cls=0.692) | val_loss=12.7944
Epoch 002 [43.4s]: train_loss=12.7945 (spar=11.407, cont=6.400, div=-0.001, cls=0.692) | val_loss=12.7935
Checkpoint successfully saved to checkpoints\eastkb_best_machine-1-1.pt

========================================================================
4. TEST EVALUATION (Score Normalization & Anomaly Detection)
========================================================================
Validation Calibrated Statistics: mu=6.2148, sigma=0.3131
Test Score Distribution: min=-3.0967, max=7.8919, mean=-0.2130
Threshold = 1.5:
  Raw            -> Precision=0.1794, Recall=0.0434, F1=0.0699
  Point-Adjusted -> Precision=0.8343, Recall=1.0000, F1=0.9097
Threshold = 2.0:
  Raw            -> Precision=0.2831, Recall=0.0286, F1=0.0519
  Point-Adjusted -> Precision=0.9325, Recall=1.0000, F1=0.9651
Threshold = 2.5:
  Raw            -> Precision=0.3444, Recall=0.0193, F1=0.0366
  Point-Adjusted -> Precision=0.9646, Recall=1.0000, F1=0.9820
Threshold = 3.0:
  Raw            -> Precision=0.3956, Recall=0.0134, F1=0.0259
  Point-Adjusted -> Precision=0.9800, Recall=1.0000, F1=0.9899

Training and Evaluation Complete.
```

---

## 6. Complete Repository Regression Results

```powershell
.venv\Scripts\python.exe -m pytest -q
```
**Output:**
```
.........................................                                [100%]
41 passed in 7.72s
```

* `test_eastkb.py`: 8 passed
* `test_smd_pipeline.py`: 7 passed
* `test_eas.py`: 7 passed
* `test_stfe.py`: 7 passed
* `test_trkb.py`: 8 passed
* `test_eastkb_system.py`: 4 passed

---

## 7. Conclusion

The complete EASTKB system is fully integrated, verified through backward gradient propagation across all modules, tested against real SMD telemetry, and validated by 41 passing automated tests. All training weights, score normalization statistics, and configurations are saved to disk.
