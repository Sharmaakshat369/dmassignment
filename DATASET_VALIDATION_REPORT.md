# SMD Dataset Pipeline Validation Report

**Dataset Target:** Server Machine Dataset (SMD) — `machine-1-1`  
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base* — Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Location:** `data/SMD/train/`, `data/SMD/test/`, `data/SMD/test_label/`  
**Audit & Validation Date:** December 2026  

---

## 1. Executive Summary

A comprehensive validation of the SMD dataset pipeline was performed against the specifications in the EASTKB research paper. The dataset files for `machine-1-1` were verified in place without downloading duplicate data.

A dedicated dataset pipeline module, [`smd_pipeline.py`](file:///c:/Users/shram/Downloads/eastkb_project/smd_pipeline.py), was established to guarantee:
1. Strict 38-feature dimension checking.
2. Chronological 80/20 train/validation partitioning (no shuffling, zero leakage).
3. Standardization strictly computed from the training split, with zero-variance protection for constant sensor channels.
4. Guaranteed window tail coverage ($L=16, s=4$) ensuring 100% test-point coverage.
5. Exact 1-to-1 point-level anomaly label alignment.

A dedicated unit test suite ([`test_smd_pipeline.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_smd_pipeline.py)) was created and executed. All **15 automated tests** (7 dataset tests + 8 model tests) passed successfully. **The dataset pipeline is fully verified and ready for EASTKB integration.**

---

## 2. Verification of the 8 Core Criteria

### 1. Training, Testing, and Label Dimensions
* **Paper Specification (Section 4.1.1, Table 1):** SMD contains 5 consecutive weeks of telemetry across 38 variables.
* **Validation Output:**
  * Training raw shape: `(28479, 38)`
  * Testing raw shape: `(28479, 38)`
  * Ground truth test label shape: `(28479,)`
* **Integrity Check:**
  * No `NaN` values in train, test, or labels (`np.isnan().any() == False`).
  * No `Inf` values in train, test, or labels (`np.isinf().any() == False`).
  * Label values are strictly binary: $\min = 0.0, \max = 1.0$.
* **Status:** **VERIFIED (Pass)**

---

### 2. Correct 38-Variable Handling & Zero-Variance Protection
* **Paper Specification:** Multivariate data with sensor dimension $N = 38$.
* **Validation Output:**
  * Exact variable count verified: $N = 38$ in both train and test sets.
  * Near-zero variance check on training split:
    * **8 columns** in `machine-1-1` exhibit zero variance ($\sigma < 10^{-8}$) in the training split (column indices: `[4, 7, 16, 17, 26, 28, 36, 37]`), corresponding to inactive/constant server metrics.
  * **Zero-Variance Protection Mechanism:**
    * Unprotected division by $\sigma = 0$ results in `NaN` or `Inf`.
    * The pipeline sets $\sigma_{safe} = 1.0$ for columns where $\sigma < 10^{-8}$.
    * For these columns, $(x - \mu) / 1.0 = 0.0$, producing stable, zero-centered constants without numerical blowups.
* **Status:** **VERIFIED (Pass)**

---

### 3. Normalization Using Training Statistics Only (No Leakage)
* **Paper Specification (Section 4.1.3):**
  > *"For each dataset, we extract 20% from the training set as the validation set... optimize using the Adam optimizer."*
* **Validation Output:**
  * Normalization statistics ($\mu \in \mathbb{R}^{38}, \sigma \in \mathbb{R}^{38}$) are computed **strictly on the first 80% chronological split of the training set (`train_split_raw`)**:
    * $\mu_{train} \neq \mu_{full\_train}$
    * $\mu_{train} \neq \mu_{test}$
    * $\sigma_{train} \neq \sigma_{test}$
  * Scaled training data has $\mu \approx 0.0, \sigma \approx 1.0$ across all 30 active sensor channels.
  * Test data is transformed using the fixed training $\mu$ and $\sigma$ without ever contributing to statistics.
* **Status:** **VERIFIED (Pass)**

---

### 4. Sliding Window Length ($L = 16$) and Stride ($s = 4$)
* **Paper Specification (Table 1, Section 4.1.3):**
  * Sliding window size: $w = 16$.
  * Stride: $s = 4$ for SMD.
* **Validation Output:**
  * Extracted window counts:
    * Training split ($T = 22,783$): **5,693 windows**, shape `(5693, 16, 38)`
    * Validation split ($T = 5,696$): **1,421 windows**, shape `(1421, 16, 38)`
    * Test set ($T = 28,479$): **7,117 windows**, shape `(7117, 16, 38)`
  * **Tail-Coverage Check:**
    * Regular stride sequence: $0, 4, 8, \dots, 28460$.
    * $28479 - 16 = 28463$. Because $28463 \pmod 4 \neq 0$, a standard unadjusted stride would miss the final 3 data points.
    * The pipeline enforces `starts[-1] == len(x) - 16`, adding index `28463` to completely cover the tail.
* **Status:** **VERIFIED (Pass)**

---

### 5. Correct Point-Level Anomaly Label Alignment
* **Paper Specification (Section 3.5, Equations 28–29):**
  * Anomaly detection is evaluated per time point $x_t$ against binary ground truth labels.
* **Validation Output:**
  * Test point coverage count:
    $$\min_{t} \text{coverage}(t) = 1.0, \quad \max_{t} \text{coverage}(t) = 5.0$$
    * Boundary points ($t < 16$ or $t > 28463$) are covered by 1 to 4 windows.
    * Interior points are covered by $16 / 4 = 4$ overlapping windows.
    * Overlapping window predictions are accumulated and normalized by point-wise coverage counts.
  * Every timestamp $t \in [0, 28478]$ maps 1-to-1 to ground truth label $y_t \in \{0, 1\}$.
* **Status:** **VERIFIED (Pass)**

---

### 6. Chronological 20% Training-Validation Split
* **Paper Specification (Section 4.1.3):**
  > *"For each dataset, we extract 20% from the training set as the validation set."*
* **Validation Output:**
  * Total training points: $28,479$
  * Training split (first 80%): $22,783$ points ($80.00\%$)
  * Validation split (last 20%): $5,696$ points ($20.00\%$)
  * Strict temporal cut: $T_{train\_split} = [0, 22782]$, $T_{val\_split} = [22783, 28478]$.
  * Windows for train and validation are generated independently within their respective bounds, ensuring no window spans across the partition boundary.
* **Status:** **VERIFIED (Pass)**

---

### 7. No Test-Data Leakage
* **Verification:**
  1. Mean and standard deviation are calculated strictly on `train_split`.
  2. Validation loss and early stopping use `val_split`.
  3. Anomaly score mean and standard deviation for z-score standardization are computed on `val_split` predictions, not `test`.
  4. Test data is touched strictly at evaluation time in `score(test_raw)`.
* **Status:** **VERIFIED (Pass)**

---

### 8. Handling of Normal and Anomalous Samples
* **Training Data:** Unsupervised training regime assumes the training set consists of operational normal patterns.
* **Test Data Anomaly Distribution:**
  * Total anomalous time steps: **2,694** out of $28,479$ ($9.46\%$).
  * The anomalies form **8 continuous segments**:
    1. Segment 1: `[15849:16395]` — 546 steps
    2. Segment 2: `[16963:17517]` — 554 steps
    3. Segment 3: `[18071:18528]` — 457 steps
    4. Segment 4: `[19367:20088]` — 721 steps
    5. Segment 5: `[20786:21195]` — 409 steps
    6. Segment 6: `[24679:24682]` — 3 steps
    7. Segment 7: `[26114:26116]` — 2 steps
    8. Segment 8: `[27554:27556]` — 2 steps
* **Status:** **VERIFIED (Pass)**

---

## 3. Dataset Pipeline Corrections Implemented

1. **Created [`smd_pipeline.py`](file:///c:/Users/shram/Downloads/eastkb_project/smd_pipeline.py):**
   * Encapsulates `SMDDataset` dataclass and `load_smd_dataset()` factory function.
   * Enforces zero-variance masking, chronological splitting, train-only normalization, and full sliding-window tail coverage.
2. **Created [`test_smd_pipeline.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_smd_pipeline.py):**
   * Implements 7 dedicated pytest cases checking dimensions, zero-variance protection, leakage isolation, window shapes, label alignment, split fractions, and anomaly segment intervals.
3. **Updated [`run_smd.py`](file:///c:/Users/shram/Downloads/eastkb_project/run_smd.py):**
   * Migrated from ad-hoc file reading to `load_smd_dataset()`, ensuring consistent pipeline execution.

---

## 4. Test Suite Execution Output

```powershell
.venv\Scripts\python.exe -m pytest -q
```

**Output:**
```
...............                                                          [100%]
15 passed in 12.32s
```

* `test_eastkb.py`: 8 passed
  * `test_windows_cover_tail` [PASS]
  * `test_simulation_changes_only_masked_steps` [PASS]
  * `test_shapes` [PASS]
  * `test_univariate` [PASS]
  * `test_attention_depends_on_input` [PASS]
  * `test_all_knowledge_bases_get_gradients` [PASS]
  * `test_point_adjust` [PASS]
  * `test_end_to_end` [PASS]
* `test_smd_pipeline.py`: 7 passed
  * `test_dimensions` [PASS]
  * `test_38_variables_handling` [PASS]
  * `test_normalization_train_statistics_only` [PASS]
  * `test_sliding_window_length_and_stride` [PASS]
  * `test_point_level_anomaly_label_alignment` [PASS]
  * `test_train_val_split_20_percent` [PASS]
  * `test_anomaly_segment_extraction` [PASS]

---

## 5. Integration Readiness Verdict

| Requirement | Audit Result | Ready for Integration? |
| :--- | :--- | :---: |
| Data Dimensions & Feature Count | 38 variables verified, zero-variance channels stabilized | **YES** |
| Data Preprocessing & Leakage | Train-only normalization, strict 80/20 temporal split | **YES** |
| Windowing & Tail Coverage | Window 16, Stride 4, 100% test point coverage guaranteed | **YES** |
| Label Alignment & Anomaly Segments | 8 anomaly segments, exact 1-to-1 point alignment | **YES** |
| Automated Test Verification | 15/15 unit tests passing | **YES** |

**Final Verdict:** The SMD dataset pipeline is mathematically verified, leakage-free, and fully ready for EASTKB integration.
