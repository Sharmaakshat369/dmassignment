# EASTKB Codebase Audit Report

**Audit Target:** EASTKB Course Re-implementation (`eastkb.py`, `run_demo.py`, `test_eastkb.py`, `run_smd.py`, `README.md`)  
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base* — Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Date:** November 2026  
**Auditor:** Automated Codebase Audit Agent  

---

## 1. Executive Summary

This repository contains a concise, self-contained PyTorch prototype (287 lines in `eastkb.py`) implementing an attempted version of the EASTKB model. While the high-level workflow executes end-to-end without crashing, a rigorous audit against the original paper reveals that **the repository is an approximation rather than an exact implementation of the paper**.

Several core mathematical formulations in the paper contain inherent ambiguities or mathematical flaws that the original codebase author had to circumvent using heuristic modifications (tagged as `"CHOICE"` in the source code). Furthermore, key components of the spatio-temporal feature extraction (STFE), anomaly simulation (EAS), contrastive pairing, and evaluation metrics deviate substantially from the published paper.

---

## 2. Component-by-Component Audit (Items 1–10)

### 1. EAS with Intercept, Simulate, and Refactor Operations
* **Paper Reference:** Section 3.2, Equations 2–8, Figures 2–4.
* **Code Location:** `eastkb.py`, lines 48–74 (`simulate_anomalies`).
* **Audit Status:** **Implemented differently from the paper**
* **Detailed Findings:**
  * **Intercept:** The paper states that exogenous sample $X_j$ is randomly intercepted from the global collection of sliding sub-sequences $\Omega = \{X_1, \dots, X_N\}$ with minimum length $\varepsilon$. In `eastkb.py`, $X_j$ is selected strictly from within the current mini-batch (`j = (i + randint(1, B - 1)) % B`). If batch size $B=1$, $j=i$, collapsing to a same-window refactoring (which the paper's ablation shows underperforms cross-window refactoring).
  * **Simulate (Eq. 4):** The paper defines trend disturbance $S_{tr} = \varphi \cdot (p \cdot A + q \cdot A^2) + N_G$ with unnormalized temporal indices $A = \{1, 2, \dots, L\}$. In `eastkb.py`, line 66 normalizes $A$ to $(0, 1]$ (`a = torch.arange(...) / length`). While this prevents explosive quadratic values, it alters the disturbance scale compared to the paper.
  * **Noise distribution:** The paper assumes Gaussian noise $N_G$ without specifying variance; the code adopts $\sigma = 0.1$ (`noise_std = 0.1`).
  * **Dimensional selection:** The paper specifies perturbing $d$ dimensions randomly ($d=15$ for ASD, $d=5$ for other multivariate datasets). The code uses `k = min(cfg.n_dims, N)`, which aligns when `n_dims` is configured per dataset, but does not enforce univariate vs. multivariate logic automatically.

---

### 2. Both Parallel STFE Transformer Pathways (Temporal-Spatial and Spatial-Temporal)
* **Paper Reference:** Section 3.3, Equations 10–15, Figures 2 and 5.
* **Code Location:** `eastkb.py`, lines 95–114 (`STFE`).
* **Audit Status:** **Implemented differently from the paper**
* **Detailed Findings:**
  * **Pathway Structure:** The model defines two pathways (`time_ts` $\to$ `space_ts` and `space_st` $\to$ `time_st`).
  * **Critical Dimension Flaw in TS Pathway:**
    * In the paper (Section 3.3.1), the input $X_{TS}^{IN} \in \mathbb{R}^{L \times N}$ is embedded to dimension $D_{model}$ ($X_{Time} \in \mathbb{R}^{L \times D_{model}}$), and then transposed to capture inter-sensor relationships across $N$.
    * In `eastkb.py` lines 108–109:
      ```python
      a = self.time_ts(add_pe(self.embed_ts(x)))          # (B, L, D)
      a = self.space_ts(add_pe(a.transpose(1, 2))).transpose(1, 2)
      ```
      Because `embed_ts` already projected sensor dimension $N$ to hidden dimension $D_{model}$, transposing dimension 1 and 2 produces tensor shape `(B, D, L)`. When passed to `self.space_ts = transformer(w, h, k)` (where $w = \text{window}$), `TransformerEncoder` treats $D_{model}$ as the sequence length and $L$ as the feature dimension! Hence, **it attends across latent hidden channels $D_{model}$, not across physical sensors $N$**.
  * **Rigid Divisibility Constraint:** Because `space_ts` treats `window` length as the embedding dimension of the transformer, PyTorch requires `cfg.window % cfg.heads == 0`. In the paper, attention heads $h$ divide $D_{model}$, not the temporal window length $L$.

---

### 3. Three Separate Trainable Knowledge Bases: General, Normal, and Abnormal
* **Paper Reference:** Section 3.4, Section 3.4.1, Figure 2.
* **Code Location:** `eastkb.py`, lines 136–138 (`EASTKB.__init__`), lines 147–153 (`branch`).
* **Audit Status:** **Implemented correctly**
* **Detailed Findings:**
  * The implementation instantiates three distinct `nn.Parameter` tensors:
    * `self.normal`: shape $(S, C)$
    * `self.abnormal`: shape $(S, C)$
    * `self.general`: shape $(S, C)$
  * Normal samples query `self.normal` and `self.general`.
  * Abnormal samples query `self.abnormal` and `self.general`.
  * Verified in `test_eastkb.py` line 50 (`test_all_knowledge_bases_get_gradients`): all three matrices receive non-zero gradients during training.

---

### 4. Learnable Additive Similarity as Defined in Equation 18
* **Paper Reference:** Section 3.4.1, Equations 17–18.
* **Code Location:** `eastkb.py`, lines 116–127 (`AdditiveSimilarity`).
* **Audit Status:** **Implemented differently from the paper** (Mathematically Necessary Correction)
* **Detailed Findings:**
  * Paper Equation 18 states:
    $$\text{add}(z_l, \pi_s) = v^T \cdot (W_q \cdot z_l + W_k \cdot \pi_s)$$
  * In `eastkb.py` line 126:
    ```python
    return self.v(torch.tanh(self.wq(q).unsqueeze(-2) + self.wk(k))).squeeze(-1)
    ```
  * **Why it was changed:** In the paper's formula, there is no activation function between the linear projections and $v^T$. Mathematically:
    $$v^T (W_q z_l + W_k \pi_s) = v^T W_q z_l + v^T W_k \pi_s$$
    When substituted into the softmax of Equation 17:
    $$\theta_{l, s} = \frac{\exp(v^T W_q z_l + v^T W_k \pi_s)}{\sum_{i=1}^S \exp(v^T W_q z_l + v^T W_k \pi_i)} = \frac{\exp(v^T W_q z_l) \cdot \exp(v^T W_k \pi_s)}{\exp(v^T W_q z_l) \sum_{i=1}^S \exp(v^T W_k \pi_i)} = \frac{\exp(v^T W_k \pi_s)}{\sum_{i=1}^S \exp(v^T W_k \pi_i)}$$
    **The query feature $z_l$ cancels out completely in the softmax.** The paper authors mistakenly omitted the standard non-linearity (e.g. $\tanh$ from Bahdanau attention). Without `tanh`, the attention weights $\theta_{l, s}$ are static constants independent of input data. The codebase author correctly added `torch.tanh`, documenting it as a required `"CHOICE"`.

---

### 5. Entropy-Based Sparsity Loss (Equation 19)
* **Paper Reference:** Section 3.4.1, Equation 19.
* **Code Location:** `eastkb.py`, lines 143–145, 153, 176–181.
* **Audit Status:** **Implemented correctly**
* **Detailed Findings:**
  * Computes $\mathcal{L}_{spar} = -\frac{1}{L} \sum_{l=1}^L \sum_{s=1}^S \theta_{l, s} \log \theta_{l, s}$.
  * In code: `-(theta * torch.log(theta + 1e-12)).sum(-1).mean()`.
  * Applied to both the specific knowledge base read and the general knowledge base read for both normal and abnormal branches, then averaged.

---

### 6. Diverse Contrastive Learning (Equations 20–22)
* **Paper Reference:** Section 3.4.2, Equations 20–22.
* **Code Location:** `eastkb.py`, lines 155–173 (`contrast_loss`, `diversity_loss`).
* **Audit Status:** **Implemented differently from the paper**
* **Detailed Findings:**
  * **Contrastive Loss (Eq. 20):**
    * The paper specifies contrasting slots against positive pairs $\pi_s^+$ from the same base and negative pairs across bases. However, the paper never specifies how static knowledge slots form positive pairs.
    * In `eastkb.py` line 162, the author adopted an ad-hoc heuristic: pairing slot $i$ with adjacent slot $(i + 1) \pmod S$ (`CHOICE: the positive is the next slot in the same base`). This creates an arbitrary hardcoded ring topology among slots not justified by the paper.
  * **Diversity Loss (Eqs. 21–22):**
    * Paper Eq. 21 penalizes similarity concentration by maximizing similarity variance across slots:
      $$\mathcal{L}_{diversity} = -\frac{1}{S} \sum_{i=1}^S \left[ \frac{1}{S-1} \sum_{j \neq i}^S (\text{add}(\pi_i, \pi_j) - \text{add}_i)^2 \right]$$
    * In `eastkb.py`, line 169 adds `torch.tanh(self.sim(m, m))` before computing the variance. Without `tanh`, unbounded logits can cause variance to explode to negative infinity during gradient descent.
    * The paper formulation computes diversity on the knowledge base; the code computes and averages diversity across all three bases (`normal`, `abnormal`, `general`).

---

### 7. Adaptive Fusion (Equations 23–25)
* **Paper Reference:** Section 3.4.3, Equations 23–25, Figure 6.
* **Code Location:** `eastkb.py`, lines 147–153 (`branch`).
* **Audit Status:** **Implemented correctly**
* **Detailed Findings:**
  * The paper specifies fusing the specific base output $Z^{specific}$ and general base output $Z^{gen}$ using dynamic coefficient weights $\gamma_a$ and $\beta_a$:
    $$\tilde{Z}_a = \gamma_a \otimes Z_a^{nor} + \beta_a \otimes Z_a^{gen}$$
  * In code:
    ```python
    w = torch.softmax(self.gate(torch.cat([specific, shared], -1)), -1)
    fused = w[..., :1] * specific + w[..., 1:] * shared
    ```
  * `self.gate = nn.Linear(2 * c, 2)` dynamically predicts channel/instance weights normalized by softmax. This matches the formulation and architectural diagram.

---

### 8. Classification Loss (Equation 26)
* **Paper Reference:** Section 3.4.3, Equation 26.
* **Code Location:** `eastkb.py`, lines 140, 153, 178–181.
* **Audit Status:** **Implemented correctly**
* **Detailed Findings:**
  * The representations of normal ($y=0$) and abnormal ($y=1$) are classified using a linear classification head (`self.head = nn.Linear(c, 1)`).
  * Binary cross-entropy with logits (`F.binary_cross_entropy_with_logits`) is computed over both classes, matching Equation 26.

---

### 9. Complete Four-Term Training Objective (Equation 27)
* **Paper Reference:** Section 3.5, Equation 27, Section 4.1.3.
* **Code Location:** `eastkb.py`, lines 30, 180–182 (`loss`).
* **Audit Status:** **Implemented correctly**
* **Detailed Findings:**
  * Objective: $\mathcal{L} = \lambda_1 \mathcal{L}_{spar} + \lambda_2 \mathcal{L}_{contrast} + \lambda_3 \mathcal{L}_{diversity} + \lambda_4 \mathcal{L}_{cls}$.
  * Weights in paper: $\lambda_1 = 0.5, \lambda_2 = 1.0, \lambda_3 = 0.5, \lambda_4 = 1.0$.
  * In code: `lambdas: tuple = (0.5, 1.0, 0.5, 1.0)`.
  * Weighted loss sum is computed and backpropagated correctly.

---

### 10. Test-Time Anomaly Scoring and Thresholding (Equations 28–29)
* **Paper Reference:** Section 3.5, Equations 28–29.
* **Code Location:** `eastkb.py`, lines 184–188 (`EASTKB.score`), lines 251–268 (`Detector.score`, `Detector.predict`).
* **Audit Status:** **Partially implemented**
* **Detailed Findings:**
  * **Equation 28 (Distance to Normal Slot):**
    `Score(z_t) = \| z_t - \pi_s \|_2` is computed in `EASTKB.score` via `torch.cdist(z, self.normal).min(1).values`. This correctly evaluates Euclidean distance to the nearest normal slot.
  * **Window-to-Point Score Mapping:** `Detector._raw_scores` averages overlapping window anomaly scores back to original time steps $t$.
  * **Equation 29 (Threshold Search):**
    * The paper states: *"search for the optimal anomaly threshold, $\xi \in [-3, 3]$, according to the $3\sigma$ principle to determine whether $x_t$ is abnormal"*.
    * In `eastkb.py` line 267, `predict` uses a fixed default threshold: `(self.score(series) > 3.0).astype(int)`. **There is no dynamic threshold search or validation tuning mechanism implemented.**

---

## 3. Execution Flow Trace Starting from `run_demo.py`

When executing `python run_demo.py`, the exact call graph and data transformations are:

```mermaid
flowchart TD
    A["run_demo.py: make_series()"] -->|train (2000, 3), test (800, 3)| B["Detector(cfg).fit(train)"]
    B --> C["_scale(): Compute mean/std on first 80% (1600 steps)"]
    C --> D["sliding_windows(): window=16, stride=4 -> tr (397, 16, 3), va (97, 16, 3)"]
    D --> E["Epoch Loop (10 epochs)"]
    E --> F["_epoch(): Batch size 32"]
    F --> G["simulate_anomalies(xa, cfg) -> xe (B, 16, 3)"]
    G --> H["EASTKB.loss(xa, xe)"]
    H --> I["EASTKB.branch(xa, normal) & branch(xe, abnormal)"]
    I --> J["STFE.forward(): Dual-path Time/Space Transformers"]
    J --> K["AdditiveSimilarity: v(tanh(Wq*z + Wk*pi))"]
    K --> L["Read normal/abnormal & general slots -> Softmax attention"]
    L --> M["Gate Linear + Softmax -> Adaptive Fusion"]
    M --> N["Linear Head -> Classification Logits"]
    H --> O["contrast_loss() + diversity_loss()"]
    H --> P["Total Loss: sum(lambda_i * loss_i)"]
    P --> Q["Loss.backward() -> Adam.step()"]
    E --> R["Validation epoch -> Early stopping check"]
    B --> S["Compute validation score mean/std on va set"]
    B --> T["Detector.predict(test, threshold=3.0)"]
    T --> U["sliding_windows(test) -> STFE -> cdist(z, normal).min()"]
    U --> V["Average overlapping scores -> Standardize -> Threshold at 3.0"]
    T --> W["precision_recall_f1(): raw & point-adjusted"]
```

### Classes and Functions Actually Executed During Training:
1. `run_demo.make_series`: Generates synthetic 3-channel wave data.
2. `eastkb.Detector.__init__`: Instantiates `EASTKB` model on GPU/CPU.
3. `eastkb.Detector.fit`:
   - `_scale`: Normalizes data based on train slice mean/std.
   - `sliding_windows`: Slices 2D time series into overlapping 3D window tensors.
   - `_epoch`:
     - `simulate_anomalies`: Samples random segments, applies polynomial trend + noise, refactors into base series.
     - `EASTKB.loss`:
       - `EASTKB.branch`: Executes `STFE`, `EASTKB.read` (calls `AdditiveSimilarity`), `gate` fusion, and `head` projection.
       - `EASTKB.contrast_loss`: Concatenates normal/abnormal slots, applies `AdditiveSimilarity`, evaluates cross-entropy against shifted indices.
       - `EASTKB.diversity_loss`: Evaluates similarity variance across memory slots.
       - `F.binary_cross_entropy_with_logits`: Computes classification loss.
     - `optimizer.step()`: Updates weights.
   - `_raw_scores`: Reconstructs validation step scores for score normalization.
4. `eastkb.Detector.predict`: Standardizes test scores and thresholds at $3.0$.
5. `eastkb.precision_recall_f1` & `eastkb.point_adjust`: Calculates detection metrics.

---

## 4. Dataset, Preprocessing, Hyperparameters, and Metrics Inspection

| Aspect | Paper Specification | Implementation in Repository | Compliance Status |
| :--- | :--- | :--- | :--- |
| **Datasets Evaluated** | SMD, ASD, MSL, SWaT, AIOps, UCR (6 real-world benchmarks) | `run_demo.py` uses synthetic sine/cosine waves. (SMD `machine-1-1` text files downloaded to `data/SMD/`). | **Synthetic by default; real benchmark not integrated into test/demo suite.** |
| **Preprocessing** | Z-score normalization | Normalizes using mean and std computed on first 80% of training data; clamps $\sigma < 10^{-8}$ to 1. | **Implemented correctly** |
| **Window Length $L$** | $L = 16$ | $L = 16$ (`window = 16`) | **Implemented correctly** |
| **Stride** | Stride = 8 (ASD, AIOps), Stride = 4 (others) | Default `stride = 4` | **Implemented correctly** |
| **Knowledge Dimension $C$** | $C = 128$ ($D_{model} = 64$) for multivariate; $C = 64$ for univariate | Default `d_model = 64` ($C = 128$); overridden to 32 in `run_demo.py` | **Implemented correctly** |
| **Knowledge Slots $S$** | $S = 300$ slots | Default `slots = 300`; overridden to 32 in `run_demo.py` | **Implemented correctly** |
| **Optimizer & LR** | Adam, LR $= 10^{-4}$, 100 epochs | Config has LR $= 10^{-4}$, 100 epochs; `run_demo.py` overrides to LR $= 10^{-3}$, 10 epochs | **Partially aligned** |
| **Early Stopping** | Early stopping enabled (patience not stated in paper) | Implemented with `patience = 5` | **Reasonable assumption** |
| **Evaluation Metrics** | Raw Precision/Recall/F1, Point-Adjusted F1, Affiliation Precision/Recall/F1, and VUS-PR | Only implements Raw and Point-Adjusted Precision/Recall/F1. **Affiliation metrics and VUS-PR are completely missing.** | **Partially implemented** |

---

## 5. Summary Table: Paper vs. Implementation

| # | Feature / Component | Paper Eq. / Ref. | Implementation Status | Core Discrepancy / Root Cause |
|---|---|---|---|---|
| 1 | EAS (Intercept, Simulate, Refactor) | Sec. 3.2, Eqs. 2–8 | **Implemented differently** | Normalized $A \in (0, 1]$; batches restrict exogenous pool; fixed noise std $= 0.1$. |
| 2 | STFE Dual-Path Transformer | Sec. 3.3, Eqs. 10–15 | **Implemented differently** | TS path spatial attention attends across latent channels $D_{model}$ instead of sensors $N$; requires window divisible by heads. |
| 3 | Triplet Knowledge Base ($\Pi^{gen}, \Pi^{nor}, \Pi^{abn}$) | Sec. 3.4.1 | **Implemented correctly** | Correct shapes $(S, C)$, independent parameter tensors, receiving gradients. |
| 4 | Additive Similarity | Sec. 3.4.1, Eq. 18 | **Implemented differently** | Paper Eq. 18 linearly cancels in softmax; `torch.tanh` was added to restore input dependency. |
| 5 | Sparsity Loss | Sec. 3.4.1, Eq. 19 | **Implemented correctly** | Negative entropy over normalized similarity weights $\theta$. |
| 6 | Diverse Contrastive Learning | Sec. 3.4.2, Eqs. 20–22 | **Implemented differently** | Heuristic circular positive pairs $(i+1) \pmod S$; `tanh` added to diversity variance to prevent unbounded divergence. |
| 7 | Adaptive Fusion | Sec. 3.4.3, Eqs. 23–25 | **Implemented correctly** | Gated softmax over concatenated specific and general features. |
| 8 | Classification Loss | Sec. 3.4.3, Eq. 26 | **Implemented correctly** | Linear classifier with binary cross-entropy on normal vs simulated abnormal. |
| 9 | Four-Term Loss Objective | Sec. 3.5, Eq. 27 | **Implemented correctly** | $\lambda = (0.5, 1.0, 0.5, 1.0)$, correct summation. |
| 10 | Testing Anomaly Score & Threshold | Sec. 3.5, Eqs. 28–29 | **Partially implemented** | Minimum distance to normal slots is implemented; dynamic $\xi \in [-3, 3]$ search is missing (fixed at $3.0$). |
| 11 | Evaluation Metrics | Sec. 4.1.2 | **Partially implemented** | Affiliation metrics and VUS-PR from the paper are completely missing. |

---

## 6. Prioritized List of Corrections

### Priority 1: Architectural & Mathematical Fixes (High Priority)
1. **Fix Spatial Attention in STFE (`eastkb.py:95–114`):**
   * Refactor the Temporal-Spatial (TS) pathway so that spatial self-attention operates across actual sensor dimensions $N$ rather than latent embedding channels $D_{model}$.
   * Decouple the attention head divisibility requirement from the temporal window length $L$.
2. **Global Exogenous Sampling in EAS (`eastkb.py:49–73`):**
   * Allow `simulate_anomalies` to sample exogenous donor segments from the full training window set rather than exclusively within the mini-batch, avoiding degeneration when batch size is small.
3. **Formalize Contrastive Positive Pairing (`eastkb.py:155–164`):**
   * Replace the arbitrary $(i+1) \pmod S$ circular pairing with a principled positive definition (e.g., augmented temporal views of the same sample representation or semantic clustering of slots).

### Priority 2: Benchmark & Evaluation Alignment (Medium Priority)
4. **Implement Dynamic Threshold Search (Equation 29):**
   * Implement an automated threshold search over $\xi \in [-3, 3]$ on the validation set according to the $3\sigma$ principle, rather than hardcoding `threshold = 3.0`.
5. **Implement Affiliation and VUS-PR Metrics (Section 4.1.2):**
   * Integrate `affiliation` (precision, recall, F1) and `vus-pr` metrics to avoid relying solely on point-adjusted F1, which [README.md](file:///c:/Users/shram/Downloads/eastkb_project/README.md) already notes heavily overstates detection performance.
6. **Standardize Benchmark Datasets:**
   * Provide data loaders and preprocessing scripts for the actual paper benchmarks (SMD, MSL, SWaT, UCR) matching the configurations in Table 1 and Section 4.1.3 of the paper.

### Priority 3: Code Cleanliness & Documentation (Low Priority)
7. **Document Mathematical Corrections:**
   * Add inline mathematical proofs in docstrings explaining why `torch.tanh` was inserted in Eq. 18 and Eq. 22 to assist future code maintainers.
8. **Unify Configuration Handling:**
   * Ensure that dataset-specific hyperparameters ($d=15$ for ASD, $d=5$ for SMD/MSL/SWaT, attention heads $h=16$ vs $h=4$) are automatically selected based on the target dataset name.
