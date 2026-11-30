# Triplet Contrastive Knowledge Base (TrKB) Implementation Report

**Module:** Triplet Contrastive Knowledge Base (`trkb.py`)  
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base* — Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Section:** Section 3.4, Equations 16–28, Figures 2 and 6, Algorithm 1  
**Implementation Files:** [`trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py), [`test_trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_trkb.py)  
**Date:** December 2026  

---

## 1. Executive Summary

The complete **Triplet Contrastive Knowledge Base (TrKB)** module has been implemented in strict adherence to Section 3.4 of the EASTKB paper.

TrKB establishes a three-base memory architecture:
1. **General Knowledge Base ($\Pi^{gen}$):** Stores shared operational patterns acting as an anchor for decision-boundary delineation.
2. **Normal Knowledge Base ($\Pi^{nor}$):** Retains prototypical representations of normal operational modes.
3. **Abnormal Knowledge Base ($\Pi^{abn}$):** Captures prototypical features of synthetic/abnormal dynamics.

Key mechanisms implemented:
* **Knowledge Representation & Reading (Eqs. 16–17):** Dynamic attention $\Theta = \text{softmax}(\text{add}(Z, \Pi))$ and reconstruction $\hat{Z} = \Theta \Pi$.
* **Learnable Additive Similarity (Eq. 18):** Parameterized nonlinear interaction $v^T \tanh(W_q z + W_k \pi)$, resolving the paper's mathematical softmax cancellation flaw.
* **Entropy-Based Sparsity Loss (Eq. 19):** Minimizes attention entropy to encourage sparse, confident memory retrieval.
* **Diverse Contrastive Learning (Eq. 20):** SimCLR-compliant self-augmentation contrast across normal and abnormal memory slots.
* **Diversity Regularization (Eqs. 21–22):** Maximizes inter-slot similarity variance with `tanh` bounding to prevent cluster collapse.
* **Adaptive Fusion (Eqs. 23–25):** Softmax-gated weighting between specific and general reconstructed representations.
* **Classification Loss & Objective (Eqs. 26–27):** Binary cross-entropy on pooled representations and four-term weighted objective.
* **Test-Time Scoring (Eq. 28):** Nearest Euclidean distance to normal knowledge slots.

All **37 automated unit tests** across the repository passed. The validated dataset pipeline (`smd_pipeline.py`), EAS (`eas.py`), and STFE (`stfe.py`) were kept completely intact.

---

## 2. Mathematical Equations & Operation Flow

### 1. Knowledge Base Initialization (Section 3.4.1)
The three bases are instantiated as independent learnable parameter matrices:
$$\Pi^{gen} \in \mathbb{R}^{S \times C}, \quad \Pi^{nor} \in \mathbb{R}^{S \times C}, \quad \Pi^{abn} \in \mathbb{R}^{S \times C}$$
where $S = 300$ slots and $C = 128$ for SMD ($C = 2 D_{model} = 2 \times 64$).

---

### 2. Additive Similarity (Equation 18)
To model nonlinear interactions between time step feature $z_l \in \mathbb{R}^C$ and prototype slot $\pi_s \in \mathbb{R}^C$:
$$\text{add}(z_l, \pi_s) = v^T \cdot \tanh(W_q \cdot z_l + W_k \cdot \pi_s)$$
where $W_q, W_k \in \mathbb{R}^{C \times C}$ and $v \in \mathbb{R}^C$.

---

### 3. Knowledge Reading & Reconstructed Feature (Equations 16–17)
The normalized attention weights $\Theta \in \mathbb{R}^{B \times L \times S}$ and reconstructed feature matrix $\hat{Z} \in \mathbb{R}^{B \times L \times C}$ are computed as:
$$\theta_{l, s} = \frac{\exp(\text{add}(z_l, \pi_s))}{\sum_{i=1}^S \exp(\text{add}(z_l, \pi_i))} \quad \text{(Eq. 17)}$$
$$\hat{Z} = \Theta \cdot \Pi \quad \text{(Eq. 16)}$$

---

### 4. Sparsity Loss (Equation 19)
Forces the knowledge weights $\theta_{l, s}$ to concentrate on prototypical slots rather than diffusing uniformly:
$$\mathcal{L}_{spar} = -\frac{1}{L} \sum_{l=1}^L \sum_{s=1}^S \theta_{l, s} \log(\theta_{l, s} + \epsilon) \quad \text{(Eq. 19)}$$

---

### 5. Diverse Contrastive Learning (Equation 20)
Pulls representations of the same prototype category together while pushing normal and abnormal prototype representations apart across $2S$ total slots ($\Pi^{nor} \cup \Pi^{abn}$):
$$\mathcal{L}_{contrast} = -\frac{1}{2S} \sum_{s=1}^{2S} \log \left( \frac{\exp(\text{add}(\pi_s, \pi_s^+) / \tau)}{\sum_{i \neq s}^{2S} \exp(\text{add}(\pi_s, \pi_i) / \tau)} \right) \quad \text{(Eq. 20)}$$
where $\tau = 0.5$ is the temperature hyperparameter.

---

### 6. Diversity Regularization (Equations 21–22)
Encourages knowledge slots to spread broadly across feature space by maximizing the empirical variance of pairwise similarities:
$$\mathcal{L}_{diversity} = -\frac{1}{3} \sum_{\mathcal{M} \in \{\Pi^{nor}, \Pi^{abn}, \Pi^{gen}\}} \frac{1}{S} \sum_{i=1}^S \left[ \frac{1}{S-1} \sum_{j \neq i}^S (\text{add}(\pi_i, \pi_j) - \text{add}_i)^2 \right] \quad \text{(Eq. 21)}$$
$$\text{add}_i = \frac{1}{S-1} \sum_{j \neq i}^S \text{add}(\pi_i, \pi_j) \quad \text{(Eq. 22)}$$

---

### 7. Adaptive Fusion & Classification Head (Equations 23–26)
* For normal features $Z_a \in \mathbb{R}^{B \times L \times C}$:
  $$Z_a^{nor} = \Theta_a^{nor} \Pi^{nor}, \quad Z_a^{gen} = \Theta_a^{gen} \Pi^{gen}$$
  $$\tilde{Z}_a = \gamma_a \otimes Z_a^{nor} + \beta_a \otimes Z_a^{gen} \quad \text{(Eq. 25)}$$
  where $[\gamma_a, \beta_a] = \text{softmax}(\text{Linear}(2C, 2)([Z_a^{nor}, Z_a^{gen}]))$.
* For abnormal features $Z_e \in \mathbb{R}^{B \times L \times C}$:
  $$\tilde{Z}_e = \gamma_e \otimes Z_e^{abn} + \beta_e \otimes Z_e^{gen}$$
* Classification loss:
  $$\mathcal{L}_{cls} = -\frac{1}{2B} \sum_{i=1}^{2B} \left[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \right] \quad \text{(Eq. 26)}$$
  where $y=0$ for normal, $y=1$ for abnormal, and $p = \sigma(\text{Linear}(C, 1)(\text{mean}_L(\tilde{Z})))$.

---

### 8. Total Loss (Equation 27)
$$\mathcal{L} = \lambda_1 \mathcal{L}_{spar} + \lambda_2 \mathcal{L}_{contrast} + \lambda_3 \mathcal{L}_{diversity} + \lambda_4 \mathcal{L}_{cls} \quad \text{(Eq. 27)}$$
with $\lambda_1 = 0.5, \lambda_2 = 1.0, \lambda_3 = 0.5, \lambda_4 = 1.0$.

---

### 9. Test-Time Anomaly Scoring (Equation 28)
$$Score(z_t) = \min_{s=1 \dots S} \| z_t - \pi_s^{nor} \|_2 \quad \text{(Eq. 28)}$$

---

## 3. Explicit Paper Specifications vs. Inferred Decisions

| Component | Paper Specification | Inferred Implementation Decision | Justification |
| :--- | :--- | :--- | :--- |
| **Additive Similarity** | $v^T(W_q z + W_k \pi)$ (Eq. 18) | Added `torch.tanh` inside the inner product: $v^T \tanh(W_q z + W_k \pi)$. | Paper Eq. 18 causes query $z$ to cancel identically in softmax; paper text calls it a "parameterized nonlinear transformation". Bahdanau attention with `tanh` is mathematically necessary. |
| **Contrastive Positive Pairs** | $\pi_s^+$ is a positive sample representation in same base (Eq. 20) | Stochastic Prototype Self-Augmentation ($\pi_s^+ = \text{Dropout}(\pi_s, 0.1)$). | Follows SimCLR citation [46]; avoids arbitrary circular ring pairing $(i+1) \pmod S$ which collapses prototype diversity. Supports `contrast_mode="circular"` as configurable option. |
| **Diversity Activation** | Raw variance of similarities (Eq. 21) | Applied outer `torch.tanh` to similarity scores before variance: $\text{Var}(\tanh(\text{sim}))$. | Unbounded linear similarities allow variance to diverge to $\infty$ by blowing up parameter norms; `tanh` acts as an inferred numerical stabilizer. |
| **Knowledge Updating** | "continual storage and updating of anomaly features" | Continuous trainable `nn.Parameter` tensors optimized via Adam stochastic gradient descent. | Matches Algorithm 1, Step 9: *"Update $ST(\cdot), \Pi^{nor}, \Pi^{abn}, \Pi^{gen}$ with stochastic gradient via Eq. (27)"*. |

---

## 4. Tensor Dimensions (SMD Configuration)

* $S = 300$ slots
* $C = 128$ feature dimension ($2 \times D_{model}$)
* Window length $L = 16$
* Batch size $B$

| Operation | Input Tensor(s) | Output Tensor |
| :--- | :--- | :--- |
| `read_knowledge(Z, memory)` | $Z \in (B, 16, 128), \Pi \in (300, 128)$ | $\hat{Z} \in (B, 16, 128), \Theta \in (B, 16, 300), \mathcal{L}_{spar} \in \mathbb{R}$ |
| `AdaptiveFusion(Z_spec, Z_gen)` | $Z_{spec}, Z_{gen} \in (B, 16, 128)$ | $\tilde{Z} \in (B, 16, 128), \text{weights} \in (B, 16, 2)$ |
| `contrastive_loss()` | $\Pi^{nor}, \Pi^{abn} \in (300, 128)$ | $\mathcal{L}_{contrast} \in \mathbb{R}$ |
| `diversity_loss()` | $\Pi^{nor}, \Pi^{abn}, \Pi^{gen} \in (300, 128)$ | $\mathcal{L}_{diversity} \in \mathbb{R}$ |
| `compute_total_loss(Z_a, Z_e)` | $Z_a, Z_e \in (B, 16, 128)$ | $\mathcal{L} \in \mathbb{R}, \text{loss\_dict}$ |
| `anomaly_score(Z)` | $Z \in (B, 16, 128)$ | $Score \in (B, 16)$ |

---

## 5. Automated Unit Test Results (`test_trkb.py`)

```powershell
.venv\Scripts\python.exe -m pytest -q test_trkb.py
```
**Output:**
```
........                                                                 [100%]
8 passed in 24.26s
```

* `test_knowledge_base_initialization_and_independence`: Confirms $\Pi^{nor}, \Pi^{abn}, \Pi^{gen}$ are distinct tensors with shape $(300, 128)$.
* `test_additive_similarity_query_dependency_and_gradients`: Proves query dependency and verifies non-zero gradients to $W_q, W_k, v$.
* `test_knowledge_representation_and_sparsity`: Verifies softmax normalization $\sum \theta = 1$ and non-negative finite entropy.
* `test_adaptive_fusion_weights`: Confirms $\gamma + \beta = 1.0$ across all time steps.
* `test_all_four_loss_components`: Validates individual components and weighted sum matching $\lambda = (0.5, 1.0, 0.5, 1.0)$.
* `test_knowledge_updating_and_gradient_propagation`: Verifies Adam optimizer updates all three memory matrices.
* `test_anomaly_score_calculation`: Verifies nearest Euclidean distance calculation $(B, 16)$.
* `test_smd_exact_dimensions`: Validates execution under exact SMD paper specifications.

---

## 6. Complete Repository Regression Test Suite

```powershell
.venv\Scripts\python.exe -m pytest -q
```
**Output:**
```
.....................................                                    [100%]
37 passed in 23.84s
```

* `test_eastkb.py`: 8 passed
* `test_smd_pipeline.py`: 7 passed
* `test_eas.py`: 7 passed
* `test_stfe.py`: 7 passed
* `test_trkb.py`: 8 passed

---

## 7. Conclusion

The Triplet Contrastive Knowledge Base (TrKB) module is fully implemented, verified, mathematically documented, and independently tested. It seamlessly interfaces with the STFE output $Z \in \mathbb{R}^{B \times 16 \times 128}$ and is ready for full end-to-end integration.
