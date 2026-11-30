# VERIFIED PAPER SPECIFICATION & MATHEMATICAL AUDIT
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base*  
**Authors:** Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Document Purpose:** Mathematical and architectural verification of EASTKB against the published paper PDF, resolving ambiguities, identifying paper errors, auditing the codebase, and defining exact specifications for implementation.

---

## 1. Deep-Dive Investigations (Items A–F)

### Investigation A: STFE Tensor Dimensions & Semantics

#### 1. Paper Specification (Section 3.3, Equations 10–15, Figure 2)
The paper defines a parallel dual-path spatio-temporal feature extraction (STFE) network to decouple the order of feature extraction:
* **Temporal-Spatial (TS) Encoder Pathway:**
  1. Input: $X_{TS}^{IN} \in \mathbb{R}^{L \times N}$ ($L$ = window length, $N$ = sensor dimension).
  2. Input Embedding + Positional Encoding:
     $X_{Time}^{PE} = \text{Embed}(X_{TS}^{IN}) + PE \in \mathbb{R}^{L \times D_{model}}$.
  3. Temporal Encoding Layer (Time Transformer):
     Applies multi-head self-attention along the time dimension $L$. Queries, Keys, Values are linear projections of $X_{Time}^{PE} \in \mathbb{R}^{L \times D_{model}}$. The output is $X_{Time} \in \mathbb{R}^{L \times D_{model}}$.
  4. Transposition to Spatial Input:
     The paper states (Section 3.3.1 (2)):
     > *"Because the goal of spatial encoding is to capture inter-sensor correlations, $X_{Time}$ is transposed to be converted to $X_{Spatial} \in \mathbb{R}^{D_{model} \times L}$ first, and then, the same operations as in the temporal encoding layer (positional encoding and feature extraction) are applied, yielding output $X_{TS}^{OUT} \in \mathbb{R}^{D_{model} \times L}$."*
  5. Section 3.3.2 specifies:
     > *"Finally, we transpose the output, $X_{TS}^{OUT} \in \mathbb{R}^{D_{model} \times L}$, of the temporal-spatial encoder to obtain $X_{TS} \in \mathbb{R}^{L \times D_{model}}$."*

* **Spatial-Temporal (ST) Encoder Pathway:**
  1. Input: Transposed input $X_{ST}^{IN} \in \mathbb{R}^{N \times L}$.
  2. Spatial Encoding Layer:
     > *"in the spatial-temporal encoder, only positional encoding is applied to the input data when they are entering the spatial encoder"* (without embedding to higher dimension).
     Self-attention operates across the $N$ sensors, where feature vector length is $L$. Output is $X_{Spatial}^{OUT} \in \mathbb{R}^{N \times L}$.
  3. Temporal Encoding Layer:
     Transposed to $\mathbb{R}^{L \times N}$, projected via linear embedding to $\mathbb{R}^{L \times D_{model}}$, positional encoding added, followed by temporal multi-head self-attention.
     Output: $X_{ST}^{OUT} \in \mathbb{R}^{L \times D_{model}}$.

* **Feature Fusion:**
  Concatenation along feature dimension:
  $$Z = \text{Linear}([X_{TS}, X_{ST}^{OUT}]) \in \mathbb{R}^{L \times 2D_{model}}$$

#### 2. Mathematical & Dimensional Flaw in the Paper
A major contradiction exists in the paper's description of the **Temporal-Spatial (TS)** path:
1. The paper claims the spatial layer in the TS path captures *"inter-sensor correlations"*.
2. However, the temporal embedding layer $\text{Linear}(N, D_{model})$ maps the physical sensor dimension $N$ into the latent embedding space $D_{model}$ **before** spatial encoding.
3. Once the input is projected to $\mathbb{R}^{L \times D_{model}}$, the original $N$ sensors no longer exist as an explicit dimension.
4. Transposing $\mathbb{R}^{L \times D_{model}}$ yields $\mathbb{R}^{D_{model} \times L}$. If self-attention is applied to this matrix with sequence length $D_{model}$ and feature dimension $L$, the attention operates across **latent hidden feature channels**, NOT physical sensors.
5. In Equation 13, the paper writes $\alpha_d = \text{softmax}\left(\frac{Q K^T}{\sqrt{D_k}}\right)$ and claims it computes attention *"for sensor $d$"*. But $Q, K$ are computed from $X_{Time}^{PE} \in \mathbb{R}^{L \times D_{model}}$, where $d$ is an embedding dimension index ($1 \dots D_{model}$), not sensor index ($1 \dots N$).

#### 3. Current Code Implementation (`eastkb.py:95–114`)
```python
class STFE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n, d, w, h, k = cfg.n_vars, cfg.d_model, cfg.window, cfg.heads, cfg.layers
        self.embed_ts = nn.Linear(n, d)
        self.time_ts = transformer(d, h, k)
        self.space_ts = transformer(w, h, k)
        self.space_st = transformer(w, h, k)
        self.embed_st = nn.Linear(n, d)
        self.time_st = transformer(d, h, k)
        self.fuse = nn.Linear(2 * d, 2 * d)

    def forward(self, x):                                   # (B, L, N)
        a = self.time_ts(add_pe(self.embed_ts(x)))          # (B, L, D)
        a = self.space_ts(add_pe(a.transpose(1, 2))).transpose(1, 2)
        b = self.space_st(add_pe(x.transpose(1, 2)))        # (B, N, L)
        b = self.time_st(add_pe(self.embed_st(b.transpose(1, 2))))
        return self.fuse(torch.cat([a, b], dim=-1))         # (B, L, 2D)
```
* **Discrepancy:**
  * In `self.space_ts`: input is `(B, D, L)`. Because `nn.TransformerEncoder` expects feature dimension $d_{model}$ as the last dimension, it treats $L = w$ (`cfg.window`) as the transformer hidden size. This introduces an artificial requirement that `cfg.window % cfg.heads == 0`.
  * In `self.space_st`: input is `(B, N, L)`. Sequence length is $N$ and feature dimension is $L$. This also requires `cfg.window % cfg.heads == 0`.
  * In `b`: `space_st` runs directly on $x^T \in \mathbb{R}^{B \times N \times L}$ without sensor-to-channel embedding. While this matches the paper's sentence *"only positional encoding is applied to the input data when they are entering the spatial encoder"*, running attention with hidden dimension $L=16$ severely restricts representational capacity.

---

### Investigation B: Additive Similarity Formulation & Attention Softmax Cancellation

#### 1. Paper Formulation (Section 3.4.1, Equations 17–18)
The paper defines the normalized similarity matrix $\Theta \in \mathbb{R}^{L \times S}$ as:
$$\theta_{l, s} = \frac{\exp(\text{add}(z_l, \pi_s))}{\sum_{i=1}^S \exp(\text{add}(z_l, \pi_i))} \quad \text{(Eq. 17)}$$
$$\text{add}(z_l, \pi_s) = v^T \cdot (W_q \cdot z_l + W_k \cdot \pi_s) \quad \text{(Eq. 18)}$$
where $z_l \in \mathbb{R}^C$ is the input feature vector at time step $l$, $\pi_s \in \mathbb{R}^C$ is knowledge slot $s$, $W_q, W_k \in \mathbb{R}^{C \times C}$, and $v \in \mathbb{R}^C$.

#### 2. Exact Mathematical Proof of Query Cancellation
Expanding Equation 18 via linearity of matrix multiplication:
$$\text{add}(z_l, \pi_s) = v^T W_q z_l + v^T W_k \pi_s$$
Substitute this into Equation 17:
$$\theta_{l, s} = \frac{\exp\left(v^T W_q z_l + v^T W_k \pi_s\right)}{\sum_{i=1}^S \exp\left(v^T W_q z_l + v^T W_k \pi_i\right)}$$
Using exponent product rules $\exp(a + b) = \exp(a) \cdot \exp(b)$:
$$\theta_{l, s} = \frac{\exp(v^T W_q z_l) \cdot \exp(v^T W_k \pi_s)}{\sum_{i=1}^S \left[ \exp(v^T W_q z_l) \cdot \exp(v^T W_k \pi_i) \right]}$$
Because $\exp(v^T W_q z_l)$ does not depend on the summation index $i$, it factors out of the denominator:
$$\theta_{l, s} = \frac{\exp(v^T W_q z_l) \cdot \exp(v^T W_k \pi_s)}{\exp(v^T W_q z_l) \cdot \sum_{i=1}^S \exp(v^T W_k \pi_i)}$$
Canceling $\exp(v^T W_q z_l)$ in the numerator and denominator gives:
$$\theta_{l, s} = \frac{\exp(v^T W_k \pi_s)}{\sum_{i=1}^S \exp(v^T W_k \pi_i)}$$

#### 3. Mathematical Implications
* **Complete Loss of Input Dependency:** The attention weights $\theta_{l, s}$ are entirely independent of the input feature $z_l$ and time step $l$.
* **Static Reconstructed Feature:**
  $$\hat{z}_l = \sum_{s=1}^S \theta_{l, s} \pi_s = \sum_{s=1}^S \left( \frac{\exp(v^T W_k \pi_s)}{\sum_i \exp(v^T W_k \pi_i)} \right) \pi_s = \text{constant vector } \bar{\pi}$$
  For every single time step of every single input sample, the reconstructed feature $\hat{Z}$ is identical.
* **Zero Gradient to $W_q$:** Because $W_q$ cancels out of $\theta_{l, s}$, $\frac{\partial \theta_{l, s}}{\partial W_q} = 0$, so $W_q$ receives zero gradient from the reconstruction and sparsity loss.
* **Paper Text vs. Equation Conflict:**
  Section 3.4.1 explicitly states:
  > *"the additive similarity we adopt realizes the **nonlinear interaction modelling** between feature $z_l$ and knowledge point $\pi_s$ by introducing the learnable parameters $v, W_q, W_k$."*
  Equation 18 as printed is strictly linear, not nonlinear. The authors omitted the activation function (such as $\tanh$ from Bahdanau attention: $v^T \tanh(W_q z_l + W_k \pi_s)$).

#### 4. Audit of Current Implementation & Interpretation Options
In `eastkb.py:126`, the author added `torch.tanh`:
```python
self.v(torch.tanh(self.wq(q).unsqueeze(-2) + self.wk(k))).squeeze(-1)
```
* **Interpretation 1 (Bahdanau Attention - Recommended & Currently Used):**
  $\text{add}(z_l, \pi_s) = v^T \tanh(W_q z_l + W_k \pi_s)$. This prevents cancellation and matches standard literature.
* **Interpretation 2 (Bilinear / Scaled Dot-Product):**
  $\text{sim}(z_l, \pi_s) = \frac{z_l^T W \pi_s}{\sqrt{C}}$. This does not cancel, but deviates from the additive formula.
* **Verdict:** The paper's Equation 18 contains a fatal typographical omission. The addition of `tanh` is strictly necessary for the model to function as described in the paper's text.

---

### Investigation C: Definition of Positive and Negative Pairs in Diverse Contrastive Learning

#### 1. Paper Formulation (Section 3.4.2, Equation 20)
$$\mathcal{L}_{contrast} = -\log \left( \frac{\exp(\text{add}(\pi_s, \pi_s^+) / \tau)}{\sum_{i=1, i \neq s}^{2S} \exp(\text{add}(\pi_s, \pi_i) / \tau)} \right) \quad \text{(Eq. 20)}$$
* The paper states:
  * $\pi_s^+$ denotes the positive sample representation belonging to the same knowledge base as $\pi_s$.
  * $\pi_i$ denotes the knowledge slots other than $\pi_s$ ($2S$ total slots in the denominator, consisting of $S$ normal and $S$ abnormal slots).
  * $\tau$ is a temperature parameter (not specified in the paper text; code uses $\tau = 0.5$).

#### 2. Ambiguity in the Paper
* Each knowledge base contains $S$ fixed, learnable prototype slots $\Pi = \{\pi_1, \dots, \pi_S\}$.
* **The paper never defines which slot $\pi_s^+$ is the positive counterpart for slot $\pi_s$.**
* If all slots in $\Pi^{nor}$ are distinct prototypical normal patterns, forcing slot $\pi_s$ to be close to another slot $\pi_k$ directly contradicts prototype diversity and encourages slot collapse (homogenization).

#### 3. Audit of Current Implementation (`eastkb.py:155–164`)
```python
s = len(self.normal)
slots = torch.cat([self.normal, self.abnormal])
logits = self.sim(slots, slots) / self.cfg.tau
logits = logits.masked_fill(torch.eye(2 * s, dtype=torch.bool, device=slots.device), -1e9)
# CHOICE: the positive is the next slot in the same base
idx = torch.arange(s, device=slots.device)
positive = torch.cat([(idx + 1) % s, (idx + 1) % s + s])
return F.cross_entropy(logits, positive)
```
* **Discrepancy:** The codebase links slot $i$ to slot $(i+1) \pmod S$ in an artificial ring topology. There is no mathematical or theoretical basis in the paper for pairing slot 0 with slot 1, slot 1 with slot 2, etc.
* **Alternative Valid Interpretations:**
  1. **Multi-instance Positive Contrast (Supervised Contrastive / SupCon):** All $S-1$ other slots in the same base are positives, and all $S$ slots in the opposing base are negatives:
     $$\mathcal{L}_{contrast} = -\frac{1}{2S} \sum_{s=1}^{2S} \frac{1}{|P(s)|} \sum_{p \in P(s)} \log \frac{\exp(\text{add}(\pi_s, \pi_p)/\tau)}{\sum_{i \neq s} \exp(\text{add}(\pi_s, \pi_i)/\tau)}$$
  2. **Sample-to-Memory Contrast:** Rather than slot-to-slot contrast, input normal representations $z_a$ take $\Pi^{nor}$ slots as positives and $\Pi^{abn}$ slots as negatives. (However, Equation 20 explicitly writes $\text{add}(\pi_s, \pi_s^+)$, which uses slot variables $\pi$, not sample variables $z$).
  3. **Data Augmentation View of Slots:** Perturbing $\pi_s$ with small noise or dropout to create $\pi_s^+ = \pi_s + \delta$.

---

### Investigation D: Knowledge Updating Mechanism

#### 1. Paper Specification
* Section 3.4.1 states:
  > *"The knowledge base module stores feature encodings obtained from the STFE and comprises two components: the knowledge representation unit and the knowledge updating unit. During training, the knowledge base module is randomly initialised. The three bases are populated to record global prototypical patterns, normal-sample prototypical patterns, and abnormal-sample prototypical patterns."*
* Section 2.3 states:
  > *"Existing single-repository knowledge-base schemes typically store complete samples directly... lacking mechanisms for the continuous storage and updating of anomaly features."*
* Algorithm 1, Step 9 explicitly specifies the updating rule:
  > **"9: Update the $ST(\cdot), \Pi^{nor}, \Pi^{abn}$ and $\Pi^{gen}$ with stochastic gradient via Eq. (27) and weighting parameters $\lambda_1, \lambda_2, \lambda_3$ and $\lambda_4$."**

#### 2. Verification Finding
* Despite descriptive terms in the text like *"stores feature encodings"*, *"populated to record"*, and *"sustainable updating"*, the paper **does not use a dictionary write, moving average, or memory buffer**.
* The knowledge bases $\Pi^{gen}, \Pi^{nor}, \Pi^{abn} \in \mathbb{R}^{S \times C}$ are standard continuous trainable parameter matrices updated strictly via gradient descent (Adam optimizer).
* **Current Implementation Audit:** `eastkb.py` lines 136–138 defines them as `nn.Parameter(torch.randn(cfg.slots, c) * 0.1)`. This **correctly matches** Step 9 of Algorithm 1.

---

### Investigation E: Score Normalization and Threshold Selection Procedure

#### 1. Paper Formulation (Section 3.5, Equations 28–29)
* **Raw Anomaly Score (Eq. 28):**
  $$Score(z_t) = \| z_t - \pi_s \|_2$$
  where $\pi_s$ is the most similar knowledge slot in the normal knowledge base $\Pi^{nor}$.
* **Normalization & Thresholding (Eq. 29):**
  > *"We convert the obtained raw anomaly score to a normalised score and then search for the optimal anomaly threshold, $\xi \in [-3, 3]$, according to the $3\sigma$ principle to determine whether $x_t$ is abnormal (0 for normal and 1 for abnormal). If $x_t$ exceeds the threshold, it is abnormal:
  $$x_t = \begin{cases} \text{normal}, & \text{if } Score(z_t) \le \xi \\ \text{anomaly}, & \text{if } Score(z_t) > \xi \end{cases} \quad \text{(Eq. 29)}"$$*

#### 2. Verification Finding & Audit
* **Score Normalization:**
  Standard score normalization translates raw Euclidean distances to z-scores:
  $$\widetilde{Score}(z_t) = \frac{Score(z_t) - \mu_{val}}{\sigma_{val}}$$
  where $\mu_{val}, \sigma_{val}$ are the mean and standard deviation of raw scores computed on the normal validation set. Under normal conditions, $\widetilde{Score} \sim \mathcal{N}(0, 1)$, bounded within $[-3, 3]$ by the $3\sigma$ rule.
* **Optimal Threshold Search:**
  The paper specifies searching for the optimal threshold $\xi \in [-3, 3]$. In standard TSAD research, this requires sweeping a fine grid (e.g., step size $0.05$ or $0.1$ from $-3.0$ to $3.0$) on validation data to maximize validation F1 score.
* **Current Code Discrepancy:**
  * In `eastkb.py:267`:
    ```python
    def predict(self, series, threshold=3.0):
        return (self.score(series) > threshold).astype(int)
    ```
  * The threshold is hardcoded to `3.0`. No grid search is performed over $[-3, 3]$.

---

### Investigation F: Dataset-Specific Configurations & Experimental Details

#### Verified Configuration Matrix (Section 4.1.1, 4.1.3, Table 1)

| Parameter | SMD | ASD | MSL | SWaT | AIOps | UCR | Code Default (`Config`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Variables ($N$)** | 38 | 19 | 55 | 51 | 1 | 1 | Required arg `n_vars` |
| **Window Length ($L$)** | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| **Stride ($s$)** | 4 | **8** | 4 | 4 | **8** | 4 | 4 (fixed) |
| **Batch Size ($B$)** | 128 | 128 | 32 | 128 | 32 | 32 | 32 (fixed) |
| **Attention Heads ($h$)** | **16** | 4 | **16** | **16** | 4 | 4 | 4 (fixed) |
| **Min Segment Length ($\varepsilon$)** | 10 | **5** | 10 | 10 | 10 | 10 | 10 |
| **Perturbed Dims ($d$)** | 5 | **15** | 5 | 5 | 1 | 1 | 5 |
| **Knowledge Slots ($S$)** | 300 | 300 | 300 | 300 | 300 | 300 | 300 |
| **Slot Dimension ($C$)** | 128 ($D_{model}=64$) | 128 ($D_{model}=64$) | 128 ($D_{model}=64$) | 128 ($D_{model}=64$) | 64 ($D_{model}=32$) | 64 ($D_{model}=32$) | `d_model=64` ($C=128$) |
| **Trend Parameter ($\varphi$)** | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| **Loss Weights ($\lambda_1,\lambda_2,\lambda_3,\lambda_4$)** | $(0.5, 1.0, 0.5, 1.0)$ | $(0.5, 1.0, 0.5, 1.0)$ | $(0.5, 1.0, 0.5, 1.0)$ | $(0.5, 1.0, 0.5, 1.0)$ | $(0.5, 1.0, 0.5, 1.0)$ | $(0.5, 1.0, 0.5, 1.0)$ | $(0.5, 1.0, 0.5, 1.0)$ |
| **Learning Rate** | $1 \times 10^{-4}$ | $1 \times 10^{-4}$ | $1 \times 10^{-4}$ | $1 \times 10^{-4}$ | $1 \times 10^{-4}$ | $1 \times 10^{-4}$ | $1 \times 10^{-4}$ |
| **Max Epochs** | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| **Validation Split** | 20% | 20% | 20% | 20% | 20% | 20% | 20% |

* **Code Discrepancies:**
  * In `eastkb.py`, `Config` has static defaults that do not adjust according to dataset. For example:
    * SWaT, SMD, and MSL require `heads = 16`, but `Config.heads` defaults to 4.
    * ASD requires `min_seg = 5`, `n_dims = 15`, `stride = 8`, `batch = 128`.
    * Univariate datasets (AIOps, UCR) require `d_model = 32` ($C = 64$), but `Config.d_model` defaults to 64.

---

## 2. Comprehensive Equation-by-Equation Verification Table

| Eq. # | Paper Formulation | Status | Current Code Implementation | Critique & Mathematical Verification |
| :---: | :--- | :---: | :--- | :--- |
| **1–3** | Time series decomposition: $X = \rho(2\pi\omega T) + \tau(T)$ | **Conceptual** | None (used for synthetic analysis) | Baseline theoretical concept for TS structure. |
| **4** | $S_{tr} = \varphi \cdot (p \cdot A + q \cdot A^2) + N_G$ | **Different** | `eastkb.py:70`: `cfg.phi * (p * a + q * a**2) + noise` | Code scales $a \in (0, 1]$ by dividing by `length`; paper specifies raw indices $A = \{1, \dots, L\}$. Noise $\sigma=0.1$ is assumed. |
| **5–8** | $X_e(e)$ refactoring piecewise formula | **Different** | `eastkb.py:59–72`: replaces slice `dst:dst+length` | Code draws replacement from current batch $B$. If $B=1$, collapses to Same-Win. Paper requires cross-sequence sampling from global set $\Omega$. |
| **9** | Inter-variable covariance $\text{cov}(X, X)$ | **Conceptual** | None (used in paper to prove anomaly type S6) | Theoretical justification for correlation anomalies. |
| **10–11** | Positional Encoding $PE(L, 2d)$ & $PE(L, 2d+1)$ | **Different** | `eastkb.py:77–83`: standard sine-cosine PE | Code implements standard Vaswani PE along sequence dimension; paper formula confusingly writes $L$ as the numerator. |
| **12–15** | Multi-Head Attention along Time and Space | **Different** | `eastkb.py:95–114`: `time_ts`, `space_ts`, `space_st`, `time_st` | TS path applies spatial attention across hidden channels $D_{model}$ instead of sensors $N$; requires `window % heads == 0`. |
| **16** | Reconstructed feature $\hat{Z} = \Theta \Pi$ | **Correct** | `eastkb.py:145`: `theta @ memory` | Exact matrix multiplication $\Theta \in \mathbb{R}^{L \times S}, \Pi \in \mathbb{R}^{S \times C} \implies \hat{Z} \in \mathbb{R}^{L \times C}$. |
| **17** | Softmax similarity $\theta_{l, s} = \frac{\exp(\text{add}(z_l, \pi_s))}{\sum_i \exp(\text{add}(z_l, \pi_i))}$ | **Correct** | `eastkb.py:143`: `torch.softmax(self.sim(z, memory), dim=-1)` | Exact row-wise softmax over knowledge slots $S$. |
| **18** | $\text{add}(z_l, \pi_s) = v^T \cdot (W_q z_l + W_k \pi_s)$ | **Paper Error / Necessary Fix** | `eastkb.py:126`: `self.v(torch.tanh(self.wq(q) + self.wk(k)))` | Paper formula is linear, causing $z_l$ to cancel out in Eq. 17 softmax. Inserting $\tanh$ is mathematically necessary. |
| **19** | $\mathcal{L}_{spar} = -\frac{1}{L} \sum_{l=1}^L \sum_{s=1}^S \theta_{l, s} \log \theta_{l, s}$ | **Correct** | `eastkb.py:144`: `-(theta * torch.log(theta + 1e-12)).sum(-1).mean()` | Exact entropy calculation with numerical stability $\epsilon = 10^{-12}$. |
| **20** | $\mathcal{L}_{contrast} = -\log \frac{\exp(\text{add}(\pi_s, \pi_s^+)/\tau)}{\sum_{i \neq s}^{2S} \exp(\text{add}(\pi_s, \pi_i)/\tau)}$ | **Different / Ambiguous** | `eastkb.py:155–164`: `(idx + 1) % s` as positive target | Paper leaves $\pi_s^+$ undefined among $S$ prototype slots. Code uses arbitrary circular pairing. |
| **21–22** | $\mathcal{L}_{diversity} = -\frac{1}{S} \sum_i \left[ \frac{1}{S-1} \sum_{j \neq i} (\text{add}(\pi_i, \pi_j) - \text{add}_i)^2 \right]$ | **Different** | `eastkb.py:165–173`: adds `torch.tanh`, averages over 3 bases | Raw variance of unbounded linear scores diverges to negative infinity; code adds `tanh` to constrain variance. |
| **23–25** | $\tilde{Z}_a = \gamma_a \otimes Z_a^{nor} + \beta_a \otimes Z_a^{gen}$ | **Correct** | `eastkb.py:151–152`: gated softmax sum | Gated fusion dynamically computes $\gamma_a, \beta_a$ via linear layer + softmax. |
| **26** | $\mathcal{L}_{cls} = -\frac{1}{2N} \sum [y_a \log p_a + (1 - y_a) \log(1 - p_a)]$ | **Correct** | `eastkb.py:181`: `F.binary_cross_entropy_with_logits` | Standard BCE loss on normal ($y=0$) and simulated abnormal ($y=1$). |
| **27** | $\mathcal{L} = \lambda_1 \mathcal{L}_{spar} + \lambda_2 \mathcal{L}_{contrast} + \lambda_3 \mathcal{L}_{diversity} + \lambda_4 \mathcal{L}_{cls}$ | **Correct** | `eastkb.py:182`: `sum(w * p for w, p in zip(self.cfg.lambdas, parts))` | Exact 4-part loss combination with $\lambda = (0.5, 1.0, 0.5, 1.0)$. |
| **28** | $Score(z_t) = \| z_t - \pi_s \|_2$ | **Correct** | `eastkb.py:187`: `torch.cdist(z, self.normal).min(1).values` | Nearest normal slot Euclidean distance. |
| **29** | Decision rule: $Score(z_t) > \xi$ with $\xi \in [-3, 3]$ | **Partially Implemented** | `eastkb.py:267`: fixed `threshold = 3.0` | Paper specifies dynamic search for $\xi \in [-3, 3]$ via $3\sigma$ rule; code uses fixed 3.0 without search. |

---

## 3. Discrepancy Analysis & Recommendations

### Discrepancy 1: Additive Similarity Mathematical Degeneracy (Eq. 18)
* **Paper Reference:** Section 3.4.1, Equation 18.
* **Exact Formulation:** $\text{add}(z_l, \pi_s) = v^T \cdot (W_q \cdot z_l + W_k \cdot \pi_s)$.
* **Current Implementation:** `self.v(torch.tanh(self.wq(q).unsqueeze(-2) + self.wk(k))).squeeze(-1)`.
* **Issue:** Equation 18 as published is purely linear. When substituted into softmax (Eq. 17), $v^T W_q z_l$ is identical across all slots $s=1\dots S$ and cancels completely. Attention becomes input-independent.
* **Does Paper Provide Enough Info?** No. The text claims "nonlinear interaction modelling" but omits the activation function in the equation.
* **Recommended Correction:** Retain `torch.tanh` as the canonical implementation of Bahdanau additive attention, and explicitly document this correction with mathematical proof.

### Discrepancy 2: Spatial Transformer Dimension Semantics in STFE (Sec. 3.3)
* **Paper Reference:** Section 3.3.1 (2), Section 3.3.2, Figure 2.
* **Exact Formulation:** TS path: $X_{TS}^{IN} \in \mathbb{R}^{L \times N} \to \text{Temporal} \to X_{Time} \in \mathbb{R}^{L \times D_{model}} \to \text{Spatial} \to X_{TS}^{OUT} \in \mathbb{R}^{D_{model} \times L}$.
* **Current Implementation:** Directly transposes `(B, L, D)` to `(B, D, L)` and passes into a transformer with hidden size $L$.
* **Issue:** 
  1. Spatial attention in the TS path operates over hidden channels $D_{model}$ rather than sensors $N$.
  2. The window length $L$ becomes the hidden dimension of the transformer, requiring `window % heads == 0` and restricting hidden capacity to 16.
* **Does Paper Provide Enough Info?** The paper's mathematical tensor descriptions are self-contradictory.
* **Recommended Correction:**
  * For the TS path: keep sensor dimension $N$ explicit through temporal self-attention (e.g., shape $B \times N \times L \times D_{k}$ or factorized attention), or apply spatial attention first across sensors before temporal projection.
  * Alternatively, implement dual spatial-temporal architectures using standard multivariate spatio-temporal layers (such as Graph Attention or Permute-Transformer) where attention over $N$ always has dimension $N$ regardless of temporal ordering.

### Discrepancy 3: Positive Pair Definition in Contrastive Loss (Eq. 20)
* **Paper Reference:** Section 3.4.2, Equation 20.
* **Exact Formulation:** $\mathcal{L}_{contrast} = -\log \frac{\exp(\text{add}(\pi_s, \pi_s^+)/\tau)}{\sum_{i \neq s}^{2S} \exp(\text{add}(\pi_s, \pi_i)/\tau)}$.
* **Current Implementation:** Hardcoded circular mapping `positive = (idx + 1) % s`.
* **Issue:** A static knowledge base has no inherent "positive" slot pairing. Arbitrarily pairing slot $i$ with $i+1$ imposes an artificial topology.
* **Does Paper Provide Enough Info?** No. $\pi_s^+$ is undefined.
* **Recommended Correction:** 
  * Replace the arbitrary $(i+1) \pmod S$ pairing with Supervised Contrastive Loss (SupCon), treating all other $S-1$ slots in the same base as positive targets:
    $$\mathcal{L}_{contrast}^{s} = -\frac{1}{S-1} \sum_{p \in \text{same base}, p \neq s} \log \frac{\exp(\text{add}(\pi_s, \pi_p)/\tau)}{\sum_{i \neq s}^{2S} \exp(\text{add}(\pi_s, \pi_i)/\tau)}$$

### Discrepancy 4: Fixed Threshold vs. Optimal Grid Search (Eq. 29)
* **Paper Reference:** Section 3.5, Equation 29.
* **Exact Formulation:** Search $\xi \in [-3, 3]$ according to $3\sigma$ principle.
* **Current Implementation:** Fixed `threshold = 3.0` in `Detector.predict`.
* **Issue:** Fixed thresholding misses optimal precision/recall trade-offs and explains poor raw F1 scores (e.g. 0.057 on SMD).
* **Does Paper Provide Enough Info?** Yes. $\xi$ should be searched in $[-3, 3]$.
* **Recommended Correction:** Implement a grid search over $[-3.0, 3.0]$ with step $0.1$ on the validation set to find the threshold $\xi^*$ maximizing validation F1, and apply $\xi^*$ to test scores.

### Discrepancy 5: Missing Evaluation Metrics (Sec. 4.1.2)
* **Paper Reference:** Section 4.1.2, Tables 2, 3, 4, 5.
* **Exact Formulation:** Affiliation Metrics (Huet et al., 2022) and VUS-PR (Paparrizos et al., 2022).
* **Current Implementation:** Only raw and point-adjusted Precision, Recall, and F1.
* **Issue:** As highlighted in [README.md](file:///c:/Users/shram/Downloads/eastkb_project/README.md), point-adjusted F1 heavily inflates detection performance (e.g. 0.992 vs 0.057). Without Affiliation and VUS-PR metrics, results cannot be validated against Tables 3 and 5 of the paper.
* **Does Paper Provide Enough Info?** Yes (citations [67] and [68] point to standard benchmark packages).
* **Recommended Correction:** Implement or integrate `affiliation` and `vus-pr` calculation in `eastkb.py` or an evaluation utility.

---

## 4. Prioritized Implementation Plan

### Phase 1: High Priority (Algorithmic & Mathematical Correctness)
1. **Dynamic Threshold Search (Eq. 29):**
   * Add `tune_threshold(val_series, val_labels)` to `Detector` sweeping $\xi \in [-3.0, 3.0]$ with step $0.05$ to find optimal $\xi^*$.
2. **Global Exogenous Pool for EAS (Sec. 3.2):**
   * Modify `simulate_anomalies` to accept the global training window tensor $\Omega$, allowing exogenous sampling across the full dataset rather than within the mini-batch.
3. **Formalize Contrastive Positive Pairing (Eq. 20):**
   * Refactor `contrast_loss` to use multi-positive Supervised Contrastive Loss across all slots within the same base, removing the arbitrary `(idx + 1) % s` ring pairing.

### Phase 2: Medium Priority (Architecture & Model Fidelity)
4. **Refactor STFE Spatial Attention (Sec. 3.3):**
   * Decouple the transformer hidden size from the temporal window length $L$.
   * Ensure spatial attention in both pathways genuinely captures sensor-to-sensor correlations across dimension $N$.
5. **Add Affiliation and VUS-PR Evaluation Metrics (Sec. 4.1.2):**
   * Implement Affiliation Precision/Recall/F1 and Range-based / VUS-PR metrics to enable direct comparison with Tables 2–5 in the research paper.
6. **Dataset-Specific Configuration Factory:**
   * Create configuration presets for SMD, ASD, MSL, SWaT, AIOps, and UCR reflecting the exact values from Table 1 and Section 4.1.3 (e.g., $h=16$ for SWaT/SMD/MSL; $\varepsilon=5, d=15$ for ASD; $D_{model}=32$ for univariate).

### Phase 3: Low Priority (Benchmarking & Code Quality)
7. **Benchmark Runner:**
   * Provide a unified script `run_benchmark.py --dataset smd` to train and evaluate on all machines reported in the paper (e.g., SMD machines 1-1, 2-2, 3-2; ASD machines 7, 8, 9).
8. **Mathematical Documentation:**
   * Include mathematical docstrings detailing the softmax cancellation proof and justification for `tanh` in `AdditiveSimilarity`.
