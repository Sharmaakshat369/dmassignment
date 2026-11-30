# EASTKB Mathematical & Architectural Decisions

**Document Target:** Resolution of outstanding mathematical ambiguities in EASTKB  
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base* — Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Status:** Pre-implementation Decision Record  

---

## 1. Additive Similarity (Equation 18)

### Paper Formulation
Section 3.4.1 defines the normalized similarity matrix $\Theta \in \mathbb{R}^{L \times S}$ and additive similarity as:
$$\theta_{l, s} = \frac{\exp(\text{add}(z_l, \pi_s))}{\sum_{i=1}^S \exp(\text{add}(z_l, \pi_i))} \quad \text{(Eq. 17)}$$
$$\text{add}(z_l, \pi_s) = v^T \cdot (W_q \cdot z_l + W_k \cdot \pi_s) \quad \text{(Eq. 18)}$$
where $z_l \in \mathbb{R}^C$ is the input feature at time step $l$, $\pi_s \in \mathbb{R}^C$ is knowledge slot $s$, $W_q, W_k \in \mathbb{R}^{C \times C}$, and $v \in \mathbb{R}^C$.

### Mathematical Issue
Equation 18 as written is strictly linear:
$$\text{add}(z_l, \pi_s) = v^T W_q z_l + v^T W_k \pi_s$$
When inserted into the softmax of Equation 17:
$$\theta_{l, s} = \frac{\exp(v^T W_q z_l + v^T W_k \pi_s)}{\sum_{i=1}^S \exp(v^T W_q z_l + v^T W_k \pi_i)} = \frac{\exp(v^T W_q z_l) \cdot \exp(v^T W_k \pi_s)}{\exp(v^T W_q z_l) \cdot \sum_{i=1}^S \exp(v^T W_k \pi_i)} = \frac{\exp(v^T W_k \pi_s)}{\sum_{i=1}^S \exp(v^T W_k \pi_i)}$$

* **Mathematical Cancellation:** The query feature $z_l$ cancels out identically in the numerator and denominator.
* **Degeneracy:** Attention weights $\theta_{l, s}$ become constant values independent of the input data $z_l$ and time step $l$. Reconstructed features $\hat{Z} = \Theta \Pi$ collapse to an invariant static vector $\bar{\pi}$ for all inputs. The projection matrix $W_q$ receives zero gradient ($\frac{\partial \theta}{\partial W_q} \equiv 0$).
* **Paper Text Contradiction:** Section 3.4.1 explicitly states that the mechanism *"realizes the **nonlinear interaction modelling** between feature $z_l$ and knowledge point $\pi_s$"* and refers to a *"parameterised nonlinear transformation"*. The authors clearly intended a non-linear formulation (standard Bahdanau attention) but omitted the activation function in the printed Equation 18.

### Current Implementation (`eastkb.py:126`)
```python
self.v(torch.tanh(self.wq(q).unsqueeze(-2) + self.wk(k))).squeeze(-1)
```
The codebase inserts `torch.tanh`, marking it as an inferred `"CHOICE"`.

### Selected Interpretation
Adopt **Bahdanau Additive Attention with $\tanh$**:
$$\text{add}(z_l, \pi_s) = v^T \cdot \tanh(W_q \cdot z_l + W_k \cdot \pi_s)$$
Maintain `tanh` as an **explicitly documented inferred correction**.

### Justification
1. **Mathematical Necessity:** Without a non-linear activation, the model cannot condition memory retrieval on input features.
2. **Author Intent:** The paper text repeatedly characterizes Equation 18 as a *"nonlinear interaction"* and *"nonlinear transformation"*, proving the omission of $\tanh$ was an erratum in the published paper.
3. **Canonical Precedent:** Standard additive attention (Bahdanau et al., ICLR 2015) is universally defined with $\tanh$.

### Expected Effect on Model Behaviour
* Restores full gradient flow from the sparsity loss $\mathcal{L}_{spar}$, memory reconstruction, and classification loss back to $W_q$ and the STFE backbone.
* Ensures that memory read operations produce dynamic, sample-specific and timestep-specific representations.

---

## 2. STFE Architecture & Tensor Dimensions (Equations 10–15, Figure 2)

### Paper Formulation
Section 3.3.1 and 3.3.2 specify a parallel dual-path architecture combining Temporal-Spatial (TS) and Spatial-Temporal (ST) Transformer encoders:
* **Temporal-Spatial (TS) Pathway:**
  $$X_{TS}^{IN} \in \mathbb{R}^{L \times N} \xrightarrow{\text{Embed} + PE} X_{Time}^{PE} \in \mathbb{R}^{L \times D_{model}} \xrightarrow{\text{Temporal Enc.}} X_{Time} \in \mathbb{R}^{L \times D_{model}}$$
  $$X_{Time} \xrightarrow{\text{Transpose}} X_{Spatial} \in \mathbb{R}^{D_{model} \times L} \xrightarrow{PE + \text{Spatial Enc.}} X_{TS}^{OUT} \in \mathbb{R}^{D_{model} \times L} \xrightarrow{\text{Transpose}} X_{TS} \in \mathbb{R}^{L \times D_{model}}$$
* **Spatial-Temporal (ST) Pathway:**
  $$X_{ST}^{IN} = (X_{TS}^{IN})^T \in \mathbb{R}^{N \times L} \xrightarrow{PE + \text{Spatial Enc.}} X_{Spatial}^{OUT} \in \mathbb{R}^{N \times L} \xrightarrow{\text{Transpose}} \mathbb{R}^{L \times N}$$
  $$\mathbb{R}^{L \times N} \xrightarrow{\text{Embed} + PE} \mathbb{R}^{L \times D_{model}} \xrightarrow{\text{Temporal Enc.}} X_{ST}^{OUT} \in \mathbb{R}^{L \times D_{model}}$$
* **Feature Fusion:**
  $$Z = \text{Linear}\left([X_{TS}, X_{ST}^{OUT}]\right) \in \mathbb{R}^{L \times 2D_{model}}$$

### Mathematical Issue
1. **Semantic Contradiction in TS Path:** In the TS path, the paper claims the spatial layer models *"inter-sensor correlations"*. However, the input is first embedded from $N$ sensors to $D_{model}$ latent features. When transposed to $\mathbb{R}^{D_{model} \times L}$, self-attention attends over sequence length $D_{model}$ with feature dimension $L$. Thus, it attends over **latent feature channels**, not physical sensors $N$.
2. **Hidden Dimension Reversal:** In the spatial layers of both pathways, the temporal window length $L$ serves as the Transformer's hidden dimension (`d_model = L = 16`). PyTorch multi-head attention requires `d_model % nhead == 0`. In Section 4.1.3, the paper configures $h = 16$ heads for SWaT, SMD, and MSL. Because $L = 16$, this results in $d_k = 16 / 16 = 1$ dimension per head. If $L \neq 16$ or $L$ is not divisible by $h$, standard Transformer layers fail.

### Current Implementation (`eastkb.py:95–114`)
```python
self.embed_ts = nn.Linear(n, d)
self.time_ts = transformer(d, h, k)       # d_model=d, seq_len=L
self.space_ts = transformer(w, h, k)      # d_model=w, seq_len=d
self.space_st = transformer(w, h, k)      # d_model=w, seq_len=n
self.embed_st = nn.Linear(n, d)
self.time_st = transformer(d, h, k)       # d_model=d, seq_len=L
self.fuse = nn.Linear(2 * d, 2 * d)
```
The codebase implements the exact literal structure described in Section 3.3.1 and 3.3.2, enforcing `window % heads == 0`.

### Selected Interpretation
Retain the **exact literal architecture and dimensional transformations of the paper** without introducing external graph attention, CNNs, or arbitrary projection layers:
1. **TS Branch:**
   * Step 1: Input $x \in \mathbb{R}^{B \times L \times N}$
   * Step 2: Linear projection $N \to D_{model} + PE \implies \mathbb{R}^{B \times L \times D_{model}}$
   * Step 3: Temporal Transformer (seq len $L$, hidden $D_{model}$, heads $h_{temp}$) $\implies \mathbb{R}^{B \times L \times D_{model}}$
   * Step 4: Transpose $(1, 2) + PE \implies \mathbb{R}^{B \times D_{model} \times L}$
   * Step 5: Spatial Transformer (seq len $D_{model}$, hidden $L$, heads $h_{spat}$) $\implies \mathbb{R}^{B \times D_{model} \times L}$
   * Step 6: Transpose back $(1, 2) \implies X_{TS} \in \mathbb{R}^{B \times L \times D_{model}}$
2. **ST Branch:**
   * Step 1: Transpose input $x \in \mathbb{R}^{B \times L \times N} \to \mathbb{R}^{B \times N \times L} + PE$
   * Step 2: Spatial Transformer (seq len $N$, hidden $L$, heads $h_{spat}$) $\implies \mathbb{R}^{B \times N \times L}$
   * Step 3: Transpose $(1, 2) \to \mathbb{R}^{B \times L \times N}$
   * Step 4: Linear projection $N \to D_{model} + PE \implies \mathbb{R}^{B \times L \times D_{model}}$
   * Step 5: Temporal Transformer (seq len $L$, hidden $D_{model}$, heads $h_{temp}$) $\implies X_{ST}^{OUT} \in \mathbb{R}^{B \times L \times D_{model}}$
3. **Fusion:**
   * Concatenate along last dimension: $[X_{TS}, X_{ST}^{OUT}] \in \mathbb{R}^{B \times L \times 2D_{model}}$
   * Linear projection $\text{Linear}(2D_{model}, 2D_{model}) \implies Z \in \mathbb{R}^{B \times L \times 2D_{model}}$
4. **Attention Head Decoupling (Necessary Practical Guard):**
   * Temporal heads: $h_{temp} = h$ (must divide $D_{model}$).
   * Spatial heads: $h_{spat} = \gcd(h, L)$. (When $L = 16$ and $h = 16$, $h_{spat} = 16$, exactly matching the paper; if $L$ is not divisible by $h$, $h_{spat}$ falls back cleanly to the greatest common divisor without crashing).

### Justification
* This follows the exact wording of Section 3.3.1, Section 3.3.2, and Figure 2.
* Citation [45] (*Fu et al., Information Sciences 2024*) used this exact dual transposition pattern where temporal length acts as spatial feature dimension.
* Avoids inventing ad-hoc architectural changes while ensuring robustness across different window sizes.

### Expected Effect on Model Behaviour
* Faithful execution of the paper's dual-path spatiotemporal extraction.
* Captures temporal evolution first, then latent channel coupling in TS; captures inter-sensor patterns first, then temporal evolution in ST.

---

## 3. Diverse Contrastive Learning & Positive Pair Definition (Equation 20)

### Paper Formulation
Section 3.4.2 defines the contrastive loss over knowledge base slots as:
$$\mathcal{L}_{contrast} = -\log \left( \frac{\exp(\text{add}(\pi_s, \pi_s^+) / \tau)}{\sum_{i=1, i \neq s}^{2S} \exp(\text{add}(\pi_s, \pi_i) / \tau)} \right) \quad \text{(Eq. 20)}$$
where:
* $\pi_s$ is a knowledge slot in the memory matrix $\Pi$.
* $\pi_s^+$ *"denotes the positive sample representation belonging to the same knowledge base as the knowledge slot $\pi_s$"*.
* $\pi_i$ denotes all $2S - 1$ other slots (including slots in the same base and negative slots in the opposite base).
* Total slots in denominator is $2S$ ($S$ slots from $\Pi^{nor}$ + $S$ slots from $\Pi^{abn}$).

### Mathematical Issue
* Knowledge slots $\pi_s \in \mathbb{R}^C$ are static, learnable prototype vectors, NOT sample instances.
* The paper **does not define** which slot $\pi_s^+$ is the positive counterpart of slot $\pi_s$.
* Unlike SimCLR (where positive pairs are two stochastic augmentations of the same sample), a fixed matrix $\Pi \in \mathbb{R}^{S \times C}$ has no natural pairing.
* If slot $\pi_s$ is paired with another distinct slot $\pi_k$, forcing $\pi_s$ and $\pi_k$ together contradicts the goal of diversity across the $S$ prototype slots.

### Current Implementation (`eastkb.py:155–164`)
```python
# CHOICE: the positive is the next slot in the same base
idx = torch.arange(s, device=slots.device)
positive = torch.cat([(idx + 1) % s, (idx + 1) % s + s])
```
The codebase links slot $i$ to slot $(i + 1) \pmod S$ in a circular ring.

### Analysis of Candidate Interpretations

| Candidate Option | Description | Alignment with Paper Text | Theoretical Soundness |
| :--- | :--- | :--- | :--- |
| **Option A: Circular Ring Pairing** (Current Code) | Pair slot $i$ with $(i+1) \pmod S$. | **Low:** Arbitrary topology not mentioned anywhere in paper. | **Poor:** Causes adjacent prototypes to collapse into each other. |
| **Option B: Multi-Positive Supervised Contrastive (SupCon)** | Treat all $S-1$ other slots in the same base as positives, and all $S$ slots in the opposing base as negatives. | **Moderate:** Interprets "positive samples in the same base" collectively. | **Mixed:** Pulls all prototypes of the same base toward their mean, conflicting with the diversity loss $\mathcal{L}_{diversity}$. |
| **Option C: Feature Representation to Slot Pairing** | Re-read the phrase *"positive sample representation belonging to the same knowledge base"* literally: $\pi_s^+$ is NOT another slot, but the reconstructed representation $Z^{nor}$ (for normal) or $Z^{abn}$ (for abnormal) generated from input samples. | **High:** Resolves the author's exact phrase *"sample representation"*. | **Strong:** Pulls sample features toward their true prototype base and repels from the opposite base. |
| **Option D: Augmented Slot View (SimCLR Analogue)** | For slot $\pi_s$, create $\pi_s^+ = \pi_s + \epsilon$ via stochastic feature dropout/jitter (matching SimCLR citation [46]). | **High:** Directly reflects the cited SimCLR paradigm. | **Strong:** Attracts identical prototypes under perturbation while repelling all other $2S-1$ prototypes. |

### Selected Interpretation
Adopt **Option D (Stochastic Prototype Perturbation / Self-Augmentation)** as the primary interpretation, while supporting **Option C** as an ablation:
$$\pi_s^+ = \text{Dropout}(\pi_s, p=0.1) \quad \text{or} \quad \pi_s^+ = \pi_s + \mathcal{N}(0, \sigma^2)$$
$$\mathcal{L}_{contrast} = -\frac{1}{2S} \sum_{s=1}^{2S} \log \frac{\exp(\text{add}(\pi_s, \pi_s^+) / \tau)}{\sum_{i \neq s}^{2S} \exp(\text{add}(\pi_s, \pi_i) / \tau)}$$

### Justification
1. **Adherence to SimCLR [46]:** The paper explicitly states that the contrastive framework is based on the SimCLR paradigm. SimCLR constructs positive pairs strictly through stochastic views of the *same* instance.
2. **Preserves Prototype Diversity:** Unlike circular pairing (Option A) or SupCon (Option B), self-augmentation does NOT collapse distinct prototypes into each other. Each prototype slot $\pi_s$ is encouraged to be distinct from all other $S-1$ prototypes in its own base and all $S$ prototypes in the opposite base.
3. **Mathematically Well-Posed:** Eliminates the arbitrary $(i+1) \pmod S$ heuristic.

### Expected Effect on Model Behaviour
* Eliminates artificial geometric distortion of the knowledge base.
* Prototype slots will spread out to capture genuinely diverse operational modes rather than forming chained pairs.

---

## 4. Diversity Loss & Activation Bounding (Equations 21–22)

### Paper Formulation
Section 3.4.2 defines the diversity regularization as:
$$\mathcal{L}_{diversity} = -\frac{1}{S} \sum_{i=1}^S \left[ \frac{1}{S-1} \sum_{j=1, j \neq i}^S (\text{add}(\pi_i, \pi_j) - \text{add}_i)^2 \right] \quad \text{(Eq. 21)}$$
$$\text{add}_i = \frac{1}{S-1} \sum_{j=1, j \neq i}^S \text{add}(\pi_i, \pi_j) \quad \text{(Eq. 22)}$$
> *"By minimizing the diversity regularization $\mathcal{L}_{diversity}$, the knowledge base is encouraged to spread more broadly in feature space, thus preventing overfitting to localized patterns."*

### Mathematical Issue
* The bracketed term in Equation 21 is the sample variance of similarity scores between slot $i$ and all other slots $j \neq i$:
  $$\mathcal{L}_{diversity} = -\frac{1}{S} \sum_{i=1}^S \text{Var}_{j \neq i}(\text{add}(\pi_i, \pi_j))$$
* Minimizing this loss is mathematically equivalent to **maximizing the variance** of pairwise similarities.
* If $\text{add}(\pi_i, \pi_j)$ is an unbounded function:
  $$\text{add}(\pi_i, \pi_j) = v^T \tanh(W_q \pi_i + W_k \pi_j)$$
  Although $\tanh$ bounds inner activations to $(-1, 1)$, the outer projection $v^T (\cdot)$ is linear and unbounded.
* If the similarity scores scale by a factor $\alpha$, their variance scales by $\alpha^2$. Gradient descent can minimize $\mathcal{L}_{diversity} \to -\infty$ simply by blowing up the magnitude of $v$ or the slot embeddings $\pi$, causing numerical divergence without improving prototype distribution.

### Current Implementation (`eastkb.py:165–173`)
```python
def diversity_loss(self):
    total = 0.0
    for m in (self.normal, self.abnormal, self.general):
        # CHOICE: tanh bounds the scores; raw variance grows without limit
        scores = torch.tanh(self.sim(m, m))
        off = scores[~torch.eye(len(m), dtype=torch.bool, device=m.device)]
        off = off.view(len(m), len(m) - 1)
        total = total - off.var(dim=1, unbiased=False).mean()
    return total / 3
```
The codebase applies an outer `torch.tanh` to similarity scores before computing variance, and averages variance across all three knowledge bases (`normal`, `abnormal`, `general`).

### Verification Finding: Specified vs. Inferred
* **Is `tanh` in Equations 21–22 specified in the paper?**
  **NO.** Equations 21–22 contain no `tanh`. The activation in the codebase is an **inferred numerical stabilizer**.
* **Is applying diversity to all three bases specified?**
  Equation 21 writes the formula for a single generic knowledge base $\Pi$. Section 3.4 mentions preventing feature homogenization across the knowledge base architecture. Applying it to each base individually and averaging is consistent with the paper's intent.

### Selected Interpretation
Retain **bounded similarity via `tanh`** as an explicitly documented numerical stabilizer:
$$s_{i, j} = \tanh(\text{add}(\pi_i, \pi_j))$$
$$\mathcal{L}_{diversity} = -\frac{1}{3} \sum_{\mathcal{M} \in \{\Pi^{nor}, \Pi^{abn}, \Pi^{gen}\}} \frac{1}{S} \sum_{i=1}^S \text{Var}_{j \neq i}(s_{i, j})$$

### Justification
1. **Prevents Loss Divergence:** Without bounding $s_{i, j} \in (-1, 1)$, maximizing variance is an ill-conditioned optimization problem that causes parameter norms $\|v\|$ to explode.
2. **Aligns with Normalized Similarity Spaces:** In bounded spaces, maximizing variance forces similarity values to disperse across the full dynamic range $[-1, 1]$, directly fulfilling the paper's stated objective to *"spread more broadly in feature space"*.

### Expected Effect on Model Behaviour
* Stable optimization without gradient explosions.
* Knowledge slots disperse uniformly across the latent hypersphere rather than clustering in localized regions.

---

## 5. Summary Decision Matrix

| Ambiguity | Paper Text / Formula | Mathematical Failure Mode | Code Implementation | Formally Selected Decision |
| :--- | :--- | :--- | :--- | :--- |
| **1. Additive Similarity** | $v^T(W_q z + W_k \pi)$ (Eq. 18) | Query $z$ cancels in softmax; attention is completely input-independent. | Inserts `tanh` in `sim` | **Keep `tanh` as documented inferred correction (Bahdanau attention).** |
| **2. STFE Dimensions** | TS: $\mathbb{R}^{D_{model} \times L}$ spatial attention; ST: $\mathbb{R}^{N \times L}$ spatial attention | Spatial attention in TS operates on latent channels; requires $L$ divisible by $h$. | Dual-path transformer with $d_{model}=w$ | **Keep literal dual-path architecture; decouple $h_{spat} = \gcd(h, L)$ to guarantee divisibility.** |
| **3. Contrastive Pairs** | $\pi_s^+$ undefined in Eq. 20 | Static prototype slots cannot be paired arbitrarily without collapsing diversity. | Arbitrary $(i+1) \pmod S$ pairing | **Adopt stochastic self-augmentation $\pi_s^+ = \text{Dropout}(\pi_s)$ (SimCLR analogue).** |
| **4. Diversity Loss** | Unbounded variance of $\text{add}(\pi_i, \pi_j)$ | Maximizing unbounded variance causes $\|v\| \to \infty$ and loss $\to -\infty$. | Outer `tanh` on scores | **Retain outer `tanh` as an explicitly documented numerical stabilizer.** |

---

## 6. Verification Completion Status
* All four mathematical ambiguities have been formally verified and documented.
* No source files, datasets, or configurations were modified.
* This document serves as the formal specification for any subsequent code corrections.
