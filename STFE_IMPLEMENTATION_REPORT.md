# Spatio-Temporal Feature Extraction (STFE) Implementation Report

**Module:** Spatio-Temporal Feature Extraction (`stfe.py`)  
**Reference Paper:** *Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base* — Yushun Xia & Zhizhong Mao (*Knowledge-Based Systems* 331, 2025, 114800)  
**Section:** Section 3.3, Equations 10–15, and Figure 2  
**Implementation Files:** [`stfe.py`](file:///c:/Users/shram/Downloads/eastkb_project/stfe.py), [`test_stfe.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_stfe.py), [`draw_stfe_diagram.py`](file:///c:/Users/shram/Downloads/eastkb_project/draw_stfe_diagram.py)  
**Architecture Diagram:** `stfe_architecture.png`  
**Date:** December 2026  

---

## 1. Executive Summary

The **Spatio-Temporal Feature Extraction (STFE)** module has been implemented in strict adherence to Section 3.3 and Figure 2 of the EASTKB paper.

The module features a parallel dual-path Transformer architecture:
1. **Temporal-Spatial (TS) Encoder:** Models temporal evolution along time steps $L$ first, transposes to latent channels, and captures cross-channel relationships.
2. **Spatial-Temporal (ST) Encoder:** Models inter-sensor correlations directly across sensor dimension $N$ first, transposes, projects to latent embedding space, and models temporal evolution along $L$.
3. **Feature Fusion Layer:** Concatenates both pathway representations $[X_{TS}, X_{ST}^{OUT}]$ and projects through a linear layer to produce the unified feature representation $Z \in \mathbb{R}^{B \times L \times 2D_{model}}$ (where $2D_{model} = C = 128$ for SMD).

The complete regression test suite comprising **29 unit tests** (8 core + 7 SMD pipeline + 7 EAS + 7 STFE) passed with 100% success. The architectural diagram was generated and saved to `stfe_architecture.png`.

---

## 2. Mathematical Equations & Operation Flow

### 1. Sinusoidal Positional Encoding (Equations 10–11)
To allow the model to perceive temporal order and relative step distances, sinusoidal positional encoding is applied:
$$PE(l, 2i) = \sin\left(\frac{l}{10000^{2i / D}}\right) \quad \text{(Eq. 10)}$$
$$PE(l, 2i + 1) = \cos\left(\frac{l}{10000^{(2i + 1) / D}}\right) \quad \text{(Eq. 11)}$$
where $l$ is the sequence position index ($1 \le l \le \text{seq\_len}$) and $i$ is the feature dimension index ($0 \le i < D / 2$).

---

### 2. Multi-Head Self-Attention & Feed-Forward Block (Equations 12–15, Figure 5)
Each Transformer block contains multi-head self-attention, feed-forward networks, residual connections, and layer normalization:
1. **Linear Projections (Eq. 12):**
   $$Q = X \cdot W^Q, \quad K = X \cdot W^K, \quad V = X \cdot W^V$$
   where $W^Q, W^K, W^V \in \mathbb{R}^{D \times D_k}$, with $D_k = D / h$ and $h$ attention heads.
2. **Scaled Dot-Product Attention (Eq. 13–14):**
   $$\text{Att}_m = \text{softmax}\left(\frac{Q_m K_m^T}{\sqrt{D_k}}\right) V_m, \quad m \in \{1, \dots, h\}$$
3. **Multi-Head Projection & Residual Connection (Eq. 15):**
   $$\text{MultiHead} = \text{Concat}(\text{Att}_1, \dots, \text{Att}_h) W^O$$
   $$\tilde{X} = \text{LayerNorm}(X + \text{Dropout}(\text{MultiHead}))$$
4. **Feed-Forward Network (FFN):**
   $$\text{FFN}(\tilde{X}) = \text{Linear}_2(\text{Dropout}(\text{GELU}(\text{Linear}_1(\tilde{X}))))$$
   $$X_{out} = \text{LayerNorm}(\tilde{X} + \text{Dropout}(\text{FFN}(\tilde{X})))$$

---

## 3. Step-by-Step Tensor Dimension Trace (SMD Benchmark)

For SMD: Batch size $B$, Window length $L = 16$, Variables $N = 38$, $D_{model} = 64$, Attention heads $h = 16$, Final dimension $C = 128$.

### Pathway 1: Temporal-Spatial (TS) Encoder
```
Input: x ∈ ℝ^(B × 16 × 38)
 │
 ├── [Step 1] Linear Embedding (N=38 -> D_model=64) + Temporal PE
 │             Tensor shape: (B, 16, 64)
 │
 ├── [Step 2] Temporal Transformer (H Layers along time L=16)
 │             Sequence length = 16, Hidden dim = 64, Heads = 16 (d_k = 4)
 │             Tensor shape: (B, 16, 64)
 │
 ├── [Step 3] Transposition (dims 1, 2) + Spatial PE (w/o Embedding)
 │             Tensor shape: (B, 64, 16)
 │
 ├── [Step 4] Spatial Transformer (H Layers along latent channels D_model=64)
 │             Sequence length = 64, Hidden dim = 16, Heads = 16 (d_k = 1)
 │             Tensor shape: (B, 64, 16)
 │
 └── [Step 5] Transposition back (dims 1, 2)
               Output X_TS ∈ ℝ^(B × 16 × 64)
```

### Pathway 2: Spatial-Temporal (ST) Encoder
```
Input: x ∈ ℝ^(B × 16 × 38)
 │
 ├── [Step 1] Transposition (dims 1, 2) + Spatial PE (w/o Embedding)
 │             Tensor shape: (B, 38, 16)
 │
 ├── [Step 2] Spatial Transformer (H Layers along physical sensors N=38)
 │             Sequence length = 38, Hidden dim = 16, Heads = 16 (d_k = 1)
 │             Tensor shape: (B, 38, 16)
 │
 ├── [Step 3] Transposition back (dims 1, 2)
 │             Tensor shape: (B, 16, 38)
 │
 ├── [Step 4] Linear Embedding (N=38 -> D_model=64) + Temporal PE
 │             Tensor shape: (B, 16, 64)
 │
 └── [Step 5] Temporal Transformer (H Layers along time L=16)
               Sequence length = 16, Hidden dim = 64, Heads = 16 (d_k = 4)
               Output X_ST_OUT ∈ ℝ^(B × 16 × 64)
```

### Feature Fusion
```
Concatenation: [X_TS, X_ST_OUT] along dim=-1
 Tensor shape: (B, 16, 128)
  │
  └── Linear Projection: Linear(2 * D_model, 2 * D_model) = Linear(128, 128)
       Final Output Z ∈ ℝ^(B × 16 × 128)
```

---

## 4. Implementation Decisions & Inferred Safeguards

As established in `MATHEMATICAL_DECISIONS.md`:

1. **Decoupled Attention Heads ($h_{spat}$):**
   * *Paper Specification:* Section 4.1.3 sets attention heads $h = 16$ for SWaT/SMD/MSL.
   * *Implementation:* For temporal attention, $h_{temp} = 16$ divides $D_{model} = 64$ cleanly ($d_k = 4$). For spatial attention where hidden size is $L = 16$, $h_{spat} = \gcd(h, L) = \gcd(16, 16) = 16$ ($d_k = 1$). If window length $L$ is varied, $\gcd(h, L)$ automatically guarantees PyTorch head divisibility without crashing.
2. **Positional Encoding Application:**
   * In the ST path, the paper explicitly notes: *"only positional encoding is applied to the input data when they are entering the spatial encoder, followed by embedding and positional encoding operations when the output enters the temporal encoder"*. This order is strictly maintained.

---

## 5. Automated Test Suite Results

The independent test suite [`test_stfe.py`](file:///c:/Users/shram/Downloads/eastkb_project/test_stfe.py) validates all architectural properties:

```powershell
.venv\Scripts\python.exe -m pytest -q test_stfe.py
```
**Output:**
```
.......                                                                  [100%]
7 passed in 3.85s
```

* `test_positional_encoding`: Confirms sinusoidal frequency pattern and position distinctiveness.
* `test_temporal_spatial_encoder_dimensions`: Validates $(B, 16, 38) \to (B, 16, 64)$ through TS path.
* `test_spatial_temporal_encoder_dimensions`: Validates $(B, 16, 38) \to (B, 16, 64)$ through ST path.
* `test_smd_exact_dimensions`: Verifies exact output $(B, 16, 128)$ for SMD.
* `test_attention_operations`: Demonstrates contextual attention propagation across time steps.
* `test_gradient_propagation_both_pathways`: Proves backward gradients propagate through all layers of both encoders and the fusion projection.
* `test_batch_processing_and_varied_batch_sizes`: Verifies invariant behavior across $B=1, B=16, B=128$.

---

## 6. Complete Repository Regression Results

```powershell
.venv\Scripts\python.exe -m pytest -q
```
**Output:**
```
.............................                                            [100%]
29 passed in 21.67s
```

* `test_eastkb.py`: 8 passed
* `test_smd_pipeline.py`: 7 passed
* `test_eas.py`: 7 passed
* `test_stfe.py`: 7 passed

---

## 7. Architecture Diagram

The architectural diagram was rendered and saved to **`stfe_architecture.png`** using [`draw_stfe_diagram.py`](file:///c:/Users/shram/Downloads/eastkb_project/draw_stfe_diagram.py), illustrating both parallel pathways, tensor dimensions, and the final feature fusion layer.
