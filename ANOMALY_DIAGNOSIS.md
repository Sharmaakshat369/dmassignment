# EASTKB Anomaly Detection Performance Diagnosis

**Target Checkpoint:** [`checkpoints/eastkb_smd_machine-1-1/eastkb_best_machine-1-1.pt`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1/eastkb_best_machine-1-1.pt) (Epoch 23, `val_loss = 9.4170`)  
**Dataset:** SMD `machine-1-1` (`28,479` test points, `2,694` anomalous points across `8` segments)  
**Observed Metrics:** Raw AUROC = `0.5417`, Raw F1 = `0.0000`, Point-Adjusted F1 = `0.0000` (at $\xi \in \{1.5, 2.0, 2.5, 3.0\}$)  
**Diagnostic Plot:** [`anomaly_diagnosis_plots.png`](file:///c:/Users/shram/Downloads/eastkb_project/anomaly_diagnosis_plots.png)  
**Constraint:** Read-only diagnosis; no architectural, loss, or threshold modifications were applied.

---

## 1. Executive Summary of Root Causes

Although training loss decreased monotonically from `12.7914` $\to$ `9.4249` (`val_loss`: `12.7883` $\to$ `9.4170`, `L_cls`: `0.690` $\to$ `0.375`, `L_spar`: `11.407` $\to$ `5.710`), **the trained model is NOT separating normal from anomalous time-series patterns**. Instead, four coupled mechanisms caused a complete representation and scoring breakdown:

1. **Primary Root Cause 1 — Trivial Classification Shortcut (`L_cls` Eq. 26):** `z_normal` only queries `Normal KB` (`y=0`) and `z_abnormal` only queries `Abnormal KB` (`y=1`). Because attention over both `Normal KB` and `Abnormal KB` remained completely uniform ($\theta \approx 1/300$, `std` of $\hat{z}$ across samples $= 0.000003$), `forward_branch(z, Normal)` always outputs logit `-0.808 ± 0.0001` and `forward_branch(z, Abnormal)` always outputs `+0.808 ± 0.0001` **even when fed identical normal validation inputs**. The classifier learned to identify *which static KB matrix was queried*, bypassing `STFE(x)` completely.
2. **Primary Root Cause 2 — Severe `STFE` Sample Collapse & Asymmetric KB Collapse:** Without an input-dependent classification gradient, `General KB` collapsed onto a **single slot** ($\max \theta = 0.9995$, entropy $h_{\text{gen}} = 0.0057$, dropping `L_spar` from `11.407` $\to$ `5.710`), while `STFE` collapsed its sample-to-sample variance by **`23.7×`** (`Z_sample_std`: `0.18772` at Epoch 0 $\to$ `0.15442` at Epoch 1 $\to$ `0.00791` at Epoch 23). At Epoch 23, `STFE` outputs are dominated by the fixed sinusoidal positional encoding (`Z_time_std = 0.4341` vs `Z_sample_std = 0.0079`), making normal and anomalous test windows almost identical ($\cos = 0.9999$, $\|\bar{Z}_{\text{te,norm}} - \bar{Z}_{\text{te,anom}}\|_2 = 0.1153$).
3. **Primary Root Cause 3 — Metric & Norm Mismatch Between Training (Eq. 27) and Testing (Eq. 28):** Training optimizes **Additive Similarity** (`v^T tanh(Wq z + Wk pi)`) with zero Euclidean alignment/reconstruction term linking `STFE(z)` to `Normal KB` slots $\Pi^{nor}$. At test time, Eq. 28 scores anomalies using **Euclidean distance** $\min_s \|z_t - \pi_s^{nor}\|_2$. Because `TransformerBlock` `LayerNorm` + `stfe.fusion` outputs have norm $\|\mathbf{z}_t\|_2 = 10.46 \pm 1.77$ while `Normal KB` slots have norm $\|\pi_s^{nor}\|_2 = 1.21 \pm 0.08$, the distance ($\approx 10.27$) is overwhelmingly dominated by the radial norm gap rather than semantic distance to normal prototypes.
4. **Primary Root Cause 4 — Positional-Encoding Overlap Phase & Boundary Artifacts Inflate $\sigma_{\text{val}}$ (`33×`):** Because `STFE` collapsed across samples while retaining strong positional-encoding time variation (`step 01 = 8.80` vs `step 14 = 14.18`, intra-step sample std $\approx 0.013$), `stride=4` overlap averaging creates a 4-phase sawtooth (`4` discrete modes in score histogram) and leaves edge timestamps (`t=0, 4, 8` and `28470..28477`) unaveraged. These boundary points spike to `8.99σ` on validation and `9.20σ` on test, inflating $\sigma_{\text{val}} = 0.4329$ (`~33×` larger than true signal variation `0.013`) and causing **all 8 test points $> 1.5$ to be normal boundary points (`0 TP`)** while all `2,694` anomalous points score $\le 1.4264$.

---

## 2. Step-by-Step Verification Findings (Checklist 1–9)

### Item 1 & 2: Anomaly Score Calculation & Directionality (`trkb.py`, `eastkb_system.py`)
- **Code Inspected:** [`trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L283-L300) (`TripletKnowledgeBase.anomaly_score`), [`eastkb_system.py`](file:///c:/Users/shram/Downloads/eastkb_project/eastkb_system.py#L317-L349) (`compute_window_scores`, `score_series`).
- **Mechanism:** `torch.cdist(z_flat, self.normal).min(dim=-1).values` computes $\min_s \|z_t - \pi_s^{nor}\|_2$ (Eq. 28), then overlaps are averaged per timestamp in `compute_window_scores` and standardized via $(s - \mu_{\text{val}}) / \sigma_{\text{val}}$.
- **Alternative Eq. 28 Interpretation Checked:** Using the slot selected by $\arg\max_s \text{add}(z_t, \pi_s^{nor})$ instead of Euclidean $\arg\min_s$ yields virtually identical non-separating distances (`10.4332 ± 1.7732` on test normal vs `10.4597 ± 1.7759` on test anomaly).
- **Directionality Check:** Higher scores **do** correspond to anomalies mathematically and marginally empirically (`test_anomaly mean = 0.0723` vs `test_normal mean = 0.0439`; raw distance `10.3027` vs `10.2904`; `AUROC = 0.5417 > 0.50`). The score direction is not inverted; separation signal is simply swamped by collapse and positional variance.

### Item 3: Normal KB, Abnormal KB, and General KB Similarity Distributions
Measured on Epoch 23 checkpoint across validation (`1,421` windows), train normal (`512`), EAS abnormal (`512`), test pure-normal (`6,413` windows), and test anomaly-containing (`704` windows):

| Knowledge Base | Entropy ($h$, max $\ln 300 = 5.7038$) | Max Attention Weight ($\max \theta$) | Unique Top Slots (Val / Test Anom) | Max `add(z, pi)` (Val) | $\text{std}_{\text{samples}}(\hat{z})$ | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Normal KB ($\Pi^{nor}$)** | `5.7037` | `0.0035` | `1 / 2` of `300` | `-12.1273` | `0.000003` | **Completely Uniform ($\approx 1/300$)** |
| **Abnormal KB ($\Pi^{abn}$)** | `5.7037` | `0.0034` | `2 / 3` of `300` | `-12.1504` | `0.000003` | **Completely Uniform ($\approx 1/300$)** |
| **General KB ($\Pi^{gen}$)** | `0.0057` | `0.9995` | `1 / 1` of `300` | `+5.3010` | `0.000000` | **Collapsed to 1 Slot** |

- **Gate Behavior:** `AdaptiveFusion` gate weight $\gamma$ (`specific` vs `general`) saturated at **`0.9872`**, effectively ignoring `General KB` (`0.0128`) when forming `z_fused`.
- **Additive Similarity Magnitudes:** `||Wq * z||_2 = 12.0166` dominates `||Wk * pi_nor||_2 = 0.7608` (pre-`tanh` `abs_mean = 1.0425`, `||v||_2 = 1.4290`), leaving `Normal` and `Abnormal` similarity distributions nearly flat across slots (`max - min` insufficient to overcome softmax temperature).

### Item 4: Score Normalization & Validation Calibration
- **Calibrated Validation Stats:** $\mu_{\text{val}} = 10.2714$, $\sigma_{\text{val}} = 0.4329$.
- **Validation Normalized Quantiles `[0%, 50%, 90%, 95%, 99%, 99.7%, 100%]`:**
  `[-3.4172, 0.1078, 1.1089, 1.1219, 1.1506, 1.1742, 8.9907]`.
- **Per-Step Raw Distance Artifact (`val_windows`, `l = 0..15`):**
  - `step 00`: `13.1547 ± 0.0122`
  - `step 01`: `8.8008 ± 0.0156`
  - `step 13`: `13.6220 ± 0.0162`
  - `step 14`: `14.1777 ± 0.0154`
  - `step 15`: `9.5726 ± 0.0169`
- **Boundary Spike Proof:** The only validation points $> 2.0\sigma$ are **`[0, 4, 5686, 5689, 5690, 5693, 5694]`** (exact start/end boundaries where fewer than 4 stride windows overlap). Similarly, the only `8` test points $> 1.5\sigma$ are **`[0, 4, 8, 28470, 28473, 28474, 28476, 28477]`**, all with `label = 0` (`scores = [6.661, 4.183, 1.664, 2.426, 4.204, 4.362, 7.837, 9.203]`).

### Item 5: Test Windows & Point-Level Label Alignment
- Verified programmatically across all `7,117` test windows and `28,479` test timestamps (`task-955`):
  - `ds.test_windows[i] == ds.test_scaled[s:s+16]` for every `i`, `s = ds.test_starts[i]`.
  - Every timestamp $t \in [0, 28478]$ has coverage $\in [1, 5]$.
  - Interior anomaly segments (e.g. `[15849:16395]`, `[16963:17517]`, `[18071:18528]`) have mean scores (`0.0676`, `0.0717`, `0.0634`) nearly indistinguishable from immediately preceding normal contexts (`0.0519`, `0.0748`, `0.0630`).
- **Conclusion:** There is **no** window-to-label alignment bug.

### Item 6: Is the Model Learning Different Representations for Normal vs. Abnormal Samples?
**No.** Comparative diagnostics across checkpoints demonstrate progressive representation collapse during training:

| Checkpoint | `Z_sample_std` (Val) | $h_{\text{nor}}$ | $h_{\text{abn}}$ | $h_{\text{gen}}$ | Normal Branch Logit (on Val) | Abnormal Branch Logit (on Val) | Test AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Epoch 0 (Fresh)** | `0.18772` | `5.7032` | `5.7033` | `5.7033` | `+0.001 ± 0.0000` | `+0.003 ± 0.0000` | `0.4308` |
| **Epoch 1 (Legacy)** | `0.15442` | `5.7034` | `5.7035` | `5.7031` | `-0.012 ± 0.0000` | `+0.012 ± 0.0000` | `0.4582` |
| **Epoch 23 (Best)** | **`0.00791`** | `5.7037` | `5.7037` | **`0.0057`** | **`-0.808 ± 0.0001`** | **`+0.808 ± 0.0001`** | `0.5417` |

- Across `Epoch 0 -> Epoch 23`, `STFE` sample-to-sample standard deviation collapsed **`23.7×`** (`0.18772` $\to$ `0.00791`).
- At Epoch 23, `||Z_eas - Z_tr||_2` on EAS-perturbed masked steps (`0.7746`) barely exceeds unmasked normal steps (`0.7415`), and `||mean(Z_te_norm) - mean(Z_te_anom)||_2 = 0.1153` (`cos = 0.9999`).
- Crucially, passing **Train Normal**, **Train EAS Abnormal**, **Val Normal**, **Test Pure-Norm**, or **Test Anom** into `forward_branch(z, Normal)` yields `-0.808` in all 5 cases, and `forward_branch(z, Abnormal)` yields `+0.808` in all 5 cases! Thus `L_cls` decreased from `0.690 -> 0.375` purely via the static difference between `mean(Pi^nor)` and `mean(Pi^abn)`.

### Item 7: Score-Distribution Plots
Generated [`anomaly_diagnosis_plots.png`](file:///c:/Users/shram/Downloads/eastkb_project/anomaly_diagnosis_plots.png) showing:
1. **Top-Left:** Normalized score histograms for Normal (`y=0`, `n=25,785`) vs. Anomaly (`y=1`, `n=2,694`) test points — completely overlapping across 4 discrete positional-encoding phase modes (`-1.5, 0.1, 0.5, 1.2`), with `0` true anomalies exceeding `1.5`.
2. **Top-Right:** Full test score timeline overlaid with the 8 ground-truth anomaly segments — flat interior band (`[-1.55, +1.20]`) and boundary spikes at `t ≈ 0` (`6.66σ`) and `t ≈ 28477` (`9.20σ`).
3. **Bottom-Left:** Intra-window step (`l=0..15`) raw L2 distance profile (`8.80` to `14.18`), proving positional variation (`~1.77` overall std) overwhelms sample variation (`~0.013` per-step std).
4. **Bottom-Right:** Latent norm histogram comparing `Normal KB ||pi||` (`mean = 1.21`), `Abnormal KB ||pi||` (`mean = 1.21`), and `STFE ||Z_val||` (`mean = 10.46`).

### Item 8: LayerNorm & Knowledge-Slot Norm Mismatch
- `TransformerBlock` ([stfe.py](file:///c:/Users/shram/Downloads/eastkb_project/stfe.py#L79-L93)) ends with `nn.LayerNorm(d_model)`, fixing token vector norms near $\sqrt{D_{\text{model}}}$ ($\sqrt{64}=8$ in time layers, $\sqrt{16}=4$ in spatial layers), and `stfe.fusion` (`weight norm = 5.4525`) outputs $Z \in \mathbb{R}^{B \times L \times 128}$ with L2 norm **`10.46 ± 1.77`** (`min = 8.91`, `max = 14.49`).
- `TripletKnowledgeBase` ([trkb.py](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L111-L113)) initializes $\Pi^{nor}, \Pi^{abn}, \Pi^{gen} \sim \mathcal{N}(0, 0.1^2)$ (expected norm $\sqrt{128} \times 0.1 \approx 1.13$), and after 23 epochs `Normal KB` norm is **`1.2097 ± 0.0796`** and `Abnormal KB` norm is **`1.2062 ± 0.0767`**.
- Because Euclidean distance satisfies $\|z - \pi\|_2 \ge \big|\|z\|_2 - \|\pi\|_2\big| \approx 10.46 - 1.21 = 9.25$, the test-time anomaly score is overwhelmingly a measure of **raw `||z_t||_2` radial scale** (driven by positional encoding step `l`) rather than prototype matching.

---

## 3. Summary Diagnosis & Recommended Minimal Corrections

### Exact Root Cause Ranking
1. **Unconstrained `L_cls` Shortcut + Input-Independent Memory Read:** `z_normal` only queries `Pi^nor` and `z_abnormal` only queries `Pi^abn`, allowing `classifier` to separate `mean(Pi^nor)` from `mean(Pi^abn)` while `Normal/Abnormal KB` attention remains uniform (`1/300`) and `STFE` receives no discriminative training pressure.
2. **STFE Collapse (`23.7×` loss of sample variance) & `General KB` 1-Slot Collapse:** Driven by unconstrained `General KB` sparsity minimization (`h_gen -> 0.0057`) and lack of sample-level reconstruction/discriminative pressure on `STFE`.
3. **Training/Inference Metric & Scale Disconnect:** Eq. 27 optimizes additive attention without an L2 Euclidean alignment/reconstruction term or vector normalization, creating a `10.46` vs `1.21` norm gap for Eq. 28.
4. **Intra-Window Positional Phase Artifact Under `stride=4`:** Positional encoding differences across `l=0..15` create `4`-mode score oscillations and boundary spikes (`9.20σ`) that inflate $\sigma_{\text{val}}$ (`0.4329`) by `33×`.

### Recommended Minimal Corrections (To Be Reviewed Before Modifying Code)
1. **Enforce Input-Dependent Classification & L2 Prototype Alignment in `TrKB` (Minimal Loss Fix):**
   - Pass each representation $Z$ through **both** `Normal KB` and `Abnormal KB` (or compute L2 reconstruction/alignment loss $\|Z_{\text{normal}} - \hat{Z}_{\text{normal}}\|_2^2$) so:
     - `L_cls` cannot cheat by identifying which static KB matrix was called (e.g., classify using `Z_nor_fused - Z_abn_fused` or require `forward_branch(z, Pi^nor)` / `forward_branch(z, Pi^abn)` to classify based on *input* $z$, OR apply `classifier` to `z_fused` alongside an L2 reconstruction residual `||z - z_hat_nor||_2`).
     - Adding a prototype alignment / reconstruction loss $\|Z_{\text{normal}} - \hat{Z}_{\text{normal}}\|_2^2$ directly anchors `Pi^nor` to the Euclidean manifold and scale of `STFE(Z_normal)` required by Eq. 28.
2. **Fix Scale / Norm Mismatch & `General KB` Collapse:**
   - L2-normalize $Z$ and $\Pi$ (or match initialization scale of $\Pi$ to `LayerNorm` / apply `LayerNorm` to $\Pi$) before Euclidean scoring and/or `AdditiveSimilarity`, and scale `Wk * pi` / `Wq * z` cleanly so `AdditiveSimilarity` remains sensitive to `z` rather than collapsing to uniform `theta = 1/300` or 1-slot `General KB`.
3. **Remove Boundary / Positional Phase Distortion in `score_series` Calibration:**
   - Standardize scores **per intra-window step `l`** (`(raw_step_score[:, l] - mu_val_l) / sigma_val_l` before overlap averaging, or score only interior/center positions), eliminating the `0.433` positional sawtooth and boundary spike inflation of $\sigma_{\text{val}}$ without using test labels.
