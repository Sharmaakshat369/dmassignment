# EASTKB Epoch-100 Read-Only Diagnostic Report

**Scope & Safety:** Read-only diagnostic audit of [`eastkb_best_machine-1-1.pt` (Epoch 100)](file:///c:/Users/HP/dmassignment/checkpoints/eastkb_smd_machine-1-1_ep100/eastkb_best_machine-1-1.pt) compared against [`eastkb_best_machine-1-1.pt` (Epoch 40)](file:///c:/Users/HP/dmassignment/checkpoints/eastkb_smd_machine-1-1_ep40/eastkb_best_machine-1-1.pt) and [`training_history.json`](file:///c:/Users/HP/dmassignment/checkpoints/eastkb_smd_machine-1-1_ep100/training_history.json).  
**Data Policy:** Uses **validation data only** (`ds.val_windows`, `1,421 × 16 × 38` = `22,736` tokens; `ds.train_windows` used solely as EAS donor pool matching `_eval_epoch`). **Zero test data and zero test labels were used.** No source files, hyperparameters, or checkpoints were modified.

---

## Executive Summary

Between Epoch 40 and Epoch 100, validation total loss fell from **`4.5864` → `0.3319`** and `L_cls` fell from **`0.6932` → `0.0125`**, while **all three Knowledge Bases collapsed to 1–2 dominant attention slots** (`eff_slots`: Normal `298.41 → 1.29`, Abnormal `299.52 → 2.51`, General `1.02 → 1.00`).

The diagnostic measurements show three key findings:
1. **Attention collapse occurred without prototype-vector collapse:** All 300 prototype vectors in each KB remain distinct (`clusters_099 = 300`, `eff_rank = 14.0–22.5`), even though softmax attention concentrates `88.4%–100.0%` of probability mass onto 1 slot per KB.
2. **How `L_cls` dropped to `0.0125`:** `STFE` separated normal validation windows from EAS-perturbed windows (`cos(Z_val, Z_eas) = 0.911 → 0.383`). The `AdaptiveFusion` gate exploited that difference by routing **normal inputs to the Specific KB (`γ = 0.975–0.995`)** and **EAS-abnormal inputs to General KB slot `#85` (`β = 0.957–0.995`)**, which the linear classifier then separates cleanly (`logit ≈ -4.1 to -4.4` vs `+4.6 to +4.9`).
3. **Why slot collapse happened and temporal detail vanished:** Mathematically, in `trkb.py`, `w_spar * L_spar` applies strictly greater entropy-minimization weight (`+0.50` on General, `+0.25` on Normal/Abnormal) than `lambda_balance * L_balance` (`-0.167` per KB). Simultaneously, `STFE` collapsed intra-window temporal variance by `1,100×` (`0.4374 → 0.000397`), treating each 16-step window as a nearly uniform vector.

---

## 1. Knowledge Base Slot Analysis (Epoch 40 vs. Epoch 100)

### 1.1 Prototype Vector Geometry (`300 × 128` Matrices)

| KB | Metric | Epoch 40 | Epoch 100 | Change |
| :--- | :--- | :---: | :---: | :--- |
| **Normal KB** | Norm mean ± std (`min..max`) | `1.203 ± 0.082` (`0.969..1.457`) | `1.319 ± 0.096` (`1.031..1.609`) | `+9.6%` |
| | Off-diag cosine mean ± std | `0.412 ± 0.061` (`0.170..0.774`) | `0.559 ± 0.049` (`0.343..0.972`) | `+0.147` |
| | Effective rank / Clusters (`>0.95`, `>0.99`) | `28.53` / `300`, `300` | `14.18` / `299`, `300` | Rank halved; 1 pair `>0.95` |
| **Abnormal KB** | Norm mean ± std (`min..max`) | `1.197 ± 0.078` (`0.997..1.435`) | `1.317 ± 0.090` (`1.080..1.638`) | `+10.0%` |
| | Off-diag cosine mean ± std | `0.421 ± 0.058` (`0.171..0.651`) | `0.561 ± 0.049` (`0.322..0.863`) | `+0.140` |
| | Effective rank / Clusters (`>0.95`, `>0.99`) | `27.60` / `300`, `300` | `13.99` / `300`, `300` | Rank halved; 0 pairs `>0.95` |
| **General KB** | Norm mean ± std (`min..max`) | `1.176 ± 0.108` (`0.755..1.474`) | `1.191 ± 0.117` (`0.723..1.509`) | `+1.3%` |
| | Off-diag cosine mean ± std | `0.061 ± 0.284` (`-0.581..0.828`) | `0.321 ± 0.236` (`-0.572..0.866`) | `+0.260` |
| | Effective rank / Clusters (`>0.95`, `>0.99`) | `46.62` / `300`, `300` | `22.51` / `300`, `300` | Rank halved; 0 pairs `>0.95` |

* **Dominant slot isolation (Epoch 100):** General KB dominant slot `#85` is anti-correlated with the rest of General KB (`mean cos = -0.466`, `max = -0.375`), Normal dominant slot `#171` (`cos = -0.802`), and Abnormal dominant slot `#294` (`cos = -0.572`). Normal `#171` vs. Abnormal `#294` have `cos = +0.220`.
* **Conclusion (Prototypes vs. Attention):** **Only the attention distributions collapsed to 1–2 slots; prototype vectors did NOT collapse into duplicates** (`299–300` distinct clusters at cosine `0.95`, `300` at `0.99`), though prototype effective rank narrowed by ~50%.

![KB Prototype Cosine Heatmaps](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/kb_prototype_cosine_heatmaps.png)

### 1.2 Attention & Slot-Usage Distributions (Validation Split, `22,736` Tokens)

*(Normal & General evaluated on `Z_val`; Abnormal evaluated on `Z_eas_abn`.)*

| KB | Metric | Epoch 40 | Epoch 100 |
| :--- | :--- | :---: | :---: |
| **Normal KB** | `max_p` mean / median | `0.00389` / `0.00388` | **`0.97167`** / `0.97232` |
| | Top-1 slot ID & token share | `#247` (`75.15%`, 6 unique top-1) | **`#171` (`99.93%`**, 2 unique top-1) |
| | Top-5 cumulative mass | `0.01916` (16 unique top-5) | **`0.98076`** (10 unique top-5) |
| | `H_marg` / `H_tok` / Effective slots | `5.6985` / `5.6984` / **`298.41`** | `0.2545` / `0.2497` / **`1.29`** |
| **Abnormal KB** | `max_p` mean / median | `0.00376` / `0.00376` | **`0.88454`** / `0.88483` |
| | Top-1 slot ID & token share | `#296` (`99.97%`, 3 unique top-1) | **`#294` (`99.93%`**, 2 unique top-1) |
| | Top-5 cumulative mass | `0.01864` (9 unique top-5) | **`0.89922`** (10 unique top-5) |
| | `H_marg` / `H_tok` / Effective slots | `5.7022` / `5.7022` / **`299.52`** | `0.9216` / `0.9166` / **`2.51`** |
| **General KB** | `max_p` mean / median | `0.99832` / `0.99981` | **`1.00000`** / `1.00000` |
| | Top-1 slot ID & token share | `#85` (`100.0%`, 1 unique top-1) | **`#85` (`100.0%`**, 1 unique top-1) |
| | Top-5 cumulative mass | `0.99890` (5 unique top-5) | **`1.00000`** (9 unique top-5) |
| | `H_marg` / `H_tok` / Effective slots | `0.0195` / `0.0184` / **`1.02`** | `1.96e-9` / `1.51e-9` / **`1.00`** |

![KB Attention and Slot Usage](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/kb_attention_and_slot_usage.png)

---

## 2. Classification Branch Investigation

### 2.1 All 4 Classification Branches (`Ep 40` vs. `Ep 100`)

| Branch (`target`) | Ep 40 Logit (mean±std) | Ep 40 Prob / BCE | Ep 100 Logit (mean±std) | Ep 100 Prob (`min..max`) | Ep 100 BCE / Acc@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `matched_nor` (`0`) | `-0.0071 ± 0.00002` | `0.4982` / `0.6896` | **`-4.413 ± 0.239`** | `0.0126` (`0.0119..0.9898`) | `0.0152` / **`99.93%`** |
| `matched_abn` (`1`) | `+0.0007 ± 0.00001` | `0.5002` / `0.6928` | **`+4.894 ± 0.239`** | `0.9919` (`0.0164..0.9926`) | `0.0103` / **`99.93%`** |
| `cross_val_on_abn` (`0`) | `+0.0007 ± 0.00002` | `0.5002` / `0.6935` | **`-4.094 ± 0.239`** | `0.0170` (`0.0163..0.9926`) | `0.0199` / **`99.93%`** |
| `cross_abn_on_nor` (`1`) | `-0.0070 ± 0.00001` | `0.4983` / `0.6966` | **`+4.565 ± 0.238`** | `0.9891` (`0.0119..0.9898`) | `0.0134` / **`99.93%`** |

### 2.2 Classifier Inputs, Parameter Norms & Mechanism

* **Classifier Input (`pooled = z_fused.mean(dim=1)`) Separation:**
  * At **Ep 40**, `pooled` cosine similarity between normal and EAS-abnormal on the same KB was `0.999989` (Normal KB) and `0.999993` (Abnormal KB), with `pooled_norm = 0.162–0.197`.
  * At **Ep 100**, `pooled` cosine similarity flipped to **`-0.8031`** (`matched_nor` vs `matched_abn`), **`-0.8051`** (`Normal KB`: `Z_val` vs `Z_eas`), and **`-0.8744`** (`Abnormal KB`: `Z_val` vs `Z_eas`), with `pooled_norm = 0.834–0.993`.
* **Parameter Norms (`Ep 40 → Ep 100`):**
  * `classifier.weight` norm: `0.917 → 5.222` (`bias`: `-0.036 → -0.287`)
  * `fusion.gate.weight` norm: `2.153 → 8.561` (`bias`: `[+0.003, -0.016] → [-0.266, +0.253]`)
  * `sim.wq`: `23.73 → 40.95`, `sim.wk`: `21.38 → 35.63`, `sim.v`: `3.27 → 5.45`
* **Shortcut vs. Genuine Separation:** Because `cross_val_on_abn` and `cross_abn_on_nor` both achieve **`99.93%` accuracy** (`1,420 / 1,421` windows), the classifier is **not** using the Epoch-1 static-KB shortcut. Instead, `Z_val` and `Z_eas` genuinely produce different `z_spec` attention patterns (`Normal KB`: `eff_slots = 1.29` on `Z_val` vs `108.13` on `Z_eas`; `Abnormal KB`: `eff_slots = 2.51` on `Z_eas` vs `15.79` on `Z_val`), which the fusion gate converts into a **binary routing switch**.

![Classifier Probability Distributions](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/classifier_probabilities_ep40_vs_ep100.png)

---

## 3. Fusion Gate Analysis (Epoch 40 vs. Epoch 100)

| Branch | Ep 40 `γ` (Spec) / `β` (Gen) | Ep 40 Contrib `‖γz_s‖` / `‖βz_g‖` | Ep 100 `γ` (Spec) / `β` (Gen) | Ep 100 Contrib `‖γz_s‖` / `‖βz_g‖` |
| :--- | :---: | :---: | :---: | :---: |
| `matched_nor` (`Z_val, NorKB`) | `0.534` / `0.466` | `0.344` / `0.465` | **`0.9946`** / `0.0054` | **`0.9867`** / `0.0054` |
| `matched_abn` (`Z_eas, AbnKB`) | `0.513` / `0.487` | `0.334` / `0.484` | `0.0048` / **`0.9952`** | `0.0046` / **`0.9952`** |
| `cross_val_on_abn` (`Z_val, AbnKB`) | `0.514` / `0.486` | `0.335` / `0.485` | **`0.9750`** / `0.0250` | **`0.8546`** / `0.0250` |
| `cross_abn_on_nor` (`Z_eas, NorKB`) | `0.533` / `0.467` | `0.343` / `0.465` | `0.0430` / **`0.9570`** | `0.0336` / **`0.9570`** |

* At **Epoch 40**, the gate was nearly balanced (`γ ≈ 0.51–0.53`, `β ≈ 0.47–0.49`).
* At **Epoch 100**, **a single KB dominates every branch**:
  * For **normal queries (`Z_val`)**, `γ = 0.975–0.995` (almost **100% Specific KB**, `~0.5–2.5%` General KB).
  * For **EAS-abnormal queries (`Z_eas`)**, `β = 0.957–0.995` (almost **100% General KB slot `#85`**, `~0.5–4.3%` Specific KB—even on the matched `Abnormal KB` branch!).
* **Anomaly scoring (`trkb.anomaly_score`) note:** Because Eq. 28 scoring uses only `Normal KB` directly (bypassing `AdaptiveFusion` and `General KB`), this gate behavior affects `L_cls` training gradients rather than inference scoring directly.

![Fusion Gate Distributions](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/fusion_gate_distributions.png)

---

## 4. STFE Representation Analysis (Validation Split Only)

| STFE Metric (`val_windows`, `1,421 × 16 × 128`) | Epoch 40 | Epoch 100 | Change |
| :--- | :---: | :---: | :--- |
| `Z_val` L2 norm (`mean ± std`) | `17.757 ± 4.458` | `27.832 ± 0.104` | Higher, tight norm |
| `Z_eas` L2 norm (`mean ± std`) | `21.241 ± 1.018` | `25.650 ± 0.081` | Higher, tight norm |
| Sample-to-sample variance (`var(dim=0).mean()`) | `0.00309` | `0.00472` | `+52.7%` (small vs norm) |
| **Intra-window temporal variance** (`var(dim=1).mean()`) | **`0.43741`** | **`0.000397`** | **`-99.91%` (`1,102×` drop)** |
| Inter-feature variance (`var(dim=2).mean()`) | `2.607` | `6.052` | `+132.1%` |
| Sample-to-sample cosine (pooled / step 0) | `0.999956` / `0.999219` | `0.9999994` / `0.999994` | Nearly rank-1 cone |
| Adjacent step cosine `cos(z[:,t], z[:,t+1])` (mean / min) | `0.8733` / `0.6112` | **`0.999945`** / `0.999638` | Steps nearly identical |
| Span cosine `cos(z[:,0], z[:,15])` | `0.8595` | **`0.999947`** | No temporal variation |
| Paired `cos(Z_val, Z_eas)` (all / masked / unmasked) | `0.9106` / `0.9110` / `0.9087` | **`0.3834`** / `0.3833` / `0.3838` | Strong window-level shift |
| Paired unit-L2 dist (masked / unmasked) | `0.3545` / `0.3740` | **`1.1098`** / `1.1093` | Masked ≈ Unmasked! |

* **Temporal information:** **STFE is NOT preserving intra-window temporal variation at Epoch 100.** Adjacent steps within a window have cosine similarity `0.999945`, and EAS perturbations cause identical representation shifts on unmasked steps (`cos = 0.3838`, `unit_L2 = 1.1093`) and masked steps (`cos = 0.3833`, `unit_L2 = 1.1098`). STFE acts as a window-level normal-vs-abnormal detector rather than a per-step temporal encoder.

![STFE Representation Analysis](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/stfe_representation_analysis.png)

---

## 5. Loss & Disposable Gradient Analysis

### 5.1 Mathematical Balance Deficit in [`trkb.py`](file:///c:/Users/HP/dmassignment/trkb.py#L316-L371)

In `TripletKnowledgeBase.compute_total_loss`:
* `w_spar * L_spar` = $0.5 \cdot \left(\frac{H_{\text{nor}} + H_{\text{abn}}}{2} + H_{\text{gen}}\right) = 0.25 H_{\text{nor}} + 0.25 H_{\text{abn}} + 0.50 H_{\text{gen}}$
* `lambda_balance * L_balance` = $-0.5 \cdot \frac{H_{\text{marg,nor}} + H_{\text{marg,abn}} + H_{\text{marg,gen}}}{3} = -0.167 H_{\text{marg,nor}} - 0.167 H_{\text{marg,abn}} - 0.167 H_{\text{marg,gen}}$

Because per-token entropy is bounded above by marginal entropy ($H_{\text{tok}} \le H_{\text{marg}}$) and converges to $H_{\text{tok}} \approx H_{\text{marg}}$ under a shared dominant slot, **the net entropy coefficient is strictly positive for all three KBs** (`+0.333` on General, `+0.083` on Normal and Abnormal). Once `Sim` weights grow large enough to overcome `L_contrast`/`L_align` noise, collapse to 1 slot is guaranteed.

### 5.2 Disposable Single-Batch Gradient Norms (`batch_size = 128`, Validation)

| Weighted Term | Ep 40 Value | Ep 40 `‖∇STFE‖` | Ep 40 `‖∇NorKB‖` | Ep 100 Value | Ep 100 `‖∇STFE‖` | Ep 100 `‖∇NorKB‖` | Ep 100 `‖∇AbnKB‖` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5 * L_spar` | `2.867` | `0.0563` | `0.0354` | `0.292` | **`0.5881`** | **`4.174`** | **`12.730`** |
| `0.5 * L_balance` | `-1.906` | `0.0191` | `0.0236` | `-0.195` | `0.3929` | `2.781` | `8.495` |
| `1.0 * L_contrast` | `2.770` | `0.0` | `0.7371` | `0.317` | `0.0` | `1.951` | `2.795` |
| `1.0 * L_align` | `0.217` | `0.0387` | `0.0854` | `0.038` | `0.1960` | `0.247` | `0.748` |
| `1.0 * L_cls` | `0.693` | `0.0007` | `0.0004` | `0.012` | `0.0044` | `0.010` | `0.064` |
| `0.5 * L_div` | `-0.162` | `0.0` | `0.00004` | `-0.165` | `0.0` | `~0.0` | `0.0003` |
| **TOTAL** | `4.617` | `0.0102` | `0.7164` | `0.365` | `0.0066` | `1.218` | `1.367` |

At **both** Epoch 40 and Epoch 100, `L_spar` gradient norms are **~1.5× larger** than `L_balance` across `STFE`, `Normal KB`, and `Abnormal KB`.

![Ep 40 vs Ep 100 Summary and Gradients](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/ep40_vs_ep100_summary_and_gradients.png)

---

## 6. Research Interpretation (Evidence vs. Hypotheses)

1. **Why did classification loss improve so dramatically?**
   * *Measured evidence:* `STFE` shifted `cos(Z_val, Z_eas)` from `0.911 → 0.383`, creating distinct `z_spec` reads on Specific KBs; `AdaptiveFusion` learned to send normal queries to Specific KB (`γ ≈ 0.98–0.995`) and EAS-abnormal queries to General KB `#85` (`β ≈ 0.96–0.995`), whose `pooled` vectors are anti-correlated (`cos = -0.803` to `-0.874`), allowing `classifier` to drop BCE to `0.010–0.020`.
2. **Why did all three KBs collapse to one or two dominant slots?**
   * *Measured evidence:* `w_spar * L_spar` has strictly larger weight (`+0.50` General, `+0.25` Normal/Abnormal) and `~1.5×` larger gradient norms than `lambda_balance * L_balance` (`-0.167` per KB), while `sim` weights (`wq: 23.7 → 41.0`, `wk: 21.4 → 35.6`) grew enough to drive softmax temperature effectively sharp.
   * *Hypothesis:* `Normal` and `Abnormal` KBs resisted collapse until Epochs 75 and 90 because `L_contrast` (`0.737` grad norm at Ep 40) kept slot prototypes moving relative to `wq`/`wk` until `L_contrast` converged (`2.90 → 0.36`).
3. **Are the 300 learned prototypes still meaningfully distinct?**
   * *Measured evidence:* **Yes, as vectors** (`300` clusters at cosine `0.99`; `299–300` at `0.95`; `eff_rank = 14.0–22.5`). **No, in utilization** (`297–299` slots receive `<0.3%` attention mass each).
4. **Is the classifier learning genuine normal-versus-abnormal separation?**
   * *Measured evidence:* **Yes for normal vs. EAS-simulated abnormal windows** (`99.93%` accuracy on both matched and cross branches). However, because `General KB #85` acts as an "abnormal sink" via the fusion gate and `STFE` erases intra-window temporal variation, separation is **window-level and EAS-aligned** rather than fine-grained multi-prototype matching.
5. **Is the fusion mechanism using all three KBs?**
   * *Measured evidence:* **Partially and asymmetrically.** Normal queries use `Normal KB` (matched) or `Abnormal KB` (cross) at `97.5–99.5%`; EAS-abnormal queries use `General KB` (`#85`) at `95.7–99.5%` and largely ignore `Abnormal KB` (`0.48%` weight even on `matched_abn`).
6. **Is STFE preserving temporal information?**
   * *Measured evidence:* **No.** `intra_win_var` fell `1,102×` (`0.4374 → 0.000397`) and adjacent steps have `cos = 0.999945`. Masked and unmasked steps shift identically under EAS (`cos = 0.3833` vs `0.3838`).
7. **Does the epoch-100 model demonstrate the intended EASTKB architecture behavior?**
   * *Measured evidence:* **No.** The intended EASTKB design uses diverse sparse prototypes across `Normal`, `Abnormal`, and `General` KBs (with `General KB` capturing shared normal/abnormal patterns and `STFE` preserving spatio-temporal structure). Instead, each KB collapsed to 1–2 active slots, `General KB` became an abnormal-only routing sink, and `STFE` collapsed intra-window time variation.
8. **What are the most likely causes of the observed behavior?**
   * *Measured:* (a) `w_spar > lambda_balance / 3` guarantees net collapse pressure in `trkb.py`; (b) `L_align` pulls all 16 normal window steps toward the nearest Normal slot without any temporal-variation preservation term, while `L_cls` pushes all 16 steps of an EAS window away from normal, incentivizing `STFE` to smooth over `l = 0..15`.
   * *Hypothesis:* `L_contrast` only contrasts `Normal` vs `Abnormal` slots (excluding `General KB`), leaving `General KB` free to become a single isolated vector (`#85`, `cos = -0.80` to Normal `#171`) that `AdaptiveFusion` exploits for `L_cls`.
9. **Which problems require code-level investigation before another experiment?**
   * Balance vs. sparsity weighting in [`trkb.py`](file:///c:/Users/HP/dmassignment/trkb.py#L316-L371) (so `H_marg` penalty cannot be overwhelmed by `L_spar`, e.g., per-KB balance weight `> w_spar` or hinge/target marginal entropy).
   * `General KB` exclusion from `L_contrast` / `L_align` and the `AdaptiveFusion` abnormal-sink routing behavior.
   * `STFE` intra-window temporal smoothing (`intra_win_var -> 0.0004`) and window-level vs. step-level EAS loss supervision.

---

## 7. Generated Artifacts (`reports/eastkb_ep100_diagnostic/`)

* [diagnostic_report.md](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/diagnostic_report.md)
* [diagnostic_metrics.json](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/diagnostic_metrics.json)
* [kb_prototype_cosine_heatmaps.png](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/kb_prototype_cosine_heatmaps.png)
* [kb_attention_and_slot_usage.png](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/kb_attention_and_slot_usage.png)
* [classifier_probabilities_ep40_vs_ep100.png](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/classifier_probabilities_ep40_vs_ep100.png)
* [fusion_gate_distributions.png](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/fusion_gate_distributions.png)
* [stfe_representation_analysis.png](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/stfe_representation_analysis.png)
* [ep40_vs_ep100_summary_and_gradients.png](file:///c:/Users/HP/dmassignment/reports/eastkb_ep100_diagnostic/ep40_vs_ep100_summary_and_gradients.png)

