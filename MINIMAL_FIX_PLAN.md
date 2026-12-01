# EASTKB Minimal Fix Plan (Pre-Implementation Review)

**Objective:** Resolve the four verified root causes identified in [`ANOMALY_DIAGNOSIS.md`](file:///c:/Users/shram/Downloads/eastkb_project/ANOMALY_DIAGNOSIS.md) while preserving the EASTKB `EAS -> STFE -> TrKB -> Anomaly Score` architecture, existing dashboard, and saved checkpoints.  
**Execution Context:** Prepared for the 12-hour SMD `machine-1-1` training budget.  
**Status:** Design specification only — **no source code or checkpoints have been modified yet**.

---

## Summary Matrix: Paper Specifications vs. Engineering Modifications

| Root Cause | Target File & Functions | Paper-Supported Baseline | Proposed Minimal Engineering Modification |
| :--- | :--- | :--- | :--- |
| **1. Static-KB `L_cls` Shortcut** | [`trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py): `forward_branch`, `compute_total_loss` | Eq. 23–26: branch routing through `Pi^nor`/`Pi^abn` + `Pi^gen`, gated fusion, binary cross-entropy `L_cls` | Add symmetric **cross-query classification** (`(z_normal, Pi^abn) -> 0` and `(z_abnormal, Pi^nor) -> 1`) alongside matched-branch classification so `L_cls` cannot drop via static KB mean separation alone. |
| **2. `STFE` & `General KB` Collapse** | [`trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py): `read_knowledge`, `AdditiveSimilarity.forward`, `compute_total_loss` | Eq. 17–19 (`L_spar`, Bahdanau `tanh` in `sim`), `STFE` dual-path Transformer (`stfe.py` preserved intact) | (a) Add **batch marginal slot-usage entropy regularization** (`-H(mean_theta)`) to prevent single-slot collapse on `General KB` (and mode collapse on `Normal`/`Abnormal` KBs); (b) L2-normalize query `z` and keys `pi` before `AdditiveSimilarity` so `Wq z` and `Wk pi` stay balanced in `O(1)` range. |
| **3. Training vs. Euclidean Scoring & Norm Mismatch** | [`trkb.py`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py): `read_knowledge`, `compute_total_loss`, `anomaly_score` | Eq. 16 (`Z_hat = Theta @ Pi`), Eq. 27 (4-term objective), Eq. 28 (`Score = min_s ||z_t - pi_s^nor||_2`) | L2-normalize `z` and `memory` slots at the `TrKB` boundary (eliminating `10.46` vs `1.21` norm gap) and add a **prototype reconstruction / alignment term** `||z_norm_unit - normalize(z_hat_nor)||_2^2` (plus abnormal counterpart) bridging Eq. 27 with Eq. 28 Euclidean scoring. |
| **4. Positional-Encoding Phase & Boundary Artifacts** | [`eastkb_system.py`](file:///c:/Users/shram/Downloads/eastkb_project/eastkb_system.py): `_calibrate_score_statistics`, `compute_window_scores`, `score_series` | Eq. 29: validation-only z-score normalization `(Score - mu_val) / sigma_val`, overlap averaging | Calibrate per-intra-window-step baseline `mu_val_step[l]` (`l = 0..15`) on **validation data only**, subtract `mu_val_step` before overlap averaging, then compute `(mu_val, sigma_val)` on the detrended validation series. |

---

## Detailed Design by Root Cause

### Fix 1: Eliminate Static-KB Classification Shortcut in $\mathcal{L}_{\text{cls}}$

#### Exact Source Functions
- `TripletKnowledgeBase.forward_branch` ([`trkb.py:150-178`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L150-L178))
- `TripletKnowledgeBase.compute_total_loss` ([`trkb.py:239-281`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L239-L281))

#### Current Flaw
In `compute_total_loss`:
```python
la, za_fused, ha, _ = self.forward_branch(z_normal, self.normal)      # label = 0
le, ze_fused, he, _ = self.forward_branch(z_abnormal, self.abnormal)  # label = 1
```
When attention over `Pi^nor` and `Pi^abn` is nearly uniform ($\theta \approx 1/300$), `z_spec` reduces to $\operatorname{mean}(\Pi^{nor})$ vs. $\operatorname{mean}(\Pi^{abn})$ independent of `z`. The linear classifier trivially separates the two static KB averages (`-0.808` vs. `+0.808`), driving `L_cls` from `0.690 -> 0.375` with zero input discrimination.

#### Mathematical Change
Keep `forward_branch` (Eqs. 16, 17, 23–26) unchanged, and in `compute_total_loss` also evaluate **cross-queried branches**:
$$\ell_{a,\text{nor}} = \text{branch}(Z_{\text{normal}}, \Pi^{nor}) \;\; (y=0), \qquad \ell_{e,\text{nor}} = \text{branch}(Z_{\text{abnormal}}, \Pi^{nor}) \;\; (y=1)$$
$$\ell_{e,\text{abn}} = \text{branch}(Z_{\text{abnormal}}, \Pi^{abn}) \;\; (y=1), \qquad \ell_{a,\text{abn}} = \text{branch}(Z_{\text{normal}}, \Pi^{abn}) \;\; (y=0)$$
$$\mathcal{L}_{\text{cls}} = \frac{1}{2}\text{BCE}\big([\ell_{a,\text{nor}}, \ell_{e,\text{abn}}], [0, 1]\big) + \frac{1}{2}\text{BCE}\big([\ell_{e,\text{nor}}, \ell_{a,\text{abn}}], [1, 0]\big)$$
(while **only** applying sparsity $\mathcal{L}_{\text{spar}}$ to the matched branches `(z_normal, Pi^nor)` and `(z_abnormal, Pi^abn)`, so normal samples are not forced into sparse `Abnormal KB` matches or vice versa).

**Why the shortcut becomes impossible:** If attention $\theta$ is input-invariant, then $\ell_{a,\text{nor}} \equiv \ell_{e,\text{nor}}$ and $\ell_{a,\text{abn}} \equiv \ell_{e,\text{abn}}$, locking cross-query BCE at $\ge \ln(2) \approx 0.6931$. To reduce $\mathcal{L}_{\text{cls}}$, `STFE(x)` and `AdditiveSimilarity(z, Pi)` **must** produce distinct slot weights and fused representations for normal vs. abnormal inputs.

#### Paper vs. Engineering Distinction
- **Paper-supported:** Matched-branch routing (Section 3.4.3, Eqs. 23–26) and BCE loss $\mathcal{L}_{\text{cls}}$.
- **Engineering modification:** Symmetric cross-query classification term in `compute_total_loss` (note: adds 2 extra forward reads through `TrKB` per training step, negligible vs. `STFE` + `contrastive_loss`).

#### Potential Side Effects & Tests
- *Side effect:* Slightly higher initial `L_cls` and slightly more compute per batch (`+2` `read_knowledge` calls inside `TrKB`, `< 5%` overhead). If `z_normal` and `z_abnormal` initially produce similar $\Theta$, cross-query gradients strongly push `Wq` and `STFE` rather than `Pi^nor`/`Pi^abn` bias.
- *Tests:* Assert that passing identical `z` into `(z, Pi^nor)` vs `(z, Pi^abn)` cannot reduce the combined `L_cls` below $\ln 2$ unless `z_normal != z_abnormal`, and verify `loss_dict["l_cls"]` drops on synthetic separable `(z_normal, z_abnormal)` ONLY when `z_normal` and `z_abnormal` actually differ.

---

### Fix 2: Stop `STFE` Representation Collapse & `General KB` Single-Slot Collapse

#### Exact Source Functions
- `AdditiveSimilarity.forward` ([`trkb.py:52-69`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L52-L69))
- `TripletKnowledgeBase.read_knowledge` ([`trkb.py:124-148`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L124-L148))
- `TripletKnowledgeBase.compute_total_loss` ([`trkb.py:239-281`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L239-L281))
- (`STFE` architecture in [`stfe.py`](file:///c:/Users/shram/Downloads/eastkb_project/stfe.py) is preserved **unmodified**; collapse is resolved at the training objective and `TrKB` interface.)

#### Current Flaw
1. `General KB` is excluded from `L_contrast`, so `L_spar` drives `General KB` to put $\theta \approx 0.9995$ on 1 single slot ($h_{\text{gen}} = 0.0057$).
2. Because `||Wq * z||_2 = 12.02` overwhelms `||Wk * pi_nor||_2 = 0.76`, `AdditiveSimilarity` scores on `Normal KB` and `Abnormal KB` stay nearly flat across all 300 slots ($h_{\text{nor}} = h_{\text{abn}} = 5.7037 \approx \ln 300$).
3. Without sample-level reconstruction/contrast pressure on `Z`, `STFE` minimized `L_spar` perturbation by shrinking sample-to-sample variance `23.7×` (`0.1877 -> 0.0079`).

#### Mathematical Change
1. **Balanced Input Scaling in `AdditiveSimilarity` / `read_knowledge`:**
   Normalize queries and memory slots onto the unit sphere before computing similarity (and optionally scale pre-`tanh` / logit temperature):
   $$\hat{z} = \frac{z}{\|z\|_2 + \epsilon}, \qquad \hat{\pi} = \frac{\pi}{\|\pi\|_2 + \epsilon}$$
   $$\text{add}(z_l, \pi_s) = v^T \tanh(W_q \hat{z}_l + W_k \hat{\pi}_s)$$
   This ensures $\|W_q \hat{z}_l\|_2$ and $\|W_k \hat{\pi}_s\|_2$ operate on the exact same $O(1)$ scale, preventing `z` norm dominance or `tanh` saturation.
2. **Batch Marginal Slot-Usage Balance Regularization (`L_balance`) inside Sparsity/Usage Control:**
   While per-token entropy $H(\theta_{b,l})$ (Eq. 19) encourages each token to select few slots, a **batch-marginal usage distribution** $\bar{\theta}_s = \frac{1}{B L} \sum_{b,l} \theta_{b,l,s}$ measures global slot utilization across the batch:
   $$\mathcal{L}_{\text{balance}} = \sum_{s=1}^{S} \bar{\theta}_s \log \bar{\theta}_s = -H(\bar{\theta})$$
   Adding a mild weight (e.g. `0.5 * (L_spar + lambda_bal * L_balance)` with `lambda_bal = 0.5`, or applied to `General`, `Normal`, and `Abnormal` reads) penalizes single-slot collapse (`General KB` putting 99.95% mass on 1 slot yields $H(\bar{\theta}) \approx 0 \implies$ huge penalty), forcing diverse slots across different samples and timesteps to remain active!
3. **Sample Variance / Reconstruction Preservation (`STFE`):**
   Combined with Fix 1 (cross-query `L_cls`) and Fix 3 (unit-normalized L2 reconstruction/alignment loss), `STFE` receives direct sample-dependent gradients (`Z` cannot collapse to a constant positional template without failing both reconstruction and cross-query classification).

#### Paper vs. Engineering Distinction
- **Paper-supported:** Eq. 17–19 (`read_knowledge` softmax + token entropy), Bahdanau `tanh` in Eq. 18 (documented in `MATHEMATICAL_DECISIONS.md`), `STFE` dual-path encoder architecture.
- **Engineering modification:** Unit-norm scaling of `z` and `pi` entering `AdditiveSimilarity` and batch-marginal entropy regularizer `-H(bar_theta)` to prevent single-slot prototype collapse in `General KB` (and mode collapse across all KBs).

#### Potential Side Effects & Tests
- *Side effect:* If `lambda_bal` is too large (`>= 1.0`), per-token attention could stay slightly too uniform (`theta -> 1/300`); keeping `lambda_bal` moderate (`0.25–0.5`, bounded so `H(theta) - 0.5 * H(bar_theta)` is minimized) allows sharp per-token sparsity ($H(\theta) \to 0$) while ensuring **different** tokens use **different** slots ($H(\bar{\theta}) \to \ln S$).
- *Tests:* Verify on a small multi-batch synthetic / SMD subset over ~20 optimization steps that: (a) `General KB` does not collapse to `< 5` unique top-1 slots, (b) `Normal KB` entropy drops below $\ln S$ while maintaining high marginal entropy $H(\bar{\theta}) > 0.5 \ln S$, and (c) `STFE` `Z_sample_std` does not collapse near zero.

---

### Fix 3: Bridge Euclidean Scoring vs. Additive-Similarity Training & Eliminate Norm Mismatch

#### Exact Source Functions
- `TripletKnowledgeBase.__init__` ([`trkb.py:104-122`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L104-L122))
- `TripletKnowledgeBase.read_knowledge` ([`trkb.py:124-148`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L124-L148))
- `TripletKnowledgeBase.compute_total_loss` ([`trkb.py:239-281`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L239-L281))
- `TripletKnowledgeBase.anomaly_score` ([`trkb.py:283-300`](file:///c:/Users/shram/Downloads/eastkb_project/trkb.py#L283-L300))

#### Current Flaw
`STFE` outputs `Z` have L2 norm `10.46 ± 1.77`, while `Normal KB` slots (`randn * 0.1`) have L2 norm `1.21 ± 0.08`. Meanwhile, Eq. 27 contains no Euclidean distance or reconstruction loss aligning `Z_normal` with `Pi^nor`. Consequently, Eq. 28 `min_s ||z_t - pi_s^nor||_2` measures radial norm offset (`~10.27`) rather than semantic distance to normal patterns.

#### Mathematical Change
1. **Unit-Hypersphere Normalization for Memory Alignment & Euclidean Scoring:**
   In `read_knowledge` and `anomaly_score`, normalize both `z` and `memory` along `dim=-1`:
   $$\tilde{z}_t = \frac{z_t}{\|z_t\|_2 + \epsilon}, \qquad \tilde{\pi}_s = \frac{\pi_s}{\|\pi_s\|_2 + \epsilon}$$
   $$\text{Score}(z_t) = \min_{s=1..S} \| \tilde{z}_t - \tilde{\pi}_s^{nor} \|_2 \in [0, 2]$$
   This eliminates the `10.46` vs `1.21` radial norm mismatch by construction while remaining exact Euclidean distance (strictly non-negative, compatible with `test_anomaly_score_calculation`).
2. **Prototype Reconstruction & Euclidean Alignment Loss ($\mathcal{L}_{\text{align}}$) in `compute_total_loss`:**
   Add an alignment/reconstruction term tying `Z_normal` to `Pi^nor` and `Z_abnormal` to `Pi^abn` in Euclidean space (and pulling `STFE(x_normal)` toward its nearest normal slot $\tilde{\pi}_s^{nor}$):
   $$\mathcal{L}_{\text{recon}} = \frac{1}{BL}\sum_{b,l} \| \tilde{z}_{b,l}^{\text{nor}} - \hat{z}_{b,l}^{\text{nor}} \|_2^2 + \frac{1}{BL}\sum_{b,l} \| \tilde{z}_{b,l}^{\text{abn}} - \hat{z}_{b,l}^{\text{abn}} \|_2^2$$
   $$\mathcal{L}_{\text{pull}} = \frac{1}{BL}\sum_{b,l} \min_{s} \| \tilde{z}_{b,l}^{\text{nor}} - \tilde{\pi}_s^{nor} \|_2^2$$
   where $\hat{z}^{\text{nor}} = \theta^{\text{nor}} \tilde{\Pi}^{nor}$ (Eq. 16 on normalized prototypes).
   *(With moderate weight $\lambda_{\text{align}} = 1.0$, added alongside the 4 existing terms in `total_loss`, keeping the 4-term `loss_dict` keys intact and adding `"l_align"` cleanly — note: check `test_four_term_loss_objective_weights` in [`test_eastkb_system.py:66-85`](file:///c:/Users/shram/Downloads/eastkb_project/test_eastkb_system.py#L66-L85), which asserts exact equality against the 4 `lambdas`! Let's handle that explicitly below!)*

#### Critical Compatibility Note on Existing Unit Test `test_four_term_loss_objective_weights`
Look at [`test_eastkb_system.py:83-84`](file:///c:/Users/shram/Downloads/eastkb_project/test_eastkb_system.py#L83-L84):
```python
expected = 0.5 * d["l_spar"] + 1.0 * d["l_contrast"] + 0.5 * d["l_diversity"] + 1.0 * d["l_cls"]
assert abs(loss.item() - expected) < 1e-4
```
- **Engineering safeguard:** Add `lambda_align: float = 0.0` (default `0.0` in `TrKBConfig` so existing unit tests testing the strict 4-term sum pass unchanged unless enabled, and set `lambda_align: float = 1.0` in `EASTKBSystemConfig` / `train_smd.py` for training, OR update `test_four_term_loss_objective_weights` with an explicit `lambda_align=0.0` config + a new test for `lambda_align > 0`!). Even cleaner: default `lambda_align: float = 0.0` in `TrKBConfig` preserves strict backward compatibility for `test_trkb.py` & `test_eastkb_system.py`, while `EASTKBSystemConfig` / `train_smd.py` enables `lambda_align = 1.0` (and `test_eastkb_system.py` adds a dedicated test verifying the alignment term!).

#### Paper vs. Engineering Distinction
- **Paper-supported:** Eq. 16 ($\hat{Z} = \Theta \Pi$), Eq. 27 (4-term objective), Eq. 28 ($\min_s \|z_t - \pi_s^{nor}\|_2$).
- **Engineering modification:** Unit-hypersphere normalization of `z` and `memory` + explicit $\mathcal{L}_{\text{recon}} + \mathcal{L}_{\text{pull}}$ Euclidean alignment loss (with configurable `lambda_align`) so Eq. 28 Euclidean distance matches the training manifold.

#### Potential Side Effects & Tests
- *Side effect:* With unit normalization, raw scores lie in $[0, 2]$ instead of $[8, 15]$. Existing `score_series` z-score normalization `(s - mu_val) / sigma_val` adapts automatically via validation calibration.
- *Tests:* Verify `anomaly_score(z)` is invariant to scaling `z -> 10 * z` (proving LayerNorm norm mismatch is eliminated), verify `l_align` decreases when `Pi^nor` updates toward `z_normal`, and verify `test_four_term_loss_objective_weights` continues passing cleanly.

---

### Fix 4: Remove Positional Encoding Phase Variation & Boundary Artifacts in Score Calibration

#### Exact Source Functions
- `EASTKBTrainer._calibrate_score_statistics` ([`eastkb_system.py:330-336`](file:///c:/Users/shram/Downloads/eastkb_project/eastkb_system.py#L330-L336))
- `EASTKBTrainer.compute_window_scores` ([`eastkb_system.py:337-363`](file:///c:/Users/shram/Downloads/eastkb_project/eastkb_system.py#L337-L363))
- `EASTKBTrainer.score_series` ([`eastkb_system.py:364-369`](file:///c:/Users/shram/Downloads/eastkb_project/eastkb_system.py#L364-L369))

#### Current Flaw
`compute_window_scores` averages raw step scores $s_{w, l}$ across overlapping windows (`stride = 4, window = 16`). Because `STFE` outputs carry strong intra-window positional encoding bias ($s_{w, l}$ depends on $l \in \{0,\dots,15\}$), interior points oscillate across 4 modulo phases (`std = 0.4329`) while boundary timestamps (`t < 12` or `t >= T - 15`) receive incomplete phase averages and spike to `8.99σ` / `9.20σ`, yielding 100% boundary false positives.

#### Mathematical Change (Validation-Only, Zero Test-Label Usage)
Add a calibration step computing **per-position validation mean** $\mu_{\text{val}, l}$ across `ds.val_windows` (`W_va` normal validation windows):
1. During `_calibrate_score_statistics(dataset)`:
   Compute raw per-window-step scores $S^{\text{val}} \in \mathbb{R}^{W_{\text{va}} \times L}$ (`model.score_batch`), and store:
   $$\mu_{\text{val}, l} = \frac{1}{W_{\text{va}}} \sum_{w=1}^{W_{\text{va}}} S^{\text{val}}_{w, l} \quad \forall l \in \{0, \dots, L-1\}$$
   *(stored in `self.step_score_mean: Optional[np.ndarray]`, saved inside checkpoints).*
2. Inside `compute_window_scores(..., apply_step_detrend: bool = True)`:
   For every window $w$ and step $l$, subtract the validation position baseline before overlap averaging:
   $$\hat{s}_{w, l} = s_{w, l} - \mu_{\text{val}, l}$$
   Then average $\hat{s}_{w, l}$ over overlapping timestamps $t$ to produce `point_scores`.
3. Finally, in `_calibrate_score_statistics` and `score_series`:
   Compute `self.score_mean = float(detrended_val_point_scores.mean())` and `self.score_std = float(detrended_val_point_scores.std()) + 1e-8`, and standardize via `(point_scores - self.score_mean) / self.score_std` (Eq. 29).

**Why this works cleanly:**
- Any constant positional-encoding offset at step $l$ (`step 0 = 13.15` vs `step 1 = 8.80`) cancels **before** overlap averaging, so neither boundary timestamps (`count = 1..3`) nor interior `t % 4` phases exhibit sawtooth spikes!
- Uses **strictly `ds.val_windows` only** (zero test data, zero labels).
- Backward compatible: if loading a legacy checkpoint without `step_score_mean`, `self.step_score_mean` stays `None` and `compute_window_scores` falls back to raw overlap averaging without breaking existing dashboard compatibility for legacy checkpoints.

#### Paper vs. Engineering Distinction
- **Paper-supported:** Eq. 29 z-score normalization using validation statistics $(\mu_{\text{val}}, \sigma_{\text{val}})$ and overlap projection from sliding windows back to timestamps.
- **Engineering modification:** Per-intra-window-step baseline subtraction $\mu_{\text{val}, l}$ calibrated on validation windows before overlap averaging.

#### Potential Side Effects & Tests
- *Side effect:* If an anomaly occurs across the entire window, subtracting the *normal validation* per-step baseline $\mu_{\text{val}, l}$ preserves the excess anomaly distance `(s_anom(l) - mu_val(l))` identically while removing the positional bias! Note that `val_scores` mean becomes ~`0.0` and `sigma_val` reflects genuine sample-level variation instead of positional sawtooth.
- *Tests:* Construct a synthetic positional bias `score[w, l] = bias[l] + noise` on validation/test windows; assert that after `_calibrate_score_statistics`, boundary timestamps (`t = 0, T-1`) do NOT spike above `3σ` and that injecting a `+delta` anomaly at any position (boundary or interior) yields elevated positive z-score.

---

## Pre-Training Verification & 12-Hour SMD Execution Plan (After User Approval)

Once this plan is reviewed and approved:
1. Apply the minimal edits to `trkb.py`, `eastkb_system.py`, `train_smd.py` (config flags only, keeping defaults backward-compatible), and `test_eastkb_system.py` / `test_trkb.py`.
2. **Preserve existing files untouched:**
   - Do **not** overwrite [`checkpoints/eastkb_best_machine-1-1.pt`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_best_machine-1-1.pt) or [`checkpoints/eastkb_smd_machine-1-1/`](file:///c:/Users/shram/Downloads/eastkb_project/checkpoints/eastkb_smd_machine-1-1).
   - Store the new training run in a fresh checkpoint directory (e.g., `checkpoints/eastkb_smd_machine-1-1_v2/`), and keep the dashboard `app.py` / `dashboard_service.py` working seamlessly (optionally adding the new v2 checkpoint path alongside existing checkpoints once trained).
3. Run fast unit tests + a **5-epoch synthetic/SMD diagnostic check** verifying before launching the long run:
   - `Z_sample_std` remains healthy (no STFE collapse),
   - `General KB`, `Normal KB`, and `Abnormal KB` entropies are non-collapsed and non-uniform,
   - Cross-query `L_cls` drops genuinely (meaning `STFE` separates normal vs EAS abnormal),
   - `L_align` decreases and boundary spikes disappear (`max(val_norm_scores)` bounded, no boundary FP spikes).
4. Execute full SMD `machine-1-1` training with `epochs = 100`, `early_stopping = False` (no premature patience stop; save best checkpoint separately on every improvement while continuing to 100 epochs unless numerical instability or `STOP` flag occurs), `batch_size = 128`, `lr = 1e-4`, `slots = 300`, per-epoch checkpointing & `STOP` flag monitoring within the 12-hour budget (at ~3.5–4 min/epoch, 100 epochs takes ~6–6.5 hours, leaving comfortable margin inside 12 hours).
5. Evaluate strictly once after training without using test labels for threshold tuning.

---

## Final Approved Refinements

1. **Cross-Query Classification (`trkb.py`, `test_eastkb_system.py`):** Preserve symmetric cross-query BCE; verify with a dedicated test that `L_cls` gradients reach `STFE` parameters and that identical `(z_normal == z_abnormal)` inputs cannot achieve low `L_cls` via static KB identity.
2. **Slot Balancing (`trkb.py`):** Track per-token attention entropy (`l_spar`, `h_tok_*`) and batch-marginal slot-usage entropy (`h_marg_*`, `l_balance = -mean(h_marg)`) separately so per-token attention stays sparse while single-slot collapse is prevented without forcing uniform per-token attention or hardcoding arbitrary entropy thresholds.
3. **Consistent Normalization & Alignment (`trkb.py`):** Apply the exact same unit-hypersphere normalization (`F.normalize(..., dim=-1, eps=1e-8)`) across `AdditiveSimilarity` (both matrix and pairwise self-augment views), `read_knowledge`, `l_align` (`0.5 * l_recon + l_pull`), and `anomaly_score`. Verify scale invariance (`z -> 10 * z`) and finite gradients via unit tests.
4. **Validation-Only Positional Calibration (`eastkb_system.py`):** Calibrate `step_score_mean` (shape `(L,)`) on validation windows only, persist it in checkpoints, and support legacy checkpoints lacking `step_score_mean` (`None` fallback). Verify boundary and interior positional-bias removal and anomaly sensitivity across positions using synthetic tests before claiming boundary artifacts are resolved.
5. **Training Policy (`eastkb_system.py`, `train_smd.py`):** Keep all existing checkpoints intact, target `checkpoints/eastkb_smd_machine-1-1_v2` for new full training, default `early_stopping=False` so 100-epoch runs are not halted early by `patience` while still guarding against non-finite (`NaN`/`Inf`) instability, and preserve configurable `--batch-size` (`128`) and `--lr` (`1e-4`).

