# EASTKB Forensic Investigation & Final Closure: Epoch 40 vs. Epoch 100 Three-Issue Audit

**Audit Type:** Strictly Read-Only Code, Checkpoint, Gradient & Closure Verification  
**Project Directory:** `C:\Users\HP\dmassignment`  
**Checkpoints Audited:**
- Epoch 40: [`checkpoints/eastkb_smd_machine-1-1_ep40/eastkb_best_machine-1-1.pt`](file:///c:/Users/HP/dmassignment/checkpoints/eastkb_smd_machine-1-1_ep40/eastkb_best_machine-1-1.pt)
- Epoch 100: [`checkpoints/eastkb_smd_machine-1-1_ep100/eastkb_best_machine-1-1.pt`](file:///c:/Users/HP/dmassignment/checkpoints/eastkb_smd_machine-1-1_ep100/eastkb_best_machine-1-1.pt)

**Data Scope:** SMD `machine-1-1` **validation split only** (`ds.val_windows`, shape `(1421, 16, 38)`, `22,736` tokens; `ds.train_windows` used solely as EAS donor pool with `seed=42`, matching `EASTKBTrainer._eval_epoch`). **Zero test data and zero test labels were accessed during this audit or final verification.**

*(Evidence labels used throughout: **Direct observation**, **Mathematical deduction**, **Hypothesis**, **Recommendation**.)*

---

## 1. Executive Summary

This forensic audit verifies the code, checkpoint weights, activations, and autograd gradients behind three coupled failure modes observed at Epoch 100:

1. **TrKB Sparsity vs. Balance Loss (`trkb.py`):**
   - **Mathematical deduction:** Per-token entropy $H_{\text{tok}}$ and batch-marginal slot-usage entropy $H_{\text{marg}}$ are **distinct, non-interchangeable functionals**, so their coefficients (`+0.25` vs `-0.1667` for Normal/Abnormal; `+0.50` vs `-0.1667` for General) cannot be merged into a single global entropy coefficient. In fact, the **global minimum** of `0.5 * L_spar + 0.5 * L_balance` occurs when tokens are sharp *and* diverse ($H_{\text{tok}} = 0, H_{\text{marg}} = \ln 300 \Rightarrow -0.9506$ per KB), **not** at single-slot collapse ($0.0$).
   - **Mathematical deduction & Direct observation:** However, along the **shared-distribution manifold** ($\theta_{b,l} \approx \bar{\theta}$, where Jensen's inequality $H_{\text{tok}} \le H_{\text{marg}}$ nears equality), `0.5 * L_spar + 0.5 * L_balance` reduces locally to `+0.0833 H(θ̄)` (Normal/Abnormal) and `+0.3333 H(θ̄)` (General), making single-slot collapse a **local attracting basin**. `torch.autograd.grad()` confirms $\cos(\nabla L_{\text{spar}}, \nabla L_{\text{balance}}) = -0.9993\text{ to }-1.0000$, with $\|\nabla(0.5 L_{\text{spar}})\|_2$ **`1.50×`** larger than $\|\nabla(0.5 L_{\text{balance}})\|_2$ on Normal/Abnormal KBs and **`2.90–2.92×`** larger on General KB.

2. **AdaptiveFusion Abnormal Routing (`trkb.py`):**
   - **Direct observation:** By Epoch 100, `AdaptiveFusion.gate` is saturated (`max(γ, β) > 0.95`) on `100.0%` of validation tokens: normal queries (`Z_val`) route to Specific KB (`γ = 0.9946` matched, `0.9750` cross), whereas EAS-abnormal queries (`Z_eas`) route almost entirely to **General KB slot `#85`** (`β = 0.9952` matched, `0.9570` cross).
   - **Direct observation (Causal forward-pass proof):** General KB output `z_gen` is constant across normal and EAS-abnormal inputs (`max |z_gen_val - z_gen_abn| = 1.49e-8`). Therefore, **`100%` of the gate's logit margin shift (`-8.455` on Normal KB, `-9.158` on Abnormal KB) comes causally from `W[:, :128] @ z_spec`**, while `z_gen` contributes `-9e-9`.
   - **Direct observation (Inference path):** `AdaptiveFusion` is **bypassed** in `TripletKnowledgeBase.anomaly_score()` and `CompleteEASTKB.score_batch()`.

3. **STFE Temporal Representation Collapse (`stfe.py`):**
   - **Direct observation:** Between Epoch 40 and Epoch 100, final `Z` intra-window temporal variance fell **`1,102×`** (`0.437414 → 0.000397`), adjacent-step cosine similarity rose to **`0.999945`**, and step 0-vs-15 cosine similarity rose to **`0.999947`**.
   - **Direct observation:** Temporal smoothing enters in both temporal self-attention blocks (`attn_out` norm grew `3–12×` with near-uniform `~1/16` attention), while `ts_encoder.spatial_layers` outputs a nearly sample-invariant positional pattern (`inter_win_var = 4.38e-5`). Then **`stfe.fusion` (`nn.Linear(128, 128)`) attenuates the TS pathway's output norm by `97.4%`** (`5.67 → 0.1481`, contributing `0.54%` of `ST`'s `27.4423` norm and `0.31%` of its `29.7301` normal-vs-EAS separation)—a severe suppression rather than complete mathematical disablement (`0.1481 > 0`).

```mermaid
flowchart LR
    A["TrKB: H_tok <= H_marg; near theta_bl = theta_bar, ||grad(L_spar)|| is 1.5x-2.9x > ||grad(L_bal)||"] --> B["All 3 KBs fall into single-slot local minimum (Gen #85 = 100%)"]
    C["STFE: Temporal Self-Attn smooths X_ST; fusion attenuates X_TS to 0.54% of X_ST norm"] --> D["Z loses intra-window variation (adj cos = 0.999945)"]
    B --> E["Gate uses z_spec shift against constant Gen #85 (beta=0.995 on EAS)"]
    D --> E
    E --> F["L_cls drops 0.693 -> 0.012 across all 4 branches"]
```

---

## 2. Exact Loss Equations and Entropy Mathematics Verification

### 2.1 Code Implementation (`trkb.py`)

In [`TripletKnowledgeBase.read_knowledge`](file:///c:/Users/HP/dmassignment/trkb.py#L168-L194) and [`TripletKnowledgeBase._marginal_usage_entropy`](file:///c:/Users/HP/dmassignment/trkb.py#L162-L166):

```python
# trkb.py:163-166
theta_bar = theta.mean(dim=(0, 1))                          # (S,)
h_marg = -(theta_bar * torch.log(theta_bar + 1e-12)).sum()  # scalar in [0, ln S]

# trkb.py:185-193
scores = self.sim(z_in, mem_in)                             # (B, L, S)
theta = torch.softmax(scores, dim=-1)                       # (B, L, S)
z_hat = theta @ mem_in                                      # (B, L, C)
entropy = -(theta * torch.log(theta + 1e-12)).sum(dim=-1).mean()  # H_tok
```

In [`TripletKnowledgeBase.compute_total_loss`](file:///c:/Users/HP/dmassignment/trkb.py#L308-L371):

```python
# trkb.py:316-322
l_spar = ((ha_spec + ha_gen) + (he_spec + he_gen)) / 2.0

h_marg_nor = self._marginal_usage_entropy(th_a_nor)
h_marg_abn = self._marginal_usage_entropy(th_e_abn)
h_marg_gen = self._marginal_usage_entropy(0.5 * (th_a_gen + th_e_gen))
l_balance = -(h_marg_nor + h_marg_abn + h_marg_gen) / 3.0

# trkb.py:363-371
w_spar, w_cont, w_div, w_cls = self.cfg.lambdas
total_loss = (
    w_spar * l_spar
    + w_cont * l_contrast
    + w_div * l_diversity
    + w_cls * l_cls
    + self.cfg.lambda_balance * l_balance
    + self.cfg.lambda_align * l_align
)
```

### 2.2 Exact Averaging Factors & Distinction Between $H_{\text{tok}}$ and $H_{\text{marg}}$

**Mathematical deduction:** From `lambdas = (0.5, 1.0, 0.5, 1.0)` and `lambda_balance = 0.5` (`S = 300`, $\ln 300 \approx 5.70378$):

1. **Exact expansion of `w_spar * l_spar`:**
   $$0.5\,\mathcal{L}_{\text{spar}} = \underbrace{0.25\,H_{\text{tok}}(\Theta^{\text{nor}}_a)}_{\text{Normal (0.5 / 2)}} + \underbrace{0.25\,H_{\text{tok}}(\Theta^{\text{abn}}_e)}_{\text{Abnormal (0.5 / 2)}} + \underbrace{0.25\,H_{\text{tok}}(\Theta^{\text{gen}}_a) + 0.25\,H_{\text{tok}}(\Theta^{\text{gen}}_e)}_{\text{General total weight } 0.50 \text{ on mean } \frac{1}{2}(h_{a,\text{gen}}+h_{e,\text{gen}})}$$
2. **Exact expansion of `lambda_balance * l_balance`:**
   $$0.5\,\mathcal{L}_{\text{balance}} = -\frac{1}{6}\,H_{\text{marg}}(\Theta^{\text{nor}}_a) - \frac{1}{6}\,H_{\text{marg}}(\Theta^{\text{abn}}_e) - \frac{1}{6}\,H_{\text{marg}}\!\left(\frac{\Theta^{\text{gen}}_a + \Theta^{\text{gen}}_e}{2}\right)$$
   where $-\frac{1}{6} \approx -0.1667$ for each of the three KBs.

| Knowledge Base | $H_{\text{tok}}$ Term & Exact Weight | $H_{\text{marg}}$ Term & Exact Weight | Interchangeable? | Restricted Value when $\theta_{b,l} = \bar{\theta}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Normal KB** ($\Pi^{\text{nor}}$) | $+0.25\,H_{\text{tok}}(\Theta^{\text{nor}}_a)$ | $-0.1667\,H_{\text{marg}}(\Theta^{\text{nor}}_a)$ | **No** | $+0.0833\,H(\bar{\theta})$ |
| **Abnormal KB** ($\Pi^{\text{abn}}$) | $+0.25\,H_{\text{tok}}(\Theta^{\text{abn}}_e)$ | $-0.1667\,H_{\text{marg}}(\Theta^{\text{abn}}_e)$ | **No** | $+0.0833\,H(\bar{\theta})$ |
| **General KB** ($\Pi^{\text{gen}}$) | $+0.25\,H_{\text{tok}}(\Theta^{\text{gen}}_a) + 0.25\,H_{\text{tok}}(\Theta^{\text{gen}}_e)$ | $-0.1667\,H_{\text{marg}}\!\left(\frac{\Theta^{\text{gen}}_a + \Theta^{\text{gen}}_e}{2}\right)$ | **No** | $+0.3333\,H(\bar{\theta})$ |

### 2.3 Correct Implication of $H_{\text{tok}} \le H_{\text{marg}}$ (Jensen's Inequality)

**Mathematical deduction:**
1. Because Shannon entropy $H(p)$ is strictly concave on $\Delta^{S-1}$, Jensen's inequality gives:
   $$0 \le H_{\text{tok}}(\Theta) = \frac{1}{BL}\sum_{b,l} H(\theta_{b,l}) \le H\!\left(\frac{1}{BL}\sum_{b,l} \theta_{b,l}\right) = H_{\text{marg}}(\Theta) \le \ln S.$$
   For General KB, applying concavity twice ($\frac{1}{2}H_{\text{tok}}(\Theta^{\text{gen}}_a) + \frac{1}{2}H_{\text{tok}}(\Theta^{\text{gen}}_e) \le \frac{1}{2}H_{\text{marg}}(\Theta^{\text{gen}}_a) + \frac{1}{2}H_{\text{marg}}(\Theta^{\text{gen}}_e) \le H_{\text{marg}}(\frac{1}{2}(\Theta^{\text{gen}}_a + \Theta^{\text{gen}}_e))$) yields the same upper bound.
2. **Why coefficients cannot be combined globally:** $H_{\text{tok}}(\Theta)$ and $H_{\text{marg}}(\Theta)$ depend differently on cross-token diversity:
   - **Global minimum (diverse sparse regime):** If each token sharply selects a different slot ($H_{\text{tok}} \to 0$) while batch usage covers all 300 slots ($H_{\text{marg}} \to \ln 300 = 5.704$), the combined loss is **`-0.9506` per KB** (`-2.852` total), which is **strictly lower** than single-slot collapse (`0.0`). Thus, single-slot collapse is **NOT** the global minimum of the objective.
   - **Local collapse basin (uniform-across-tokens manifold):** Equality $H_{\text{tok}}(\Theta) = H_{\text{marg}}(\Theta)$ holds if and only if $\theta_{b,l} = \bar{\theta}$ for all $(b,l)$ (e.g., at initialization or when `STFE` outputs cluster tightly). Along that manifold, reducing $H(\bar{\theta})$ toward `0` lowers the combined loss monotonically (`+0.0833 * 5.704 -> 0` for Normal/Abnormal; `+0.3333 * 5.704 -> 0` for General). Thus, **single-slot collapse is a local attractor whenever tokens fail to differentiate across slots first**.

---

## 3. Actual Gradient Comparison (Read-Only `torch.autograd.grad`)

Evaluated on a fixed validation batch (`val_windows[:128]` and `eas.generate_batch(..., donor_pool=train_windows)` with `seed=42`). Zero parameter updates were performed.

### 3.1 Epoch 40 Gradient Norms ($\|\nabla_\theta \mathcal{L}\|_2$)

| Loss Component | Loss Value | `stfe` | `kb_normal` | `kb_abnormal` | `kb_general` | `sim` | `fusion` | `classifier` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L_spar (0.5x)` | `2.8665` | `0.05621` | `0.03535` | `0.03195` | `0.07360` | `0.05362` | `0.0` | `0.0` |
| `L_balance (0.5x)` | `-1.9057` | `0.01912` | `0.02357` | `0.02130` | `0.02524` | `0.01856` | `0.0` | `0.0` |
| **`L_spar + L_balance`** | `0.9608` | **`0.03710`** | **`0.01178`** | **`0.01065`** | **`0.04837`** | **`0.03515`** | `0.0` | `0.0` |
| ↳ `L_spar_nor` (`0.25*H_nor`) | `1.4246` | `0.00031` | `0.03535` | `0.0` | `0.0` | `0.00325` | `0.0` | `0.0` |
| ↳ `L_bal_nor` (`-1/6*Hm_nor`) | `-0.9497` | `0.00014` | `0.02357` | `0.0` | `0.0` | `0.00217` | `0.0` | `0.0` |
| ↳ `L_spar_abn` (`0.25*H_abn`) | `1.4255` | `0.00006` | `0.0` | `0.03195` | `0.0` | `0.00242` | `0.0` | `0.0` |
| ↳ `L_bal_abn` (`-1/6*Hm_abn`) | `-0.9504` | `0.00004` | `0.0` | `0.02130` | `0.0` | `0.00161` | `0.0` | `0.0` |
| ↳ `L_spar_gen` (`0.25*(Ha+He)`) | `0.0164` | `0.05618` | `0.0` | `0.0` | `0.07360` | `0.05329` | `0.0` | `0.0` |
| ↳ `L_bal_gen` (`-1/6*Hm_gen`) | `-0.0056` | `0.01915` | `0.0` | `0.0` | `0.02524` | `0.01823` | `0.0` | `0.0` |
| `L_contrast (1.0x)` | `2.8652` | `0.0` | `0.75868` | `0.78563` | `0.0` | `0.81783` | `0.0` | `0.0` |
| `L_diversity (0.5x)` | `-0.1623` | `0.0` | `0.00004` | `0.0` | `0.01386` | `0.00964` | `0.0` | `0.0` |
| `L_cls (1.0x)` | `0.6931` | `0.00067` | `0.00038` | `0.00025` | `0.00046` | `0.00036` | `0.00016` | `0.00085` |
| `L_align (1.0x)` | `0.2173` | `0.03776` | `0.08578` | `0.03155` | `0.0` | `0.01161` | `0.0` | `0.0` |
| **`TOTAL`** | `4.5741` | `0.00982` | `0.75111` | `0.78659` | `0.05013` | `0.84960` | `0.00016` | `0.00085` |

### 3.2 Epoch 100 Gradient Norms ($\|\nabla_\theta \mathcal{L}\|_2$)

| Loss Component | Loss Value | `stfe` | `kb_normal` | `kb_abnormal` | `kb_general` | `sim` | `fusion` | `classifier` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L_spar (0.5x)` | `0.2926` | `0.58936` | `4.18747` | `12.73085` | `2.54e-6` | `0.63707` | `0.0` | `0.0` |
| `L_balance (0.5x)` | `-0.1951` | `0.39342` | `2.79227` | `8.48954` | `8.78e-7` | `0.42484` | `0.0` | `0.0` |
| **`L_spar + L_balance`** | `0.0975` | **`0.19594`** | **`1.39520`** | **`4.24131`** | `1.67e-6` | **`0.21224`** | `0.0` | `0.0` |
| ↳ `L_spar_nor` (`0.25*H_nor`) | `0.0630` | `0.30837` | `4.18747` | `0.0` | `0.0` | `0.19294` | `0.0` | `0.0` |
| ↳ `L_bal_nor` (`-1/6*Hm_nor`) | `-0.0420` | `0.20576` | `2.79227` | `0.0` | `0.0` | `0.12866` | `0.0` | `0.0` |
| ↳ `L_spar_abn` (`0.25*H_abn`) | `0.2297` | `0.50471` | `0.0` | `12.73085` | `0.0` | `0.68868` | `0.0` | `0.0` |
| ↳ `L_bal_abn` (`-1/6*Hm_abn`) | `-0.1532` | `0.33696` | `0.0` | `8.48954` | `0.0` | `0.45925` | `0.0` | `0.0` |
| ↳ `L_spar_gen` (`0.25*(Ha+He)`) | `4.03e-7` | `4.76e-6` | `0.0` | `0.0` | `2.54e-6` | `2.44e-6` | `0.0` | `0.0` |
| ↳ `L_bal_gen` (`-1/6*Hm_gen`) | `-1.39e-7` | `1.64e-6` | `0.0` | `0.0` | `8.78e-7` | `8.65e-7` | `0.0` | `0.0` |
| `L_contrast (1.0x)` | `0.3334` | `0.0` | `2.26297` | `2.93295` | `0.0` | `0.17728` | `0.0` | `0.0` |
| `L_diversity (0.5x)` | `-0.1650` | `0.0` | `6.29e-14` | `0.00033` | `0.00100` | `0.00083` | `0.0` | `0.0` |
| `L_cls (1.0x)` | `0.0115` | `0.00446` | `0.01030` | `0.06451` | `0.00027` | `0.00330` | `0.00099` | `0.01043` |
| ↳ `L_cls_matched` (`0.5x`) | `0.0048` | `0.00029` | `0.00570` | `0.00182` | `0.00016` | `0.00017` | `0.00023` | `0.00468` |
| ↳ `L_cls_cross` (`0.5x`) | `0.0067` | `0.00417` | `0.00857` | `0.06448` | `0.00019` | `0.00316` | `0.00083` | `0.00582` |
| `L_align (1.0x)` | `0.0383` | `0.19602` | `0.24658` | `0.74926` | `0.0` | `0.03464` | `0.0` | `0.0` |
| **`TOTAL`** | `0.3158` | `0.00592` | `1.09020` | `1.35802` | `0.00103` | `0.22730` | `0.00099` | `0.01043` |

### 3.3 Gradient Direction & Magnitude Proof

* **Direct observation (`cos(∇L_spar, ∇L_balance)`):**
  * Epoch 40: `stfe = -0.9993`, `kb_normal = -1.0000`, `kb_abnormal = -1.0000`, `kb_general = -1.0000`, `sim = -0.9968`.
  * Epoch 100: `stfe = -1.0000`, `kb_normal = -1.0000`, `kb_abnormal = -1.0000`, `kb_general = -1.0000`, `sim = -1.0000`.
* **Direct observation (Relative magnitudes):**
  * On `kb_normal` and `kb_abnormal`, `||∇(0.5 L_spar)|| / ||∇(0.5 L_balance)||` is **`1.500×`** at both Epoch 40 and Epoch 100 (matching $0.25 / (1/6) = 1.50$).
  * On `kb_general`, `||∇(0.5 L_spar_gen)|| / ||∇(0.5 L_bal_gen)||` is **`2.917×`** (`0.07360 / 0.02524`) at Epoch 40 and **`2.899×`** (`2.544e-6 / 8.776e-7`) at Epoch 100 (just below `3.000×` because $\Theta^{\text{gen}}_a$ and $\Theta^{\text{gen}}_e$ differ slightly).
* **Direct observation & Mathematical deduction:** `L_spar` pushes attention toward concentration; `L_balance` pushes toward distributed usage; `L_contrast` and `L_diversity` act only on prototype similarity/spacing (`0.0` grad on `stfe`). In the regime reached by the model (where tokens do not span diverse slots), `∇L_spar` directly opposes and outweighs `∇L_balance` (`1.5×–2.9×`), driving all three KBs into the collapsed local minimum.

---

## 4. AdaptiveFusion Routing Analysis (Verified Causation vs. Correlation)

### 4.1 Code Locations & Verified Scoring Call Chain

* **Module:** [`AdaptiveFusion`](file:///c:/Users/HP/dmassignment/trkb.py#L107-L133): `self.gate = nn.Linear(2 * c_dim, 2)` (`256 → 2`), `concat = torch.cat([z_specific, z_general], dim=-1)` `(B, L, 256)`, `weights = torch.softmax(self.gate(concat), dim=-1)` `(B, L, 2)`, `gamma = weights[..., :1]`, `beta = weights[..., 1:]`.
* **Training / Classification call site:** [`TripletKnowledgeBase._forward_branch_detailed`](file:///c:/Users/HP/dmassignment/trkb.py#L196-L215) ([line 210](file:///c:/Users/HP/dmassignment/trkb.py#L210)), called by `forward_branch` ([line 231](file:///c:/Users/HP/dmassignment/trkb.py#L231)) and `compute_total_loss` ([lines 309, 312, 336, 339](file:///c:/Users/HP/dmassignment/trkb.py#L309-L341)).
* **Inference scoring call chain (Direct observation):**
  1. [`EASTKBTrainer.compute_raw_step_scores`](file:///c:/Users/HP/dmassignment/eastkb_system.py#L374) and [`EASTKBTrainer.compute_window_scores`](file:///c:/Users/HP/dmassignment/eastkb_system.py#L418) call `self.model.score_batch(wb)`.
  2. [`CompleteEASTKB.score_batch`](file:///c:/Users/HP/dmassignment/eastkb_system.py#L118-L122) executes `z = self.stfe(x)` and returns `self.trkb.anomaly_score(z)`.
  3. [`TripletKnowledgeBase.anomaly_score`](file:///c:/Users/HP/dmassignment/trkb.py#L390-L409) computes `torch.cdist(z_in, mem_in).min(dim=-1)` using `self.normal` only.
  - **Conclusion (Direct observation):** `AdaptiveFusion` **never executes during `anomaly_score()` / `score_batch()`**; it influences inference only indirectly through `L_cls` training gradients.

### 4.2 Gate Parameters & Validation Routing Statistics (`1,421 × 16` Tokens)

| Parameter (`trkb.fusion.gate`, `weight [2, 256]`) | Epoch 40 | Epoch 100 | Ratio |
| :--- | :---: | :---: | :---: |
| `‖weight‖_F` / `‖weight[0] - weight[1]‖_2` | `2.1531` / `2.9558` | **`8.5611`** / **`12.0852`** | `3.98×` / `4.09×` |
| `‖weight[:, :128]‖` (`z_spec`) / `‖weight[:, 128:]‖` (`z_gen`) | `1.7789` / `1.2129` | **`8.3019`** / `2.0907` | `4.67×` / `1.72×` |
| `bias` (`[b_spec, b_gen]`, `‖bias‖_2`) | `[+0.0028, -0.0157]` (`0.0159`) | **`[-0.2662, +0.2533]`** (`0.3675`) | `23.10×` |

| Epoch & Branch | `‖z_spec‖` / `‖z_gen‖` | `l_spec` / `l_gen` | Margin `l_spec - l_gen` (mean, min..max) | `gamma` (mean ± std, min..max) | `beta` (mean, min..max) | `sat_95` / `sat_99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ep 40 `matched_nor`** | `0.643` / `0.998` | `+0.065` / `-0.073` | `+0.138` (`0.132..0.143`) | `0.5345 ± 0.0009` (`0.533..0.536`) | `0.4655` (`0.464..0.467`) | `0%` / `0%` |
| **Ep 40 `matched_abn`** | `0.650` / `0.995` | `+0.021` / `-0.032` | `+0.053` (`0.052..0.060`) | `0.5133 ± 0.0001` (`0.513..0.515`) | `0.4867` (`0.485..0.487`) | `0%` / `0%` |
| **Ep 40 `cross_val_on_abn`** | `0.650` / `0.998` | `+0.023` / `-0.035` | `+0.058` (`0.052..0.063`) | `0.5145 ± 0.0008` (`0.513..0.516`) | `0.4855` (`0.484..0.487`) | `0%` / `0%` |
| **Ep 40 `cross_abn_on_nor`** | `0.643` / `0.995` | `+0.063` / `-0.070` | `+0.133` (`0.132..0.140`) | `0.5332 ± 0.0001` (`0.533..0.535`) | `0.4668` (`0.465..0.467`) | `0%` / `0%` |
| **Ep 100 `matched_nor`** | `0.992` / `1.000` | `+2.658` / `-2.685` | **`+5.343`** (`-3.141..5.353`) | **`0.9946 ± 0.0253`** (`0.041..0.995`) | `0.0054` (`0.005..0.959`) | `100%` / `99.93%` |
| **Ep 100 `matched_abn`** | `0.959` / `1.000` | `-2.726` / `+2.749` | **`-5.474`** (`-5.559..3.693`) | `0.0048 ± 0.0258` (`0.004..0.976`) | **`0.9952`** (`0.024..0.996`) | `100%` / `99.93%` |
| **Ep 100 `cross_val_on_abn`** | `0.877` / `1.000` | `+1.828` / `-1.856` | **`+3.684`** (`-5.529..3.705`) | **`0.9750 ± 0.0258`** (`0.004..0.976`) | `0.0250` (`0.024..0.996`) | `100%` / `0.07%` |
| **Ep 100 `cross_abn_on_nor`** | `0.778` / `1.000` | `-1.562` / `+1.550` | **`-3.112`** (`-3.151..5.349`) | `0.0430 ± 0.0253` (`0.041..0.995`) | **`0.9570`** (`0.005..0.959`) | `100%` / `0.07%` |

### 4.3 Distinguishing Correlation, Mathematical Explanation, and Proven Causal Mechanism

* **Observed correlation (Direct observation):** Across validation windows at Epoch 100, `γ ≈ 0.975–0.995` occurs on `Z_val` and `β ≈ 0.957–0.995` occurs on `Z_eas`, while `fusion.gate` receives gradient **only** from `L_cls` (`0.0` from all other loss terms).
* **Proven causal mechanism at Epoch 100 forward pass (Direct observation & Mathematical deduction):**
  Decomposing the gate logit margin $m(z_{\text{spec}}, z_{\text{gen}}) = (w_0 - w_1)_{\text{spec}} \cdot z_{\text{spec}} + (w_0 - w_1)_{\text{gen}} \cdot z_{\text{gen}} + (b_0 - b_1)$ across normal vs. EAS-abnormal inputs on Epoch 100 gives:
  - `z_gen` constancy: `max |z_gen(Z_val) - z_gen(Z_eas)| = 1.49e-8` (`mean ||Δz_gen||_2 = 1.39e-8`).
  - **Normal KB (`matched_nor` vs `cross_abn_on_nor`):** $\Delta m_{\text{from } z_{\text{spec}}} = \mathbf{-8.454818}$, $\Delta m_{\text{from } z_{\text{gen}}} = \mathbf{-9 \times 10^{-9}}$.
  - **Abnormal KB (`cross_val_on_abn` vs `matched_abn`):** $\Delta m_{\text{from } z_{\text{spec}}} = \mathbf{-9.158193}$, $\Delta m_{\text{from } z_{\text{gen}}} = \mathbf{-9 \times 10^{-9}}$.
  Thus, in the Epoch-100 model, `z_gen` is fixed at `slot #85`, and **`z_spec` differences alone causally drive `100%` of the gate's routing switch**.
* **Training-dynamics explanation (`Hypothesis`):** Because `General KB` collapsed to isolated slot `#85` (`cos(Nor#171, Gen#85) = -0.802`) *before* `L_cls` dropped (Ep 40), optimizing `L_cls` across all 4 branches (both matched and cross) could be satisfied cleanly by having `gate` route normal `z_spec` to Specific KB and abnormal `z_spec` to constant `slot #85` (`z_gen`)—even on `matched_abn`, bypassing `Abnormal KB` (`γ = 0.0048`).

---

## 5. STFE Temporal Representation Analysis (Verified Tensor Dimensions & Fusion Decomposition)

### 5.1 Measurement Definitions (`t` of shape `(W, L, D) = (1421, 16, D)`, `model.eval()`, `torch.no_grad()`)

- `adj_cos`: `u = F.normalize(t, dim=-1)`; `(u[:, :-1, :] * u[:, 1:, :]).sum(dim=-1)` averaged over `(1421, 15)`.
- `cos(0, 15)`: `(u[:, 0, :] * u[:, 15, :]).sum(dim=-1)` averaged over `(1421,)`.
- `intra_var`: `t.var(dim=1, unbiased=False)` over `L = 16`, averaged over `(1421, D)`.
- `inter_var`: `t.var(dim=0, unbiased=False)` over `W = 1421`, averaged over `(16, D)`.
- `feat_var_across_time`: `t.var(dim=1, unbiased=False).mean(dim=0)` over `(1421,)` $\rightarrow$ `(D,)`, summarized as `mean [min..max]` over `D` (its mean equals `intra_var` identically).
- `‖x‖`: `t.norm(dim=-1)` over `D`, `mean ± std` over `(1421, 16)`.

### 5.2 Seven-Stage + Sub-Block Trace (`ds.val_windows`)

| Stage (`stfe.py`) | Shape | Ep 40 `adj_cos` | Ep 100 `adj_cos` | Ep 40 `cos(0,15)` | Ep 100 `cos(0,15)` | Ep 40 `intra_var` | Ep 100 `intra_var` | Ep 40 `inter_var` | Ep 100 `inter_var` | Ep 40 `‖x‖` | Ep 100 `‖x‖` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Original Input** | `(1421,16,38)` | `0.8553` | `0.8553` | `0.8396` | `0.8396` | `0.1728` | `0.1728` | `0.9915` | `0.9915` | `6.78 ± 3.59` | `6.78 ± 3.59` |
| 2a. TS Embed + PE | `(1421,16,64)` | `0.9343` | `0.9397` | `0.6154` | `0.6131` | `0.1376` | `0.1316` | `0.0546` | `0.0598` | `6.13 ± 0.63` | `6.02 ± 0.61` |
| 2b. TS after Attn+Norm1 | `(1421,16,64)` | `0.9041` | `0.9770` | `0.4347` | `0.8583` | `0.3426` | `0.0950` | `0.1252` | `0.0716` | `8.13 ± 0.06` | `8.57 ± 0.04` |
| **2. TS Temporal Out** | `(1421,16,64)` | `0.9179` | **`0.9968`** | `0.1724` | **`0.9767`** | `0.4873` | **`0.0136`** | `0.0653` | `0.0135` | `7.81 ± 0.06` | `8.05 ± 0.02` |
| **3. TS Spatial Out (`X_TS`)** | `(1421,16,64)` | `0.3192` | `0.3294` | `-0.8927` | **`-0.9983`** | `0.8085` | `0.6626` | `0.0067` | **`0.000044`** | `7.00 ± 1.69` | `5.67 ± 3.21` |
| **4. ST Spatial Out** | `(1421,16,38)` | `0.0683` | `0.1643` | `-0.6724` | `-0.8328` | `1.0077` | `0.9750` | `0.1101` | `0.0833` | `6.01 ± 1.46` | `5.95 ± 1.30` |
| 5a. ST Embed + PE | `(1421,16,64)` | `0.5332` | `0.6098` | `-0.0492` | `-0.2745` | `0.6477` | `0.6751` | `0.0320` | `0.0214` | `8.08 ± 1.18` | `8.28 ± 1.09` |
| 5b. ST after Attn+Norm1 | `(1421,16,64)` | `0.6078` | `0.9721` | `0.3939` | `0.9093` | `0.4758` | `0.0505` | `0.0192` | `0.0041` | `8.31 ± 0.07` | `8.97 ± 0.02` |
| **5. ST Temporal Out (`X_ST`)** | `(1421,16,64)` | `0.6870` | **`0.9955`** | `0.6746` | **`0.9807`** | `0.3880` | **`0.0112`** | `0.0092` | `0.0027` | `8.90 ± 0.17` | `10.06 ± 0.02` |
| **6. Concat `[X_TS, X_ST]`** | `(1421,16,128)` | `0.5152` | `0.7927` | `-0.0993` | `+0.1697` | `0.5983` | `0.3369` | `0.0079` | `0.0014` | `11.40 ± 1.04` | `11.86 ± 1.75` |
| **7. Final Fused `Z`** | `(1421,16,128)` | `0.8733` | **`0.999945`** | `0.8595` | **`0.999947`** | `0.4374` | **`0.000397`** | `0.0031` | **`0.0047`** | `17.76 ± 4.46` | **`27.83 ± 0.10`** |

Per-feature temporal variance at Stage 7 (`Z`): Ep 40 = `0.4374 [0.0357..1.5603]` $\rightarrow$ Ep 100 = **`0.000397 [0.000052..0.001388]`**.

### 5.3 Positional Encoding, Attention, and Exact `stfe.fusion` Decomposition

* **Positional encoding & temporal attention (`Direct observation`):**
  * `ts.pe_time / embed_time` norm ratio = `2.80×` (Ep 40) and `2.53×` (Ep 100); `ts.pe_spatial / input` = `0.78×` (Ep 40) and `1.08×` (Ep 100).
  * Temporal self-attention stays nearly uniform ($\ln 16 = 2.773$: `ts` entropy `2.771 → 2.768`, `st` entropy `2.638 → 2.593`), while `attn_out` norm grew `0.638 → 7.454` (`11.7×`) in TS and `6.440 → 18.923` (`2.94×`) in ST.
* **Exact linear decomposition of `stfe.fusion` (`stfe.py:224`, verified `max |out_ts + out_st + bias - Z| = 1.91e-6`):**

| Linear Component (`Z = out_ts + out_st + bias`) | Ep 40 (`val`) | Ep 100 (`val`) | Ep 100 (`eas_abn`) | Ep 100 `‖Δ(eas - val)‖_2` |
| :--- | :---: | :---: | :---: | :---: |
| `out_ts = X_TS @ W[:, :64]^T` (`‖W_ts‖ = 3.256`) | `2.8687` (`intra_var = 0.0757`) | **`0.1481`** (`intra_var = 0.000194`) | **`0.1657`** | **`0.0922`** |
| `out_st = X_ST @ W[:, 64:]^T` (`‖W_st‖ = 5.314`) | `16.8748` (`intra_var = 0.2748`) | **`27.4423`** (`intra_var = 0.000447`) | **`25.3513`** | **`29.7301`** |
| `bias` (`norm`) | `0.6689` | `0.7520` | `0.7520` | `0.0` |

* **Nuanced Conclusion (`Direct observation`):** `stfe.fusion` does **not** prove the TS pathway is completely disabled (`out_ts` has non-zero norm `0.1481` and non-zero normal-vs-EAS delta `0.0922`); rather, `stfe.fusion` **heavily suppresses the TS pathway** (`97.4%` norm reduction from `5.67 → 0.1481`), leaving `out_ts` at **`0.54%`** of `out_st`'s norm (`0.1481 / 27.4423`) and **`0.31%`** of `out_st`'s normal-vs-EAS separation (`0.0922 / 29.7301`). Meanwhile, the `ST` pathway supplies **`99.5%`** of `Z`'s representation norm after temporal smoothing in Stage 5 (`intra_var = 0.0112`) and further linear projection (`intra_var = 0.000447`).

---

## 6. Relevant Code References

- **Entropy & loss objective:** [`TripletKnowledgeBase.compute_total_loss`](file:///c:/Users/HP/dmassignment/trkb.py#L294-L388)
- **AdaptiveFusion & branches:** [`AdaptiveFusion.forward`](file:///c:/Users/HP/dmassignment/trkb.py#L118-L133), [`TripletKnowledgeBase._forward_branch_detailed`](file:///c:/Users/HP/dmassignment/trkb.py#L196-L215)
- **Scoring path:** [`TripletKnowledgeBase.anomaly_score`](file:///c:/Users/HP/dmassignment/trkb.py#L390-L409), [`CompleteEASTKB.score_batch`](file:///c:/Users/HP/dmassignment/eastkb_system.py#L118-L122)
- **STFE dual-path & fusion:** [`TemporalSpatialEncoder`](file:///c:/Users/HP/dmassignment/stfe.py#L96-L141), [`SpatialTemporalEncoder`](file:///c:/Users/HP/dmassignment/stfe.py#L144-L192), [`STFE.forward`](file:///c:/Users/HP/dmassignment/stfe.py#L208-L225)

---

## 7. Potential Corrective Directions (Proposals Only — Not Implemented)

1. **Balance vs. Sparsity Formulation (`Recommendation`):** Weight each KB's marginal-entropy balance strictly above its per-token sparsity weight (and equalize `General KB` sparsity weighting relative to `Normal`/`Abnormal`), or enforce a marginal-entropy floor/KL-to-uniform regularizer so the collapsed local minimum ($\theta_{b,l} = \bar{\theta} = \mathbf{e}_k$) cannot attract gradient descent.
2. **Prevent General-KB Sink Routing (`Recommendation`):** Include `General KB` in diversity/alignment constraints or regularize `AdaptiveFusion` gate balance so `Abnormal KB` is actually utilized on abnormal branches rather than bypassed via `General KB`.
3. **Preserve STFE Temporal & Dual-Path Structure (`Recommendation`):** Add temporal-variation preservation or step-level supervision using EAS `masks` so `L_align` and `pooled = z_fused.mean(dim=1)` do not incentivize `1/16` temporal averaging and TS-path attenuation.

---

## 8. Final Project Status & Closure

### 8.1 What Has Been Implemented and Evaluated So Far
- **Direct observation:** The `MINIMAL_FIX_PLAN.md` baseline architecture (`EAS -> STFE -> TrKB`, with unit-sphere normalization, cross-query `L_cls`, `lambda_balance=0.5`, `lambda_align=1.0`, and validation-only `step_score_mean` calibration) was transferred to the RTX 4050 GPU environment (`Python 3.12.6`, `torch 2.14.1+cu126`), verified against official `OmniAnomaly` SMD `machine-1-1` data (`28,479 × 38`), and trained sequentially from `smoke5` (Ep 1–5) $\rightarrow$ `ep40` (Ep 6–40, `val_loss = 4.5864`) $\rightarrow$ `ep100` (Ep 41–100, `val_loss = 0.3319`). Note that `train_smd.py` printed its standard single post-training test evaluation at the end of `ep40` and `ep100`; no test data/labels were touched during any diagnostic audit.

### 8.2 What Epoch 40 and Epoch 100 Established
- **Direct observation:** Epoch 40 showed steady `L_align`/`L_contrast` decrease with `Normal`/`Abnormal` KBs still uncollapsed (`eff_slots = 298–300`), `General KB` already collapsed (`eff_slots = 1.02`), and `L_cls` stuck at `0.6932`. Extending to Epoch 100 dropped `L_cls` to `0.0125` (`99.93%` validation normal-vs-EAS accuracy across all 4 branches), proving `STFE` and `TrKB` can separate normal from EAS-perturbed windows—**but** achieved this via three unintended degenerate mechanisms.

### 8.3 The Three Identified Failure Modes
1. **Attention Slot Collapse (without Prototype Vector Collapse):** All 300 prototypes per KB remain distinct vectors (`300` clusters at cosine `0.99`), but attention collapsed (`eff_slots`: Normal `1.29`, Abnormal `2.51`, General `1.00`) because `0.5 * L_spar` gradients oppose and exceed `0.5 * L_balance` (`1.5×–2.9×`) in the shared-distribution regime.
2. **AdaptiveFusion Sink Routing:** `AdaptiveFusion` saturates (`100%` tokens $>0.95$), routing normal queries to Specific KB (`γ = 0.975–0.995`) and EAS-abnormal queries to constant `General KB #85` (`β = 0.957–0.995`), driven `100%` by `z_spec` differences (not used in `anomaly_score()`).
3. **STFE Temporal Smoothing & TS Suppression:** Temporal self-attention smooths `X_TS` and `X_ST`, and `stfe.fusion` attenuates `X_TS` by `97.4%` (`0.1481` vs `27.4423` for `X_ST`), collapsing `Z` intra-window variance `1,102×` (`0.4374 → 0.000397`, adjacent cosine `0.999945`).

### 8.4 What Remains Unverified
- Whether fixing the `L_spar`/`L_balance` imbalance, `General KB` participation, and `STFE` temporal collapse produces genuinely distributed multi-slot prototypes (`eff_slots >> 1`) and improves real anomaly localization/F1.
- Why `STFE` converged onto `X_ST` while turning `X_TS` into a sample-invariant positional wave (`inter_var = 4.38e-5`)—specifically whether `ts.pe_time` (`2.53×` embedding norm) or `ts.pe_spatial` (`1.08×` input norm) causes this (`Hypothesis`).
- Generalization to other SMD machines or datasets (`MSL`, `SWaT`, `UCR`, `AIOps`).

### 8.5 Recommended Next Steps (No Implementation Performed)
- **Recommendation:** Before any full rerun, design and review a minimal targeted ablation plan addressing (1) `L_balance` vs `L_spar` dominance (e.g., per-KB entropy floor or higher per-KB balance weight), (2) `General KB` participation, and (3) `STFE` temporal-variance preservation, and validate it in a short 10-epoch diagnostic experiment tracking `eff_slots`, gate weights, and 7-stage `intra_var` on validation windows only.

### 8.6 Explicit Read-Only & Closure Confirmation

I explicitly confirm that during this final verification and report closure:
- **No source code was modified.**
- **No checkpoint was modified.**
- **No optimizer update (`optimizer.step()`) was performed.**
- **No training was started or resumed.**
- **No test data (`ds.test_raw`, `ds.test_windows`) or test labels (`ds.test_labels`) were accessed.**
- **Only the existing Markdown report (`reports/epoch40_epoch100_three_issue_forensic_audit.md`) was updated**—no additional reports, CSVs, JSONs, notebooks, plots, or other output files were created.
