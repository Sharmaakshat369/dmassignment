"""Interactive/runnable explanation script for the EASTKB project.

Explains:
1. The problem addressed by Xia & Mao (Knowledge-Based Systems 331, 2025).
2. What this repository implements and the key design choices ("CHOICE").
3. A live, step-by-step tensor walkthrough of every module in `eastkb.py`.

Run with:
    python explain_project.py
"""
try:
    import numpy as np
    import torch

    from eastkb import (
        Config,
        Detector,
        EASTKB,
        precision_recall_f1,
        simulate_anomalies,
        sliding_windows,
    )
    HAS_DEPS = True
except ImportError as exc:
    HAS_DEPS = False
    IMPORT_ERR = exc


def section(title: str) -> None:
    bar = "=" * 72
    print(f"\n{bar}\n{title}\n{bar}")


def main() -> None:
    section("1. THE PROBLEM ASKED (Xia & Mao, Knowledge-Based Systems 2025)")
    print(
        """Goal: Unsupervised Time-Series Anomaly Detection (TSAD) on multivariate
      and univariate sensor/system data.

Why existing approaches struggle:
  1) Labeled anomalies are rare and expensive -> supervised learning fails.
  2) Normality-assumption methods (train only on normal data via
     reconstruction/prediction) struggle to draw tight boundaries:
       - Unusual normal samples (N1) get flagged as false positives.
       - Subtle anomalies close to normal (A1) get missed.
  3) Prior anomaly-simulation methods (e.g. CutAddPaste, NCAD) use overly
     simple perturbations and lack a structured knowledge base to separate
     shared normal/abnormal patterns from prototypical ones.

EASTKB's proposed solution (3 core modules):
  - EAS  (Sec. 3.2): Enhanced Anomaly Simulation via Intercept-Simulate-Refactor
                     (cross-window segments + nonlinear trend + Gaussian noise).
  - STFE (Sec. 3.3): Parallel Temporal-Spatial & Spatial-Temporal Transformers
                     so feature extraction does not depend on a single ordering.
  - TrKB (Sec. 3.4): Triplet Contrastive Knowledge Base (General, Normal, and
                     Abnormal memory slots) trained with additive similarity,
                     sparsity, contrastive, diversity, and classification losses."""
    )

    section("2. WHAT WE HAVE PERFORMED IN THIS REPOSITORY")
    print(
        """This project is a concise, self-contained PyTorch re-implementation of EASTKB:
  - eastkb.py      : Core model, simulation, training/scoring, and metrics.
  - test_eastkb.py : 8 unit tests verifying shapes, masking, gradient flow,
                     attention input-dependence, point-adjust, and end-to-end fit.
  - run_demo.py    : 10-epoch synthetic demo (3-channel sine/cosine + noise bursts).
  - README.md      : Setup instructions and explicit "CHOICE" notes where the
                     paper left mathematical or hyperparameter details unspecified.

Key implementation choices ("CHOICE" in eastkb.py / README.md):
  1) Eq. 18 (AdditiveSimilarity): Added tanh(...) so the query q does not cancel
     out inside the Eq. 17 softmax.
  2) Eq. 22 (diversity_loss): Applied tanh to similarity scores so variance
     maximization remains bounded.
  3) Eq. 20 (contrast_loss): Defined positive pair as the next slot in the
     same knowledge base ((idx + 1) % S).
  4) Eq. 4  (simulate_anomalies): Scaled time index a to (0, 1] and set
     noise_std = 0.1 so quadratic trends stay bounded.
  5) Training/inference: tau = 0.5, early-stopping patience = 5, per-step anomaly
     scores averaged across overlapping sliding windows."""
    )

    section("3. LIVE STEP-BY-STEP PIPELINE WALKTHROUGH")
    if not HAS_DEPS:
        print(
            f"Skipping live tensor walkthrough because a dependency is missing: {IMPORT_ERR}\n"
            "Install dependencies with:\n"
            "    pip install torch numpy pytest\n"
            "Then re-run:\n"
            "    python explain_project.py\n"
            "    python -m pytest -q test_eastkb.py\n"
            "    python run_demo.py"
        )
        return

    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # Step 1: Sliding windows (Sec. 3.1)
    raw_series = np.sin(np.linspace(0, 6 * np.pi, 40))[:, None] + rng.normal(0, 0.05, (40, 3))
    cfg = Config(n_vars=3, window=16, stride=4, d_model=16, heads=4, slots=8, min_seg=5, n_dims=2)
    windows, starts = sliding_windows(raw_series, cfg.window, cfg.stride)
    print(f"[Step 1 - Sec 3.1] Input series shape : {raw_series.shape} (T=40, N=3)")
    print(f"                  Sliding windows    : {windows.shape} (W={len(starts)}, L={cfg.window}, N=3)")
    print(f"                  Window start indices: {starts.tolist()}")

    # Step 2: Enhanced Anomaly Simulation (Sec. 3.2)
    x_norm = torch.from_numpy(windows[:4])  # batch of 4 windows
    x_abn, mask = simulate_anomalies(x_norm, cfg, generator=torch.Generator().manual_seed(42))
    replaced_counts = mask.sum(dim=1).tolist()
    print(f"\n[Step 2 - Sec 3.2] Normal batch shape : {tuple(x_norm.shape)}")
    print(f"                  Pseudo-abnormal    : {tuple(x_abn.shape)}")
    print(f"                  Replaced steps/win : {replaced_counts} (each > min_seg={cfg.min_seg})")

    # Step 3: Spatio-Temporal Feature Extraction (Sec. 3.3)
    model = EASTKB(cfg)
    z = model.stfe(x_norm)
    print(f"\n[Step 3 - Sec 3.3] STFE dual-path out : {tuple(z.shape)} (B, L, C=2*d_model={2 * cfg.d_model})")

    # Step 4: Triplet Contrastive Knowledge Base & Losses (Sec. 3.4)
    la, ha = model.branch(x_norm, model.normal)
    le, he = model.branch(x_abn, model.abnormal)
    l_spar = (ha + he) / 2
    l_cont = model.contrast_loss()
    l_div = model.diversity_loss()
    logits = torch.cat([la, le])
    labels = torch.cat([torch.zeros_like(la), torch.ones_like(le)])
    l_cls = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    total_loss = model.loss(x_norm, x_abn)
    print(f"\n[Step 4 - Sec 3.4] Knowledge bases    : normal={tuple(model.normal.shape)}, "
          f"abnormal={tuple(model.abnormal.shape)}, general={tuple(model.general.shape)}")
    print(f"                  Loss terms         : L_spar={l_spar.item():.4f}, L_contrast={l_cont.item():.4f}, "
          f"L_diversity={l_div.item():.4f}, L_cls={l_cls.item():.4f}")
    print(f"                  Weighted total loss: {total_loss.item():.4f}")

    # Step 5: Inference scoring & metrics (Sec. 3.5 & 4.1.2)
    step_scores = model.score(x_norm)
    print(f"\n[Step 5 - Sec 3.5] Nearest-normal-slot distance shape: {tuple(step_scores.shape)} (B, L)")

    truth = np.array([0, 1, 1, 1, 0, 1, 1])
    pred = np.array([0, 0, 1, 0, 0, 0, 0])
    p_raw, r_raw, f1_raw = precision_recall_f1(pred, truth, adjust=False)
    p_adj, r_adj, f1_adj = precision_recall_f1(pred, truth, adjust=True)
    print(f"[Step 6 - Sec 4.1] Point-adjustment example on truth={truth.tolist()}, pred={pred.tolist()}:")
    print(f"                  Raw            -> P={p_raw:.3f}, R={r_raw:.3f}, F1={f1_raw:.3f}")
    print(f"                  Point-adjusted -> P={p_adj:.3f}, R={r_adj:.3f}, F1={f1_adj:.3f}")
    print("                  (Note: README.md warns point-adjusted F1 can overstate detection quality.)")

    section("4. QUICK END-TO-END FIT & SCORE CHECK")
    synth = rng.normal(size=(200, 3)).astype(np.float32)
    det_cfg = Config(n_vars=3, d_model=16, slots=8, batch=16, epochs=2, min_seg=5, n_dims=2)
    detector = Detector(det_cfg, seed=0).fit(synth, verbose=False)
    test_scores = detector.score(synth[:50])
    print(f"Trained 2 epochs on synthetic (200, 3) series -> scored (50, 3): "
          f"min={test_scores.min():.3f}, max={test_scores.max():.3f}, mean={test_scores.mean():.3f}")
    print("\nNext commands you can run:")
    print("  python -m pytest -q test_eastkb.py")
    print("  python run_demo.py")


if __name__ == "__main__":
    main()
