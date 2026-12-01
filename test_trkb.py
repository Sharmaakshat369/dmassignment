"""Unit tests for the Triplet Contrastive Knowledge Base (TrKB) module."""
import pytest
import torch

from trkb import TrKBConfig, TripletKnowledgeBase, AdditiveSimilarity, AdaptiveFusion


def test_knowledge_base_initialization_and_independence():
    """Verify three separate, independent trainable parameter matrices (Pi_nor, Pi_abn, Pi_gen)."""
    cfg = TrKBConfig(slots=300, c_dim=128)
    trkb = TripletKnowledgeBase(cfg)

    # 1. Shapes
    assert trkb.normal.shape == (300, 128)
    assert trkb.abnormal.shape == (300, 128)
    assert trkb.general.shape == (300, 128)

    # 2. Parameters are distinct
    assert not torch.equal(trkb.normal, trkb.abnormal)
    assert not torch.equal(trkb.normal, trkb.general)
    assert not torch.equal(trkb.abnormal, trkb.general)


def test_additive_similarity_query_dependency_and_gradients():
    """Verify that additive similarity produces query-dependent scores and trains W_q, W_k, v."""
    sim = AdditiveSimilarity(dim=128)
    q1 = torch.randn(2, 16, 128)
    q2 = torch.randn(2, 16, 128)
    k = torch.randn(50, 128)

    scores1 = sim(q1, k)
    scores2 = sim(q2, k)

    assert scores1.shape == (2, 16, 50)
    assert scores2.shape == (2, 16, 50)
    # Query dependency check (proves W_q does not cancel)
    assert not torch.allclose(scores1, scores2)

    # Gradient check
    loss = scores1.sum()
    loss.backward()
    assert sim.wq.weight.grad is not None and sim.wq.weight.grad.abs().sum() > 0
    assert sim.wk.weight.grad is not None and sim.wk.weight.grad.abs().sum() > 0
    assert sim.v.weight.grad is not None and sim.v.weight.grad.abs().sum() > 0


def test_knowledge_representation_and_sparsity():
    """Verify knowledge reading (Eq. 16-17) and entropy sparsity loss (Eq. 19)."""
    cfg = TrKBConfig(slots=50, c_dim=64)
    trkb = TripletKnowledgeBase(cfg)

    z = torch.randn(4, 16, 64)
    z_hat, theta, entropy = trkb.read_knowledge(z, trkb.normal)

    assert z_hat.shape == (4, 16, 64)
    assert theta.shape == (4, 16, 50)
    # Softmax probabilities sum to 1 along slots
    assert torch.allclose(theta.sum(dim=-1), torch.ones(4, 16))
    # Entropy is non-negative and finite
    assert entropy.item() >= 0.0
    assert torch.isfinite(entropy)


def test_adaptive_fusion_weights():
    """Verify adaptive fusion (Eqs. 23-25) dynamic weights sum to 1.0."""
    fusion = AdaptiveFusion(c_dim=128)
    z_spec = torch.randn(4, 16, 128)
    z_gen = torch.randn(4, 16, 128)

    z_fused, weights = fusion(z_spec, z_gen)

    assert z_fused.shape == (4, 16, 128)
    assert weights.shape == (4, 16, 2)
    # Dynamic weights gamma + beta == 1.0
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4, 16))


def test_all_four_loss_components():
    """Verify computation of all four loss components (Sparsity, Contrastive, Diversity, Cls)."""
    cfg = TrKBConfig(slots=64, c_dim=32, lambdas=(0.5, 1.0, 0.5, 1.0))
    trkb = TripletKnowledgeBase(cfg)

    z_norm = torch.randn(4, 16, 32)
    z_abn = torch.randn(4, 16, 32)

    total_loss, loss_dict = trkb.compute_total_loss(z_norm, z_abn)

    assert torch.isfinite(total_loss)
    assert "l_spar" in loss_dict and loss_dict["l_spar"] >= 0.0
    assert "l_contrast" in loss_dict and loss_dict["l_contrast"] >= 0.0
    assert "l_diversity" in loss_dict
    assert "l_cls" in loss_dict and loss_dict["l_cls"] >= 0.0

    # Verify weighted sum
    w = cfg.lambdas
    expected = (
        w[0] * loss_dict["l_spar"] +
        w[1] * loss_dict["l_contrast"] +
        w[2] * loss_dict["l_diversity"] +
        w[3] * loss_dict["l_cls"]
    )
    assert abs(total_loss.item() - expected) < 1e-4


def test_knowledge_updating_and_gradient_propagation():
    """Verify all three knowledge bases (Pi_nor, Pi_abn, Pi_gen) receive gradients and update."""
    cfg = TrKBConfig(slots=32, c_dim=16)
    trkb = TripletKnowledgeBase(cfg)
    optimizer = torch.optim.Adam(trkb.parameters(), lr=1e-3)

    initial_normal = trkb.normal.clone()
    initial_abnormal = trkb.abnormal.clone()
    initial_general = trkb.general.clone()

    z_norm = torch.randn(4, 16, 16)
    z_abn = torch.randn(4, 16, 16)

    total_loss, _ = trkb.compute_total_loss(z_norm, z_abn)
    optimizer.zero_grad()
    total_loss.backward()

    # Gradients exist on all three KBs
    assert trkb.normal.grad is not None and trkb.normal.grad.abs().sum() > 0
    assert trkb.abnormal.grad is not None and trkb.abnormal.grad.abs().sum() > 0
    assert trkb.general.grad is not None and trkb.general.grad.abs().sum() > 0

    optimizer.step()

    # Verify weights actually updated
    assert not torch.equal(trkb.normal, initial_normal)
    assert not torch.equal(trkb.abnormal, initial_abnormal)
    assert not torch.equal(trkb.general, initial_general)


def test_anomaly_score_calculation():
    """Verify test-time nearest Euclidean distance scoring (Eq. 28)."""
    cfg = TrKBConfig(slots=50, c_dim=64)
    trkb = TripletKnowledgeBase(cfg)

    z = torch.randn(4, 16, 64)
    scores = trkb.anomaly_score(z)

    assert scores.shape == (4, 16)
    assert (scores >= 0.0).all()
    assert torch.isfinite(scores).all()


def test_smd_exact_dimensions():
    """Verify TrKB forward and loss under exact SMD specifications (S=300, C=128, L=16)."""
    cfg = TrKBConfig(slots=300, c_dim=128)
    trkb = TripletKnowledgeBase(cfg)

    z_norm = torch.randn(8, 16, 128)
    z_abn = torch.randn(8, 16, 128)

    total_loss, loss_dict = trkb.compute_total_loss(z_norm, z_abn)
    scores = trkb.anomaly_score(z_norm)

    assert torch.isfinite(total_loss)
    assert scores.shape == (8, 16)


def test_per_token_and_marginal_entropy_tracked_separately():
    """Verify per-token entropy (l_spar) and batch-marginal entropy (h_marg_*) are tracked separately."""
    cfg = TrKBConfig(slots=64, c_dim=32, lambda_balance=0.5, lambda_align=1.0)
    trkb = TripletKnowledgeBase(cfg)

    z_norm = torch.randn(8, 16, 32)
    z_abn = torch.randn(8, 16, 32)
    loss, d = trkb.compute_total_loss(z_norm, z_abn)

    assert torch.isfinite(loss)
    for k in ("l_spar", "l_balance", "l_align", "h_tok_nor", "h_tok_abn", "h_tok_gen", "h_marg_nor", "h_marg_abn", "h_marg_gen"):
        assert k in d and torch.isfinite(torch.tensor(d[k]))

    # Jensen's inequality: marginal entropy >= mean per-token entropy
    assert d["h_marg_nor"] + 1e-5 >= d["h_tok_nor"]
    assert d["h_marg_abn"] + 1e-5 >= d["h_tok_abn"]
    assert d["h_marg_gen"] + 1e-5 >= d["h_tok_gen"]


def test_normalization_scale_invariance_and_finite_gradients():
    """Verify consistent unit normalization across sim, align, and anomaly_score."""
    cfg = TrKBConfig(slots=32, c_dim=64, normalize_representations=True, lambda_balance=0.5, lambda_align=1.0)
    trkb = TripletKnowledgeBase(cfg)
    trkb.eval()

    z = torch.randn(4, 16, 64, requires_grad=True)
    z_big = z * 10.0
    z_small = z * 0.05

    s_base = trkb.anomaly_score(z)
    s_big = trkb.anomaly_score(z_big)
    s_small = trkb.anomaly_score(z_small)

    assert torch.allclose(s_base, s_big, atol=1e-5)
    assert torch.allclose(s_base, s_small, atol=1e-5)

    zh_base, th_base, _ = trkb.read_knowledge(z, trkb.normal)
    zh_big, th_big, _ = trkb.read_knowledge(z_big, trkb.normal)
    assert torch.allclose(th_base, th_big, atol=1e-5)
    assert torch.allclose(zh_base, zh_big, atol=1e-5)

    z_abn = torch.randn(4, 16, 64, requires_grad=True)
    total_loss, _ = trkb.compute_total_loss(z, z_abn)
    total_loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert torch.isfinite(z_abn.grad).all() and z_abn.grad.abs().sum() > 0
    assert torch.isfinite(trkb.normal.grad).all() and trkb.normal.grad.abs().sum() > 0


def test_identical_inputs_cannot_exploit_static_kb_shortcut():
    """Verify cross-query L_cls cannot drop below ln(2) when normal == abnormal representations."""
    import math

    cfg = TrKBConfig(
        slots=16,
        c_dim=32,
        lambdas=(0.0, 0.0, 0.0, 1.0),
        use_cross_query_cls=True,
        lambda_balance=0.0,
        lambda_align=0.0,
    )
    trkb = TripletKnowledgeBase(cfg)
    opt = torch.optim.Adam(trkb.parameters(), lr=1e-2)

    z_same = torch.randn(8, 16, 32)
    for _ in range(25):
        opt.zero_grad()
        loss, d = trkb.compute_total_loss(z_same, z_same)
        loss.backward()
        opt.step()

    assert d["l_cls"] >= math.log(2.0) - 1e-3, f"Static KB shortcut still possible: l_cls={d['l_cls']}"
