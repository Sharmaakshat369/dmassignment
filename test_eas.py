"""Unit tests for the Enhanced Anomaly Simulation (EAS) module."""
import numpy as np
import pytest
import torch

from eas import EASConfig, EnhancedAnomalySimulation, simulate_eas_batch
from smd_pipeline import load_smd_dataset


def test_eas_dimensions():
    """Verify that EAS produces matching output and mask dimensions."""
    cfg = EASConfig(window=16, epsilon=10, phi=1.0, d_dims=5)
    eas = EnhancedAnomalySimulation(cfg, seed=42)

    x = torch.randn(8, 16, 38)
    x_abn, masks, metas = eas.generate_batch(x)

    assert x_abn.shape == (8, 16, 38)
    assert masks.shape == (8, 16)
    assert len(metas) == 8


def test_disturbance_generation():
    """Verify mathematical properties of the disturbance factor S_tr (Eq. 4 / Eq. 8)."""
    cfg = EASConfig(window=16, epsilon=10, phi=1.0, d_dims=5, noise_std=0.05)
    eas = EnhancedAnomalySimulation(cfg, seed=123)

    theta = 12
    k_dims = 5
    s_tr = eas.compute_disturbance(theta, k_dims)

    assert s_tr.shape == (12, 5)
    assert torch.isfinite(s_tr).all()
    # Ensure disturbance is dynamic and non-zero
    assert s_tr.abs().sum() > 0


def test_insertion_positions_and_mask_validity():
    """Verify that only the refactored interval [m_i, m_i + theta) is modified."""
    cfg = EASConfig(window=16, epsilon=10, phi=1.0, d_dims=5)
    eas = EnhancedAnomalySimulation(cfg, seed=777)

    x_i = torch.randn(16, 38)
    x_j = torch.randn(16, 38)

    x_e, mask, meta = eas.transform_sample(x_i, x_j)

    # Verify segment length constraints (epsilon < theta < L)
    assert 10 < meta.theta < 16
    assert 0 <= meta.m_i <= 16 - meta.theta
    assert 0 <= meta.m_j <= 16 - meta.theta
    assert len(meta.perturbed_dims) == 5

    # Check mask alignment
    expected_mask = torch.zeros(16, dtype=torch.bool)
    expected_mask[meta.m_i : meta.m_i + meta.theta] = True
    assert torch.equal(mask, expected_mask)

    # Outside the refactored segment, x_e must be strictly identical to x_i
    assert torch.equal(x_e[~mask], x_i[~mask])
    # Inside the refactored segment, x_e must differ from x_i
    assert not torch.equal(x_e[mask], x_i[mask])


def test_input_immutability():
    """Verify that original source and exogenous samples are not modified in-place."""
    cfg = EASConfig(window=16, epsilon=10, phi=1.0, d_dims=5)
    eas = EnhancedAnomalySimulation(cfg, seed=999)

    x_i = torch.randn(16, 38)
    x_j = torch.randn(16, 38)
    x_i_clone = x_i.clone()
    x_j_clone = x_j.clone()

    _ = eas.transform_sample(x_i, x_j)

    assert torch.equal(x_i, x_i_clone), "Source sample was mutated in-place!"
    assert torch.equal(x_j, x_j_clone), "Exogenous sample was mutated in-place!"


def test_seed_reproducibility():
    """Verify that identical random seeds produce identical outputs."""
    cfg = EASConfig(window=16, epsilon=10, phi=1.0, d_dims=5)
    x = torch.randn(4, 16, 38)

    eas1 = EnhancedAnomalySimulation(cfg, seed=2026)
    out1, mask1, _ = eas1.generate_batch(x)

    eas2 = EnhancedAnomalySimulation(cfg, seed=2026)
    out2, mask2, _ = eas2.generate_batch(x)

    assert torch.equal(out1, out2)
    assert torch.equal(mask1, mask2)

    # Different seeds must produce different results
    eas3 = EnhancedAnomalySimulation(cfg, seed=9999)
    out3, _, _ = eas3.generate_batch(x)
    assert not torch.equal(out1, out3)


def test_global_donor_pool_sampling():
    """Verify sampling from a separate global donor pool Omega."""
    cfg = EASConfig(window=16, epsilon=10, phi=1.0, d_dims=5)
    eas = EnhancedAnomalySimulation(cfg, seed=42)

    batch_x = torch.randn(4, 16, 38)
    donor_pool = torch.randn(50, 16, 38)

    out, masks, metas = eas.generate_batch(batch_x, donor_pool=donor_pool)

    assert out.shape == batch_x.shape
    for meta in metas:
        assert 0 <= meta.exogenous_idx < 50


def test_real_smd_dataset_integration():
    """Verify EAS execution on real SMD machine-1-1 windows."""
    ds = load_smd_dataset("machine-1-1")
    train_windows = torch.from_numpy(ds.train_windows[:64])  # 64 normal windows

    cfg = EASConfig(window=16, epsilon=10, phi=1.0, d_dims=5, noise_std=0.1)
    abnormal_windows, masks, metas = EnhancedAnomalySimulation(cfg, seed=0).generate_batch(train_windows)

    assert abnormal_windows.shape == train_windows.shape
    assert masks.shape == (64, 16)
    assert torch.isfinite(abnormal_windows).all()
    # At least 11 and at most 15 steps replaced per window
    assert all(10 < m.sum() < 16 for m in masks)
