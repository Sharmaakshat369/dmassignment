"""Unit tests for the Spatio-Temporal Feature Extraction (STFE) module."""
import pytest
import torch

from stfe import STFEConfig, STFE, TemporalSpatialEncoder, SpatialTemporalEncoder, SinusoidalPositionalEncoding


def test_positional_encoding():
    """Verify sinusoidal positional encoding shapes and properties."""
    pe = SinusoidalPositionalEncoding(d_model=64, max_len=100)
    x = torch.zeros(2, 16, 64)
    out = pe(x)

    assert out.shape == (2, 16, 64)
    assert torch.isfinite(out).all()
    # Ensure distinct positions receive distinct encodings
    assert not torch.allclose(out[0, 0, :], out[0, 1, :])


def test_temporal_spatial_encoder_dimensions():
    """Verify Temporal-Spatial (TS) pathway tensor dimensions at all steps."""
    cfg = STFEConfig(n_vars=38, window=16, d_model=64, heads=16, layers=1)
    ts_enc = TemporalSpatialEncoder(cfg)

    x = torch.randn(4, 16, 38)
    out = ts_enc(x)

    assert out.shape == (4, 16, 64)
    assert torch.isfinite(out).all()


def test_spatial_temporal_encoder_dimensions():
    """Verify Spatial-Temporal (ST) pathway tensor dimensions at all steps."""
    cfg = STFEConfig(n_vars=38, window=16, d_model=64, heads=16, layers=1)
    st_enc = SpatialTemporalEncoder(cfg)

    x = torch.randn(4, 16, 38)
    out = st_enc(x)

    assert out.shape == (4, 16, 64)
    assert torch.isfinite(out).all()


def test_smd_exact_dimensions():
    """Verify complete STFE forward pass under exact SMD paper specifications.
    
    SMD Specs:
    - Input: [batch, 16, 38]
    - D_model = 64
    - Heads = 16
    - C = 2 * D_model = 128
    - Output: [batch, 16, 128]
    """
    cfg = STFEConfig(n_vars=38, window=16, d_model=64, heads=16, layers=1)
    stfe = STFE(cfg)

    x = torch.randn(8, 16, 38)
    z = stfe(x)

    assert z.shape == (8, 16, 128)
    assert torch.isfinite(z).all()


def test_attention_operations():
    """Verify that multi-head self-attention alters representations based on context."""
    cfg = STFEConfig(n_vars=38, window=16, d_model=64, heads=16, layers=1, dropout=0.0)
    stfe = STFE(cfg)
    stfe.eval()

    x1 = torch.randn(2, 16, 38)
    x2 = x1.clone()
    # Modify a single time step in sample 0
    x2[0, 5, :] += 5.0

    with torch.no_grad():
        z1 = stfe(x1)
        z2 = stfe(x2)

    # Attention must propagate the perturbation across other time steps in sample 0
    assert not torch.allclose(z1[0, 4, :], z2[0, 4, :])
    # Sample 1 should remain unaffected
    assert torch.allclose(z1[1], z2[1])


def test_gradient_propagation_both_pathways():
    """Verify gradient backpropagation flows through BOTH pathways and all sub-layers."""
    cfg = STFEConfig(n_vars=38, window=16, d_model=64, heads=16, layers=1)
    stfe = STFE(cfg)

    x = torch.randn(4, 16, 38, requires_grad=True)
    z = stfe(x)
    loss = z.sum()
    loss.backward()

    # Input gradient
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    # Fusion layer gradients
    assert stfe.fusion.weight.grad is not None
    assert stfe.fusion.weight.grad.abs().sum() > 0

    # TS pathway gradients
    assert stfe.ts_encoder.embed_time.weight.grad is not None
    assert stfe.ts_encoder.embed_time.weight.grad.abs().sum() > 0
    for layer in stfe.ts_encoder.time_layers:
        assert layer.linear1.weight.grad is not None
        assert layer.linear1.weight.grad.abs().sum() > 0
    for layer in stfe.ts_encoder.spatial_layers:
        assert layer.linear1.weight.grad is not None
        assert layer.linear1.weight.grad.abs().sum() > 0

    # ST pathway gradients
    assert stfe.st_encoder.embed_time.weight.grad is not None
    assert stfe.st_encoder.embed_time.weight.grad.abs().sum() > 0
    for layer in stfe.st_encoder.spatial_layers:
        assert layer.linear1.weight.grad is not None
        assert layer.linear1.weight.grad.abs().sum() > 0
    for layer in stfe.st_encoder.time_layers:
        assert layer.linear1.weight.grad is not None
        assert layer.linear1.weight.grad.abs().sum() > 0


def test_batch_processing_and_varied_batch_sizes():
    """Verify STFE operates consistently across batch sizes (B=1, B=16, B=128)."""
    cfg = STFEConfig(n_vars=38, window=16, d_model=64, heads=16, layers=1)
    stfe = STFE(cfg)
    stfe.eval()

    with torch.no_grad():
        for b in [1, 16, 128]:
            x = torch.randn(b, 16, 38)
            z = stfe(x)
            assert z.shape == (b, 16, 128)
