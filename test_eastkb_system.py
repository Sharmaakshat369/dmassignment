"""Integration tests verifying that EAS, STFE, and all three knowledge bases participate in the complete training graph."""
from pathlib import Path
import pytest
import torch
import numpy as np

from smd_pipeline import load_smd_dataset
from eastkb_system import EASTKBSystemConfig, CompleteEASTKB, EASTKBTrainer


def test_complete_forward_pass_dimensions():
    """Verify end-to-end forward pass dimensions through EAS, STFE, and TrKB."""
    cfg = EASTKBSystemConfig(slots=50, d_model=32, c_dim=64, heads=4, batch_size=4)
    model = CompleteEASTKB(cfg)

    x_norm = torch.randn(4, 16, 38)
    x_abn = torch.randn(4, 16, 38)

    loss, loss_dict = model.forward_loss(x_norm, x_abn)
    scores = model.score_batch(x_norm)

    assert torch.isfinite(loss)
    assert scores.shape == (4, 16)
    assert "l_spar" in loss_dict
    assert "l_contrast" in loss_dict
    assert "l_diversity" in loss_dict
    assert "l_cls" in loss_dict


def test_full_training_graph_gradient_participation():
    """Verify that EAS, STFE, and all three knowledge bases actively participate in backward graph."""
    cfg = EASTKBSystemConfig(slots=30, d_model=16, c_dim=32, heads=4, batch_size=4)
    trainer = EASTKBTrainer(cfg)
    model = trainer.model

    x_norm = torch.randn(4, 16, 38)
    # Generate abnormal samples via EAS
    x_abn, _, _ = trainer.eas.generate_batch(x_norm)

    trainer.optimizer.zero_grad()
    loss, _ = model.forward_loss(x_norm, x_abn)
    loss.backward()

    # 1. Verify all three knowledge bases receive non-zero gradients
    assert model.trkb.normal.grad is not None and model.trkb.normal.grad.abs().sum() > 0, "Normal KB received no gradient!"
    assert model.trkb.abnormal.grad is not None and model.trkb.abnormal.grad.abs().sum() > 0, "Abnormal KB received no gradient!"
    assert model.trkb.general.grad is not None and model.trkb.general.grad.abs().sum() > 0, "General KB received no gradient!"

    # 2. Verify Additive Similarity weights receive non-zero gradients
    assert model.trkb.sim.wq.weight.grad is not None and model.trkb.sim.wq.weight.grad.abs().sum() > 0
    assert model.trkb.sim.wk.weight.grad is not None and model.trkb.sim.wk.weight.grad.abs().sum() > 0
    assert model.trkb.sim.v.weight.grad is not None and model.trkb.sim.v.weight.grad.abs().sum() > 0

    # 3. Verify Adaptive Fusion gate receives non-zero gradients
    assert model.trkb.fusion.gate.weight.grad is not None and model.trkb.fusion.gate.weight.grad.abs().sum() > 0

    # 4. Verify Classification head receives non-zero gradients
    assert model.trkb.classifier.weight.grad is not None and model.trkb.classifier.weight.grad.abs().sum() > 0

    # 5. Verify STFE Dual-Path Encoders and Fusion Layer receive non-zero gradients
    assert model.stfe.fusion.weight.grad is not None and model.stfe.fusion.weight.grad.abs().sum() > 0
    assert model.stfe.ts_encoder.embed_time.weight.grad is not None and model.stfe.ts_encoder.embed_time.weight.grad.abs().sum() > 0
    assert model.stfe.st_encoder.embed_time.weight.grad is not None and model.stfe.st_encoder.embed_time.weight.grad.abs().sum() > 0


def test_four_term_loss_objective_weights():
    """Verify that all four loss terms are non-zero and weighted by lambdas."""
    cfg = EASTKBSystemConfig(
        slots=30, d_model=16, c_dim=32, heads=4, batch_size=4,
        lambdas=(0.5, 1.0, 0.5, 1.0)
    )
    model = CompleteEASTKB(cfg)

    x_norm = torch.randn(4, 16, 38)
    x_abn = torch.randn(4, 16, 38)

    loss, d = model.forward_loss(x_norm, x_abn)

    assert d["l_spar"] > 0.0
    assert d["l_contrast"] > 0.0
    assert d["l_cls"] > 0.0

    expected = 0.5 * d["l_spar"] + 1.0 * d["l_contrast"] + 0.5 * d["l_diversity"] + 1.0 * d["l_cls"]
    assert abs(loss.item() - expected) < 1e-4


def test_end_to_end_smoke_training(tmp_path):
    """Run an end-to-end smoke test training 1 epoch on a real SMD window subset."""
    ds = load_smd_dataset("machine-1-1")
    # Use small subset for rapid smoke verification
    ds.train_windows = ds.train_windows[:16]
    ds.val_windows = ds.val_windows[:8]

    cfg = EASTKBSystemConfig(
        slots=32, d_model=16, c_dim=32, heads=4,
        batch_size=8, epochs=1, patience=2, lr=1e-3
    )
    trainer = EASTKBTrainer(cfg)

    ckpt_dir = str(tmp_path / "smoke_ckpts")
    trainer.fit(ds, max_epochs=1, verbose=False, checkpoint_dir=ckpt_dir)

    assert len(trainer.history) == 1
    assert trainer.history[0]["epoch"] == 1
    assert trainer.history[0]["train_loss"] > 0.0
    assert trainer.score_mean != 0.0 or trainer.score_std != 1.0

    # Verify checkpoint was written
    saved_ckpt = Path(ckpt_dir) / f"eastkb_best_{cfg.machine_id}.pt"
    assert saved_ckpt.exists()
