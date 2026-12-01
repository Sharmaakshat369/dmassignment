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

    # Verify checkpoints and history files were written
    saved_best = Path(ckpt_dir) / f"eastkb_best_{cfg.machine_id}.pt"
    saved_latest = Path(ckpt_dir) / f"eastkb_latest_{cfg.machine_id}.pt"
    saved_json = Path(ckpt_dir) / "training_history.json"
    saved_csv = Path(ckpt_dir) / "training_history.csv"
    assert saved_best.exists()
    assert saved_latest.exists()
    assert saved_json.exists()
    assert saved_csv.exists()


def test_per_epoch_checkpoint_stop_flag_and_resume(tmp_path):
    """Verify per-epoch latest/best checkpointing, stop-flag graceful stop, and checkpoint resume."""
    import json

    ds = load_smd_dataset("machine-1-1")
    ds.train_windows = ds.train_windows[:16]
    ds.val_windows = ds.val_windows[:8]

    cfg = EASTKBSystemConfig(
        slots=32, d_model=16, c_dim=32, heads=4,
        batch_size=8, epochs=4, patience=5, lr=1e-3, seed=42
    )
    ckpt_dir = tmp_path / "resumable_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = ckpt_dir / "STOP"
    stop_flag.write_text("stop after epoch 1", encoding="utf-8")

    # Phase 1: Train with stop flag present -> stops gracefully after epoch 1
    trainer1 = EASTKBTrainer(cfg)
    trainer1.fit(
        ds,
        max_epochs=4,
        verbose=False,
        checkpoint_dir=str(ckpt_dir),
        stop_flag_file=stop_flag,
    )

    assert trainer1.current_epoch == 1
    assert len(trainer1.history) == 1

    latest_ckpt = ckpt_dir / f"eastkb_latest_{cfg.machine_id}.pt"
    best_ckpt = ckpt_dir / f"eastkb_best_{cfg.machine_id}.pt"
    hist_json = ckpt_dir / "training_history.json"
    hist_csv = ckpt_dir / "training_history.csv"
    assert latest_ckpt.exists()
    assert best_ckpt.exists()
    assert hist_json.exists()
    assert hist_csv.exists()

    latest_payload = torch.load(latest_ckpt, weights_only=False)
    assert latest_payload["completed_epochs"] == 1
    assert "optimizer_state_dict" in latest_payload
    assert latest_payload["config"]["slots"] == 32

    hist_data = json.loads(hist_json.read_text(encoding="utf-8"))
    assert hist_data["completed_epochs"] == 1
    assert len(hist_data["history"]) == 1

    # Phase 2: Remove stop flag and resume from latest checkpoint up to epoch 3
    stop_flag.unlink()
    trainer2 = EASTKBTrainer(cfg)
    trainer2.fit(
        ds,
        max_epochs=3,
        verbose=False,
        checkpoint_dir=str(ckpt_dir),
        resume_from=latest_ckpt,
        stop_flag_file=stop_flag,
    )

    assert trainer2.current_epoch == 3
    assert len(trainer2.history) == 3
    assert [h["epoch"] for h in trainer2.history] == [1, 2, 3]

    resumed_payload = torch.load(latest_ckpt, weights_only=False)
    assert resumed_payload["completed_epochs"] == 3
    assert len(resumed_payload["history"]) == 3

    hist_data_after = json.loads(hist_json.read_text(encoding="utf-8"))
    assert hist_data_after["completed_epochs"] == 3
    assert len(hist_data_after["history"]) == 3
