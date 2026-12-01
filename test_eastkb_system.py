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
    """Verify exact weighting in strict 4-term mode and refined balance+align mode."""
    cfg_base = EASTKBSystemConfig(
        slots=30, d_model=16, c_dim=32, heads=4, batch_size=4,
        lambdas=(0.5, 1.0, 0.5, 1.0), lambda_balance=0.0, lambda_align=0.0,
    )
    model_base = CompleteEASTKB(cfg_base)
    x_norm = torch.randn(4, 16, 38)
    x_abn = torch.randn(4, 16, 38)

    loss_b, db = model_base.forward_loss(x_norm, x_abn)
    assert db["l_spar"] > 0.0 and db["l_contrast"] > 0.0 and db["l_cls"] > 0.0
    expected_base = 0.5 * db["l_spar"] + 1.0 * db["l_contrast"] + 0.5 * db["l_diversity"] + 1.0 * db["l_cls"]
    assert abs(loss_b.item() - expected_base) < 1e-4

    cfg_ref = EASTKBSystemConfig(
        slots=30, d_model=16, c_dim=32, heads=4, batch_size=4,
        lambdas=(0.5, 1.0, 0.5, 1.0), lambda_balance=0.5, lambda_align=1.0,
    )
    model_ref = CompleteEASTKB(cfg_ref)
    loss_r, dr = model_ref.forward_loss(x_norm, x_abn)
    expected_ref = (
        0.5 * dr["l_spar"] + 1.0 * dr["l_contrast"] + 0.5 * dr["l_diversity"] + 1.0 * dr["l_cls"]
        + 0.5 * dr["l_balance"] + 1.0 * dr["l_align"]
    )
    assert abs(loss_r.item() - expected_ref) < 1e-4


def test_cross_query_cls_gradients_reach_stfe():
    """Prove L_cls alone delivers finite non-zero gradients to STFE parameters."""
    cfg = EASTKBSystemConfig(
        slots=30, d_model=16, c_dim=32, heads=4, batch_size=4,
        lambdas=(0.0, 0.0, 0.0, 1.0),
        lambda_balance=0.0,
        lambda_align=0.0,
        use_cross_query_cls=True,
    )
    model = CompleteEASTKB(cfg)
    x_norm = torch.randn(4, 16, 38)
    x_abn = x_norm + 2.0 * torch.randn_like(x_norm)

    loss, d = model.forward_loss(x_norm, x_abn)
    loss.backward()

    assert torch.isfinite(loss)
    assert abs(loss.item() - d["l_cls"]) < 1e-5
    assert model.stfe.fusion.weight.grad is not None and model.stfe.fusion.weight.grad.abs().sum() > 0
    assert model.stfe.ts_encoder.embed_time.weight.grad is not None and model.stfe.ts_encoder.embed_time.weight.grad.abs().sum() > 0
    assert model.stfe.st_encoder.embed_time.weight.grad is not None and model.stfe.st_encoder.embed_time.weight.grad.abs().sum() > 0


def test_positional_calibration_removes_bias_at_boundary_and_interior(tmp_path):
    """Verify validation-only per-step calibration removes positional boundary/phase spikes while preserving anomalies."""
    from eastkb import sliding_windows
    from smd_pipeline import SMDDataset

    rng = np.random.default_rng(7)
    T = 128
    L, stride = 16, 4
    bias = np.linspace(8.0, 14.5, L, dtype=np.float32)

    val_series = rng.normal(0.0, 0.01, size=(T, 38)).astype(np.float32)
    test_series = rng.normal(0.0, 0.01, size=(T, 38)).astype(np.float32)
    # Inject +1.0 anomaly at boundary (t=0..2) and interior (t=64..67) in test_series channel 0
    test_series[0:3, 0] += 1.0
    test_series[64:68, 0] += 1.0

    val_w, val_s = sliding_windows(val_series, L, stride)
    test_w, test_s = sliding_windows(test_series, L, stride)

    cfg = EASTKBSystemConfig(slots=16, d_model=16, c_dim=32, heads=4, batch_size=8, early_stopping=False)
    trainer = EASTKBTrainer(cfg)

    # Mock score_batch with strong intra-window positional bias + channel 0 anomaly signal
    bias_tensor = torch.from_numpy(bias)[None, :]
    def fake_score_batch(x: torch.Tensor) -> torch.Tensor:
        return bias_tensor.to(x.device) + x[:, :, 0]

    trainer.model.score_batch = fake_score_batch

    dummy_ds = SMDDataset(
        machine_id="synthetic",
        train_raw=val_series,
        test_raw=test_series,
        test_labels=np.zeros(T, dtype=int),
        train_split_raw=val_series,
        val_split_raw=val_series,
        train_split_scaled=val_series,
        val_split_scaled=val_series,
        test_scaled=test_series,
        mean=np.zeros(38, dtype=np.float32),
        std=np.ones(38, dtype=np.float32),
        zero_std_indices=np.array([], dtype=int),
        train_windows=val_w,
        train_starts=val_s,
        val_windows=val_w,
        val_starts=val_s,
        test_windows=test_w,
        test_starts=test_s,
        anomaly_segments=[],
    )

    trainer._calibrate_score_statistics(dummy_ds)
    assert trainer.step_score_mean is not None
    assert np.allclose(trainer.step_score_mean, bias, atol=0.05)

    val_norm = trainer.score_series(val_w, val_s, T)
    assert np.max(np.abs(val_norm)) < 3.0, f"Boundary/interior val spike exceeded 3-sigma: max={np.max(np.abs(val_norm))}"

    test_norm = trainer.score_series(test_w, test_s, T)
    # Unperturbed edge (t=T-1) stays normal, while both injected anomalies stand out cleanly
    assert abs(test_norm[T - 1]) < 3.0
    assert test_norm[0] > 3.0 and test_norm[65] > 3.0

    # Verify checkpoint persistence and legacy checkpoint fallback
    ckpt_path = tmp_path / "calib_ckpt.pt"
    trainer.save_checkpoint(ckpt_path, verbose=False)
    trainer2 = EASTKBTrainer(cfg)
    trainer2.load_checkpoint(ckpt_path, verbose=False)
    assert trainer2.step_score_mean is not None and np.allclose(trainer2.step_score_mean, trainer.step_score_mean)

    payload = torch.load(ckpt_path, weights_only=False)
    payload.pop("step_score_mean", None)
    legacy_path = tmp_path / "legacy_ckpt.pt"
    torch.save(payload, legacy_path)
    trainer3 = EASTKBTrainer(cfg)
    trainer3.load_checkpoint(legacy_path, verbose=False)
    assert trainer3.step_score_mean is None


def test_early_stopping_disabled_runs_all_epochs(tmp_path):
    """Verify early_stopping=False continues through max_epochs even if patience=1."""
    ds = load_smd_dataset("machine-1-1")
    ds.train_windows = ds.train_windows[:16]
    ds.val_windows = ds.val_windows[:8]

    cfg = EASTKBSystemConfig(
        slots=16, d_model=16, c_dim=32, heads=4,
        batch_size=8, epochs=3, patience=1, early_stopping=False, lr=1e-3,
    )
    trainer = EASTKBTrainer(cfg)
    trainer.fit(ds, max_epochs=3, verbose=False, checkpoint_dir=str(tmp_path / "no_es"))
    assert trainer.current_epoch == 3
    assert len(trainer.history) == 3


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
