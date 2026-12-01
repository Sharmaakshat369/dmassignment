"""End-to-End Training and Evaluation of EASTKB on the SMD Benchmark.

Pipeline:
    Validated SMD machine-1-1 Dataset
        -> Enhanced Anomaly Simulation (EAS)
        -> Parallel STFE (Dual-Path Transformer)
        -> Triplet Contrastive Knowledge Base (TrKB)
        -> 4-Term Objective Optimization (Adam, lr=1e-4)
        -> Score Normalization & Evaluation (Raw and Point-Adjusted F1)

Usage:
    python train_smd.py --smoke-test           # 2-epoch smoke test
    python train_smd.py --epochs 100          # Full paper training
"""
import argparse
import os
from pathlib import Path
import numpy as np
import torch

# Utilize full 8 CPU threads on this host for faster training
if os.cpu_count() is not None:
    torch.set_num_threads(os.cpu_count())

from smd_pipeline import load_smd_dataset
from eastkb_system import EASTKBSystemConfig, EASTKBTrainer
from eastkb import precision_recall_f1


def parse_args():
    parser = argparse.ArgumentParser(description="Train EASTKB on SMD machine-1-1")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-epoch quick smoke test")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for smoke test")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs (default: 100)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience if --early-stopping is set (default: 10)")
    parser.add_argument("--early-stopping", action="store_true", help="Enable patience-based early stopping (disabled by default for full 100-epoch runs)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--slots", type=int, default=300, help="Number of slots per KB (default: 300)")
    parser.add_argument("--d-model", type=int, default=64, help="STFE D_model dimension (default: 64)")
    parser.add_argument("--heads", type=int, default=16, help="Attention heads (default: 16)")
    parser.add_argument("--lambda-balance", type=float, default=0.5, help="Batch-marginal slot usage entropy balance weight (default: 0.5)")
    parser.add_argument("--lambda-align", type=float, default=1.0, help="Euclidean reconstruction/alignment loss weight (default: 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/eastkb_smd_machine-1-1_v2",
        help="Directory for checkpoints, history, and STOP flag (default: checkpoints/eastkb_smd_machine-1-1_v2)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pt) to resume training from",
    )
    parser.add_argument(
        "--stop-flag",
        type=str,
        default=None,
        help="Path to stop-flag file for graceful stop after epoch (default: <checkpoint-dir>/STOP)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load validated SMD dataset
    print("=" * 72)
    print("1. LOADING VALIDATED SMD DATASET")
    print("=" * 72)
    ds = load_smd_dataset("machine-1-1")
    print(f"Dataset: SMD machine-1-1")
    print(f"  Training Split (80%): {ds.train_windows.shape} windows ({len(ds.train_split_raw)} timestamps)")
    print(f"  Validation Split (20%): {ds.val_windows.shape} windows ({len(ds.val_split_raw)} timestamps)")
    print(f"  Test Set: {ds.test_windows.shape} windows ({len(ds.test_raw)} timestamps)")
    print(f"  Test Anomalies: {int(ds.test_labels.sum())}/{len(ds.test_labels)} ({ds.test_labels.mean() * 100:.2f}%) across {len(ds.anomaly_segments)} segments")

    # 2. Configure EASTKB according to Paper Specs (Table 1, Sec 4.1.3)
    epochs = 2 if args.smoke_test else args.epochs
    cfg = EASTKBSystemConfig(
        dataset_name="SMD",
        machine_id="machine-1-1",
        n_vars=38,
        window=16,
        stride=4,
        d_model=args.d_model,
        heads=args.heads,
        slots=args.slots,
        c_dim=2 * args.d_model,
        epsilon=10,
        d_dims=5,
        phi=1.0,
        noise_std=0.1,
        tau=0.5,
        lambdas=(0.5, 1.0, 0.5, 1.0),
        normalize_representations=True,
        use_cross_query_cls=True,
        lambda_balance=args.lambda_balance,
        lambda_align=args.lambda_align,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=epochs,
        patience=args.patience,
        early_stopping=args.early_stopping,
        seed=args.seed,
    )

    print("\n" + "=" * 72)
    print("2. EASTKB ARCHITECTURE & HYPERPARAMETER CONFIGURATION")
    print("=" * 72)
    print(f"  STFE: window={cfg.window}, n_vars={cfg.n_vars}, d_model={cfg.d_model}, heads={cfg.heads}")
    print(f"  TrKB: slots={cfg.slots}, c_dim={cfg.c_dim}, tau={cfg.tau}, norm_repr={cfg.normalize_representations}, cross_cls={cfg.use_cross_query_cls}")
    print(f"  EAS:  epsilon={cfg.epsilon}, d_dims={cfg.d_dims}, phi={cfg.phi}, noise_std={cfg.noise_std}")
    print(f"  Loss Weights (lambda): {cfg.lambdas} | lambda_balance={cfg.lambda_balance}, lambda_align={cfg.lambda_align}")
    print(f"  Optimizer: Adam (lr={cfg.lr}), Batch Size={cfg.batch_size}, Max Epochs={epochs}, EarlyStopping={cfg.early_stopping}")
    print(f"  Checkpoint Dir: {args.checkpoint_dir}, Resume: {args.resume}, Stop Flag: {args.stop_flag or (args.checkpoint_dir + '/STOP')}")

    # 3. Instantiate Trainer & Execute Training
    print("\n" + "=" * 72)
    print("3. EXECUTING END-TO-END TRAINING")
    print("=" * 72)
    trainer = EASTKBTrainer(cfg)
    trainer.fit(
        ds,
        max_epochs=epochs,
        max_batches=args.max_batches,
        verbose=True,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume,
        stop_flag_file=args.stop_flag,
    )

    # 4. Score Normalization & Threshold Selection (Sec. 3.5, Eq. 28-29)
    print("\n" + "=" * 72)
    print("4. VALIDATION THRESHOLD TUNING (No Test Labels Used)")
    print("=" * 72)
    print(f"Validation Calibrated Statistics: mu={trainer.score_mean:.4f}, sigma={trainer.score_std:.4f}")

    # Validate on validation set (unsupervised normal: 0 anomalies expected)
    # Search optimal threshold xi in [-3.0, 3.0] according to 3-sigma principle (Eq. 29)
    # For unsupervised validation, paper's 3-sigma principle sets xi = 3.0 (99.7% confidence boundary)
    val_norm_scores = trainer.score_series(ds.val_windows, ds.val_starts, len(ds.val_split_raw))
    print(f"Validation Score Distribution: min={val_norm_scores.min():.4f}, max={val_norm_scores.max():.4f}, mean={val_norm_scores.mean():.4f}")

    # 5. Final Test Evaluation (Only Evaluated Once After Training)
    print("\n" + "=" * 72)
    print("5. FINAL TEST EVALUATION (Trained Checkpoint)")
    print("=" * 72)
    test_norm_scores = trainer.score_series(ds.test_windows, ds.test_starts, len(ds.test_raw))
    print(f"Test Score Distribution: min={test_norm_scores.min():.4f}, max={test_norm_scores.max():.4f}, mean={test_norm_scores.mean():.4f}")

    # Evaluate at paper's 3-sigma threshold xi = 3.0 and intermediate thresholds
    thresholds = [1.5, 2.0, 2.5, 3.0]
    for th in thresholds:
        pred = (test_norm_scores > th).astype(int)
        p_raw, r_raw, f1_raw = precision_recall_f1(pred, ds.test_labels, adjust=False)
        p_adj, r_adj, f1_adj = precision_recall_f1(pred, ds.test_labels, adjust=True)
        tag = " (Paper 3-Sigma Rule Eq. 29)" if th == 3.0 else ""
        print(f"Threshold xi = {th:.1f}{tag}:")
        print(f"  Raw            -> Precision={p_raw:.4f}, Recall={r_raw:.4f}, F1={f1_raw:.4f}")
        print(f"  Point-Adjusted -> Precision={p_adj:.4f}, Recall={r_adj:.4f}, F1={f1_adj:.4f}")

    # Save training curves (structured history JSON/CSV already persisted per-epoch in checkpoint_dir)
    save_training_artifacts(trainer.history, args.checkpoint_dir)
    print("\nTraining and Evaluation Complete.")


def save_training_artifacts(history: list, output_dir: str):
    import matplotlib.pyplot as plt
    import json

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Only write fallback JSON if trainer._save_history_files did not already write structured JSON
    json_path = out_path / "training_history.json"
    if not json_path.exists():
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"history": history}, f, indent=2)
    print(f"Training history preserved at {json_path}")

    # Plot loss curves
    if len(history) > 0:
        epochs = [h["epoch"] for h in history]
        train_loss = [h["train_loss"] for h in history]
        val_loss = [h["val_loss"] for h in history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(epochs, train_loss, "b-o", label="Train Total Loss", linewidth=2)
        ax1.plot(epochs, val_loss, "r--s", label="Val Total Loss", linewidth=2)
        ax1.set_title("Total Training & Validation Loss (Eq. 27)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Epoch", fontsize=10)
        ax1.set_ylabel("Loss", fontsize=10)
        ax1.legend(loc="upper right")
        ax1.grid(True, linestyle=":", alpha=0.6)

        # Plot components
        spar = [h["train_spar"] for h in history]
        cont = [h["train_cont"] for h in history]
        div = [h["train_div"] for h in history]
        cls = [h["train_cls"] for h in history]

        ax2.plot(epochs, spar, "g-^", label="Sparsity L_spar (Eq. 19)", linewidth=1.5)
        ax2.plot(epochs, cont, "m-v", label="Contrastive L_contrast (Eq. 20)", linewidth=1.5)
        ax2.plot(epochs, cls, "c-d", label="Classification L_cls (Eq. 26)", linewidth=1.5)
        ax2.plot(epochs, div, "k--", label="Diversity L_div (Eq. 21-22)", linewidth=1.5)
        ax2.set_title("Individual Loss Components Trajectory", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Epoch", fontsize=10)
        ax2.set_ylabel("Component Loss", fontsize=10)
        ax2.legend(loc="upper right")
        ax2.grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        plot_path = out_path / "training_loss_curves.png"
        plt.savefig(plot_path, dpi=200)
        plt.close()
        print(f"Saved training loss curves to {plot_path}")


if __name__ == "__main__":
    main()
