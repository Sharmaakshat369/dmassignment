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
from pathlib import Path
import numpy as np
import torch

from smd_pipeline import load_smd_dataset
from eastkb_system import EASTKBSystemConfig, EASTKBTrainer
from eastkb import precision_recall_f1


def parse_args():
    parser = argparse.ArgumentParser(description="Train EASTKB on SMD machine-1-1")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-epoch quick smoke test")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for smoke test")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs (default: 100)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (default: 5)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--slots", type=int, default=300, help="Number of slots per KB (default: 300)")
    parser.add_argument("--d-model", type=int, default=64, help="STFE D_model dimension (default: 64)")
    parser.add_argument("--heads", type=int, default=16, help="Attention heads (default: 16)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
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
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=epochs,
        patience=args.patience,
        seed=args.seed,
    )

    print("\n" + "=" * 72)
    print("2. EASTKB ARCHITECTURE & HYPERPARAMETER CONFIGURATION")
    print("=" * 72)
    print(f"  STFE: window={cfg.window}, n_vars={cfg.n_vars}, d_model={cfg.d_model}, heads={cfg.heads}")
    print(f"  TrKB: slots={cfg.slots}, c_dim={cfg.c_dim}, tau={cfg.tau}")
    print(f"  EAS:  epsilon={cfg.epsilon}, d_dims={cfg.d_dims}, phi={cfg.phi}, noise_std={cfg.noise_std}")
    print(f"  Loss Weights (lambda): {cfg.lambdas}")
    print(f"  Optimizer: Adam (lr={cfg.lr}), Batch Size={cfg.batch_size}, Max Epochs={epochs}")

    # 3. Instantiate Trainer & Execute Training
    print("\n" + "=" * 72)
    print("3. EXECUTING END-TO-END TRAINING")
    print("=" * 72)
    trainer = EASTKBTrainer(cfg)
    trainer.fit(ds, max_epochs=epochs, max_batches=args.max_batches, verbose=True, checkpoint_dir="checkpoints")

    # 4. Score Normalization & Evaluation (Sec. 3.5, Eq. 28-29)
    print("\n" + "=" * 72)
    print("4. TEST EVALUATION (Score Normalization & Anomaly Detection)")
    print("=" * 72)
    norm_scores = trainer.score_series(ds.test_windows, ds.test_starts, len(ds.test_raw))
    print(f"Validation Calibrated Statistics: mu={trainer.score_mean:.4f}, sigma={trainer.score_std:.4f}")
    print(f"Test Score Distribution: min={norm_scores.min():.4f}, max={norm_scores.max():.4f}, mean={norm_scores.mean():.4f}")

    # Grid search optimal threshold over [-3.0, 3.0] on validation set if possible, or evaluate standard thresholds
    thresholds = [1.5, 2.0, 2.5, 3.0]
    for th in thresholds:
        pred = (norm_scores > th).astype(int)
        p_raw, r_raw, f1_raw = precision_recall_f1(pred, ds.test_labels, adjust=False)
        p_adj, r_adj, f1_adj = precision_recall_f1(pred, ds.test_labels, adjust=True)
        print(f"Threshold = {th:.1f}:")
        print(f"  Raw            -> Precision={p_raw:.4f}, Recall={r_raw:.4f}, F1={f1_raw:.4f}")
        print(f"  Point-Adjusted -> Precision={p_adj:.4f}, Recall={r_adj:.4f}, F1={f1_adj:.4f}")

    print("\nTraining and Evaluation Complete.")


if __name__ == "__main__":
    main()
