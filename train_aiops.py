
"""Train and evaluate EASTKB on the AIOps KPI dataset.

The selected first KPI subsequence is trained independently.
Test labels are used only for final evaluation.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from aiops_pipeline import load_aiops_dataset
from eastkb_system import EASTKBSystemConfig, EASTKBTrainer


# Paper settings for AIOps
WINDOW = 16
STRIDE = 8
N_VARS = 1
ATTENTION_HEADS = 4
KNOWLEDGE_SLOTS = 300
KNOWLEDGE_DIM = 128
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 100

# Implementation choice: existing trainer default patience.
PATIENCE = 10

DEFAULT_THRESHOLD = 3.0


def calculate_metrics(labels, predictions):
    """Calculate point-wise precision, recall and F1."""

    labels = np.asarray(labels).astype(int)
    predictions = np.asarray(predictions).astype(int)

    tp = int(np.sum((labels == 1) & (predictions == 1)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def apply_point_adjustment(labels, predictions):
    """Mark a complete anomaly segment detected if any point is detected."""

    labels = np.asarray(labels).astype(int)
    adjusted = np.asarray(predictions).astype(int).copy()

    in_segment = False
    segment_start = 0

    for i in range(len(labels) + 1):
        is_anomaly = i < len(labels) and labels[i] == 1

        if is_anomaly and not in_segment:
            segment_start = i
            in_segment = True

        elif not is_anomaly and in_segment:
            segment_end = i

            if np.any(adjusted[segment_start:segment_end] == 1):
                adjusted[segment_start:segment_end] = 1

            in_segment = False

    return adjusted


def save_test_results(output_dir, labels, scores, predictions, adjusted):
    """Save point-level scores and predictions."""

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "test_predictions.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "timestamp",
            "true_label",
            "anomaly_score",
            "prediction",
            "point_adjusted_prediction",
        ])

        for i in range(len(labels)):
            writer.writerow([
                i,
                int(labels[i]),
                float(scores[i]),
                int(predictions[i]),
                int(adjusted[i]),
            ])

    return csv_path


def train_and_evaluate(seed, output_root):
    """Train EASTKB and evaluate it on the selected AIOps KPI."""

    print("\n" + "=" * 65)
    print(f"AIOPS TRAINING | Seed: {seed}")
    print("=" * 65)

    # 1. Load the selected AIOps KPI.
    dataset = load_aiops_dataset(
        window=WINDOW,
        stride=STRIDE,
    )

    print(f"KPI ID:             {dataset.kpi_id}")
    print(f"Training windows:   {dataset.train_windows.shape}")
    print(f"Validation windows: {dataset.val_windows.shape}")
    print(f"Testing windows:    {dataset.test_windows.shape}")
    print(f"Test observations:  {len(dataset.test_labels)}")

    # 2. Configure EASTKB using AIOps settings.
    cfg = EASTKBSystemConfig(
        dataset_name="AIOps",
        machine_id=dataset.kpi_id,
        n_vars=N_VARS,
        window=WINDOW,
        stride=STRIDE,

        d_model=64,
        heads=ATTENTION_HEADS,
        layers=1,
        dropout=0.1,

        slots=KNOWLEDGE_SLOTS,
        c_dim=KNOWLEDGE_DIM,

        tau=0.5,
        lambdas=(0.5, 1.0, 0.5, 1.0),

        epsilon=10,
        d_dims=5,
        phi=1.0,

        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        epochs=EPOCHS,

        early_stopping=True,
        patience=PATIENCE,

        seed=seed,
    )

    # 3. Create trainer.
    trainer = EASTKBTrainer(cfg)

    run_dir = (
        Path(output_root)
        / "first_kpi"
        / f"seed_{seed}"
    )

    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    
        # 4. Train using training and validation windows only.
    resume_checkpoint = None

    if seed == 50:
        resume_checkpoint = (
            checkpoint_dir
            / "eastkb_latest_da10a69f-d836-3baa-ad40-3e548ecf1fbd.pt"
        )

    trainer.fit(
        dataset=dataset,
        checkpoint_dir=str(checkpoint_dir),
        verbose=True,
        resume_from=resume_checkpoint,
    )

    print("\nTraining completed.")
    print(f"Best epoch: {trainer.best_epoch}")
    print(f"Best validation loss: {trainer.best_loss:.6f}")

    # 5. Score test observations.
    # Test labels are not passed to the trainer.
    scores = trainer.score_series(
        windows=dataset.test_windows,
        starts=dataset.test_starts,
        total_len=len(dataset.test_raw),
    )

    # 6. Apply the fixed 3-sigma threshold.
    threshold = DEFAULT_THRESHOLD
    predictions = (scores > threshold).astype(int)

    # 7. Calculate raw point-wise metrics.
    raw_metrics = calculate_metrics(
        dataset.test_labels,
        predictions,
    )

    # 8. Apply point adjustment.
    adjusted_predictions = apply_point_adjustment(
        dataset.test_labels,
        predictions,
    )

    adjusted_metrics = calculate_metrics(
        dataset.test_labels,
        adjusted_predictions,
    )

    # 9. Save results.
    csv_path = save_test_results(
        run_dir,
        dataset.test_labels,
        scores,
        predictions,
        adjusted_predictions,
    )

    results = {
        "dataset": "AIOps",
        "kpi_id": dataset.kpi_id,
        "seed": seed,
        "best_epoch": trainer.best_epoch,
        "best_validation_loss": float(trainer.best_loss),
        "threshold": threshold,
        "raw_metrics": raw_metrics,
        "point_adjusted_metrics": adjusted_metrics,
        "train_observations": len(dataset.train_split_raw),
        "validation_observations": len(dataset.val_split_raw),
        "test_observations": len(dataset.test_labels),
        "train_anomalies": int(np.sum(dataset.train_labels)),
        "validation_anomalies": int(np.sum(dataset.val_labels)),
        "test_anomalies": int(np.sum(dataset.test_labels)),
    }

    results_path = run_dir / "evaluation_results.json"

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nTEST RESULTS")
    print("-" * 45)
    print(f"Threshold: {threshold}")
    print(f"Raw F1: {raw_metrics['f1']:.4f}")
    print(f"Point-adjusted precision: {adjusted_metrics['precision']:.4f}")
    print(f"Point-adjusted recall:    {adjusted_metrics['recall']:.4f}")
    print(f"Point-adjusted F1:         {adjusted_metrics['f1']:.4f}")

    print(f"\nPredictions saved to: {csv_path}")
    print(f"Metrics saved to: {results_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train EASTKB on the AIOps dataset."
    )

    parser.add_argument(
        "--seeds",
        default="42",
        help="Comma-separated random seeds, e.g. 42 or 42,43,44",
    )

    parser.add_argument(
        "--output",
        default="outputs/AIOps",
        help="Directory for checkpoints and evaluation results.",
    )

    args = parser.parse_args()

    seeds = [
        int(item.strip())
        for item in args.seeds.split(",")
        if item.strip()
    ]

    all_results = []

    for seed in seeds:
        result = train_and_evaluate(
            seed=seed,
            output_root=args.output,
        )
        all_results.append(result)

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    summary_path = output_root / "all_results.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\n" + "=" * 65)
    print("ALL AIOPS EXPERIMENTS COMPLETED")
    print(f"Summary saved to: {summary_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
