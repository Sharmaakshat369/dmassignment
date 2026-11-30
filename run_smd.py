"""Train and evaluate EASTKB on the real SMD (machine-1-1) dataset using the verified pipeline."""
from pathlib import Path
import numpy as np

from eastkb import Config, Detector, precision_recall_f1
from smd_pipeline import load_smd_dataset


def main():
    ds = load_smd_dataset("machine-1-1")
    print(f"Loaded SMD {ds.machine_id}: train_split={ds.train_split_raw.shape}, "
          f"val_split={ds.val_split_raw.shape}, test={ds.test_raw.shape}, "
          f"anomalies={int(ds.test_labels.sum())}/{len(ds.test_labels)} "
          f"({ds.test_labels.mean() * 100:.2f}%) across {len(ds.anomaly_segments)} segments")

    cfg = Config(
        n_vars=ds.train_raw.shape[1],  # 38 variables
        window=16,
        stride=4,
        d_model=32,                   # CPU-friendly knowledge dim C = 64
        heads=4,                      # divides both d_model=32 and window=16
        slots=64,
        min_seg=10,
        n_dims=5,
        lr=1e-3,
        batch=128,
        epochs=5,
        patience=3,
    )
    detector = Detector(cfg, seed=0).fit(ds.train_raw, verbose=True)

    scores = detector.score(ds.test_raw)
    pred = (scores > 3.0).astype(int)
    print("\nResults at threshold = 3.0:")
    for name, adjust in (("raw", False), ("point-adjusted", True)):
        p, r, f1 = precision_recall_f1(pred, ds.test_labels, adjust)
        print(f"  {name:14s}: precision {p:.3f}  recall {r:.3f}  F1 {f1:.3f}")


if __name__ == "__main__":
    main()
