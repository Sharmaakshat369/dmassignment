"""Train and evaluate EASTKB on the real SMD (machine-1-1) dataset."""
from pathlib import Path
import numpy as np

from eastkb import Config, Detector, precision_recall_f1

DATA_DIR = Path(__file__).parent / "data" / "SMD"


def load_smd(machine: str = "machine-1-1"):
    train = np.loadtxt(DATA_DIR / "train" / f"{machine}.txt", delimiter=",", dtype=np.float32)
    test = np.loadtxt(DATA_DIR / "test" / f"{machine}.txt", delimiter=",", dtype=np.float32)
    labels = np.loadtxt(DATA_DIR / "test_label" / f"{machine}.txt", dtype=int)
    return train, test, labels


def main():
    train, test, labels = load_smd("machine-1-1")
    print(f"Loaded SMD machine-1-1: train={train.shape}, test={test.shape}, "
          f"anomalies={int(labels.sum())}/{len(labels)} ({labels.mean() * 100:.2f}%)")

    cfg = Config(
        n_vars=train.shape[1],  # 38 variables
        window=16,
        stride=4,
        d_model=32,             # CPU-friendly knowledge dim C = 64
        heads=4,                # divides both d_model=32 and window=16
        slots=64,
        min_seg=10,
        n_dims=5,
        lr=1e-3,
        batch=128,
        epochs=5,
        patience=3,
    )
    detector = Detector(cfg, seed=0).fit(train, verbose=True)

    scores = detector.score(test)
    pred = (scores > 3.0).astype(int)
    print("\nResults at threshold = 3.0:")
    for name, adjust in (("raw", False), ("point-adjusted", True)):
        p, r, f1 = precision_recall_f1(pred, labels, adjust)
        print(f"  {name:14s}: precision {p:.3f}  recall {r:.3f}  F1 {f1:.3f}")


if __name__ == "__main__":
    main()
