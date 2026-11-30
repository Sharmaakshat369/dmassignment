"""Train and evaluate on synthetic data (not one of the paper's datasets)."""
import numpy as np

from eastkb import Config, Detector, precision_recall_f1


def make_series(length, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    base = np.stack([np.sin(t / 5), np.cos(t / 7), np.sin(t / 11)], axis=1)
    return base + rng.normal(0, 0.05, base.shape)


train = make_series(2000, 0)
test = make_series(800, 1)
labels = np.zeros(len(test), dtype=int)
rng = np.random.default_rng(2)
for start in (150, 400, 650):
    test[start:start + 20] += rng.normal(0, 1.5, (20, 3))
    labels[start:start + 20] = 1

cfg = Config(n_vars=3, d_model=32, slots=32, n_dims=2, lr=1e-3, epochs=10)
detector = Detector(cfg).fit(train, verbose=True)
pred = detector.predict(test, threshold=3.0)
for name, adjust in (("raw", False), ("point-adjusted", True)):
    p, r, f1 = precision_recall_f1(pred, labels, adjust)
    print(f"{name}: precision {p:.3f}  recall {r:.3f}  F1 {f1:.3f}")
