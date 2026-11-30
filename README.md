# EASTKB re-implementation (Xia & Mao, KBS 2025)

    pip install torch numpy pytest
    python -m pytest -q test_eastkb.py
    python run_demo.py

Files: eastkb.py (data 3.1, simulation 3.2, encoder 3.3, knowledge bases 3.4,
training/scoring 3.5, metrics 4.1), test_eastkb.py (our own tests), run_demo.py (synthetic data).

## Departures from the paper / choices for unclear points
- Eq. 18: tanh added, otherwise the input cancels in the softmax.
- Eq. 22: tanh on similarity scores, otherwise the loss has no lower limit.
- Eq. 20: positive pair = next slot in the same base.
- Simulation: time index scaled to (0,1]; noise std 0.1.
- tau = 0.5, early-stopping patience = 5, per-step scores averaged over overlapping windows.
- Attention heads must divide both d_model and the window length.

## Demo result (synthetic data, small model, 10 epochs, threshold 3)
raw P 0.667 R 0.200 F1 0.308; point-adjusted F1 0.952; ranking AUC about 0.52.
AUC 0.5 is chance, so the scores barely separate anomalies. The point-adjusted
figure overstates performance and should not be quoted on its own.
No paper dataset has been run.
