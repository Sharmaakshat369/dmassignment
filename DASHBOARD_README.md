# EASTKB Streamlit Analytics Dashboard

Interactive dark-themed analytics dashboard for inspecting the **EASTKB** (*Enhanced Anomaly Simulation + Spatio-Temporal Feature Extraction + Triplet Contrastive Knowledge Base*) project on SMD `machine-1-1`.

## Exact Launch Command

From the project root directory (`eastkb_project`), run:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

*(Equivalent cross-shell invocation: `.venv\Scripts\python.exe -m streamlit run app.py`)*

## Dashboard Files

- [`app.py`](file:///c:/Users/shram/Downloads/eastkb_project/app.py) — Streamlit UI, dark theme layout, sidebar navigation, and interactive Plotly charts.
- [`dashboard_service.py`](file:///c:/Users/shram/Downloads/eastkb_project/dashboard_service.py) — Backend data loading, checkpoint inspection, real inference (`smd_pipeline.py`, `eastkb_system.py`, `eastkb.py`), and Knowledge Base extraction.
- [`.streamlit/config.toml`](file:///c:/Users/shram/Downloads/eastkb_project/.streamlit/config.toml) — Dark navy/charcoal theme configuration.
- [`requirements.txt`](file:///c:/Users/shram/Downloads/eastkb_project/requirements.txt) — Project and dashboard Python dependencies.

## Pages & Sections

1. **Overview:** Project summary, `EAS -> STFE -> TrKB -> Anomaly Score` pipeline cards, selected dataset/checkpoint metadata, training progress (`23 / 100` epochs, best validation loss `9.4170`), experimental detection warning (`AUROC = 0.5417`), and quick navigation buttons.
2. **Anomaly Detection:** Global dataset selector (`SMD`, `MSL`, `SWaT`, `UCR`, `AIOps`, `ASD`). Runs real checkpoint inference on `SMD machine-1-1`, plots actual sensor channels, anomaly scores over time, ground-truth anomaly segments, prediction vs. ground-truth timelines, and Raw / Point-Adjusted metrics. Unintegrated datasets (`MSL`, `SWaT`, `UCR`, `AIOps`, `ASD`) display `Not yet integrated / not evaluated` without fake metrics.
3. **Model Architecture:** Visual pipeline diagram, exact tensor shapes across `eas.py`, `stfe.py`, `trkb.py`, and scoring, plus saved STFE and EAS architecture diagrams when available.
4. **Training & Evaluation:** Interactive Plotly loss curves from `training_history.json` / `training_history.csv` (with optional comparison against archived `task-588`), individual loss components (`L_spar`, `L_contrast`, `L_diversity`, `L_cls`), threshold table (`xi = 1.5, 2.0, 2.5, 3.0`), score-distribution histograms, and saved evaluation figures.
5. **Knowledge Base Explorer:** Inspects actual `General KB`, `Normal KB`, and `Abnormal KB` (`300 x 128` slots each), per-slot softmax attention distributions $\Theta$, entropies, adaptive fusion gate weights ($\gamma, \beta$), slot vs. STFE output L2 norms, and 2D PCA prototype projections.

## Notes

- **Inference-Only:** The dashboard does not modify model weights, architecture, or loss functions, and does not trigger training.
- **Experimental Status:** All scores and metrics reflect actual outputs of the Epoch 23 checkpoint without test-label threshold tuning (`AUROC = 0.5417`, `F1 = 0.0000` at $\xi \in [1.5, 3.0]$). See [`ANOMALY_DIAGNOSIS.md`](file:///c:/Users/shram/Downloads/eastkb_project/ANOMALY_DIAGNOSIS.md) for details.
