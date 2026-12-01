"""EASTKB Anomaly Detection — Interactive Analytics Dashboard.

Launch with:
    .venv/Scripts/streamlit.exe run app.py
"""
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard_service import (
    DATASET_REGISTRY,
    DEFAULT_BEST_CHECKPOINT,
    DEFAULT_LOSS_PLOT,
    DIAGNOSIS_PLOT,
    EAS_PLOT,
    STFE_DIAGRAM,
    DatasetSpec,
    discover_experiments,
    evaluate_at_threshold,
    extract_kb_explorer_data,
    extract_stfe_diagnostics,
    inspect_checkpoint_summary,
    load_archived_task588_csv,
    load_dataset_and_trainer,
    load_training_history,
    run_smd_inference,
)


st.set_page_config(
    page_title="EASTKB Anomaly Detection Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Restrained dark navy/charcoal styling with blue & red/amber accents
CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    .eastkb-header {
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #3B82F6;
        margin-bottom: 1.1rem;
    }
    .eastkb-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .eastkb-subtitle {
        font-size: 0.92rem;
        color: #94A3B8;
        margin: 0;
    }
    .metric-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .metric-sub {
        font-size: 0.80rem;
        color: #64748B;
        margin-top: 0.35rem;
    }
    .status-badge-warn {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .status-badge-blue {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: rgba(59, 130, 246, 0.14);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .status-badge-red {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .pipeline-grid {
        display: flex;
        align-items: stretch;
        gap: 0.65rem;
        flex-wrap: wrap;
        margin: 0.75rem 0 1rem 0;
    }
    .pipeline-box {
        flex: 1 1 180px;
        background-color: #111827;
        border: 1px solid #1E293B;
        border-top: 3px solid #3B82F6;
        border-radius: 10px;
        padding: 0.9rem 1rem;
    }
    .pipeline-box h4 {
        margin: 0 0 0.3rem 0;
        color: #60A5FA;
        font-size: 0.96rem;
    }
    .pipeline-box p {
        margin: 0;
        color: #CBD5E1;
        font-size: 0.83rem;
        line-height: 1.4;
    }
    .pipeline-arrow {
        display: flex;
        align-items: center;
        color: #475569;
        font-size: 1.35rem;
        font-weight: 700;
    }
    .banner-experimental {
        background-color: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 1rem;
        color: #E2E8F0;
        font-size: 0.9rem;
    }
    .banner-unintegrated {
        background-color: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-left: 4px solid #3B82F6;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        color: #E2E8F0;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


PAGES = [
    "Overview",
    "Anomaly Detection",
    "Model Architecture",
    "Training & Evaluation",
    "Knowledge Base Explorer",
]

@st.cache_data(show_spinner="Discovering EASTKB experiment checkpoints...")
def cached_discover_experiments(dataset_name: Optional[str] = None, machine_id: Optional[str] = None):
    return discover_experiments(dataset_name=dataset_name, machine_id=machine_id)


def apply_dark_layout(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=48, r=24, t=48, b=42),
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.8)",
            bordercolor="#1E293B",
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155"),
    )
    return fig


def render_metric_card(label: str, value: str, sub: str = "", accent: str = "#F8FAFC"):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="color: {accent};">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading dataset and EASTKB checkpoint...")
def cached_load_dataset(dataset_name: str, machine_id: str, ckpt_path_str: str):
    return load_dataset_and_trainer(
        dataset_name=dataset_name,
        machine_id=machine_id,
        ckpt_path=Path(ckpt_path_str),
    )


@st.cache_data(show_spinner="Running EASTKB inference...")
def cached_inference(dataset_name: str, machine_id: str, ckpt_path_str: str):
    ds, trainer, err = cached_load_dataset(dataset_name, machine_id, ckpt_path_str)
    if err or ds is None or trainer is None:
        return None, err
    return run_smd_inference(ds, trainer), None


@st.cache_data(show_spinner="Extracting Knowledge Base representations...")
def cached_kb_explorer(dataset_name: str, machine_id: str, ckpt_path_str: str):
    ds, trainer, err = cached_load_dataset(dataset_name, machine_id, ckpt_path_str)
    if err or ds is None or trainer is None:
        return None, err
    return extract_kb_explorer_data(ds, trainer, sample_windows=256), None


@st.cache_data(show_spinner="Extracting STFE validation diagnostics...")
def cached_stfe_diagnostics(dataset_name: str, machine_id: str, ckpt_path_str: str):
    ds, trainer, err = cached_load_dataset(dataset_name, machine_id, ckpt_path_str)
    if err or ds is None or trainer is None:
        return None, err
    return extract_stfe_diagnostics(ds, trainer, sample_windows=256), None


def render_unintegrated_dataset_panel(spec: DatasetSpec):
    st.markdown(
        f"""
        <div class="banner-unintegrated">
            <span class="status-badge-blue">{spec.status_label}</span>
            <h3 style="margin: 0.55rem 0 0.35rem 0; color: #F8FAFC;">{spec.name} Benchmark</h3>
            <p style="margin: 0; color: #CBD5E1;">
                This dataset is configured in the selector for future multi-benchmark support,
                but local raw files and trained checkpoints are not yet integrated or evaluated.
                No synthetic predictions or placeholder scores are generated.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Variables (N)", spec.n_vars)
    c2.metric("Window / Stride", f"{spec.window} / {spec.stride}")
    c3.metric("STFE Heads / C_dim", f"{spec.heads} / {spec.c_dim}")
    c4.metric("EAS (eps / d)", f"{spec.epsilon} / {spec.d_dims}")
    st.caption(spec.notes)


# ---------------- Sidebar Navigation ----------------
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Overview"

with st.sidebar:
    st.markdown("### EASTKB Analytics")
    st.caption("Multivariate Time Series Anomaly Detection")

    selected_page = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state["nav_page"]),
        key="sidebar_nav_radio",
    )
    if selected_page != st.session_state["nav_page"]:
        st.session_state["nav_page"] = selected_page

    st.divider()
    st.markdown("**Dataset Selection**")
    dataset_name = st.selectbox(
        "Benchmark Dataset",
        list(DATASET_REGISTRY.keys()),
        index=0,
        key="sidebar_dataset_select",
    )
    spec = DATASET_REGISTRY[dataset_name]

    machine_id = None
    if spec.integrated and spec.machines:
        machine_id = st.selectbox("Machine", spec.machines, index=0)
        st.markdown(f'<span class="status-badge-blue">{dataset_name} {machine_id} Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge-warn">Not Yet Integrated</span>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**Experiment & Checkpoint**")
    discovered_exps = (
        cached_discover_experiments(dataset_name=dataset_name, machine_id=machine_id)
        if spec.integrated and machine_id
        else []
    )
    if discovered_exps:
        exp_by_label = {exp["label"]: exp for exp in discovered_exps}
        ckpt_label = st.selectbox("Experiment", list(exp_by_label.keys()), index=0, key="sidebar_experiment_select")
        selected_exp = exp_by_label[ckpt_label]

        variant_options: Dict[str, Path] = {}
        if selected_exp.get("best_ckpt_path") is not None:
            variant_options["Best Validation (.pt)"] = selected_exp["best_ckpt_path"]
        if selected_exp.get("latest_ckpt_path") is not None and selected_exp.get("latest_ckpt_path") != selected_exp.get("best_ckpt_path"):
            variant_options["Latest Epoch (.pt)"] = selected_exp["latest_ckpt_path"]
        if len(variant_options) > 1:
            variant_choice = st.radio("Checkpoint Variant", list(variant_options.keys()), index=0, horizontal=True)
            selected_ckpt_path = variant_options[variant_choice]
        else:
            selected_ckpt_path = selected_exp["checkpoint_path"]
    else:
        selected_exp = None
        ckpt_label = "No checkpoints discovered"
        selected_ckpt_path = DEFAULT_BEST_CHECKPOINT

    ckpt_summary = inspect_checkpoint_summary(selected_ckpt_path)

    if ckpt_summary["exists"]:
        best_l = ckpt_summary["best_loss"]
        best_l_str = f"{best_l:.4f}" if isinstance(best_l, (int, float)) else "N/A"
        exp_status = selected_exp["status"] if selected_exp else "Unknown"
        exp_name = selected_exp["name"] if selected_exp else selected_ckpt_path.parent.name
        badge_cls = "status-badge-warn" if (selected_exp and selected_exp["is_legacy"]) else "status-badge-blue"
        st.markdown(f'<span class="{badge_cls}">{exp_status}</span>', unsafe_allow_html=True)
        st.caption(
            f"Experiment: `{exp_name}`\n\n"
            f"Path: `{ckpt_summary['rel_path']}`\n\n"
            f"Completed Epochs: **{ckpt_summary['completed_epochs']}** | Best Val Loss: **{best_l_str}**"
        )
    else:
        st.error(ckpt_summary["error"])

    st.divider()
    st.markdown(
        '<span class="status-badge-warn">Experimental Detector</span>',
        unsafe_allow_html=True,
    )
    st.caption("Inference-only mode. Training is disabled inside the dashboard.")


active_page = st.session_state["nav_page"]


# ---------------- Page A: Overview ----------------
def page_overview():
    active_target = f"{dataset_name} <code>{machine_id}</code>" if (spec.integrated and machine_id) else f"{dataset_name} (Unintegrated)"
    st.markdown(
        f"""
        <div class="eastkb-header">
            <div class="eastkb-title">EASTKB: Enhanced Anomaly Simulation &amp; Triplet Contrastive Knowledge Base</div>
            <p class="eastkb-subtitle">
                Self-supervised multivariate time-series anomaly detection architecture (Xia &amp; Mao, <em>Knowledge-Based Systems</em> 331, 2025).
                Active target: {active_target} with real checkpoint diagnostics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    epochs_done = ckpt_summary["completed_epochs"] if ckpt_summary["exists"] else 0
    best_val = ckpt_summary["best_loss"] if ckpt_summary["exists"] else None
    val_loss_text = f"{best_val:.4f}" if isinstance(best_val, (int, float)) else "Unavailable"

    auroc_text = "Unavailable"
    f1_sub = "No checkpoint loaded"
    det_status = "Unintegrated"
    det_accent = "#94A3B8"
    banner_html = ""

    if spec.integrated and machine_id and ckpt_summary["exists"]:
        ds, trainer, load_err = cached_load_dataset(dataset_name, machine_id, str(selected_ckpt_path))
        inf, inf_err = cached_inference(dataset_name, machine_id, str(selected_ckpt_path))
        if inf is not None and ds is not None and not load_err and not inf_err:
            eval_3 = evaluate_at_threshold(inf["norm_test_scores"], ds.test_labels, 3.0)
            auroc_val = inf["auroc"]
            auroc_text = f"{auroc_val:.4f}"
            f1_sub = f"Exploratory (xi=3.0): Raw F1={eval_3['f1_raw']:.4f} | PA F1={eval_3['f1_adj']:.4f}"
            det_status = "Exploratory"
            det_accent = "#FBBF24" if auroc_val >= 0.7 else "#F87171"

            if dataset_name == "SMD":
                forensic_note = (
                    "SMD <code>machine-1-1</code> is closed as an implementation &amp; diagnostic study; "
                    "the forensic audit (Epoch 40 &amp; Epoch 100) documented TrKB slot collapse, AdaptiveFusion gate saturation, "
                    "and STFE temporal collapse. Test metrics are exploratory only."
                )
            else:
                forensic_note = (
                    f"{dataset_name} <code>{machine_id}</code> checkpoint loaded from "
                    f"<code>{ckpt_summary.get('rel_path', selected_ckpt_path.name)}</code>. "
                    "Test metrics are exploratory and thresholds are not tuned on test labels."
                )
            banner_html = (
                f'<div class="banner-experimental">'
                f'<strong>Active Experiment ({ckpt_label}):</strong> '
                f'Raw Test AUROC = <code>{auroc_text}</code>, Raw F1 = <code>{eval_3["f1_raw"]:.4f}</code>, '
                f'Point-Adjusted F1 = <code>{eval_3["f1_adj"]:.4f}</code> at <code>xi = 3.0</code>. '
                f'{forensic_note}'
                f'</div>'
            )
        else:
            det_status = "Load Error"
            det_accent = "#F87171"
            banner_html = (
                f'<div class="banner-experimental">'
                f'<strong>Checkpoint / Dataset Load Issue:</strong> {load_err or inf_err}'
                f'</div>'
            )
    elif not spec.integrated:
        banner_html = (
            f'<div class="banner-unintegrated">'
            f'<strong>{spec.name} Not Integrated:</strong> {spec.notes}'
            f'</div>'
        )

    if banner_html:
        st.markdown(banner_html, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    exp_status_sub = selected_exp["status"] if selected_exp else "No discovered experiment"
    target_pts = f"{dataset_name} {machine_id} ({len(ds.test_raw):,} pts)" if (spec.integrated and machine_id and 'ds' in locals() and ds is not None) else f"{dataset_name} benchmark"

    with c1:
        render_metric_card(
            "Training Progress",
            f"{epochs_done} / 100" if ckpt_summary["exists"] else "N/A",
            exp_status_sub,
            accent="#60A5FA",
        )
    with c2:
        render_metric_card(
            "Best Validation Loss",
            val_loss_text,
            f"Achieved at Epoch {ckpt_summary.get('best_epoch', '-')}" if ckpt_summary["exists"] else "No checkpoint",
            accent="#F8FAFC",
        )
    with c3:
        render_metric_card(
            "Exploratory Test AUROC",
            auroc_text,
            target_pts,
            accent="#FBBF24",
        )
    with c4:
        render_metric_card(
            "Evaluation Status",
            det_status,
            f1_sub,
            accent=det_accent,
        )

    st.markdown("#### Architecture Pipeline Summary")
    st.markdown(
        """
        <div class="pipeline-grid">
            <div class="pipeline-box">
                <h4>1. EAS (eas.py)</h4>
                <p>Intercepts exogenous segments (&theta; &gt; 10), injects quadratic + Gaussian disturbance across d = 5 channels, and refactors windows (S1–S6).</p>
            </div>
            <div class="pipeline-arrow">&rarr;</div>
            <div class="pipeline-box">
                <h4>2. STFE (stfe.py)</h4>
                <p>Parallel Temporal-Spatial and Spatial-Temporal Transformers (D<sub>model</sub> = 64, 16 heads) fused into latent tensor Z &isin; &Ropf;<sup>B&times;16&times;128</sup>.</p>
            </div>
            <div class="pipeline-arrow">&rarr;</div>
            <div class="pipeline-box">
                <h4>3. TrKB (trkb.py)</h4>
                <p>Three 300&times;128 knowledge bases (General, Normal, Abnormal), additive similarity, adaptive fusion, and 4-term objective.</p>
            </div>
            <div class="pipeline-arrow">&rarr;</div>
            <div class="pipeline-box" style="border-top-color:#EF4444;">
                <h4 style="color:#F87171;">4. Anomaly Score</h4>
                <p>Nearest Euclidean distance to Normal KB slots, overlap-averaged to timestamps and z-normalized via validation &mu;<sub>val</sub>, &sigma;<sub>val</sub>.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        st.markdown("#### Active Dataset & Checkpoint Details")
        info_df = pd.DataFrame([
            {"Property": "Selected Dataset", "Value": f"{spec.name}" + (f" ({machine_id})" if machine_id else "")},
            {"Property": "Integration Status", "Value": spec.status_label},
            {"Property": "Checkpoint File", "Value": ckpt_summary.get("rel_path", ckpt_summary.get("path", "Unavailable"))},
            {"Property": "Checkpoint Size", "Value": f"{ckpt_summary['size_mb']} MB" if ckpt_summary["exists"] else "N/A"},
            {"Property": "Validation Calibration", "Value": f"mu={ckpt_summary['score_mean']:.4f}, sigma={ckpt_summary['score_std']:.4f}" if ckpt_summary["exists"] else "N/A"},
        ])
        st.dataframe(info_df, hide_index=True, width="stretch")

    with col_right:
        st.markdown("#### Quick Navigation")
        b1, b2 = st.columns(2)
        if b1.button("Anomaly Detection", width="stretch"):
            st.session_state["nav_page"] = "Anomaly Detection"
            st.rerun()
        if b2.button("Model Architecture", width="stretch"):
            st.session_state["nav_page"] = "Model Architecture"
            st.rerun()
        b3, b4 = st.columns(2)
        if b3.button("Training & Evaluation", width="stretch"):
            st.session_state["nav_page"] = "Training & Evaluation"
            st.rerun()
        if b4.button("Knowledge Base Explorer", width="stretch"):
            st.session_state["nav_page"] = "Knowledge Base Explorer"
            st.rerun()
        st.caption("All charts use real data from local dataset files, saved histories, and checkpoint inference.")


# ---------------- Page B: Anomaly Detection ----------------
def page_anomaly_detection():
    st.markdown(
        """
        <div class="eastkb-header">
            <div class="eastkb-title">Anomaly Detection &amp; Time-Series Inference</div>
            <p class="eastkb-subtitle">Inspect raw sensor signals, real checkpoint anomaly scores, ground-truth anomaly segments, and threshold behavior.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not spec.integrated or machine_id is None:
        render_unintegrated_dataset_panel(spec)
        return

    if not ckpt_summary["exists"]:
        st.error(f"Cannot run inference: {ckpt_summary['error']}")
        return

    ds, trainer, err = cached_load_dataset(dataset_name, machine_id, str(selected_ckpt_path))
    if err or ds is None or trainer is None:
        st.error(err or f"Failed to load {dataset_name} dataset or checkpoint.")
        return

    inf, inf_err = cached_inference(dataset_name, machine_id, str(selected_ckpt_path))
    if inf_err or inf is None:
        st.error(inf_err or "Inference failed.")
        return

    eval_ref = evaluate_at_threshold(inf["norm_test_scores"], ds.test_labels, 3.0)
    st.markdown(
        f"""
        <div class="banner-experimental">
            <strong>Exploratory Inference Notice ({ckpt_label}):</strong>
            On {dataset_name} <code>{machine_id}</code>, this checkpoint produces Exploratory Raw AUROC = <code>{inf['auroc']:.4f}</code>,
            Raw F1 = <code>{eval_ref['f1_raw']:.4f}</code>, and Point-Adjusted F1 = <code>{eval_ref['f1_adj']:.4f}</code> at <code>xi = 3.0</code>.
            Scores shown below are unmodified model outputs; thresholds are not tuned on test labels.
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_len = len(ds.test_raw)
    norm_scores = inf["norm_test_scores"]
    raw_scores = inf["raw_test_scores"]
    has_cluster = total_len > 15000
    cluster_start = 15000 if has_cluster else 0
    cluster_end = min(22000, total_len) if has_cluster else min(5000, total_len)

    # Controls row
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.0, 1.0, 1.0])
    with ctrl1:
        range_preset = st.selectbox(
            "View Preset",
            [
                f"Focus Window ({cluster_start:,} - {cluster_end:,})",
                f"Full Test Series (0 - {total_len:,})",
                f"Start Boundary (0 - {min(200, total_len)})",
                f"End Boundary ({max(0, total_len - 200):,} - {total_len:,})",
                "Custom Range",
            ],
            index=0,
        )
    with ctrl2:
        score_mode = st.radio("Score Scale", ["Normalized (z-score)", "Raw L2 Distance"], horizontal=True)
    with ctrl3:
        sensor_mode = st.radio("Sensor Scale", ["Standardized (Train Stats)", "Raw Sensor Units"], horizontal=True)
    with ctrl4:
        xi = st.slider(
            "Inspection Threshold (xi)",
            min_value=-3.0,
            max_value=3.0,
            value=3.0,
            step=0.1,
            help="Visual inspection threshold only; never tuned on test labels.",
        )

    if range_preset.startswith("Focus Window"):
        default_range = (cluster_start, cluster_end)
    elif range_preset.startswith("Full Test"):
        default_range = (0, total_len)
    elif range_preset.startswith("Start Boundary"):
        default_range = (0, min(200, total_len))
    elif range_preset.startswith("End Boundary"):
        default_range = (max(0, total_len - 200), total_len)
    else:
        default_range = (cluster_start, cluster_end)

    col_s1, col_s2 = st.columns([1.4, 1.0])
    with col_s1:
        t_start, t_end = st.slider(
            "Timestamp Range",
            min_value=0,
            max_value=total_len,
            value=default_range,
            step=50,
            disabled=(not range_preset.startswith("Custom")),
        )
    with col_s2:
        n_channels = ds.test_raw.shape[1]
        selected_sensors = st.multiselect(
            f"Sensor Channels (0-{n_channels - 1})",
            options=list(range(n_channels)),
            default=[i for i in (0, 1, 2) if i < n_channels],
            max_selections=4,
        )

    eval_res = evaluate_at_threshold(norm_scores, ds.test_labels, xi)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Raw AUROC", f"{inf['auroc']:.4f}")
    m2.metric("Raw F1 (at xi)", f"{eval_res['f1_raw']:.4f}")
    m3.metric("Point-Adjusted F1", f"{eval_res['f1_adj']:.4f}")
    m4.metric("Predicted Positives", f"{int(eval_res['pred_raw'].sum())}")
    m5.metric("True Positives (Raw)", f"{eval_res['tp']} / {int(ds.test_labels.sum())}")

    sl = slice(t_start, t_end)
    x_idx = np.arange(t_start, t_end)

    # 1. Sensor Telemetry Plot
    if selected_sensors:
        sensor_src = ds.test_scaled if sensor_mode.startswith("Standardized") else ds.test_raw
        fig_sensor = go.Figure()
        palette = ["#3B82F6", "#38BDF8", "#818CF8", "#2DD4BF"]
        for idx, ch in enumerate(selected_sensors):
            fig_sensor.add_trace(
                go.Scatter(
                    x=x_idx,
                    y=sensor_src[sl, ch],
                    mode="lines",
                    name=f"Sensor {ch}",
                    line=dict(width=1.4, color=palette[idx % len(palette)]),
                )
            )
        for seg_s, seg_e in ds.anomaly_segments:
            if seg_e > t_start and seg_s < t_end:
                fig_sensor.add_vrect(
                    x0=max(seg_s, t_start),
                    x1=min(seg_e, t_end),
                    fillcolor="rgba(239, 68, 68, 0.18)",
                    line_width=0,
                )
        apply_dark_layout(fig_sensor, f"{dataset_name} {machine_id} Telemetry ({sensor_mode})", height=320)
        fig_sensor.update_xaxes(title_text="Test Timestamp")
        fig_sensor.update_yaxes(title_text="Value")
        st.plotly_chart(fig_sensor, width="stretch")

    # 2. Anomaly Score Plot
    plot_scores = norm_scores[sl] if score_mode.startswith("Normalized") else raw_scores[sl]
    thresh_val = xi if score_mode.startswith("Normalized") else (trainer.score_mean + xi * trainer.score_std)

    fig_score = go.Figure()
    fig_score.add_trace(
        go.Scatter(
            x=x_idx,
            y=plot_scores,
            mode="lines",
            name="Anomaly Score",
            line=dict(color="#3B82F6", width=1.4),
        )
    )
    flagged_mask = eval_res["pred_raw"][sl] == 1
    if flagged_mask.any():
        fig_score.add_trace(
            go.Scatter(
                x=x_idx[flagged_mask],
                y=plot_scores[flagged_mask],
                mode="markers",
                name="Predicted Anomaly (score > xi)",
                marker=dict(color="#F59E0B", size=6, symbol="diamond"),
            )
        )
    for idx_seg, (seg_s, seg_e) in enumerate(ds.anomaly_segments):
        if seg_e > t_start and seg_s < t_end:
            fig_score.add_vrect(
                x0=max(seg_s, t_start),
                x1=min(seg_e, t_end),
                fillcolor="rgba(239, 68, 68, 0.22)",
                line_width=0,
                annotation_text="Anomaly" if idx_seg == 0 else None,
                annotation_font_color="#FCA5A5",
            )
    fig_score.add_hline(
        y=thresh_val,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"xi = {xi:.1f} ({thresh_val:.2f})",
        annotation_font_color="#FBBF24",
    )
    apply_dark_layout(fig_score, f"EASTKB Anomaly Score Over Time ({score_mode})", height=340)
    fig_score.update_xaxes(title_text="Test Timestamp")
    fig_score.update_yaxes(title_text=score_mode)
    st.plotly_chart(fig_score, width="stretch")

    # 3. Prediction vs Ground Truth Comparison
    fig_cmp = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=("Ground-Truth Anomaly Labels (y)", f"Model Prediction (score > {xi:.1f})"),
    )
    fig_cmp.add_trace(
        go.Scatter(
            x=x_idx,
            y=ds.test_labels[sl],
            mode="lines",
            fill="tozeroy",
            name="Ground Truth",
            line=dict(color="#EF4444", width=1.2),
            fillcolor="rgba(239, 68, 68, 0.3)",
        ),
        row=1,
        col=1,
    )
    fig_cmp.add_trace(
        go.Scatter(
            x=x_idx,
            y=eval_res["pred_raw"][sl],
            mode="lines",
            fill="tozeroy",
            name="Raw Prediction",
            line=dict(color="#F59E0B", width=1.2),
            fillcolor="rgba(245, 158, 11, 0.3)",
        ),
        row=2,
        col=1,
    )
    apply_dark_layout(fig_cmp, "Ground Truth vs. Model Prediction Timeline", height=280)
    fig_cmp.update_yaxes(tickvals=[0, 1], range=[-0.1, 1.2], gridcolor="#1E293B")
    fig_cmp.update_xaxes(title_text="Test Timestamp", row=2, col=1)
    st.plotly_chart(fig_cmp, width="stretch")

    col_t1, col_t2 = st.columns([1.4, 1.0])
    with col_t1:
        st.markdown("#### Paper Threshold Grid Results (No Test-Label Tuning)")
        st.dataframe(inf["threshold_table"], hide_index=True, width="stretch")
    with col_t2:
        st.markdown(f"#### Confusion Breakdown (Full Test Set at xi = {xi:.1f})")
        conf_df = pd.DataFrame([
            {"Outcome": "True Positives (TP)", "Count": eval_res["tp"]},
            {"Outcome": "False Positives (FP)", "Count": eval_res["fp"]},
            {"Outcome": "False Negatives (FN)", "Count": eval_res["fn"]},
            {"Outcome": "True Negatives (TN)", "Count": eval_res["tn"]},
        ])
        st.dataframe(conf_df, hide_index=True, width="stretch")


# ---------------- Page C: Model Architecture ----------------
def page_model_architecture():
    n_vars = spec.n_vars
    win = spec.window
    stride = spec.stride
    c_dim = spec.c_dim
    pipeline_loader = (
        "aiops_pipeline.py"
        if dataset_name == "AIOps"
        else ("asd_pipeline.py" if dataset_name == "ASD" else "smd_pipeline.py")
    )

    st.markdown(
        f"""
        <div class="eastkb-header">
            <div class="eastkb-title">EASTKB Model Architecture</div>
            <p class="eastkb-subtitle">End-to-end tensor transformations and module specifications for {spec.name} across EAS, STFE, TrKB, and Test Scoring.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="pipeline-grid">
            <div class="pipeline-box">
                <h4>Input Window X<sub>a</sub></h4>
                <p><strong>Shape:</strong> <code>(B, {win}, {n_vars})</code><br>Train-only standardized windows with stride <code>s = {stride}</code>.</p>
            </div>
            <div class="pipeline-arrow">&rarr;</div>
            <div class="pipeline-box">
                <h4>EAS (eas.py)</h4>
                <p><strong>Output:</strong> <code>X<sub>e</sub> &isin; (B, {win}, {n_vars})</code><br>Exogenous intercept (&epsilon; = {spec.epsilon}), disturbance S<sub>tr</sub> on {spec.d_dims} dims, refactor.</p>
            </div>
            <div class="pipeline-arrow">&rarr;</div>
            <div class="pipeline-box">
                <h4>Parallel STFE (stfe.py)</h4>
                <p><strong>Output:</strong> <code>Z &isin; (B, {win}, {c_dim})</code><br>TS + ST dual-path Transformers (D<sub>model</sub> = 64, {spec.heads} heads) + Linear({c_dim}, {c_dim}).</p>
            </div>
            <div class="pipeline-arrow">&rarr;</div>
            <div class="pipeline-box">
                <h4>TrKB (trkb.py)</h4>
                <p><strong>Memory:</strong> <code>3 &times; (300, {c_dim})</code><br>Additive similarity &Theta;, adaptive fusion &gamma;, &beta;, and cross-query linear head.</p>
            </div>
            <div class="pipeline-arrow">&rarr;</div>
            <div class="pipeline-box" style="border-top-color:#EF4444;">
                <h4 style="color:#F87171;">Anomaly Score</h4>
                <p><strong>Output:</strong> <code>(T,)</code><br><code>min<sub>s</sub> ||z<sub>t</sub> - &pi;<sub>s</sub><sup>nor</sup>||<sub>2</sub></code> overlap-averaged and z-normalized.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f"#### Exact Tensor Shapes & Hyperparameters ({spec.name} Configuration)")
    arch_rows = [
        {"Stage": f"Dataset Pipeline ({pipeline_loader})", "Input Shape": f"(T, {n_vars})", "Output Shape": f"(B, {win}, {n_vars})", "Key Implementation Details": "80/20 chronological split; train-only standardization; zero-variance clamp; tail-covering windows"},
        {"Stage": "EAS (eas.py)", "Input Shape": f"(B, {win}, {n_vars})", "Output Shape": f"(B, {win}, {n_vars})", "Key Implementation Details": f"epsilon={spec.epsilon}, d_dims={spec.d_dims}, phi=1.0, noise_std=0.1; synthesizes S1-S6 anomalies from global donor pool"},
        {"Stage": "STFE Temporal-Spatial Path (stfe.py)", "Input Shape": f"(B, {win}, {n_vars})", "Output Shape": f"(B, {win}, 64)", "Key Implementation Details": f"Linear({n_vars}->64)+PE -> Temporal Transformer(64,{spec.heads}h) -> Transpose(64,{win})+PE -> Spatial Transformer({win},{spec.heads}h)"},
        {"Stage": "STFE Spatial-Temporal Path (stfe.py)", "Input Shape": f"(B, {win}, {n_vars})", "Output Shape": f"(B, {win}, 64)", "Key Implementation Details": f"Transpose({n_vars},{win})+PE -> Spatial Transformer({win},{spec.heads}h) -> Transpose({win},{n_vars}) -> Linear({n_vars}->64)+PE -> Temporal Transformer"},
        {"Stage": "STFE Fusion (stfe.py)", "Input Shape": f"2 x (B, {win}, 64)", "Output Shape": f"(B, {win}, {c_dim})", "Key Implementation Details": f"Concat along last dim -> Linear({c_dim}, {c_dim})"},
        {"Stage": "TrKB Knowledge Read (trkb.py)", "Input Shape": f"(B, {win}, {c_dim})", "Output Shape": f"Z_hat (B, {win}, {c_dim}), Theta (B, {win}, 300)", "Key Implementation Details": f"Three unit-normalized (300, {c_dim}) bases: General, Normal, Abnormal; Bahdanau tanh additive similarity"},
        {"Stage": "Adaptive Fusion & Cross-Query Head (trkb.py)", "Input Shape": f"2 x (B, {win}, {c_dim})", "Output Shape": "Logits (B,)", "Key Implementation Details": f"Linear({2 * c_dim}->2)+Softmax gates specific vs general; cross-query read for L_cls; mean-pool over L={win} -> Linear({c_dim}->1)"},
        {"Stage": "Multi-Term Objective & Calibration (trkb.py)", "Input Shape": "Z_norm, Z_abn", "Output Shape": "Scalar Loss", "Key Implementation Details": "Includes L_spar, L_balance (batch-marginal entropy), L_contrast, L_diversity, L_align, and L_cls; step_score_mean validation calibration"},
    ]
    st.dataframe(pd.DataFrame(arch_rows), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### STFE Diagram (Saved Artifact)")
        if STFE_DIAGRAM.exists():
            st.image(str(STFE_DIAGRAM), caption="Dual-Path STFE Diagram (stfe_architecture.png)", width="stretch")
        else:
            st.info("Saved diagram stfe_architecture.png not found.")
    with c2:
        st.markdown("#### EAS Disturbance Samples (Saved Artifact)")
        if EAS_PLOT.exists():
            st.image(str(EAS_PLOT), caption="Original vs. EAS Augmented Windows (eas_visualizations.png)", width="stretch")
        else:
            st.info("Saved plot eas_visualizations.png not found.")


# ---------------- Page D: Training & Evaluation ----------------
def page_training_evaluation():
    target_desc = f"{dataset_name} {machine_id}" if (spec.integrated and machine_id) else dataset_name
    st.markdown(
        f"""
        <div class="eastkb-header">
            <div class="eastkb-title">Training Curves &amp; Evaluation Artifacts</div>
            <p class="eastkb-subtitle">Verified training loss logs and post-training evaluation for <strong>{target_desc}</strong> ({ckpt_label}).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if selected_exp is not None:
        h_json = selected_exp.get("history_json_path")
        h_csv = selected_exp.get("history_csv_path")
        if h_json is not None or h_csv is not None:
            hist_meta, hist_df, hist_err = load_training_history(
                json_path=h_json if h_json is not None else Path("__missing__.json"),
                csv_path=h_csv if h_csv is not None else Path("__missing__.csv"),
            )
        else:
            hist_meta, hist_df, hist_err = None, None, "No training history JSON or CSV found in the selected experiment directory."
    else:
        hist_meta, hist_df, hist_err = None, None, "No experiment selected."

    if hist_err and hist_df is None:
        st.info(hist_err)
    elif hist_df is not None and not hist_df.empty:
        completed = int(hist_meta.get("completed_epochs", len(hist_df))) if hist_meta else len(hist_df)
        target_ep = int(hist_meta.get("epochs_target", completed)) if hist_meta else completed
        best_ep = int(hist_meta.get("best_epoch", int(hist_df.loc[hist_df["val_loss"].idxmin(), "epoch"]))) if hist_meta else int(hist_df.loc[hist_df["val_loss"].idxmin(), "epoch"])
        best_vl = float(hist_meta.get("best_val_loss", hist_df["val_loss"].min())) if hist_meta else float(hist_df["val_loss"].min())
        total_sec = float(hist_df["duration"].sum()) if "duration" in hist_df.columns else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Completed Epochs", f"{completed} / {max(completed, target_ep)}")
        c2.metric("Best Validation Loss", f"{best_vl:.4f}", f"Epoch {best_ep}")
        c3.metric("Final Train Class Loss", f"{hist_df['train_cls'].iloc[-1]:.4f}" if "train_cls" in hist_df.columns else "N/A")
        c4.metric("Total Compute Time", f"{total_sec / 60.0:.1f} min" if total_sec > 0 else "N/A")

        show_archived = False
        if dataset_name == "SMD":
            show_archived = st.checkbox("Overlay archived interrupted run (task-588, Epochs 1-14)", value=False)
        arch_df = load_archived_task588_csv() if show_archived else None

        col_l, col_r = st.columns(2)
        with col_l:
            fig_tot = go.Figure()
            fig_tot.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines+markers", name="Train Total Loss", line=dict(color="#3B82F6", width=2)))
            fig_tot.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines+markers", name="Val Total Loss", line=dict(color="#38BDF8", width=2, dash="dash")))
            if arch_df is not None and not arch_df.empty:
                fig_tot.add_trace(go.Scatter(x=arch_df["epoch"], y=arch_df["val_loss"], mode="lines", name="Archived task-588 Val", line=dict(color="#94A3B8", width=1.5, dash="dot")))
            apply_dark_layout(fig_tot, "Total Training & Validation Loss", height=360)
            fig_tot.update_xaxes(title_text="Epoch")
            fig_tot.update_yaxes(title_text="Loss")
            st.plotly_chart(fig_tot, width="stretch")

        with col_r:
            fig_comp = go.Figure()
            comp_specs = [
                ("train_spar", "Sparsity (L_spar)", "#3B82F6"),
                ("train_balance", "Balance (L_balance)", "#A855F7"),
                ("train_cont", "Contrastive (L_contrast)", "#818CF8"),
                ("train_cls", "Classification (L_cls)", "#F59E0B"),
                ("train_div", "Diversity (L_diversity)", "#2DD4BF"),
                ("train_align", "Alignment (L_align)", "#FB7185"),
            ]
            for col_name, label, color in comp_specs:
                if col_name in hist_df.columns:
                    fig_comp.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df[col_name], mode="lines+markers", name=label, line=dict(color=color, width=2)))
            apply_dark_layout(fig_comp, "Individual Loss Components Across Epochs", height=360)
            fig_comp.update_xaxes(title_text="Epoch")
            fig_comp.update_yaxes(title_text="Component Value")
            st.plotly_chart(fig_comp, width="stretch")

        entropy_cols = [
            ("h_tok_nor", "H_tok Normal", "#3B82F6", "solid"),
            ("h_marg_nor", "H_marg Normal", "#93C5FD", "dash"),
            ("h_tok_abn", "H_tok Abnormal", "#EF4444", "solid"),
            ("h_marg_abn", "H_marg Abnormal", "#FCA5A5", "dash"),
            ("h_tok_gen", "H_tok General", "#38BDF8", "solid"),
            ("h_marg_gen", "H_marg General", "#BAE6FD", "dash"),
        ]
        if any(col_name in hist_df.columns for col_name, _, _, _ in entropy_cols):
            fig_ent = go.Figure()
            for col_name, label, color, dash in entropy_cols:
                if col_name in hist_df.columns:
                    fig_ent.add_trace(
                        go.Scatter(
                            x=hist_df["epoch"],
                            y=hist_df[col_name],
                            mode="lines",
                            name=label,
                            line=dict(color=color, width=2, dash=dash),
                        )
                    )
            apply_dark_layout(fig_ent, "KB Attention Entropy Trajectories (Per-Token H_tok vs Batch-Marginal H_marg)", height=340)
            fig_ent.update_xaxes(title_text="Epoch")
            fig_ent.update_yaxes(title_text="Shannon Entropy (nats)")
            st.plotly_chart(fig_ent, width="stretch")

        with st.expander("View Per-Epoch Training History Table"):
            st.dataframe(hist_df, hide_index=True, width="stretch")

    st.divider()
    st.markdown(f"#### Post-Training Evaluation & Score Distributions ({target_desc})")
    if not spec.integrated or machine_id is None:
        render_unintegrated_dataset_panel(spec)
    elif not ckpt_summary["exists"]:
        st.warning(ckpt_summary["error"])
    else:
        inf, inf_err = cached_inference(dataset_name, machine_id, str(selected_ckpt_path))
        if inf_err or inf is None:
            st.warning(inf_err or "Checkpoint inference unavailable.")
        else:
            st.dataframe(inf["threshold_table"], hide_index=True, width="stretch")

            ds, trainer, _ = cached_load_dataset(dataset_name, machine_id, str(selected_ckpt_path))
            if ds is not None and trainer is not None:
                norm_test = inf["norm_test_scores"]
                labels = ds.test_labels.astype(bool)
                zoom_interior = st.checkbox("Zoom histogram to interior [-2.5, 2.0]", value=True)
                fig_hist = go.Figure()
                if zoom_interior:
                    bins_spec = dict(start=-2.5, end=2.0, size=0.08)
                else:
                    bins_spec = dict(start=float(norm_test.min()), end=float(norm_test.max()) + 0.1, size=0.25)

                fig_hist.add_trace(
                    go.Histogram(
                        x=norm_test[~labels],
                        histnorm="probability density",
                        xbins=bins_spec,
                        name=f"Normal Test Points (n={(~labels).sum()})",
                        marker_color="rgba(59, 130, 246, 0.55)",
                    )
                )
                fig_hist.add_trace(
                    go.Histogram(
                        x=norm_test[labels],
                        histnorm="probability density",
                        xbins=bins_spec,
                        name=f"Anomalous Test Points (n={labels.sum()})",
                        marker_color="rgba(239, 68, 68, 0.55)",
                    )
                )
                fig_hist.add_vline(x=1.5, line_dash="dash", line_color="#F59E0B", annotation_text="xi=1.5")
                fig_hist.add_vline(x=3.0, line_dash="dot", line_color="#F8FAFC", annotation_text="xi=3.0")
                apply_dark_layout(fig_hist, f"Test Normalized Score Distribution (Exploratory AUROC = {inf['auroc']:.4f})", height=360)
                fig_hist.update_layout(barmode="overlay")
                fig_hist.update_xaxes(title_text="Normalized Score (z-score vs Val)")
                fig_hist.update_yaxes(title_text="Density")
                st.plotly_chart(fig_hist, width="stretch")

    loss_plot = selected_exp.get("loss_plot_path") if selected_exp else None
    show_diag = (dataset_name == "SMD" and DIAGNOSIS_PLOT.exists())
    if (loss_plot is not None and Path(loss_plot).exists()) or show_diag:
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            if loss_plot is not None and Path(loss_plot).exists():
                st.image(str(loss_plot), caption=f"Saved Training Loss Curves ({Path(loss_plot).name})", width="stretch")
        with col_img2:
            if show_diag:
                st.image(str(DIAGNOSIS_PLOT), caption="Diagnostic Score & Norm Analysis (anomaly_diagnosis_plots.png)", width="stretch")


# ---------------- Page E: Knowledge Base Explorer ----------------
def page_kb_explorer():
    st.markdown(
        """
        <div class="eastkb-header">
            <div class="eastkb-title">Triplet Knowledge Base (TrKB) Explorer</div>
            <p class="eastkb-subtitle">Inspect actual learned slot prototypes (General, Normal, Abnormal), attention weights &Theta;, norms, and adaptive fusion gate weights.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not spec.integrated or machine_id is None:
        render_unintegrated_dataset_panel(spec)
        return

    if not ckpt_summary["exists"]:
        st.error(f"Checkpoint unavailable: {ckpt_summary['error']}")
        return

    kb, err = cached_kb_explorer(dataset_name, machine_id, str(selected_ckpt_path))
    if err or kb is None:
        st.error(err or "Could not extract Knowledge Base state.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Slots per Knowledge Base", f"{kb['slots']} (900 total)")
    c2.metric("Slot Dimension (C)", kb["c_dim"])
    c3.metric(
        "Adaptive Gate gamma (Specific)",
        f"{kb['gate_weights']['normal_branch_gamma_val']:.4f}",
        f"beta (General) = {kb['gate_weights']['normal_branch_beta_val']:.4f}",
    )
    c4.metric(
        "Max Uniform Entropy",
        f"{kb['entropies']['max_uniform']:.4f}",
        f"General KB actual: {kb['entropies']['val']['General KB']:.4f}",
    )

    max_u = kb["entropies"]["max_uniform"]
    h_gen = kb["entropies"]["val"]["General KB"]
    h_nor = kb["entropies"]["val"]["Normal KB"]
    h_abn = kb["entropies"]["val"]["Abnormal KB"]

    def _classify_entropy(h_val: float) -> str:
        if h_val < 0.5:
            return f"collapsed ({h_val:.4f} nats)"
        if h_val < 0.9 * max_u:
            return f"concentrated ({h_val:.4f} nats)"
        return f"near-uniform ({h_val:.4f} nats)"

    st.markdown(
        f"""
        <div class="banner-experimental">
            <strong>Observed Memory Behavior ({dataset_name} {machine_id} — {ckpt_label}):</strong>
            On validation normal windows, <strong>General KB</strong> is {_classify_entropy(h_gen)},
            <strong>Normal KB</strong> is {_classify_entropy(h_nor)}, and
            <strong>Abnormal KB</strong> is {_classify_entropy(h_abn)} (max uniform = <code>{max_u:.4f}</code> nats).
            Mean branch logits on validation normal inputs are <code>{kb['branch_logits']['normal_branch_on_val']:.3f}</code> (Normal branch)
            and <code>{kb['branch_logits']['abnormal_branch_on_val']:.3f}</code> (Abnormal branch).
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_type = st.radio(
        "Query Input Batch for Attention Inspection",
        ["Validation Normal Windows", "Test Anomaly Windows"],
        horizontal=True,
    )
    attn_dict = kb["attention_mean_val"] if sample_type.startswith("Validation") else kb["attention_mean_anom"]
    ent_dict = kb["entropies"]["val"] if sample_type.startswith("Validation") else kb["entropies"]["test_anom"]

    # 1. Attention Distributions across 300 slots for Normal, Abnormal, General KBs
    slot_ids = np.arange(kb["slots"])
    fig_attn = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            f"General KB (H = {ent_dict['General KB']:.4f})",
            f"Normal KB (H = {ent_dict['Normal KB']:.4f})",
            f"Abnormal KB (H = {ent_dict['Abnormal KB']:.4f})",
        ),
    )
    fig_attn.add_trace(go.Bar(x=slot_ids, y=attn_dict["General KB"], name="General KB", marker_color="#38BDF8"), row=1, col=1)
    fig_attn.add_trace(go.Bar(x=slot_ids, y=attn_dict["Normal KB"], name="Normal KB", marker_color="#3B82F6"), row=1, col=2)
    fig_attn.add_trace(go.Bar(x=slot_ids, y=attn_dict["Abnormal KB"], name="Abnormal KB", marker_color="#EF4444"), row=1, col=3)
    apply_dark_layout(fig_attn, f"Mean Softmax Attention Weight Across 300 Slots ({sample_type})", height=340)
    fig_attn.update_xaxes(title_text="Slot Index (0-299)")
    fig_attn.update_yaxes(title_text="Mean Attention Weight", row=1, col=1)
    st.plotly_chart(fig_attn, width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        # 2. Adaptive Fusion Gate Weights & Branch Logits
        gate_df = pd.DataFrame([
            {
                "Branch": "Normal Branch (Pi_nor + Pi_gen)",
                "Input": "Validation Normal",
                "gamma (Specific Weight)": round(kb["gate_weights"]["normal_branch_gamma_val"], 4),
                "beta (General Weight)": round(kb["gate_weights"]["normal_branch_beta_val"], 4),
                "Mean Logit": round(kb["branch_logits"]["normal_branch_on_val"], 4),
            },
            {
                "Branch": "Normal Branch (Pi_nor + Pi_gen)",
                "Input": "Test Anomaly",
                "gamma (Specific Weight)": round(kb["gate_weights"]["normal_branch_gamma_anom"], 4),
                "beta (General Weight)": round(1.0 - kb["gate_weights"]["normal_branch_gamma_anom"], 4),
                "Mean Logit": round(kb["branch_logits"]["normal_branch_on_anom"], 4),
            },
            {
                "Branch": "Abnormal Branch (Pi_abn + Pi_gen)",
                "Input": "Validation Normal",
                "gamma (Specific Weight)": round(kb["gate_weights"]["abnormal_branch_gamma_val"], 4),
                "beta (General Weight)": round(kb["gate_weights"]["abnormal_branch_beta_val"], 4),
                "Mean Logit": round(kb["branch_logits"]["abnormal_branch_on_val"], 4),
            },
            {
                "Branch": "Abnormal Branch (Pi_abn + Pi_gen)",
                "Input": "Test Anomaly",
                "gamma (Specific Weight)": round(kb["gate_weights"]["abnormal_branch_gamma_anom"], 4),
                "beta (General Weight)": round(1.0 - kb["gate_weights"]["abnormal_branch_gamma_anom"], 4),
                "Mean Logit": round(kb["branch_logits"]["abnormal_branch_on_anom"], 4),
            },
        ])
        st.markdown("#### Adaptive Fusion Gate & Classification Logits")
        st.dataframe(gate_df, hide_index=True, width="stretch")

        # L2 Norm Comparison Histogram
        fig_norm = go.Figure()
        fig_norm.add_trace(go.Histogram(x=kb["kb_norms"]["Normal KB"], histnorm="probability density", name="Normal KB ||pi||", marker_color="rgba(59, 130, 246, 0.65)"))
        fig_norm.add_trace(go.Histogram(x=kb["kb_norms"]["Abnormal KB"], histnorm="probability density", name="Abnormal KB ||pi||", marker_color="rgba(239, 68, 68, 0.55)"))
        fig_norm.add_trace(go.Histogram(x=kb["kb_norms"]["General KB"], histnorm="probability density", name="General KB ||pi||", marker_color="rgba(56, 189, 248, 0.55)"))
        fig_norm.add_trace(go.Histogram(x=kb["stfe_val_norms"], histnorm="probability density", name="STFE ||Z_val||", marker_color="rgba(245, 158, 11, 0.6)"))
        apply_dark_layout(fig_norm, "Slot Norms vs. STFE Output Norms (C = 128)", height=320)
        fig_norm.update_layout(barmode="overlay")
        fig_norm.update_xaxes(title_text="L2 Vector Norm")
        fig_norm.update_yaxes(title_text="Density")
        st.plotly_chart(fig_norm, width="stretch")

    with col_right:
        # 3. 2D PCA Projection of 900 Knowledge Prototypes
        pca = kb["pca_coords"]
        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter(x=pca["Normal KB"][:, 0], y=pca["Normal KB"][:, 1], mode="markers", name="Normal KB (300)", marker=dict(size=6, color="#3B82F6", opacity=0.75)))
        fig_pca.add_trace(go.Scatter(x=pca["Abnormal KB"][:, 0], y=pca["Abnormal KB"][:, 1], mode="markers", name="Abnormal KB (300)", marker=dict(size=6, color="#EF4444", opacity=0.75)))
        fig_pca.add_trace(go.Scatter(x=pca["General KB"][:, 0], y=pca["General KB"][:, 1], mode="markers", name="General KB (300)", marker=dict(size=6, color="#38BDF8", opacity=0.75)))
        apply_dark_layout(
            fig_pca,
            f"2D PCA of 900 Knowledge Prototypes (PC1 {pca['var_pc1']:.1f}%, PC2 {pca['var_pc2']:.1f}%)",
            height=460,
        )
        fig_pca.update_xaxes(title_text="PC1")
        fig_pca.update_yaxes(title_text="PC2")
        st.plotly_chart(fig_pca, width="stretch")

        st.caption(
            f"Inter-KB mean pairwise L2 distances — Normal↔Abnormal: {kb['inter_kb_l2']['normal_to_abnormal_mean']:.3f}, "
            f"Normal↔General: {kb['inter_kb_l2']['normal_to_general_mean']:.3f}, "
            f"Abnormal↔General: {kb['inter_kb_l2']['abnormal_to_general_mean']:.3f}."
        )

    st.divider()
    st.markdown("#### STFE Temporal Representation Diagnostics (Validation Only)")
    stfe_diag, stfe_err = cached_stfe_diagnostics(dataset_name, machine_id, str(selected_ckpt_path))
    if stfe_err or stfe_diag is None:
        st.warning(stfe_err or "STFE validation diagnostics unavailable.")
    else:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Adjacent-Step Cosine", f"{stfe_diag['adj_step_cos_mean']:.4f}", "Mean cos(z_t, z_{t+1})")
        s2.metric("Span (0 vs 15) Cosine", f"{stfe_diag['span_0_15_cos_mean']:.4f}", "Mean cos(z_0, z_15)")
        s3.metric("Intra-Window Variance", f"{stfe_diag['intra_win_var']:.6f}", f"Inter-window: {stfe_diag['inter_win_var']:.6f}")
        s4.metric("TS / ST Fusion Ratio", f"{stfe_diag['ts_to_st_ratio_pct']:.2f}%", f"||TS||={stfe_diag['out_ts_norm']:.3f} vs ||ST||={stfe_diag['out_st_norm']:.3f}")
        st.caption(
            f"Computed strictly on {stfe_diag['n_val_windows']} validation windows (no test data or labels accessed). "
            f"Latent ||Z|| mean={stfe_diag['z_norm_mean']:.4f} (std={stfe_diag['z_norm_std']:.4f})."
        )


if active_page == "Overview":
    page_overview()
elif active_page == "Anomaly Detection":
    page_anomaly_detection()
elif active_page == "Model Architecture":
    page_model_architecture()
elif active_page == "Training & Evaluation":
    page_training_evaluation()
elif active_page == "Knowledge Base Explorer":
    page_kb_explorer()
