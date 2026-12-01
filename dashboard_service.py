"""Backend service layer for the EASTKB Streamlit Dashboard.

Strictly reuses existing repository modules (smd_pipeline.py, eastkb_system.py,
eastkb.py) without duplicating model math, altering architecture/weights, or
triggering training. All paths resolve relative to the project root directory.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json

import numpy as np
import pandas as pd
import torch

from eastkb import point_adjust, precision_recall_f1
from eastkb_system import EASTKBSystemConfig, EASTKBTrainer
from smd_pipeline import SMDDataset, load_smd_dataset


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "eastkb_smd_machine-1-1"
DEFAULT_BEST_CHECKPOINT = DEFAULT_CHECKPOINT_DIR / "eastkb_best_machine-1-1.pt"
DEFAULT_LATEST_CHECKPOINT = DEFAULT_CHECKPOINT_DIR / "eastkb_latest_machine-1-1.pt"
DEFAULT_HISTORY_JSON = DEFAULT_CHECKPOINT_DIR / "training_history.json"
DEFAULT_HISTORY_CSV = DEFAULT_CHECKPOINT_DIR / "training_history.csv"
DEFAULT_LOSS_PLOT = DEFAULT_CHECKPOINT_DIR / "training_loss_curves.png"
DIAGNOSIS_PLOT = PROJECT_ROOT / "anomaly_diagnosis_plots.png"
STFE_DIAGRAM = PROJECT_ROOT / "stfe_architecture.png"
EAS_PLOT = PROJECT_ROOT / "eas_visualizations.png"
LEGACY_1EPOCH_CKPT = PROJECT_ROOT / "checkpoints" / "eastkb_best_machine-1-1.pt"
ARCHIVED_TASK588_CSV = PROJECT_ROOT / "checkpoints" / "task588_interrupted_history.csv"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    integrated: bool
    machines: List[str]
    n_vars: int
    window: int
    stride: int
    batch_size: int
    heads: int
    epsilon: int
    d_dims: int
    c_dim: int
    status_label: str
    notes: str


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    "SMD": DatasetSpec(
        name="SMD",
        integrated=True,
        machines=["machine-1-1"],
        n_vars=38,
        window=16,
        stride=4,
        batch_size=128,
        heads=16,
        epsilon=10,
        d_dims=5,
        c_dim=128,
        status_label="Integrated (machine-1-1, Epoch 23 Checkpoint)",
        notes="Local files verified under data/SMD/; 80/20 chronological split and train-only standardization.",
    ),
    "MSL": DatasetSpec(
        name="MSL",
        integrated=False,
        machines=[],
        n_vars=55,
        window=16,
        stride=4,
        batch_size=32,
        heads=16,
        epsilon=10,
        d_dims=5,
        c_dim=128,
        status_label="Not yet integrated / not evaluated",
        notes="Paper Table 1 target: 55 variables, stride 4, 16 heads. No local dataset or checkpoint yet.",
    ),
    "SWaT": DatasetSpec(
        name="SWaT",
        integrated=False,
        machines=[],
        n_vars=51,
        window=16,
        stride=4,
        batch_size=128,
        heads=16,
        epsilon=10,
        d_dims=5,
        c_dim=128,
        status_label="Not yet integrated / not evaluated",
        notes="Paper Table 1 target: 51 variables, stride 4, 16 heads. No local dataset or checkpoint yet.",
    ),
    "UCR": DatasetSpec(
        name="UCR",
        integrated=False,
        machines=[],
        n_vars=1,
        window=16,
        stride=4,
        batch_size=32,
        heads=4,
        epsilon=10,
        d_dims=1,
        c_dim=64,
        status_label="Not yet integrated / not evaluated",
        notes="Paper Table 1 target: univariate (1 variable), stride 4, D_model=32 (C=64), 4 heads.",
    ),
    "AIOps": DatasetSpec(
        name="AIOps",
        integrated=False,
        machines=[],
        n_vars=1,
        window=16,
        stride=8,
        batch_size=32,
        heads=4,
        epsilon=10,
        d_dims=1,
        c_dim=64,
        status_label="Not yet integrated / not evaluated",
        notes="Paper Table 1 target: univariate (1 variable), stride 8, D_model=32 (C=64), 4 heads.",
    ),
    "ASD": DatasetSpec(
        name="ASD",
        integrated=False,
        machines=[],
        n_vars=19,
        window=16,
        stride=8,
        batch_size=128,
        heads=4,
        epsilon=5,
        d_dims=15,
        c_dim=128,
        status_label="Not yet integrated / not evaluated",
        notes="Paper Table 1 target: 19 variables, stride 8, epsilon=5, d=15, 4 heads.",
    ),
}


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Computes exact ROC-AUC via trapezoidal integration without external dependencies."""
    y = np.asarray(labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    tpr = np.cumsum(y_sorted) / float(n_pos)
    fpr = np.cumsum(1.0 - y_sorted) / float(n_neg)
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(tpr, fpr))
    return float(np.trapz(tpr, fpr))


def load_training_history(
    json_path: Path = DEFAULT_HISTORY_JSON,
    csv_path: Path = DEFAULT_HISTORY_CSV,
) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame], Optional[str]]:
    """Loads saved training history JSON and CSV gracefully."""
    meta: Optional[Dict[str, Any]] = None
    df: Optional[pd.DataFrame] = None
    errors: List[str] = []

    if json_path.exists():
        try:
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and isinstance(meta.get("history"), list):
                df = pd.DataFrame(meta["history"])
        except Exception as exc:
            errors.append(f"Failed to read {json_path.name}: {exc}")
    else:
        errors.append(f"History JSON not found at {json_path}")

    if df is None and csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            errors.append(f"Failed to read {csv_path.name}: {exc}")
    elif df is None and not csv_path.exists():
        errors.append(f"History CSV not found at {csv_path}")

    err_msg = "; ".join(errors) if (df is None and errors) else None
    return meta, df, err_msg


def load_archived_task588_csv() -> Optional[pd.DataFrame]:
    """Loads the archived 14-epoch interrupted run history CSV if present."""
    if not ARCHIVED_TASK588_CSV.exists():
        return None
    try:
        return pd.read_csv(ARCHIVED_TASK588_CSV)
    except Exception:
        return None


def inspect_checkpoint_summary(ckpt_path: Path = DEFAULT_BEST_CHECKPOINT) -> Dict[str, Any]:
    """Reads lightweight checkpoint metadata without running inference."""
    if not ckpt_path.exists():
        return {"exists": False, "path": str(ckpt_path), "error": f"Checkpoint not found: {ckpt_path}"}
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        history = payload.get("history", [])
        return {
            "exists": True,
            "path": str(ckpt_path),
            "rel_path": str(ckpt_path.relative_to(PROJECT_ROOT)) if ckpt_path.is_relative_to(PROJECT_ROOT) else str(ckpt_path),
            "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
            "completed_epochs": int(payload.get("completed_epochs", len(history))),
            "best_epoch": int(payload.get("best_epoch", len(history))),
            "best_loss": payload.get("best_loss"),
            "score_mean": float(payload.get("score_mean", 0.0)),
            "score_std": float(payload.get("score_std", 1.0)),
            "config": payload.get("config", {}),
            "history_len": len(history),
            "error": None,
        }
    except Exception as exc:
        return {"exists": False, "path": str(ckpt_path), "error": f"Failed to load checkpoint: {exc}"}


def load_smd_and_trainer(
    machine_id: str = "machine-1-1",
    ckpt_path: Path = DEFAULT_BEST_CHECKPOINT,
) -> Tuple[Optional[SMDDataset], Optional[EASTKBTrainer], Optional[str]]:
    """Loads validated SMD dataset and restores the trained EASTKBTrainer checkpoint."""
    if not ckpt_path.exists():
        return None, None, f"Checkpoint file missing: {ckpt_path}"

    try:
        ds = load_smd_dataset(machine=machine_id, data_dir=PROJECT_ROOT / "data" / "SMD")
    except Exception as exc:
        return None, None, f"Failed to load SMD {machine_id}: {exc}"

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_cfg = payload.get("config", {})
        cfg = EASTKBSystemConfig(
            dataset_name=raw_cfg.get("dataset_name", "SMD"),
            machine_id=raw_cfg.get("machine_id", machine_id),
            n_vars=int(raw_cfg.get("n_vars", 38)),
            window=int(raw_cfg.get("window", 16)),
            stride=int(raw_cfg.get("stride", 4)),
            d_model=int(raw_cfg.get("d_model", 64)),
            heads=int(raw_cfg.get("heads", 16)),
            layers=int(raw_cfg.get("layers", 1)),
            dropout=float(raw_cfg.get("dropout", 0.1)),
            slots=int(raw_cfg.get("slots", 300)),
            c_dim=int(raw_cfg.get("c_dim", 128)),
            tau=float(raw_cfg.get("tau", 0.5)),
            lambdas=tuple(raw_cfg.get("lambdas", (0.5, 1.0, 0.5, 1.0))),
            contrast_mode=raw_cfg.get("contrast_mode", "self_augment"),
            normalize_representations=bool(raw_cfg.get("normalize_representations", False)),
            use_cross_query_cls=bool(raw_cfg.get("use_cross_query_cls", False)),
            lambda_balance=float(raw_cfg.get("lambda_balance", 0.0)),
            lambda_align=float(raw_cfg.get("lambda_align", 0.0)),
            epsilon=int(raw_cfg.get("epsilon", 10)),
            d_dims=int(raw_cfg.get("d_dims", 5)),
            phi=float(raw_cfg.get("phi", 1.0)),
            noise_std=float(raw_cfg.get("noise_std", 0.1)),
            lr=float(raw_cfg.get("lr", 1e-4)),
            batch_size=int(raw_cfg.get("batch_size", 128)),
            epochs=int(raw_cfg.get("epochs", 100)),
            patience=int(raw_cfg.get("patience", 5)),
            seed=int(raw_cfg.get("seed", 42)),
            device="cpu",
        )
        trainer = EASTKBTrainer(cfg)
        trainer.load_checkpoint(ckpt_path, verbose=False)
        trainer.model.eval()
        return ds, trainer, None
    except Exception as exc:
        return None, None, f"Failed to restore EASTKB checkpoint {ckpt_path.name}: {exc}"


def run_smd_inference(ds: SMDDataset, trainer: EASTKBTrainer) -> Dict[str, Any]:
    """Executes actual inference on SMD validation and test sets using the loaded checkpoint."""
    raw_val_scores = trainer.compute_window_scores(
        ds.val_windows, ds.val_starts, len(ds.val_split_raw)
    )
    norm_val_scores = (raw_val_scores - trainer.score_mean) / trainer.score_std

    raw_test_scores = trainer.compute_window_scores(
        ds.test_windows, ds.test_starts, len(ds.test_raw)
    )
    norm_test_scores = (raw_test_scores - trainer.score_mean) / trainer.score_std

    auroc = compute_auroc(norm_test_scores, ds.test_labels)
    interior = slice(ds.test_starts[0] + 16, len(ds.test_raw) - 16)
    auroc_interior = compute_auroc(norm_test_scores[interior], ds.test_labels[interior])

    threshold_rows: List[Dict[str, Any]] = []
    for xi in (1.5, 2.0, 2.5, 3.0):
        pred = (norm_test_scores > xi).astype(int)
        p_raw, r_raw, f1_raw = precision_recall_f1(pred, ds.test_labels, adjust=False)
        p_adj, r_adj, f1_adj = precision_recall_f1(pred, ds.test_labels, adjust=True)
        threshold_rows.append({
            "Threshold (xi)": xi,
            "Pred Positive Points": int(pred.sum()),
            "True Positives (Raw)": int(((pred == 1) & (ds.test_labels == 1)).sum()),
            "Raw Precision": round(p_raw, 4),
            "Raw Recall": round(r_raw, 4),
            "Raw F1": round(f1_raw, 4),
            "PA Precision": round(p_adj, 4),
            "PA Recall": round(r_adj, 4),
            "PA F1": round(f1_adj, 4),
        })

    return {
        "raw_val_scores": raw_val_scores,
        "norm_val_scores": norm_val_scores,
        "raw_test_scores": raw_test_scores,
        "norm_test_scores": norm_test_scores,
        "auroc": auroc,
        "auroc_interior": auroc_interior,
        "threshold_table": pd.DataFrame(threshold_rows),
    }


def evaluate_at_threshold(
    norm_test_scores: np.ndarray,
    test_labels: np.ndarray,
    xi: float,
) -> Dict[str, Any]:
    """Evaluates raw and point-adjusted predictions for a single threshold."""
    pred_raw = (norm_test_scores > xi).astype(int)
    pred_adj = point_adjust(pred_raw, test_labels)
    p_raw, r_raw, f1_raw = precision_recall_f1(pred_raw, test_labels, adjust=False)
    p_adj, r_adj, f1_adj = precision_recall_f1(pred_raw, test_labels, adjust=True)

    truth = np.asarray(test_labels, dtype=int)
    tp = int(((pred_raw == 1) & (truth == 1)).sum())
    fp = int(((pred_raw == 1) & (truth == 0)).sum())
    fn = int(((pred_raw == 0) & (truth == 1)).sum())
    tn = int(((pred_raw == 0) & (truth == 0)).sum())

    return {
        "pred_raw": pred_raw,
        "pred_adj": pred_adj,
        "p_raw": p_raw,
        "r_raw": r_raw,
        "f1_raw": f1_raw,
        "p_adj": p_adj,
        "r_adj": r_adj,
        "f1_adj": f1_adj,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@torch.no_grad()
def extract_kb_explorer_data(
    ds: SMDDataset,
    trainer: EASTKBTrainer,
    sample_windows: int = 256,
) -> Dict[str, Any]:
    """Extracts actual KB prototype matrices, norms, attention weights, and fusion gate values."""
    trainer.model.eval()
    trkb = trainer.model.trkb

    nor = trkb.normal.detach().cpu()
    abn = trkb.abnormal.detach().cpu()
    gen = trkb.general.detach().cpu()

    # Use actual validation normal windows and anomaly-containing test windows
    n_val = min(sample_windows, len(ds.val_windows))
    x_val = torch.from_numpy(ds.val_windows[:n_val])

    win_len = trainer.cfg.window
    win_has_anom = np.array([ds.test_labels[s:s + win_len].any() for s in ds.test_starts])
    anom_indices = np.where(win_has_anom)[0][:n_val]
    x_test_anom = torch.from_numpy(ds.test_windows[anom_indices]) if len(anom_indices) > 0 else x_val

    z_val = trainer.model.stfe(x_val)
    z_anom = trainer.model.stfe(x_test_anom)

    # Actual read_knowledge attention matrices & entropies
    _, theta_nor_val, h_nor_val = trkb.read_knowledge(z_val, trkb.normal)
    _, theta_abn_val, h_abn_val = trkb.read_knowledge(z_val, trkb.abnormal)
    _, theta_gen_val, h_gen_val = trkb.read_knowledge(z_val, trkb.general)

    _, theta_nor_anom, h_nor_anom = trkb.read_knowledge(z_anom, trkb.normal)
    _, theta_abn_anom, h_abn_anom = trkb.read_knowledge(z_anom, trkb.abnormal)
    _, theta_gen_anom, h_gen_anom = trkb.read_knowledge(z_anom, trkb.general)

    # Actual adaptive fusion gate weights (gamma, beta) and branch logits
    logit_nor_val, _, _, gate_nor_val = trkb.forward_branch(z_val, trkb.normal)
    logit_abn_val, _, _, gate_abn_val = trkb.forward_branch(z_val, trkb.abnormal)
    logit_nor_anom, _, _, gate_nor_anom = trkb.forward_branch(z_anom, trkb.normal)
    logit_abn_anom, _, _, gate_abn_anom = trkb.forward_branch(z_anom, trkb.abnormal)

    # Joint 2D PCA via PyTorch SVD over all 3 * S prototypes (for real geometry inspection)
    all_slots = torch.cat([nor, abn, gen], dim=0)  # (3S, C)
    centered = all_slots - all_slots.mean(dim=0, keepdim=True)
    _, svals, v_t = torch.linalg.svd(centered, full_matrices=False)
    coords = (centered @ v_t[:2].T).numpy()
    var_explained = ((svals ** 2) / torch.clamp((svals ** 2).sum(), min=1e-12)).numpy()

    s_count = trkb.cfg.slots
    return {
        "slots": s_count,
        "c_dim": trkb.cfg.c_dim,
        "kb_norms": {
            "Normal KB": nor.norm(dim=-1).numpy(),
            "Abnormal KB": abn.norm(dim=-1).numpy(),
            "General KB": gen.norm(dim=-1).numpy(),
        },
        "stfe_val_norms": z_val.norm(dim=-1).reshape(-1).cpu().numpy(),
        "inter_kb_l2": {
            "normal_to_abnormal_mean": float(torch.cdist(nor, abn).mean().item()),
            "normal_to_general_mean": float(torch.cdist(nor, gen).mean().item()),
            "abnormal_to_general_mean": float(torch.cdist(abn, gen).mean().item()),
        },
        "attention_mean_val": {
            "Normal KB": theta_nor_val.mean(dim=(0, 1)).cpu().numpy(),
            "Abnormal KB": theta_abn_val.mean(dim=(0, 1)).cpu().numpy(),
            "General KB": theta_gen_val.mean(dim=(0, 1)).cpu().numpy(),
        },
        "attention_mean_anom": {
            "Normal KB": theta_nor_anom.mean(dim=(0, 1)).cpu().numpy(),
            "Abnormal KB": theta_abn_anom.mean(dim=(0, 1)).cpu().numpy(),
            "General KB": theta_gen_anom.mean(dim=(0, 1)).cpu().numpy(),
        },
        "entropies": {
            "val": {
                "Normal KB": float(h_nor_val.item()),
                "Abnormal KB": float(h_abn_val.item()),
                "General KB": float(h_gen_val.item()),
            },
            "test_anom": {
                "Normal KB": float(h_nor_anom.item()),
                "Abnormal KB": float(h_abn_anom.item()),
                "General KB": float(h_gen_anom.item()),
            },
            "max_uniform": float(np.log(s_count)),
        },
        "gate_weights": {
            "normal_branch_gamma_val": float(gate_nor_val[..., 0].mean().item()),
            "normal_branch_beta_val": float(gate_nor_val[..., 1].mean().item()),
            "abnormal_branch_gamma_val": float(gate_abn_val[..., 0].mean().item()),
            "abnormal_branch_beta_val": float(gate_abn_val[..., 1].mean().item()),
            "normal_branch_gamma_anom": float(gate_nor_anom[..., 0].mean().item()),
            "abnormal_branch_gamma_anom": float(gate_abn_anom[..., 0].mean().item()),
            "normal_branch_gamma_dist": gate_nor_val[..., 0].reshape(-1).cpu().numpy(),
            "abnormal_branch_gamma_dist": gate_abn_val[..., 0].reshape(-1).cpu().numpy(),
        },
        "branch_logits": {
            "normal_branch_on_val": float(logit_nor_val.mean().item()),
            "abnormal_branch_on_val": float(logit_abn_val.mean().item()),
            "normal_branch_on_anom": float(logit_nor_anom.mean().item()),
            "abnormal_branch_on_anom": float(logit_abn_anom.mean().item()),
        },
        "pca_coords": {
            "Normal KB": coords[:s_count],
            "Abnormal KB": coords[s_count:2 * s_count],
            "General KB": coords[2 * s_count:],
            "var_pc1": float(var_explained[0] * 100.0),
            "var_pc2": float(var_explained[1] * 100.0),
        },
    }
