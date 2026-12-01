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
from aiops_pipeline import AIOpsDataset, load_aiops_dataset
from asd_pipeline import ASDDataset, load_asd_dataset
from smd_pipeline import SMDDataset, load_smd_dataset


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
LEGACY_CHECKPOINT_DIR = CHECKPOINTS_ROOT / "eastkb_smd_machine-1-1"
DEFAULT_CHECKPOINT_DIR = LEGACY_CHECKPOINT_DIR
DEFAULT_BEST_CHECKPOINT = DEFAULT_CHECKPOINT_DIR / "eastkb_best_machine-1-1.pt"
DEFAULT_LATEST_CHECKPOINT = DEFAULT_CHECKPOINT_DIR / "eastkb_latest_machine-1-1.pt"
DEFAULT_HISTORY_JSON = DEFAULT_CHECKPOINT_DIR / "training_history.json"
DEFAULT_HISTORY_CSV = DEFAULT_CHECKPOINT_DIR / "training_history.csv"
DEFAULT_LOSS_PLOT = DEFAULT_CHECKPOINT_DIR / "training_loss_curves.png"
DIAGNOSIS_PLOT = PROJECT_ROOT / "anomaly_diagnosis_plots.png"
STFE_DIAGRAM = PROJECT_ROOT / "stfe_architecture.png"
EAS_PLOT = PROJECT_ROOT / "eas_visualizations.png"
LEGACY_1EPOCH_CKPT = CHECKPOINTS_ROOT / "eastkb_best_machine-1-1.pt"
ARCHIVED_TASK588_CSV = CHECKPOINTS_ROOT / "task588_interrupted_history.csv"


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
        status_label="Integrated (machine-1-1, SMD Ready)",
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
        integrated=True,
        machines=["da10a69f-d836-3baa-ad40-3e548ecf1fbd"],
        n_vars=1,
        window=16,
        stride=8,
        batch_size=32,
        heads=4,
        epsilon=10,
        d_dims=5,
        c_dim=128,
        status_label="Integrated (da10a69f-d836-3baa-ad40-3e548ecf1fbd — Epoch 100 GPU)",
        notes="Local files verified under data/AIOps/; first KPI subsequence (6,790 train / 1,697 val / 8,784 test), window=16, stride=8.",
    ),
    "ASD": DatasetSpec(
        name="ASD",
        integrated=True,
        machines=["omi-7", "omi-8", "omi-9"],
        n_vars=19,
        window=16,
        stride=8,
        batch_size=128,
        heads=4,
        epsilon=5,
        d_dims=15,
        c_dim=128,
        status_label="Integrated (omi-7, omi-8, omi-9 — Epoch 100 GPU)",
        notes="Local .pkl files verified under data/ASD/; preserves [0, 1] scaling, 80/20 split, window=16, stride=8.",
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


def _is_legacy_checkpoint(completed_epochs: int, config: Dict[str, Any], is_root_file: bool = False) -> bool:
    """Determines whether a checkpoint belongs to a legacy/pre-fix 1-epoch run based on metadata."""
    if is_root_file or completed_epochs <= 1:
        return True
    required_keys = ("lambda_balance", "lambda_align", "normalize_representations", "use_cross_query_cls")
    return not all(k in config for k in required_keys)


def _inspect_experiment_candidate(
    exp_name: str,
    exp_dir: Path,
    primary_ckpt: Path,
    best_ckpt: Optional[Path] = None,
    latest_ckpt: Optional[Path] = None,
    is_root_file: bool = False,
) -> Optional[Dict[str, Any]]:
    """Reads verified metadata for a single discovered experiment directory or root checkpoint."""
    if not primary_ckpt.exists():
        return None
    try:
        payload = torch.load(primary_ckpt, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            return None
    except Exception:
        return None

    history = payload.get("history", [])
    config = payload.get("config", {})
    if not isinstance(config, dict):
        config = {}

    completed_epochs = int(payload.get("completed_epochs", payload.get("epoch", len(history))))
    raw_best_epoch = payload.get("best_epoch", len(history))
    best_epoch = int(raw_best_epoch) if raw_best_epoch is not None else 0
    best_loss = payload.get("best_loss")
    if best_loss is not None:
        best_loss = float(best_loss)

    is_legacy = _is_legacy_checkpoint(completed_epochs, config, is_root_file=is_root_file)

    history_json = (exp_dir / "training_history.json") if not is_root_file else None
    history_csv = (exp_dir / "training_history.csv") if not is_root_file else None
    loss_plot = (exp_dir / "training_loss_curves.png") if not is_root_file else None

    return {
        "name": exp_name,
        "dir": exp_dir,
        "checkpoint_path": primary_ckpt,
        "best_ckpt_path": best_ckpt if (best_ckpt and best_ckpt.exists()) else None,
        "latest_ckpt_path": latest_ckpt if (latest_ckpt and latest_ckpt.exists()) else None,
        "rel_path": str(primary_ckpt.relative_to(PROJECT_ROOT)) if primary_ckpt.is_relative_to(PROJECT_ROOT) else str(primary_ckpt),
        "size_mb": round(primary_ckpt.stat().st_size / (1024 * 1024), 2),
        "completed_epochs": completed_epochs,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "score_mean": float(payload.get("score_mean", 0.0)),
        "score_std": float(payload.get("score_std", 1.0)),
        "has_step_calibration": payload.get("step_score_mean") is not None,
        "dataset_name": str(config.get("dataset_name", "SMD")),
        "machine_id": str(config.get("machine_id", "machine-1-1")),
        "config": config,
        "history_len": len(history),
        "history_json_path": history_json if (history_json and history_json.exists()) else None,
        "history_csv_path": history_csv if (history_csv and history_csv.exists()) else None,
        "loss_plot_path": loss_plot if (loss_plot and loss_plot.exists()) else None,
        "is_legacy": is_legacy,
        "is_latest_completed": False,
        "status": "Legacy" if is_legacy else "Completed",
        "label": "",
    }


def _scan_ckpt_dir(exp_name: str, exp_dir: Path) -> Optional[Dict[str, Any]]:
    """Inspects a single checkpoint directory containing eastkb_best_*.pt / eastkb_latest_*.pt."""
    best_candidates = sorted(exp_dir.glob("eastkb_best_*.pt"))
    latest_candidates = sorted(exp_dir.glob("eastkb_latest_*.pt"))
    best_ckpt = best_candidates[0] if best_candidates else None
    latest_ckpt = latest_candidates[0] if latest_candidates else None
    primary = best_ckpt or latest_ckpt
    if primary is None:
        any_pts = sorted(exp_dir.glob("*.pt"))
        primary = any_pts[0] if any_pts else None
    if primary is None:
        return None

    return _inspect_experiment_candidate(
        exp_name=exp_name,
        exp_dir=exp_dir,
        primary_ckpt=primary,
        best_ckpt=best_ckpt,
        latest_ckpt=latest_ckpt,
        is_root_file=False,
    )


def discover_experiments(
    checkpoints_root: Path = CHECKPOINTS_ROOT,
    outputs_root: Optional[Path] = OUTPUTS_ROOT,
    dataset_name: Optional[str] = None,
    machine_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Dynamically discovers and sorts valid EASTKB experiment checkpoints by verified metadata."""
    discovered: List[Dict[str, Any]] = []

    if checkpoints_root.exists() and checkpoints_root.is_dir():
        for child in sorted(checkpoints_root.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            rec = _scan_ckpt_dir(child.name, child)
            if rec is not None:
                discovered.append(rec)

        for root_pt in sorted(checkpoints_root.glob("*.pt"), key=lambda p: p.name):
            rec = _inspect_experiment_candidate(
                exp_name=root_pt.name,
                exp_dir=checkpoints_root,
                primary_ckpt=root_pt,
                best_ckpt=root_pt,
                latest_ckpt=None,
                is_root_file=True,
            )
            if rec is not None:
                discovered.append(rec)

    if outputs_root is not None and outputs_root.exists() and outputs_root.is_dir():
        for suite_dir in sorted(outputs_root.iterdir(), key=lambda p: p.name):
            if not suite_dir.is_dir():
                continue
            for machine_dir in sorted(suite_dir.iterdir(), key=lambda p: p.name):
                if not machine_dir.is_dir():
                    continue
                for seed_dir in sorted(machine_dir.iterdir(), key=lambda p: p.name):
                    ckpt_dir = seed_dir / "checkpoints"
                    if not ckpt_dir.is_dir():
                        continue
                    exp_name = f"{suite_dir.name}/{machine_dir.name}/{seed_dir.name}"
                    rec = _scan_ckpt_dir(exp_name, ckpt_dir)
                    if rec is not None:
                        discovered.append(rec)

    if dataset_name is not None:
        discovered = [r for r in discovered if r["dataset_name"].upper() == dataset_name.upper()]
    if machine_id is not None:
        discovered = [r for r in discovered if r["machine_id"].lower() == machine_id.lower()]

    discovered.sort(
        key=lambda r: (
            1 if r["is_legacy"] else 0,
            -r["completed_epochs"],
            0 if "GPU" in r["name"] else 1,
            r["best_loss"] if r["best_loss"] is not None else float("inf"),
            r["name"],
        )
    )

    non_legacy = [r for r in discovered if not r["is_legacy"]]
    if non_legacy:
        non_legacy[0]["is_latest_completed"] = True
        non_legacy[0]["status"] = "Latest Completed"

    for r in discovered:
        ep = r["completed_epochs"]
        ep_unit = "epoch" if ep == 1 else "epochs"
        if r["is_latest_completed"]:
            tag = "Latest"
        elif r["is_legacy"]:
            tag = "Legacy"
        else:
            tag = "Completed"
        r["label"] = f"{r['name']} — {ep} {ep_unit} ({tag})"

    return discovered


def get_default_experiment(
    checkpoints_root: Path = CHECKPOINTS_ROOT,
    outputs_root: Optional[Path] = OUTPUTS_ROOT,
    dataset_name: Optional[str] = None,
    machine_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Returns the highest-epoch non-legacy experiment discovered, or None if none exist."""
    experiments = discover_experiments(
        checkpoints_root=checkpoints_root,
        outputs_root=outputs_root,
        dataset_name=dataset_name,
        machine_id=machine_id,
    )
    return experiments[0] if experiments else None


def load_dataset_and_trainer(
    dataset_name: str = "SMD",
    machine_id: str = "machine-1-1",
    ckpt_path: Path = DEFAULT_BEST_CHECKPOINT,
) -> Tuple[Optional[Any], Optional[EASTKBTrainer], Optional[str]]:
    """Loads validated SMD or ASD dataset and restores the trained EASTKBTrainer checkpoint."""
    if not ckpt_path.exists():
        return None, None, f"Checkpoint file missing: {ckpt_path}"

    ds_upper = dataset_name.upper()
    try:
        if ds_upper == "SMD":
            ds = load_smd_dataset(machine=machine_id, data_dir=PROJECT_ROOT / "data" / "SMD")
        elif ds_upper == "ASD":
            ds = load_asd_dataset(machine=machine_id, data_dir=PROJECT_ROOT / "data" / "ASD")
        elif ds_upper == "AIOPS":
            ds = load_aiops_dataset(data_dir=PROJECT_ROOT / "data" / "AIOps")
        else:
            return None, None, f"Dataset {dataset_name} is not integrated."
    except Exception as exc:
        return None, None, f"Failed to load {dataset_name} {machine_id}: {exc}"

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_cfg = payload.get("config", {})
        cfg = EASTKBSystemConfig(
            dataset_name=raw_cfg.get("dataset_name", ds_upper),
            machine_id=raw_cfg.get("machine_id", machine_id),
            n_vars=int(raw_cfg.get("n_vars", 38 if ds_upper == "SMD" else 19)),
            window=int(raw_cfg.get("window", 16)),
            stride=int(raw_cfg.get("stride", 4 if ds_upper == "SMD" else 8)),
            d_model=int(raw_cfg.get("d_model", 64)),
            heads=int(raw_cfg.get("heads", 16 if ds_upper == "SMD" else 4)),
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
            epsilon=int(raw_cfg.get("epsilon", 10 if ds_upper == "SMD" else 5)),
            d_dims=int(raw_cfg.get("d_dims", 5 if ds_upper == "SMD" else 15)),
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


def load_smd_and_trainer(
    machine_id: str = "machine-1-1",
    ckpt_path: Path = DEFAULT_BEST_CHECKPOINT,
) -> Tuple[Optional[SMDDataset], Optional[EASTKBTrainer], Optional[str]]:
    """Backward-compatible wrapper for loading SMD dataset and checkpoint."""
    return load_dataset_and_trainer("SMD", machine_id, ckpt_path)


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


@torch.no_grad()
def extract_stfe_diagnostics(
    ds: Any,
    trainer: EASTKBTrainer,
    sample_windows: int = 256,
) -> Dict[str, Any]:
    """Computes read-only STFE temporal variation & fusion pathway diagnostics on validation windows."""
    trainer.model.eval()
    n_val = min(sample_windows, len(ds.val_windows))
    x_val = torch.from_numpy(ds.val_windows[:n_val])
    stfe = trainer.model.stfe

    x_ts = stfe.ts_encoder(x_val)
    x_st = stfe.st_encoder(x_val)
    z = stfe.fusion(torch.cat([x_ts, x_st], dim=-1))

    fw = stfe.fusion.weight.detach()
    d_mid = x_ts.size(-1)
    out_ts = x_ts @ fw[:, :d_mid].T
    out_st = x_st @ fw[:, d_mid:].T

    u = torch.nn.functional.normalize(z, p=2, dim=-1, eps=1e-8)
    adj_cos = float((u[:, :-1, :] * u[:, 1:, :]).sum(dim=-1).mean().item())
    span_cos = float((u[:, 0, :] * u[:, -1, :]).sum(dim=-1).mean().item())
    intra_win_var = float(z.var(dim=1, unbiased=False).mean().item())
    inter_win_var = float(z.var(dim=0, unbiased=False).mean().item())
    z_norms = z.norm(dim=-1)

    out_ts_norm = float(out_ts.norm(dim=-1).mean().item())
    out_st_norm = float(out_st.norm(dim=-1).mean().item())

    return {
        "n_val_windows": n_val,
        "adj_step_cos_mean": adj_cos,
        "span_0_15_cos_mean": span_cos,
        "intra_win_var": intra_win_var,
        "inter_win_var": inter_win_var,
        "z_norm_mean": float(z_norms.mean().item()),
        "z_norm_std": float(z_norms.std(unbiased=False).item()),
        "out_ts_norm": out_ts_norm,
        "out_st_norm": out_st_norm,
        "ts_to_st_ratio_pct": float(100.0 * out_ts_norm / max(out_st_norm, 1e-12)),
    }
