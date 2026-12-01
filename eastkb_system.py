"""Complete EASTKB End-to-End System Integration.

Pipeline:
    SMD Dataset -> EAS Simulation -> Parallel STFE -> Triplet Contrastive Knowledge Base (TrKB)

Reference:
    Xia & Mao, "Time series anomaly detection based on enhanced anomaly simulation
    and triplet contrastive knowledge base", Knowledge-Based Systems 331 (2025) 114800.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import copy
import csv
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from smd_pipeline import SMDDataset, load_smd_dataset
from eas import EASConfig, EnhancedAnomalySimulation
from stfe import STFEConfig, STFE
from trkb import TrKBConfig, TripletKnowledgeBase


@dataclass
class EASTKBSystemConfig:
    # Dataset specs (SMD)
    dataset_name: str = "SMD"
    machine_id: str = "machine-1-1"
    n_vars: int = 38
    window: int = 16
    stride: int = 4
    
    # STFE specs
    d_model: int = 64
    heads: int = 16
    layers: int = 1
    dropout: float = 0.1
    
    # TrKB specs
    slots: int = 300
    c_dim: int = 128           # 2 * d_model
    tau: float = 0.5
    lambdas: Tuple[float, float, float, float] = (0.5, 1.0, 0.5, 1.0)
    contrast_mode: str = "self_augment"
    # Engineering refinements (MINIMAL_FIX_PLAN.md)
    normalize_representations: bool = True
    use_cross_query_cls: bool = True
    lambda_balance: float = 0.5
    lambda_align: float = 1.0
    
    # EAS specs
    epsilon: int = 10
    d_dims: int = 5
    phi: float = 1.0
    noise_std: float = 0.1
    
    # Training specs (Sec. 4.1.3)
    lr: float = 1e-4
    batch_size: int = 128
    epochs: int = 100
    patience: int = 10
    early_stopping: bool = False
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class CompleteEASTKB(nn.Module):
    """End-to-End EASTKB Model combining STFE and TrKB."""

    def __init__(self, cfg: EASTKBSystemConfig):
        super().__init__()
        self.cfg = cfg

        # STFE Module
        stfe_cfg = STFEConfig(
            n_vars=cfg.n_vars,
            window=cfg.window,
            d_model=cfg.d_model,
            heads=cfg.heads,
            layers=cfg.layers,
            dropout=cfg.dropout,
        )
        self.stfe = STFE(stfe_cfg)

        # TrKB Module
        trkb_cfg = TrKBConfig(
            slots=cfg.slots,
            c_dim=cfg.c_dim,
            tau=cfg.tau,
            lambdas=cfg.lambdas,
            contrast_mode=cfg.contrast_mode,
            normalize_representations=cfg.normalize_representations,
            use_cross_query_cls=cfg.use_cross_query_cls,
            lambda_balance=cfg.lambda_balance,
            lambda_align=cfg.lambda_align,
        )
        self.trkb = TripletKnowledgeBase(trkb_cfg)

    def forward_loss(
        self,
        x_normal: torch.Tensor,
        x_abnormal: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Processes normal and abnormal batches through STFE and TrKB."""
        # STFE Dual-Path Feature Extraction: (B, L, N) -> (B, L, C)
        z_normal = self.stfe(x_normal)
        z_abnormal = self.stfe(x_abnormal)

        # TrKB Knowledge Representation & 4-term loss
        total_loss, loss_dict = self.trkb.compute_total_loss(z_normal, z_abnormal)
        return total_loss, loss_dict

    def score_batch(self, x: torch.Tensor) -> torch.Tensor:
        """Computes nearest Euclidean distance anomaly scores: (B, L)."""
        z = self.stfe(x)                     # (B, L, C)
        scores = self.trkb.anomaly_score(z)  # (B, L)
        return scores


class EASTKBTrainer:
    """Trainer orchestrating the complete SMD -> EAS -> STFE -> TrKB pipeline."""

    def __init__(self, cfg: EASTKBSystemConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.set_seed(cfg.seed)

        self.model = CompleteEASTKB(cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)

        # EAS Anomaly Generator
        eas_cfg = EASConfig(
            window=cfg.window,
            epsilon=cfg.epsilon,
            phi=cfg.phi,
            d_dims=cfg.d_dims,
            noise_std=cfg.noise_std,
        )
        self.eas = EnhancedAnomalySimulation(eas_cfg, seed=cfg.seed)

        self.history: List[Dict[str, Any]] = []
        self.current_epoch: int = 0
        self.best_loss: float = float("inf")
        self.best_epoch: int = 0
        self.bad_epochs: int = 0
        self.step_score_mean: Optional[np.ndarray] = None
        self.score_mean: float = 0.0
        self.score_std: float = 1.0
        self.optimal_threshold: float = 3.0

    _METRIC_KEYS = (
        "l_spar",
        "l_contrast",
        "l_diversity",
        "l_cls",
        "l_balance",
        "l_align",
        "h_tok_nor",
        "h_tok_abn",
        "h_tok_gen",
        "h_marg_nor",
        "h_marg_abn",
        "h_marg_gen",
    )

    def set_seed(self, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _run_epoch(
        self,
        dataloader: DataLoader,
        donor_pool: torch.Tensor,
        train: bool,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        self.model.train(train)
        total_loss = 0.0
        sum_losses = {k: 0.0 for k in self._METRIC_KEYS}
        total_samples = 0

        for b_idx, (xa_batch,) in enumerate(dataloader):
            if max_batches is not None and b_idx >= max_batches:
                break
            B = xa_batch.size(0)
            xe_batch, _, _ = self.eas.generate_batch(xa_batch, donor_pool=donor_pool)

            xa = xa_batch.to(self.device)
            xe = xe_batch.to(self.device)

            with torch.set_grad_enabled(train):
                loss, loss_dict = self.model.forward_loss(xa, xe)
                if train:
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite training loss encountered at batch {b_idx}: {loss.item()}")
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

            total_loss += loss.item() * B
            for k in self._METRIC_KEYS:
                sum_losses[k] += loss_dict.get(k, 0.0) * B
            total_samples += B

        avg_loss = total_loss / max(total_samples, 1)
        metrics = {k: v / max(total_samples, 1) for k, v in sum_losses.items()}
        metrics["total_loss"] = avg_loss
        return metrics

    def _train_epoch(
        self,
        dataloader: DataLoader,
        donor_pool: torch.Tensor,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        return self._run_epoch(dataloader, donor_pool, train=True, max_batches=max_batches)

    @torch.no_grad()
    def _eval_epoch(
        self,
        dataloader: DataLoader,
        donor_pool: torch.Tensor,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        return self._run_epoch(dataloader, donor_pool, train=False, max_batches=max_batches)

    def fit(
        self,
        dataset: SMDDataset,
        max_epochs: Optional[int] = None,
        max_batches: Optional[int] = None,
        verbose: bool = True,
        checkpoint_dir: str = "checkpoints",
        resume_from: Optional[Union[str, Path]] = None,
        stop_flag_file: Optional[Union[str, Path]] = None,
    ) -> "EASTKBTrainer":
        epochs = max_epochs or self.cfg.epochs
        ckpt_path = Path(checkpoint_dir)
        ckpt_path.mkdir(parents=True, exist_ok=True)

        best_ckpt_path = ckpt_path / f"eastkb_best_{self.cfg.machine_id}.pt"
        latest_ckpt_path = ckpt_path / f"eastkb_latest_{self.cfg.machine_id}.pt"
        stop_flag_path = Path(stop_flag_file) if stop_flag_file else (ckpt_path / "STOP")

        if resume_from is not None:
            self.load_checkpoint(Path(resume_from), verbose=verbose)
            if not best_ckpt_path.exists() and self.current_epoch > 0 and self.current_epoch == self.best_epoch:
                self.save_checkpoint(best_ckpt_path, verbose=verbose)
                self._save_history_files(ckpt_path)

        # Build PyTorch DataLoaders
        tr_tensor = torch.from_numpy(dataset.train_windows)
        va_tensor = torch.from_numpy(dataset.val_windows)

        tr_loader = DataLoader(TensorDataset(tr_tensor), batch_size=self.cfg.batch_size, shuffle=True)
        va_loader = DataLoader(TensorDataset(va_tensor), batch_size=self.cfg.batch_size, shuffle=False)

        best_state = copy.deepcopy(self.model.state_dict()) if (
            self.current_epoch > 0 and self.current_epoch == self.best_epoch
        ) else None

        start_epoch = self.current_epoch + 1
        if verbose:
            print(f"Starting EASTKB Training on {self.cfg.dataset_name} ({self.cfg.machine_id})")
            print(f"Train windows: {len(tr_tensor)}, Val windows: {len(va_tensor)}, Device: {self.device}")
            print(f"Parameters: start_epoch={start_epoch}, max_epochs={epochs}, batch={self.cfg.batch_size}, lr={self.cfg.lr}")
            print(f"Checkpoints: latest={latest_ckpt_path}, best={best_ckpt_path}")
            print(f"Graceful stop flag path: {stop_flag_path}")

        if start_epoch > epochs and verbose:
            print(f"Checkpoint already at epoch {self.current_epoch} (>= max_epochs={epochs}). Skipping training loop.")

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            try:
                train_m = self._train_epoch(tr_loader, tr_tensor, max_batches=max_batches)
                val_m = self._eval_epoch(va_loader, tr_tensor, max_batches=max_batches)
            except FloatingPointError as exc:
                if verbose:
                    print(f"Numerical instability detected at epoch {epoch}: {exc}. Halting safely.", flush=True)
                break
            duration = time.time() - t0

            if not (np.isfinite(train_m["total_loss"]) and np.isfinite(val_m["total_loss"])):
                if verbose:
                    print(f"Non-finite epoch metrics at epoch {epoch}. Halting safely.", flush=True)
                break

            self.current_epoch = epoch
            record = {
                "epoch": epoch,
                "train_loss": train_m["total_loss"],
                "val_loss": val_m["total_loss"],
                "train_spar": train_m["l_spar"],
                "train_cont": train_m["l_contrast"],
                "train_div": train_m["l_diversity"],
                "train_cls": train_m["l_cls"],
                "train_balance": train_m["l_balance"],
                "train_align": train_m["l_align"],
                "h_tok_nor": train_m["h_tok_nor"],
                "h_tok_abn": train_m["h_tok_abn"],
                "h_tok_gen": train_m["h_tok_gen"],
                "h_marg_nor": train_m["h_marg_nor"],
                "h_marg_abn": train_m["h_marg_abn"],
                "h_marg_gen": train_m["h_marg_gen"],
                "duration": duration,
            }
            self.history.append(record)

            if verbose:
                print(
                    f"Epoch {epoch:03d} [{duration:.1f}s]: "
                    f"train_loss={train_m['total_loss']:.4f} "
                    f"(spar={train_m['l_spar']:.3f}, cont={train_m['l_contrast']:.3f}, "
                    f"div={train_m['l_diversity']:.3f}, cls={train_m['l_cls']:.3f}, "
                    f"bal={train_m['l_balance']:.3f}, align={train_m['l_align']:.3f}) | "
                    f"val_loss={val_m['total_loss']:.4f}",
                    flush=True,
                )

            # Best validation checkpointing & early stopping state
            if val_m["total_loss"] < self.best_loss:
                self.best_loss = val_m["total_loss"]
                self.best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                self.bad_epochs = 0
                self.save_checkpoint(best_ckpt_path, verbose=verbose)
            else:
                self.bad_epochs += 1

            # Always persist latest checkpoint and history after every completed epoch
            self.save_checkpoint(latest_ckpt_path, verbose=verbose)
            self._save_history_files(ckpt_path)

            if self.cfg.early_stopping and self.bad_epochs >= self.cfg.patience:
                if verbose:
                    print(f"Early stopping triggered after {epoch} epochs (patience={self.cfg.patience}).", flush=True)
                break

            if stop_flag_path.exists():
                if verbose:
                    print(f"Graceful stop flag detected at {stop_flag_path} after epoch {epoch}. Stopping training.", flush=True)
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        elif best_ckpt_path.exists():
            best_payload = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(best_payload["model_state_dict"])

        # Calibrate score statistics on validation set using best validation weights (Eq. 29)
        self._calibrate_score_statistics(dataset)

        # Save calibrated best validation checkpoint (leaving latest checkpoint untouched as latest epoch)
        self.save_checkpoint(best_ckpt_path, verbose=verbose, override_epoch=self.best_epoch or self.current_epoch)
        self._save_history_files(ckpt_path)
        return self

    @torch.no_grad()
    def compute_raw_step_scores(self, windows: np.ndarray) -> np.ndarray:
        """Computes raw per-window-step anomaly scores of shape (W, L)."""
        self.model.eval()
        batch_size = self.cfg.batch_size
        chunks = []
        for i in range(0, len(windows), batch_size):
            wb = torch.from_numpy(windows[i : i + batch_size]).to(self.device)
            chunks.append(self.model.score_batch(wb).cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, self.cfg.window), dtype=np.float32)

    @torch.no_grad()
    def _calibrate_score_statistics(self, dataset: SMDDataset):
        """Computes validation-only per-step baseline mu_val_l and scalar (mu_val, sigma_val)."""
        raw_val_steps = self.compute_raw_step_scores(dataset.val_windows)
        if len(raw_val_steps) > 0:
            self.step_score_mean = raw_val_steps.mean(axis=0).astype(np.float32)
        else:
            self.step_score_mean = None
        detrended_val_scores = self.compute_window_scores(
            dataset.val_windows,
            dataset.val_starts,
            len(dataset.val_split_raw),
            apply_step_detrend=True,
        )
        self.score_mean = float(detrended_val_scores.mean())
        self.score_std = float(detrended_val_scores.std()) + 1e-8

    @torch.no_grad()
    def compute_window_scores(
        self,
        windows: np.ndarray,
        starts: np.ndarray,
        total_len: int,
        apply_step_detrend: bool = True,
    ) -> np.ndarray:
        """Projects window predictions back to point-level series by averaging overlapping steps."""
        self.model.eval()
        scores_accum = np.zeros(total_len, dtype=np.float32)
        counts = np.zeros(total_len, dtype=np.float32)

        batch_size = self.cfg.batch_size
        n_windows = len(windows)
        step_baseline = (
            self.step_score_mean[None, :]
            if (apply_step_detrend and self.step_score_mean is not None)
            else None
        )

        for i in range(0, n_windows, batch_size):
            wb = torch.from_numpy(windows[i : i + batch_size]).to(self.device)
            sb = starts[i : i + batch_size]
            step_scores = self.model.score_batch(wb).cpu().numpy()  # (B, L)
            if step_baseline is not None:
                step_scores = step_scores - step_baseline

            for start, row in zip(sb, step_scores):
                scores_accum[start : start + self.cfg.window] += row
                counts[start : start + self.cfg.window] += 1.0

        point_scores = scores_accum / np.maximum(counts, 1.0)
        return point_scores

    def score_series(self, windows: np.ndarray, starts: np.ndarray, total_len: int) -> np.ndarray:
        """Computes normalized anomaly score vector for a series: (Score - mu_val) / sigma_val."""
        raw_scores = self.compute_window_scores(windows, starts, total_len, apply_step_detrend=True)
        norm_scores = (raw_scores - self.score_mean) / self.score_std
        return norm_scores

    def _save_history_files(self, output_dir: Path):
        """Persists current configuration, progress, and per-epoch history to JSON and CSV."""
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "training_history.json"
        json_tmp = output_dir / "training_history.json.tmp"
        payload = {
            "config": asdict(self.cfg),
            "completed_epochs": self.current_epoch,
            "best_epoch": self.best_epoch,
            "best_val_loss": None if self.best_loss == float("inf") else self.best_loss,
            "bad_epochs": self.bad_epochs,
            "history": self.history,
        }
        json_tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        json_tmp.replace(json_path)

        csv_path = output_dir / "training_history.csv"
        csv_tmp = output_dir / "training_history.csv.tmp"
        fieldnames = [
            "epoch", "duration", "train_loss", "train_spar",
            "train_cont", "train_div", "train_cls", "train_balance",
            "train_align", "h_tok_nor", "h_tok_abn", "h_tok_gen",
            "h_marg_nor", "h_marg_abn", "h_marg_gen", "val_loss",
        ]
        with csv_tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.history:
                writer.writerow({k: row.get(k) for k in fieldnames})
        csv_tmp.replace(csv_path)

    def save_checkpoint(
        self,
        path: Union[str, Path],
        verbose: bool = True,
        override_epoch: Optional[int] = None,
    ):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        payload = {
            "config": asdict(self.cfg),
            "epoch": override_epoch if override_epoch is not None else self.current_epoch,
            "completed_epochs": self.current_epoch,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "rng_state": {
                "torch": torch.get_rng_state(),
                "eas_generator": self.eas.generator.get_state(),
            },
            "step_score_mean": self.step_score_mean.tolist() if self.step_score_mean is not None else None,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "optimal_threshold": self.optimal_threshold,
            "history": self.history,
        }
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
        if verbose:
            print(f"Checkpoint successfully saved to {path}", flush=True)

    def load_checkpoint(self, path: Union[str, Path], verbose: bool = True):
        path = Path(path)
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        has_opt = "optimizer_state_dict" in payload
        if has_opt:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.history = list(payload.get("history", []))
        if "completed_epochs" in payload or "epoch" in payload:
            self.current_epoch = int(payload.get("completed_epochs", payload.get("epoch", 0)))
        elif self.history:
            self.current_epoch = int(self.history[-1].get("epoch", len(self.history)))
        else:
            self.current_epoch = 0

        if "best_loss" in payload:
            self.best_loss = float(payload["best_loss"])
            self.best_epoch = int(payload.get("best_epoch", 0))
        elif self.history:
            best_entry = min(self.history, key=lambda h: float(h.get("val_loss", float("inf"))))
            self.best_loss = float(best_entry.get("val_loss", float("inf")))
            self.best_epoch = int(best_entry.get("epoch", 0))
        else:
            self.best_loss = float("inf")
            self.best_epoch = 0

        self.bad_epochs = int(payload.get("bad_epochs", 0))
        ssm = payload.get("step_score_mean")
        self.step_score_mean = np.asarray(ssm, dtype=np.float32) if ssm is not None else None
        self.score_mean = float(payload.get("score_mean", 0.0))
        self.score_std = float(payload.get("score_std", 1.0))
        self.optimal_threshold = float(payload.get("optimal_threshold", 3.0))
        rng_state = payload.get("rng_state")
        if isinstance(rng_state, dict):
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"].cpu())
            if "eas_generator" in rng_state:
                self.eas.generator.set_state(rng_state["eas_generator"].cpu())
        if verbose:
            opt_msg = "" if has_opt else " [legacy checkpoint without optimizer_state_dict; Adam moments initialized fresh]"
            print(
                f"Resumed checkpoint from {path} "
                f"(completed_epochs={self.current_epoch}, best_epoch={self.best_epoch}, best_loss={self.best_loss:.4f}){opt_msg}",
                flush=True,
            )
