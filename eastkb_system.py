"""Complete EASTKB End-to-End System Integration.

Pipeline:
    SMD Dataset -> EAS Simulation -> Parallel STFE -> Triplet Contrastive Knowledge Base (TrKB)

Reference:
    Xia & Mao, "Time series anomaly detection based on enhanced anomaly simulation
    and triplet contrastive knowledge base", Knowledge-Based Systems 331 (2025) 114800.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import copy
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
    
    # EAS specs
    epsilon: int = 10
    d_dims: int = 5
    phi: float = 1.0
    noise_std: float = 0.1
    
    # Training specs (Sec. 4.1.3)
    lr: float = 1e-4
    batch_size: int = 128
    epochs: int = 100
    patience: int = 5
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
        self.score_mean: float = 0.0
        self.score_std: float = 1.0
        self.optimal_threshold: float = 3.0

    def set_seed(self, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _train_epoch(
        self,
        dataloader: DataLoader,
        donor_pool: torch.Tensor,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        sum_losses = {"l_spar": 0.0, "l_contrast": 0.0, "l_diversity": 0.0, "l_cls": 0.0}
        total_samples = 0

        for b_idx, (xa_batch,) in enumerate(dataloader):
            if max_batches is not None and b_idx >= max_batches:
                break
            B = xa_batch.size(0)
            # Generate pseudo-anomalies via EAS
            xe_batch, _, _ = self.eas.generate_batch(xa_batch, donor_pool=donor_pool)

            xa = xa_batch.to(self.device)
            xe = xe_batch.to(self.device)

            self.optimizer.zero_grad()
            loss, loss_dict = self.model.forward_loss(xa, xe)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * B
            for k in sum_losses:
                sum_losses[k] += loss_dict[k] * B
            total_samples += B

        avg_loss = total_loss / max(total_samples, 1)
        metrics = {k: v / max(total_samples, 1) for k, v in sum_losses.items()}
        metrics["total_loss"] = avg_loss
        return metrics

    @torch.no_grad()
    def _eval_epoch(
        self,
        dataloader: DataLoader,
        donor_pool: torch.Tensor,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        sum_losses = {"l_spar": 0.0, "l_contrast": 0.0, "l_diversity": 0.0, "l_cls": 0.0}
        total_samples = 0

        for b_idx, (xa_batch,) in enumerate(dataloader):
            if max_batches is not None and b_idx >= max_batches:
                break
            B = xa_batch.size(0)
            xe_batch, _, _ = self.eas.generate_batch(xa_batch, donor_pool=donor_pool)

            xa = xa_batch.to(self.device)
            xe = xe_batch.to(self.device)

            loss, loss_dict = self.model.forward_loss(xa, xe)

            total_loss += loss.item() * B
            for k in sum_losses:
                sum_losses[k] += loss_dict[k] * B
            total_samples += B

        avg_loss = total_loss / max(total_samples, 1)
        metrics = {k: v / max(total_samples, 1) for k, v in sum_losses.items()}
        metrics["total_loss"] = avg_loss
        return metrics

    def fit(
        self,
        dataset: SMDDataset,
        max_epochs: Optional[int] = None,
        max_batches: Optional[int] = None,
        verbose: bool = True,
        checkpoint_dir: str = "checkpoints",
    ) -> "EASTKBTrainer":
        epochs = max_epochs or self.cfg.epochs
        ckpt_path = Path(checkpoint_dir)
        ckpt_path.mkdir(parents=True, exist_ok=True)

        # Build PyTorch DataLoaders
        tr_tensor = torch.from_numpy(dataset.train_windows)
        va_tensor = torch.from_numpy(dataset.val_windows)

        tr_loader = DataLoader(TensorDataset(tr_tensor), batch_size=self.cfg.batch_size, shuffle=True)
        va_loader = DataLoader(TensorDataset(va_tensor), batch_size=self.cfg.batch_size, shuffle=False)

        best_loss = float("inf")
        best_state = None
        bad_epochs = 0

        if verbose:
            print(f"Starting EASTKB Training on {self.cfg.dataset_name} ({self.cfg.machine_id})")
            print(f"Train windows: {len(tr_tensor)}, Val windows: {len(va_tensor)}, Device: {self.device}")
            print(f"Parameters: epochs={epochs}, batch={self.cfg.batch_size}, lr={self.cfg.lr}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_m = self._train_epoch(tr_loader, tr_tensor, max_batches=max_batches)
            val_m = self._eval_epoch(va_loader, tr_tensor, max_batches=max_batches)
            duration = time.time() - t0

            record = {
                "epoch": epoch,
                "train_loss": train_m["total_loss"],
                "val_loss": val_m["total_loss"],
                "train_spar": train_m["l_spar"],
                "train_cont": train_m["l_contrast"],
                "train_div": train_m["l_diversity"],
                "train_cls": train_m["l_cls"],
                "duration": duration,
            }
            self.history.append(record)

            if verbose:
                print(f"Epoch {epoch:03d} [{duration:.1f}s]: "
                      f"train_loss={train_m['total_loss']:.4f} "
                      f"(spar={train_m['l_spar']:.3f}, cont={train_m['l_contrast']:.3f}, "
                      f"div={train_m['l_diversity']:.3f}, cls={train_m['l_cls']:.3f}) | "
                      f"val_loss={val_m['total_loss']:.4f}")

            # Early stopping & checkpointing
            if val_m["total_loss"] < best_loss:
                best_loss = val_m["total_loss"]
                best_state = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.cfg.patience:
                    if verbose:
                        print(f"Early stopping triggered after {epoch} epochs (patience={self.cfg.patience}).")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        # Calibrate score statistics on validation set for normalization (Eq. 29)
        self._calibrate_score_statistics(dataset)

        # Save checkpoint
        self.save_checkpoint(ckpt_path / f"eastkb_best_{self.cfg.machine_id}.pt")
        return self

    @torch.no_grad()
    def _calibrate_score_statistics(self, dataset: SMDDataset):
        """Computes mu_val and sigma_val from validation set predictions for score normalization."""
        raw_val_scores = self.compute_window_scores(dataset.val_windows, dataset.val_starts, len(dataset.val_split_raw))
        self.score_mean = float(raw_val_scores.mean())
        self.score_std = float(raw_val_scores.std()) + 1e-8

    @torch.no_grad()
    def compute_window_scores(
        self,
        windows: np.ndarray,
        starts: np.ndarray,
        total_len: int,
    ) -> np.ndarray:
        """Projects window predictions back to point-level series by averaging overlapping steps."""
        self.model.eval()
        scores_accum = np.zeros(total_len, dtype=np.float32)
        counts = np.zeros(total_len, dtype=np.float32)

        batch_size = self.cfg.batch_size
        n_windows = len(windows)

        for i in range(0, n_windows, batch_size):
            wb = torch.from_numpy(windows[i : i + batch_size]).to(self.device)
            sb = starts[i : i + batch_size]
            step_scores = self.model.score_batch(wb).cpu().numpy()  # (B, L)

            for start, row in zip(sb, step_scores):
                scores_accum[start : start + self.cfg.window] += row
                counts[start : start + self.cfg.window] += 1.0

        point_scores = scores_accum / np.maximum(counts, 1.0)
        return point_scores

    def score_series(self, windows: np.ndarray, starts: np.ndarray, total_len: int) -> np.ndarray:
        """Computes normalized anomaly score vector for a series: (Score - mu_val) / sigma_val."""
        raw_scores = self.compute_window_scores(windows, starts, total_len)
        norm_scores = (raw_scores - self.score_mean) / self.score_std
        return norm_scores

    def save_checkpoint(self, path: Path):
        payload = {
            "config": asdict(self.cfg),
            "model_state_dict": self.model.state_dict(),
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "optimal_threshold": self.optimal_threshold,
            "history": self.history,
        }
        torch.save(payload, path)
        print(f"Checkpoint successfully saved to {path}")
