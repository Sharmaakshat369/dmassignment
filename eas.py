"""Enhanced Anomaly Simulation (EAS) Module.

Reference:
    Xia & Mao, "Time series anomaly detection based on enhanced anomaly simulation
    and triplet contrastive knowledge base", Knowledge-Based Systems 331 (2025) 114800.
    Section 3.2, Equations 2-8.

Implements:
    1. Intercept: Random segment of length theta > epsilon from exogenous sample X_j.
    2. Simulate: Nonlinear disturbance S_tr = phi * (p * A + q * A^2) + N_G on d random dimensions.
    3. Refactor: Replacement of segment in source sample X_i to synthesize anomaly sample X_e.
    4. Anomaly Characterization: S1 (Global), S2 (Contextual), S3 (Shape), S4 (Trend),
       S5 (Seasonal), S6 (Correlation).
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional, List, Dict, Union
import numpy as np
import torch


@dataclass
class EASConfig:
    window: int = 16          # Window length L
    epsilon: int = 10         # Minimum segment length lower bound (eps in (0, L))
    phi: float = 1.0          # Trend magnitude hyperparameter (phi > 0)
    d_dims: int = 5           # Number of randomly perturbed sensor dimensions (d <= N)
    noise_std: float = 0.1    # Standard deviation of random Gaussian noise N_G
    scale_time_index: bool = False  # If True, scales A to (0, 1]; if False, uses raw A = {1, ..., theta}


@dataclass
class AnomalyMetadata:
    source_idx: int
    exogenous_idx: int
    theta: int                # Segment length
    m_i: int                  # Start position in source sample
    m_j: int                  # Start position in exogenous sample
    perturbed_dims: List[int] # Randomly selected d dimensions
    anomaly_types: List[str]  # Simulated anomaly characteristics


class EnhancedAnomalySimulation:
    """Enhanced Anomaly Simulation (EAS) engine following Section 3.2."""

    def __init__(self, cfg: EASConfig, seed: Optional[int] = None):
        self.cfg = cfg
        self.seed = seed
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def set_seed(self, seed: int):
        self.seed = seed
        self.generator.manual_seed(seed)

    def _randint(self, low: int, high: int) -> int:
        """Draw a random integer in [low, high] inclusive."""
        if low > high:
            low = high
        return int(torch.randint(low, high + 1, (1,), generator=self.generator).item())

    def compute_disturbance(
        self,
        theta: int,
        k_dims: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """Computes disturbance factor S_tr = phi * (p * A + q * A^2) + N_G (Eq. 4 / Eq. 8).
        
        Args:
            theta: Length of intercepted segment (theta > epsilon).
            k_dims: Number of randomly selected dimensions (d).
            dtype: Tensor dtype.
            device: Tensor device.
            
        Returns:
            Tensor of shape (theta, k_dims) representing S_tr.
        """
        # Temporal indices A
        if self.cfg.scale_time_index:
            # Scaled variant (0, 1] to prevent large quadratic values
            a = torch.arange(1, theta + 1, dtype=dtype, device=device)[:, None] / float(theta)
        else:
            # Paper literal formulation: A = {1, 2, ..., theta}
            a = torch.arange(1, theta + 1, dtype=dtype, device=device)[:, None]

        # Random slopes p and q in (-1, 1)
        p = torch.rand(1, k_dims, dtype=dtype, device=device, generator=self.generator) * 2.0 - 1.0
        q = torch.rand(1, k_dims, dtype=dtype, device=device, generator=self.generator) * 2.0 - 1.0

        # Random Gaussian noise N_G
        n_g = torch.randn(theta, k_dims, dtype=dtype, device=device, generator=self.generator) * self.cfg.noise_std

        # Eq. 4 / Eq. 8: S_tr = phi * (p * A + q * A^2) + N_G
        s_tr = self.cfg.phi * (p * a + q * (a ** 2)) + n_g
        return s_tr

    def transform_sample(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, AnomalyMetadata]:
        """Refactors source sample X_i using exogenous sample X_j (Eq. 5).
        
        Args:
            x_i: Source sample of shape (L, N).
            x_j: Exogenous sample of shape (L, N).
            
        Returns:
            Tuple of:
                - x_e: Synthesized anomaly sample of shape (L, N).
                - mask: Binary boolean mask of shape (L,) marking modified time steps.
                - meta: AnomalyMetadata recording synthesis parameters.
        """
        L, N = x_i.shape
        if L <= self.cfg.epsilon:
            raise ValueError(f"Window length L ({L}) must be greater than epsilon ({self.cfg.epsilon})")

        # 1. Intercept: length theta with epsilon < theta < L
        # For L=16 and epsilon=10: theta in [11, 15]
        min_theta = self.cfg.epsilon + 1
        max_theta = L - 1
        theta = self._randint(min_theta, max_theta)

        # Starting offsets m_i and m_j constrained by 0 <= m <= L - theta
        m_i = self._randint(0, L - theta)
        m_j = self._randint(0, L - theta)

        # Clone to guarantee immutability of original inputs
        x_e = x_i.clone()
        mask = torch.zeros(L, dtype=torch.bool, device=x_i.device)

        # Intercept segment from X_j: shape (theta, N)
        segment = x_j[m_j : m_j + theta, :].clone()

        # 2. Simulate: randomly select d dimensions
        k_dims = min(self.cfg.d_dims, N)
        perm = torch.randperm(N, generator=self.generator)
        dims = perm[:k_dims]

        # Compute disturbance S_tr for the selected dimensions
        s_tr = self.compute_disturbance(theta, k_dims, dtype=x_i.dtype, device=x_i.device)

        # Add disturbance to the intercepted segment on selected dimensions
        segment[:, dims] += s_tr

        # 3. Refactor: replace segment in source sample (Eq. 5)
        x_e[m_i : m_i + theta, :] = segment
        mask[m_i : m_i + theta] = True

        # Characterize anomaly types generated
        anomaly_types = ["S1_Global", "S2_Contextual", "S3_Shape", "S4_Trend", "S6_Correlation"]
        if theta > self.cfg.epsilon:
            anomaly_types.append("S5_Seasonal")

        meta = AnomalyMetadata(
            source_idx=-1,
            exogenous_idx=-1,
            theta=theta,
            m_i=m_i,
            m_j=m_j,
            perturbed_dims=dims.tolist(),
            anomaly_types=anomaly_types,
        )
        return x_e, mask, meta

    def generate_batch(
        self,
        x: torch.Tensor,
        donor_pool: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[AnomalyMetadata]]:
        """Applies EAS to a batch of samples.
        
        Args:
            x: Batch of normal samples, shape (B, L, N).
            donor_pool: Optional global pool of donor windows, shape (M, L, N).
                        If None, samples are paired within the mini-batch.
                        
        Returns:
            Tuple of:
                - x_abnormal: Refactored anomaly batch, shape (B, L, N).
                - masks: Boolean mask tensor, shape (B, L).
                - metadatas: List of AnomalyMetadata per sample.
        """
        B, L, N = x.shape
        x_abnormal = x.clone()
        masks = torch.zeros((B, L), dtype=torch.bool, device=x.device)
        metas: List[AnomalyMetadata] = []

        pool_size = len(donor_pool) if donor_pool is not None else B

        for i in range(B):
            # Exogenous index selection
            if donor_pool is not None:
                j = self._randint(0, pool_size - 1)
                x_j = donor_pool[j]
            else:
                # Pair within mini-batch (ensuring j != i if B > 1)
                j = (i + self._randint(1, B - 1)) % B if B > 1 else i
                x_j = x[j]

            x_e, mask, meta = self.transform_sample(x[i], x_j)
            meta.source_idx = i
            meta.exogenous_idx = j

            x_abnormal[i] = x_e
            masks[i] = mask
            metas.append(meta)

        return x_abnormal, masks, metas


def simulate_eas_batch(
    x: torch.Tensor,
    donor_pool: Optional[torch.Tensor] = None,
    cfg: Optional[EASConfig] = None,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Functional interface for EAS batch generation.
    
    Args:
        x: Tensor of shape (B, L, N).
        donor_pool: Optional tensor of shape (M, L, N).
        cfg: EASConfig instance (defaults to SMD configuration).
        seed: Random seed for reproducibility.
        
    Returns:
        (x_abnormal, masks) where x_abnormal is (B, L, N) and masks is (B, L).
    """
    if cfg is None:
        cfg = EASConfig()
    engine = EnhancedAnomalySimulation(cfg, seed=seed)
    x_abn, masks, _ = engine.generate_batch(x, donor_pool=donor_pool)
    return x_abn, masks
