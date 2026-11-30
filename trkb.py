"""Triplet Contrastive Knowledge Base (TrKB) Module.

Reference:
    Xia & Mao, "Time series anomaly detection based on enhanced anomaly simulation
    and triplet contrastive knowledge base", Knowledge-Based Systems 331 (2025) 114800.
    Section 3.4, Equations 16-27.

Components:
    1. Knowledge Base Initialization: Three separate trainable memory matrices
       - General Knowledge Base Pi_gen in R^(S x C)
       - Normal Knowledge Base Pi_nor in R^(S x C)
       - Abnormal Knowledge Base Pi_abn in R^(S x C)
    2. Additive Similarity Module: add(z, pi) = v^T * tanh(W_q * z + W_k * pi) (Eq. 18 with Bahdanau tanh)
    3. Knowledge Representation Unit: Z_hat = Theta * Pi (Eq. 16, 17)
    4. Sparsity Loss: Negative entropy over attention weights (Eq. 19)
    5. Diverse Contrastive Learning: SimCLR-style contrast between normal and abnormal slots (Eq. 20)
    6. Diversity Regularization: Variance maximization across inter-slot similarities (Eqs. 21-22)
    7. Adaptive Fusion: Gated dynamic weighting between specific and general knowledge (Eqs. 23-25)
    8. Classification Head & 4-Term Objective (Eqs. 26-27)
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TrKBConfig:
    slots: int = 300          # Number of knowledge slots per base (S = 300 for SMD)
    c_dim: int = 128          # Feature dimension (C = 2 * D_model = 128 for SMD)
    tau: float = 0.5          # Contrastive temperature parameter (tau)
    lambdas: Tuple[float, float, float, float] = (0.5, 1.0, 0.5, 1.0)  # (spar, contrast, diversity, cls)
    contrast_mode: str = "self_augment"  # "self_augment" (SimCLR analogue) or "circular" (legacy)
    augment_dropout: float = 0.1         # Dropout rate for prototype self-augmentation


class AdditiveSimilarity(nn.Module):
    """Learnable Additive Similarity (Equation 18 with Bahdanau tanh correction).
    
    Paper text: "realizes the nonlinear interaction modelling between feature z_l and knowledge point pi_s"
    Formula: add(z_l, pi_s) = v^T * tanh(W_q * z_l + W_k * pi_s)
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, 1, bias=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Computes similarity scores between queries q and keys k.
        
        Args:
            q: Tensor of shape (..., C) representing query feature vectors.
            k: Tensor of shape (S, C) or (..., S, C) representing knowledge slots.
            
        Returns:
            Tensor of shape (..., S) representing similarity scores.
        """
        # Linear projections
        proj_q = self.wq(q).unsqueeze(-2)  # (..., 1, C)
        proj_k = self.wk(k)                # (..., S, C) or (S, C)

        # Nonlinear interaction via tanh (prevents softmax query cancellation)
        interaction = torch.tanh(proj_q + proj_k)  # (..., S, C)
        scores = self.v(interaction).squeeze(-1)   # (..., S)
        return scores


class AdaptiveFusion(nn.Module):
    """Adaptive Fusion Module (Equations 23-25, Figure 6).
    
    Formula: Z_tilde = gamma * Z_specific + beta * Z_general
    where (gamma, beta) are dynamic weights computed via softmax gate.
    """

    def __init__(self, c_dim: int):
        super().__init__()
        self.gate = nn.Linear(2 * c_dim, 2)

    def forward(self, z_specific: torch.Tensor, z_general: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dynamically fuses specific and general reconstructed representations.
        
        Args:
            z_specific: Tensor of shape (B, L, C).
            z_general: Tensor of shape (B, L, C).
            
        Returns:
            (z_fused, weights) where z_fused is (B, L, C) and weights is (B, L, 2).
        """
        concat = torch.cat([z_specific, z_general], dim=-1)  # (B, L, 2 * C)
        weights = torch.softmax(self.gate(concat), dim=-1)   # (B, L, 2)
        gamma = weights[..., :1]                             # (B, L, 1)
        beta = weights[..., 1:]                              # (B, L, 1)
        z_fused = gamma * z_specific + beta * z_general      # (B, L, C)
        return z_fused, weights


class TripletKnowledgeBase(nn.Module):
    """Complete Triplet Contrastive Knowledge Base (TrKB) Network."""

    def __init__(self, cfg: TrKBConfig):
        super().__init__()
        self.cfg = cfg
        s = cfg.slots
        c = cfg.c_dim

        # 1. Three independent trainable knowledge base matrices (Section 3.4.1)
        self.normal = nn.Parameter(torch.randn(s, c) * 0.1)    # Pi_nor: normal prototypes
        self.abnormal = nn.Parameter(torch.randn(s, c) * 0.1)  # Pi_abn: abnormal prototypes
        self.general = nn.Parameter(torch.randn(s, c) * 0.1)   # Pi_gen: shared prototypes

        # 2. Additive similarity engine
        self.sim = AdditiveSimilarity(c)

        # 3. Adaptive fusion gate
        self.fusion = AdaptiveFusion(c)

        # 4. Classification head
        self.classifier = nn.Linear(c, 1)

    def read_knowledge(self, z: torch.Tensor, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reads reconstructed features from a knowledge base (Equations 16-17, 19).
        
        Args:
            z: Input feature tensor of shape (B, L, C).
            memory: Knowledge base matrix of shape (S, C).
            
        Returns:
            Tuple of:
                - z_hat: Reconstructed feature tensor (B, L, C).
                - theta: Attention weight matrix (B, L, S).
                - entropy: Sparsity loss scalar L_spar (Eq. 19).
        """
        # Eq. 17: Softmax over knowledge slots
        scores = self.sim(z, memory)                             # (B, L, S)
        theta = torch.softmax(scores, dim=-1)                    # (B, L, S)

        # Eq. 16: Reconstructed feature matrix
        z_hat = theta @ memory                                   # (B, L, C)

        # Eq. 19: Sparsity loss (negative entropy)
        # L_spar = -1/L * sum_{l=1}^L sum_{s=1}^S theta * log(theta)
        eps = 1e-12
        entropy = -(theta * torch.log(theta + eps)).sum(dim=-1).mean()
        return z_hat, theta, entropy

    def forward_branch(
        self,
        z: torch.Tensor,
        specific_memory: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Processes a representation branch through specific and general KBs.
        
        Args:
            z: Feature representation (B, L, C).
            specific_memory: Specific KB matrix (self.normal or self.abnormal).
            
        Returns:
            Tuple of (logits, z_fused, sparsity_loss, fusion_weights).
        """
        # Read from specific KB
        z_spec, _, h_spec = self.read_knowledge(z, specific_memory)

        # Read from general KB
        z_gen, _, h_gen = self.read_knowledge(z, self.general)

        # Eq. 25: Adaptive fusion
        z_fused, weights = self.fusion(z_spec, z_gen)

        # Eq. 26: Pooling & Linear Classification Head
        pooled = z_fused.mean(dim=1)                             # (B, C)
        logits = self.classifier(pooled).squeeze(-1)             # (B,)

        total_sparsity = h_spec + h_gen
        return logits, z_fused, total_sparsity, weights

    def contrastive_loss(self) -> torch.Tensor:
        """Diverse Contrastive Loss across Knowledge Bases (Equation 20).
        
        L_contrast = -log( exp(add(pi_s, pi_s^+) / tau) / sum_{i != s}^{2S} exp(add(pi_s, pi_i) / tau) )
        """
        s = self.cfg.slots
        tau = self.cfg.tau
        slots = torch.cat([self.normal, self.abnormal], dim=0)  # (2S, C)

        if self.cfg.contrast_mode == "self_augment":
            # SimCLR paradigm (MATHEMATICAL_DECISIONS.md Item 3):
            # Positive pair pi_s^+ is a perturbed view of pi_s
            drop = nn.Dropout(p=self.cfg.augment_dropout)
            slots_pos = drop(slots)                              # (2S, C)

            # Similarity between positive pairs: (2S,)
            sim_pos = self.sim(slots.unsqueeze(1), slots_pos).squeeze(1)  # (2S,)
            pos_logit = torch.diagonal(sim_pos, 0) / tau                  # (2S,)

            # Similarities among all slots (2S, 2S)
            all_logits = self.sim(slots, slots) / tau            # (2S, 2S)
            # Mask out self-contrast
            mask_self = torch.eye(2 * s, dtype=torch.bool, device=slots.device)
            all_logits = all_logits.masked_fill(mask_self, -1e9)

            # Contrastive denominator: sum of exp over i != s
            exp_neg = torch.exp(all_logits).sum(dim=-1)          # (2S,)
            exp_pos = torch.exp(pos_logit)                       # (2S,)
            loss = -torch.log((exp_pos / (exp_pos + exp_neg)) + 1e-12).mean()
            return loss

        elif self.cfg.contrast_mode == "circular":
            # Legacy choice: adjacent slot circular pairing
            logits = self.sim(slots, slots) / tau
            logits = logits.masked_fill(torch.eye(2 * s, dtype=torch.bool, device=slots.device), -1e9)
            idx = torch.arange(s, device=slots.device)
            positive = torch.cat([(idx + 1) % s, (idx + 1) % s + s])
            return F.cross_entropy(logits, positive)
        else:
            raise ValueError(f"Unknown contrast_mode: {self.cfg.contrast_mode}")

    def diversity_loss(self) -> torch.Tensor:
        """Diversity Regularization (Equations 21-22).
        
        Maximizes similarity variance across slots with tanh activation bounding
        (MATHEMATICAL_DECISIONS.md Item 4).
        """
        total = 0.0
        for m in (self.normal, self.abnormal, self.general):
            s = len(m)
            # Apply tanh to bound similarity scores and prevent variance explosion
            scores = torch.tanh(self.sim(m, m))  # (S, S)
            # Extract off-diagonal similarities (j != i)
            off_diag = scores[~torch.eye(s, dtype=torch.bool, device=m.device)]
            off_diag = off_diag.view(s, s - 1)
            # Negative variance: minimizing loss maximizes variance
            var_term = -off_diag.var(dim=1, unbiased=False).mean()
            total = total + var_term
        return total / 3.0

    def compute_total_loss(
        self,
        z_normal: torch.Tensor,
        z_abnormal: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes complete four-term training objective (Equation 27).
        
        L = lambda_1 * L_spar + lambda_2 * L_contrast + lambda_3 * L_diversity + lambda_4 * L_cls
        """
        la, za_fused, ha, _ = self.forward_branch(z_normal, self.normal)
        le, ze_fused, he, _ = self.forward_branch(z_abnormal, self.abnormal)

        # 1. Sparsity Loss (Eq. 19)
        l_spar = (ha + he) / 2.0

        # 2. Contrastive Loss (Eq. 20)
        l_contrast = self.contrastive_loss()

        # 3. Diversity Loss (Eqs. 21-22)
        l_diversity = self.diversity_loss()

        # 4. Classification Loss (Eq. 26)
        logits = torch.cat([la, le], dim=0)
        labels = torch.cat([torch.zeros_like(la), torch.ones_like(le)], dim=0)
        l_cls = F.binary_cross_entropy_with_logits(logits, labels)

        # Eq. 27: Weighted sum
        w_spar, w_cont, w_div, w_cls = self.cfg.lambdas
        total_loss = (
            w_spar * l_spar +
            w_cont * l_contrast +
            w_div * l_diversity +
            w_cls * l_cls
        )

        loss_dict = {
            "total_loss": total_loss.item(),
            "l_spar": l_spar.item(),
            "l_contrast": l_contrast.item(),
            "l_diversity": l_diversity.item(),
            "l_cls": l_cls.item(),
        }
        return total_loss, loss_dict

    def anomaly_score(self, z: torch.Tensor) -> torch.Tensor:
        """Calculates test-time anomaly score via Euclidean distance to normal slots (Eq. 28).
        
        Score(z_t) = min_s || z_t - pi_s^nor ||_2
        
        Args:
            z: Input feature tensor of shape (B, L, C).
            
        Returns:
            Per-step anomaly scores of shape (B, L).
        """
        B, L, C = z.shape
        z_flat = z.reshape(-1, C)  # (B * L, C)
        # Pairwise Euclidean distances: (B * L, S)
        dists = torch.cdist(z_flat, self.normal)
        # Nearest distance to normal knowledge base
        min_dists, _ = dists.min(dim=-1)  # (B * L,)
        return min_dists.view(B, L)
