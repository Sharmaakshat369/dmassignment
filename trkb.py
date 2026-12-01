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
from torch.utils.checkpoint import checkpoint


def _normalize_vecs(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Projects vectors onto the unit L2 hypersphere along the feature dimension."""
    return F.normalize(x, p=2, dim=-1, eps=eps)


@dataclass
class TrKBConfig:
    slots: int = 300          # Number of knowledge slots per base (S = 300 for SMD)
    c_dim: int = 128          # Feature dimension (C = 2 * D_model = 128 for SMD)
    tau: float = 0.5          # Contrastive temperature parameter (tau)
    lambdas: Tuple[float, float, float, float] = (0.5, 1.0, 0.5, 1.0)  # (spar, contrast, diversity, cls)
    contrast_mode: str = "self_augment"  # "self_augment" (SimCLR analogue) or "circular" (legacy)
    augment_dropout: float = 0.1         # Dropout rate for prototype self-augmentation
    # Engineering modifications (documented in MINIMAL_FIX_PLAN.md):
    normalize_representations: bool = True  # Consistent unit-L2 normalization across sim, align, and scoring
    use_cross_query_cls: bool = True        # Symmetric cross-query BCE preventing static KB identity shortcut
    lambda_balance: float = 0.0             # Weight for batch-marginal slot usage balance (-H(bar_theta))
    lambda_align: float = 0.0               # Weight for Euclidean reconstruction + nearest-slot pull loss


class AdditiveSimilarity(nn.Module):
    """Learnable Additive Similarity (Equation 18 with Bahdanau tanh correction).
    
    Paper text: "realizes the nonlinear interaction modelling between feature z_l and knowledge point pi_s"
    Formula: add(z_l, pi_s) = v^T * tanh(W_q * z_hat_l + W_k * pi_hat_s)
    Engineering modification: optional unit-L2 normalization of q and k ensures
    balanced O(1) projection magnitudes between STFE queries and KB slots.
    """

    def __init__(self, dim: int, normalize_inputs: bool = True):
        super().__init__()
        self.dim = dim
        self.normalize_inputs = normalize_inputs
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, 1, bias=False)

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        return _normalize_vecs(x) if self.normalize_inputs else x

    def _score_proj(self, pq: torch.Tensor, pk: torch.Tensor) -> torch.Tensor:
        return self.v(torch.tanh(pq.unsqueeze(-2) + pk)).squeeze(-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Computes similarity scores between queries q and keys k.
        
        Uses L3-cache-sized token chunking (with activation checkpointing during training)
        when q is a 3D batch tensor (B, L, C) and k is (S, C), preserving exact outputs and
        gradients while eliminating multi-gigabyte intermediate allocations on CPU.
        """
        q_in = self._prep(q)
        k_in = self._prep(k)
        proj_q = self.wq(q_in)
        proj_k = self.wk(k_in)

        if proj_q.ndim == 3 and proj_k.ndim == 2 and proj_q.size(0) * proj_q.size(1) > 128:
            B, L, C = proj_q.shape
            flat_q = proj_q.reshape(B * L, C)
            use_ckpt = torch.is_grad_enabled() and (proj_q.requires_grad or proj_k.requires_grad)
            chunks = []
            for start in range(0, B * L, 128):
                pq_c = flat_q[start : start + 128]
                if use_ckpt:
                    chunks.append(checkpoint(self._score_proj, pq_c, proj_k, use_reentrant=False))
                else:
                    chunks.append(self._score_proj(pq_c, proj_k))
            return torch.cat(chunks, dim=0).view(B, L, -1)

        return self._score_proj(proj_q, proj_k)

    def pair_score(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Computes paired elementwise additive similarity between aligned tensors q and k of shape (..., C)."""
        q_in = self._prep(q)
        k_in = self._prep(k)
        interaction = torch.tanh(self.wq(q_in) + self.wk(k_in))
        return self.v(interaction).squeeze(-1)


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

        # 2. Additive similarity engine (consistent representation normalization)
        self.sim = AdditiveSimilarity(c, normalize_inputs=cfg.normalize_representations)

        # 3. Adaptive fusion gate
        self.fusion = AdaptiveFusion(c)

        # 4. Classification head
        self.classifier = nn.Linear(c, 1)

    def _prep_vecs(self, x: torch.Tensor) -> torch.Tensor:
        return _normalize_vecs(x) if self.cfg.normalize_representations else x

    @staticmethod
    def _marginal_usage_entropy(theta: torch.Tensor) -> torch.Tensor:
        """Entropy of batch-marginal slot usage H(mean_{b,l}(theta)) in [0, ln(S)]."""
        theta_bar = theta.mean(dim=(0, 1))
        return -(theta_bar * torch.log(theta_bar + 1e-12)).sum()

    def read_knowledge(self, z: torch.Tensor, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reads reconstructed features from a knowledge base (Equations 16-17, 19).
        
        Args:
            z: Input feature tensor of shape (B, L, C).
            memory: Knowledge base matrix of shape (S, C).
            
        Returns:
            Tuple of:
                - z_hat: Reconstructed feature tensor (B, L, C).
                - theta: Attention weight matrix (B, L, S).
                - entropy: Per-token sparsity loss scalar L_spar (Eq. 19).
        """
        z_in = self._prep_vecs(z)
        mem_in = self._prep_vecs(memory)

        # Eq. 17: Softmax over knowledge slots
        scores = self.sim(z_in, mem_in)                          # (B, L, S)
        theta = torch.softmax(scores, dim=-1)                    # (B, L, S)

        # Eq. 16: Reconstructed feature matrix in unified normalized space
        z_hat = theta @ mem_in                                   # (B, L, C)

        # Eq. 19: Per-token sparsity loss (entropy)
        eps = 1e-12
        entropy = -(theta * torch.log(theta + eps)).sum(dim=-1).mean()
        return z_hat, theta, entropy

    def _forward_branch_detailed(
        self,
        z: torch.Tensor,
        specific_memory: torch.Tensor,
        cached_general: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Internal branch helper returning detailed per-token and attention outputs."""
        z_spec, theta_spec, h_spec = self.read_knowledge(z, specific_memory)
        if cached_general is not None:
            z_gen, theta_gen, h_gen = cached_general
        else:
            z_gen, theta_gen, h_gen = self.read_knowledge(z, self.general)

        # Eq. 25: Adaptive fusion
        z_fused, weights = self.fusion(z_spec, z_gen)

        # Eq. 26: Pooling & Linear Classification Head
        pooled = z_fused.mean(dim=1)                             # (B, C)
        logits = self.classifier(pooled).squeeze(-1)             # (B,)
        return logits, z_fused, h_spec, h_gen, theta_spec, theta_gen, z_spec, z_gen, weights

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
        logits, z_fused, h_spec, h_gen, _, _, _, _, weights = self._forward_branch_detailed(z, specific_memory)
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

            # Similarity between positive pairs using consistent normalization
            pos_logit = self.sim.pair_score(slots, slots_pos) / tau  # (2S,)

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
        """Computes training objective (Equation 27 + engineering refinements).
        
        Base Eq. 27:
            L_base = lambda_1 * L_spar + lambda_2 * L_contrast + lambda_3 * L_diversity + lambda_4 * L_cls
        Engineering refinements (MINIMAL_FIX_PLAN.md):
            - Symmetric cross-query BCE in L_cls (prevents static KB identity shortcut)
            - Batch-marginal slot usage entropy balance L_balance = -mean(H(bar_theta))
            - Euclidean reconstruction + nearest-slot alignment L_align in unified normalized space
        """
        (
            la_nor, _, ha_spec, ha_gen, th_a_nor, th_a_gen, za_spec, za_gen, _
        ) = self._forward_branch_detailed(z_normal, self.normal)
        (
            le_abn, _, he_spec, he_gen, th_e_abn, th_e_gen, ze_spec, ze_gen, _
        ) = self._forward_branch_detailed(z_abnormal, self.abnormal)

        # 1. Per-token Sparsity Loss (Eq. 19, strictly token-level entropy)
        l_spar = ((ha_spec + ha_gen) + (he_spec + he_gen)) / 2.0

        # Batch-marginal slot usage entropies tracked separately from per-token entropy
        h_marg_nor = self._marginal_usage_entropy(th_a_nor)
        h_marg_abn = self._marginal_usage_entropy(th_e_abn)
        h_marg_gen = self._marginal_usage_entropy(0.5 * (th_a_gen + th_e_gen))
        l_balance = -(h_marg_nor + h_marg_abn + h_marg_gen) / 3.0

        # 2. Contrastive Loss (Eq. 20)
        l_contrast = self.contrastive_loss()

        # 3. Diversity Loss (Eqs. 21-22)
        l_diversity = self.diversity_loss()

        # 4. Classification Loss (Eq. 26 + symmetric cross-query guard, reusing general KB reads)
        matched_logits = torch.cat([la_nor, le_abn], dim=0)
        matched_labels = torch.cat([torch.zeros_like(la_nor), torch.ones_like(le_abn)], dim=0)
        l_cls_matched = F.binary_cross_entropy_with_logits(matched_logits, matched_labels)

        if self.cfg.use_cross_query_cls:
            le_nor, _, _, _, _, _, _, _, _ = self._forward_branch_detailed(
                z_abnormal, self.normal, cached_general=(ze_gen, th_e_gen, he_gen)
            )
            la_abn, _, _, _, _, _, _, _, _ = self._forward_branch_detailed(
                z_normal, self.abnormal, cached_general=(za_gen, th_a_gen, ha_gen)
            )
            cross_logits = torch.cat([le_nor, la_abn], dim=0)
            cross_labels = torch.cat([torch.ones_like(le_nor), torch.zeros_like(la_abn)], dim=0)
            l_cls_cross = F.binary_cross_entropy_with_logits(cross_logits, cross_labels)
            l_cls = 0.5 * (l_cls_matched + l_cls_cross)
        else:
            l_cls = l_cls_matched

        # 5. Euclidean Prototype Alignment & Reconstruction Loss (same normalization as sim & scoring)
        c = z_normal.size(-1)
        z_norm_u = self._prep_vecs(z_normal)
        z_abn_u = self._prep_vecs(z_abnormal)
        mem_nor_u = self._prep_vecs(self.normal)
        l_recon = (
            (z_norm_u - za_spec).pow(2).sum(dim=-1).mean()
            + (z_abn_u - ze_spec).pow(2).sum(dim=-1).mean()
        )
        dists_nor = torch.cdist(z_norm_u.reshape(-1, c), mem_nor_u)
        l_pull = dists_nor.min(dim=-1).values.pow(2).mean()
        l_align = 0.5 * l_recon + l_pull

        # Eq. 27 weighted sum + optional balance & alignment engineering terms
        w_spar, w_cont, w_div, w_cls = self.cfg.lambdas
        total_loss = (
            w_spar * l_spar
            + w_cont * l_contrast
            + w_div * l_diversity
            + w_cls * l_cls
            + self.cfg.lambda_balance * l_balance
            + self.cfg.lambda_align * l_align
        )

        loss_dict = {
            "total_loss": total_loss.item(),
            "l_spar": l_spar.item(),
            "l_contrast": l_contrast.item(),
            "l_diversity": l_diversity.item(),
            "l_cls": l_cls.item(),
            "l_balance": l_balance.item(),
            "l_align": l_align.item(),
            "h_tok_nor": ha_spec.item(),
            "h_tok_abn": he_spec.item(),
            "h_tok_gen": (0.5 * (ha_gen + he_gen)).item(),
            "h_marg_nor": h_marg_nor.item(),
            "h_marg_abn": h_marg_abn.item(),
            "h_marg_gen": h_marg_gen.item(),
        }
        return total_loss, loss_dict

    def anomaly_score(self, z: torch.Tensor) -> torch.Tensor:
        """Calculates test-time anomaly score via Euclidean distance to normal slots (Eq. 28).
        
        Score(z_t) = min_s || z_hat_t - pi_hat_s^nor ||_2
        Uses the exact same representation normalization as AdditiveSimilarity and L_align.
        
        Args:
            z: Input feature tensor of shape (B, L, C).
            
        Returns:
            Per-step anomaly scores of shape (B, L).
        """
        B, L, C = z.shape
        z_in = self._prep_vecs(z).reshape(-1, C)  # (B * L, C)
        mem_in = self._prep_vecs(self.normal)     # (S, C)
        # Pairwise Euclidean distances: (B * L, S)
        dists = torch.cdist(z_in, mem_in)
        # Nearest distance to normal knowledge base
        min_dists, _ = dists.min(dim=-1)  # (B * L,)
        return min_dists.view(B, L)
