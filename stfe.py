"""Spatio-Temporal Feature Extraction (STFE) Module.

Reference:
    Xia & Mao, "Time series anomaly detection based on enhanced anomaly simulation
    and triplet contrastive knowledge base", Knowledge-Based Systems 331 (2025) 114800.
    Section 3.3, Equations 10-15, and Figure 2.

Architecture:
    Dual-path parallel encoder decoupling spatial and temporal feature extraction:
    1. Temporal-Spatial (TS) Encoder:
       - Input Embedding (N -> D_model) + Positional Encoding
       - Temporal Transformer (H layers along time dimension L)
       - Transposition to (D_model, L) + Positional Encoding
       - Spatial Transformer (H layers along latent channel dimension D_model)
       - Transposition back to (L, D_model) -> X_TS
    2. Spatial-Temporal (ST) Encoder:
       - Transposition to (N, L) + Positional Encoding (w/o embedding)
       - Spatial Transformer (H layers along sensor dimension N)
       - Transposition back to (L, N)
       - Input Embedding (N -> D_model) + Positional Encoding
       - Temporal Transformer (H layers along time dimension L) -> X_ST_OUT
    3. Feature Fusion:
       - Concatenate [X_TS, X_ST_OUT] along feature dimension -> (L, 2 * D_model)
       - Feature Fusion Linear Layer -> Output Z (L, 2 * D_model)
"""
import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class STFEConfig:
    n_vars: int = 38          # Number of sensors/variables (N)
    window: int = 16          # Window length (L)
    d_model: int = 64         # Latent hidden dimension (D_model)
    heads: int = 16           # Number of attention heads (h = 16 for SMD/SWaT/MSL)
    layers: int = 1           # Number of Transformer layers per block (H)
    dropout: float = 0.1      # Dropout rate
    dim_feedforward: Optional[int] = None  # FFN intermediate dimension (defaults to 4 * d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding (Equations 10-11)."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # Shape: (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Adds positional encoding to x: (B, seq_len, d_model)."""
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)


class TransformerBlock(nn.Module):
    """Transformer Encoder layer (Multi-Head Self-Attention + FFN + Residual + LayerNorm)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # Multi-Head Self-Attention + Residual + Norm
        attn_out, _ = self.self_attn(src, src, src)
        src = self.norm1(src + self.dropout1(attn_out))

        # Feed-Forward Network + Residual + Norm
        ffn_out = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ffn_out))
        return src


class TemporalSpatialEncoder(nn.Module):
    """Temporal-Spatial (TS) Encoder Pathway (Section 3.3.1)."""

    def __init__(self, cfg: STFEConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        w = cfg.window
        ffn_d = cfg.dim_feedforward or 4 * d
        ffn_w = 4 * w

        # Decouple spatial heads to ensure divisibility: gcd(heads, window)
        h_temp = cfg.heads
        h_spat = math.gcd(cfg.heads, w)

        self.embed_time = nn.Linear(cfg.n_vars, d)
        self.pe_time = SinusoidalPositionalEncoding(d, max_len=max(w, 500))
        self.time_layers = nn.ModuleList([
            TransformerBlock(d, h_temp, ffn_d, cfg.dropout) for _ in range(cfg.layers)
        ])

        self.pe_spatial = SinusoidalPositionalEncoding(w, max_len=max(d, 500))
        self.spatial_layers = nn.ModuleList([
            TransformerBlock(w, h_spat, ffn_w, cfg.dropout) for _ in range(cfg.layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Input Embedding + PE along time
        x_time = self.embed_time(x)          # (B, L, N) -> (B, L, D_model)
        x_time = self.pe_time(x_time)        # (B, L, D_model)

        # 2. Temporal Transformer along time dimension L
        for layer in self.time_layers:
            x_time = layer(x_time)           # (B, L, D_model)

        # 3. Transpose to (B, D_model, L) + Positional Encoding (w/o embedding)
        x_spatial = x_time.transpose(1, 2)   # (B, D_model, L)
        x_spatial = self.pe_spatial(x_spatial)

        # 4. Spatial Transformer along channel dimension D_model
        for layer in self.spatial_layers:
            x_spatial = layer(x_spatial)     # (B, D_model, L)

        # 5. Transpose back to (B, L, D_model)
        x_ts = x_spatial.transpose(1, 2)     # (B, L, D_model)
        return x_ts


class SpatialTemporalEncoder(nn.Module):
    """Spatial-Temporal (ST) Encoder Pathway (Section 3.3.2)."""

    def __init__(self, cfg: STFEConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        w = cfg.window
        n = cfg.n_vars
        ffn_d = cfg.dim_feedforward or 4 * d
        ffn_w = 4 * w

        h_temp = cfg.heads
        h_spat = math.gcd(cfg.heads, w)

        # Spatial step: PE added directly without embedding
        self.pe_spatial = SinusoidalPositionalEncoding(w, max_len=max(n, 500))
        self.spatial_layers = nn.ModuleList([
            TransformerBlock(w, h_spat, ffn_w, cfg.dropout) for _ in range(cfg.layers)
        ])

        # Temporal step: Embedding + PE along time
        self.embed_time = nn.Linear(n, d)
        self.pe_time = SinusoidalPositionalEncoding(d, max_len=max(w, 500))
        self.time_layers = nn.ModuleList([
            TransformerBlock(d, h_temp, ffn_d, cfg.dropout) for _ in range(cfg.layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Transpose input to (B, N, L) + PE along sensor dimension N
        x_spatial = x.transpose(1, 2)        # (B, L, N) -> (B, N, L)
        x_spatial = self.pe_spatial(x_spatial)

        # 2. Spatial Transformer along sensor dimension N
        for layer in self.spatial_layers:
            x_spatial = layer(x_spatial)     # (B, N, L)

        # 3. Transpose back to (B, L, N)
        x_trans = x_spatial.transpose(1, 2)  # (B, L, N)

        # 4. Embedding + PE along time
        x_time = self.embed_time(x_trans)    # (B, L, D_model)
        x_time = self.pe_time(x_time)

        # 5. Temporal Transformer along time dimension L
        for layer in self.time_layers:
            x_time = layer(x_time)           # (B, L, D_model)

        return x_time                        # X_ST_OUT: (B, L, D_model)


class STFE(nn.Module):
    """Complete Spatio-Temporal Feature Extraction Network (Section 3.3)."""

    def __init__(self, cfg: STFEConfig):
        super().__init__()
        self.cfg = cfg
        self.ts_encoder = TemporalSpatialEncoder(cfg)
        self.st_encoder = SpatialTemporalEncoder(cfg)
        
        # Feature fusion linear layer: 2 * D_model -> 2 * D_model
        c = 2 * cfg.d_model
        self.fusion = nn.Linear(c, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of STFE.
        
        Args:
            x: Input tensor of shape (B, L, N).
            
        Returns:
            Fused feature representation Z of shape (B, L, 2 * D_model).
        """
        x_ts = self.ts_encoder(x)            # (B, L, D_model)
        x_st = self.st_encoder(x)            # (B, L, D_model)

        # Concatenate along feature dimension
        concat_features = torch.cat([x_ts, x_st], dim=-1)  # (B, L, 2 * D_model)

        # Final linear feature fusion layer
        z = self.fusion(concat_features)     # (B, L, 2 * D_model)
        return z
