"""
Shared model components: PatchEmbedding, PositionalEncoding, RevIN.
"""

import math
import torch
import torch.nn as nn


class RevIN(nn.Module):
    """
    Reversible Instance Normalization.
    Normalizes input per-instance and can denormalize output to original scale.
    Handles non-stationary time series by removing instance-level statistics.
    """

    def __init__(self, num_features: int, target_idx: int = 0, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.target_idx = target_idx
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

        # Buffers for storing instance stats during forward pass
        # Non-persistent: these are transient runtime state, not saved in state_dict
        self.register_buffer("mean", torch.zeros(1), persistent=False)
        self.register_buffer("stdev", torch.ones(1), persistent=False)

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, features) for norm; (batch, pred_len) for denorm
            mode: 'norm' to normalize, 'denorm' to reverse
        """
        if mode == "norm":
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == "denorm":
            x = self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return x

    def _get_statistics(self, x: torch.Tensor):
        """Compute and store per-instance mean and std."""
        # x: (batch, seq_len, features) — compute stats over seq_len
        self.mean = x.mean(dim=1, keepdim=True).detach()  # (batch, 1, features)
        self.stdev = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Denormalize — x may be (batch, pred_len) or (batch, pred_len, 1)."""
        # We only denormalize the target channel
        # Use mean/stdev from the last normalize call
        mean = self.mean[:, :, self.target_idx]   # (batch, 1)
        stdev = self.stdev[:, :, self.target_idx]  # (batch, 1)
        if x.ndim == 3:
            mean = mean.unsqueeze(-1)
            stdev = stdev.unsqueeze(-1)
            
        if self.affine:
            weight = self.affine_weight[self.target_idx]
            bias = self.affine_bias[self.target_idx]
            x = (x - bias) / (weight + self.eps)
        x = x * stdev + mean
        return x


class PatchEmbedding(nn.Module):
    """
    Patch-based tokenization for time series.
    Splits a 1D sequence into overlapping/non-overlapping patches,
    then projects each patch to d_model dimensions.
    """

    def __init__(self, patch_len: int, stride: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

        # Linear projection of each patch
        self.projection = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len) — single channel
        Returns:
            patches: (batch, n_patches, d_model)
        """
        # Unfold into patches: (batch, n_patches, patch_len)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # Project: (batch, n_patches, d_model)
        x = self.projection(x)
        x = self.dropout(x)
        return x

    def num_patches(self, seq_len: int) -> int:
        """Calculate number of patches for a given sequence length."""
        return max(0, (seq_len - self.patch_len) // self.stride + 1)


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding added to patch embeddings."""

    def __init__(self, d_model: int, max_patches: int = 512, dropout: float = 0.1):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, n_patches, d_model)
        Returns:
            (batch, n_patches, d_model) with positional encoding added
        """
        n_patches = x.size(1)
        x = x + self.pos_embed[:, :n_patches, :]
        return self.dropout(x)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (fallback/alternative)."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)
