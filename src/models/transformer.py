"""
PatchTST-inspired Transformer model for time series forecasting.

Architecture:
1. RevIN normalization
2. Linear input projection (all features -> d_model)
3. Patch embedding on the projected sequence
4. Learnable positional encoding
5. Stack of TransformerEncoder layers
6. Flatten + Linear head -> direct forecast
7. RevIN denormalization
"""

import torch
import torch.nn as nn

from .components import RevIN, PatchEmbedding, LearnablePositionalEncoding


class PatchTSTModel(nn.Module):
    """
    PatchTST-inspired Transformer for multivariate time series forecasting.

    Projects all input features into d_model space, then applies
    patch embedding + Transformer encoding for efficient processing.
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        target_idx: int = 0,
        d_model: int = 64,
        n_heads: int = 4,
        n_encoder_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        patch_len: int = 16,
        stride: int = 8,
        activation: str = "gelu",
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.target_idx = target_idx

        # Reversible Instance Normalization
        self.revin = RevIN(num_features=n_features, target_idx=target_idx)

        # Patch embedding (operates on 1D sequences per feature channel)
        self.patch_embed = PatchEmbedding(
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            dropout=dropout,
        )
        self.n_patches = self.patch_embed.num_patches(seq_len)

        # Positional encoding
        self.pos_enc = LearnablePositionalEncoding(
            d_model=d_model,
            max_patches=self.n_patches + 10,
            dropout=dropout,
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,  # Pre-norm for better training stability
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_encoder_layers,
        )

        # Layer norm before head
        self.layer_norm = nn.LayerNorm(d_model)

        # Forecasting head: flatten patches -> pred_len (applied to target channel tokens only)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.n_patches * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, pred_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            forecast: (batch, pred_len)
        """
        batch_size = x.size(0)

        # 1) RevIN normalization
        x = self.revin(x, mode="norm")  # (batch, seq_len, n_features)

        # 2) Channel-Independent Reshaping
        # Permute to (batch, n_features, seq_len) and flatten batch/channel dims
        x_ci = x.permute(0, 2, 1).reshape(batch_size * self.n_features, self.seq_len)

        # 3) Patch embedding: (batch * n_features, n_patches, d_model)
        patches = self.patch_embed(x_ci)

        # 4) Add positional encoding
        patches = self.pos_enc(patches)

        # 5) Transformer encoding: (batch * n_features, n_patches, d_model)
        encoded = self.transformer_encoder(patches)
        encoded = self.layer_norm(encoded)

        # Reshape back to separate batch and features: (batch, n_features, n_patches, d_model)
        encoded = encoded.reshape(batch_size, self.n_features, self.n_patches, self.d_model)

        # Extract only the target feature's tokens
        target_encoded = encoded[:, self.target_idx, :, :]  # (batch, n_patches, d_model)

        # 6) Forecasting head: maps (batch, n_patches, d_model) -> (batch, pred_len)
        forecast = self.head(target_encoded)

        # 7) RevIN denormalization using the target channel statistics
        forecast = self.revin(forecast, mode="denorm")

        return forecast
