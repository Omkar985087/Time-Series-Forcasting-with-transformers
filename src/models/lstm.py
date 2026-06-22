"""
LSTM baseline model for time series forecasting.
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    Multi-layer LSTM baseline for time series forecasting.

    Architecture:
    1. Multi-layer LSTM encoder
    2. Take last hidden state
    3. Linear head → direct forecast of pred_len values
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        hidden_size: int = 128,
        n_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.hidden_size = hidden_size
        self.n_layers = n_layers

        # Input projection
        self.input_proj = nn.Linear(n_features, hidden_size)

        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )

        # Forecasting head
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            forecast: (batch, pred_len)
        """
        # Project input features
        x = self.input_proj(x)  # (batch, seq_len, hidden_size)

        # LSTM encoding
        lstm_out, (h_n, _) = self.lstm(x)  # lstm_out: (batch, seq_len, hidden_size)

        # Use last time step output
        last_out = lstm_out[:, -1, :]  # (batch, hidden_size)

        # Forecast
        forecast = self.head(last_out)  # (batch, pred_len)
        return forecast
