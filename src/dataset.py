"""
PyTorch Dataset and DataLoader factory for time-series sliding-window approach.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class TimeSeriesDataset(Dataset):
    """
    Sliding-window dataset for time-series forecasting.

    Each sample:
        X: (seq_len, n_features)  — historical lookback window
        y: (pred_len,)            — future target values
    """

    def __init__(
        self,
        data: pd.DataFrame,
        target_column: str,
        seq_len: int,
        pred_len: int,
    ):
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Convert to numpy arrays
        self.features = data.values.astype(np.float32)
        target_idx = data.columns.get_loc(target_column)
        self.targets = data.iloc[:, target_idx].values.astype(np.float32)
        self.n_samples = len(data) - seq_len - pred_len + 1

        if self.n_samples <= 0:
            raise ValueError(
                f"Not enough data for seq_len={seq_len}, pred_len={pred_len}. "
                f"Got {len(data)} rows, need at least {seq_len + pred_len}."
            )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_start = idx
        x_end = idx + self.seq_len
        y_start = x_end
        y_end = y_start + self.pred_len

        x = torch.from_numpy(self.features[x_start:x_end])  # (seq_len, n_features)
        y = torch.from_numpy(self.targets[y_start:y_end])    # (pred_len,)
        return x, y


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str,
    seq_len: int,
    pred_len: int,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders."""
    train_ds = TimeSeriesDataset(train_df, target_column, seq_len, pred_len)
    val_ds = TimeSeriesDataset(val_df, target_column, seq_len, pred_len)
    test_ds = TimeSeriesDataset(test_df, target_column, seq_len, pred_len)

    print(f"[Dataset] pred_len={pred_len} -> "
          f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
