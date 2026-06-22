"""
Preprocessing: missing-value handling, normalization pipeline.
Scaler is fit on train data only and applied consistently to val/test.
"""

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values: forward-fill → backward-fill → linear interpolation."""
    df = df.ffill().bfill()
    df = df.interpolate(method="linear", limit_direction="both")
    remaining = df.isna().sum().sum()
    if remaining > 0:
        print(f"[Preprocessing] Warning: {remaining} NaN values remain after imputation")
        df = df.fillna(0)
    return df


class Normalizer:
    """StandardScaler wrapper that fits on train and transforms all splits consistently."""

    def __init__(self):
        self.scaler: Optional[StandardScaler] = None
        self.columns: Optional[list] = None

    def fit(self, train_df: pd.DataFrame) -> "Normalizer":
        """Fit scaler on training data only."""
        self.columns = train_df.columns.tolist()
        self.scaler = StandardScaler()
        self.scaler.fit(train_df.values)
        print(f"[Preprocessing] Scaler fit on {len(self.columns)} features")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data using the fitted scaler."""
        if self.scaler is None:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        values = self.scaler.transform(df[self.columns].values)
        return pd.DataFrame(values, index=df.index, columns=self.columns)

    def inverse_transform(self, data: np.ndarray, column: str) -> np.ndarray:
        """Inverse-transform a single column's data back to original scale."""
        if self.scaler is None:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        col_idx = self.columns.index(column)
        mean = self.scaler.mean_[col_idx]
        scale = self.scaler.scale_[col_idx]
        return data * scale + mean

    def save(self, path: Path) -> None:
        """Save scaler to disk."""
        with open(path, "wb") as f:
            pickle.dump({"scaler": self.scaler, "columns": self.columns}, f)
        print(f"[Preprocessing] Scaler saved to {path}")

    def load(self, path: Path) -> "Normalizer":
        """Load scaler from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.scaler = data["scaler"]
        self.columns = data["columns"]
        return self


def preprocess_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Normalizer]:
    """
    Full preprocessing pipeline:
    1. Handle missing values in each split
    2. Fit normalizer on train, transform all splits
    """
    train_df = handle_missing_values(train_df)
    val_df = handle_missing_values(val_df)
    test_df = handle_missing_values(test_df)

    normalizer = Normalizer().fit(train_df)
    train_norm = normalizer.transform(train_df)
    val_norm = normalizer.transform(val_df)
    test_norm = normalizer.transform(test_df)

    print(f"[Preprocessing] Normalized shapes - "
          f"Train: {train_norm.shape}, Val: {val_norm.shape}, Test: {test_norm.shape}")
    return train_norm, val_norm, test_norm, normalizer
