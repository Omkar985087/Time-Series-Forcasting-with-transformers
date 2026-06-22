"""
Data loader: download ETTh1 dataset and perform chronological train/val/test split.
"""

import pandas as pd
import requests
from pathlib import Path

from config import DataConfig


def download_dataset(cfg: DataConfig) -> Path:
    """Download ETTh1.csv from GitHub if not already present."""
    filepath = cfg.data_dir / cfg.dataset_filename
    if filepath.exists():
        print(f"[DataLoader] Dataset already exists at {filepath}")
        return filepath

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DataLoader] Downloading ETTh1.csv from {cfg.dataset_url} ...")
    response = requests.get(cfg.dataset_url, timeout=60)
    response.raise_for_status()
    filepath.write_bytes(response.content)
    print(f"[DataLoader] Saved to {filepath} ({filepath.stat().st_size:,} bytes)")
    return filepath


def load_dataset(cfg: DataConfig) -> pd.DataFrame:
    """Load the ETTh1 CSV into a DataFrame with datetime index."""
    filepath = download_dataset(cfg)
    df = pd.read_csv(filepath, parse_dates=[cfg.date_column])
    df.set_index(cfg.date_column, inplace=True)
    df = df.sort_index()
    print(f"[DataLoader] Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"[DataLoader] Date range: {df.index[0]} -> {df.index[-1]}")
    return df


def split_data(
    df: pd.DataFrame,
    cfg: DataConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological train / val / test split.
    No shuffling — preserves temporal order.
    """
    n = len(df)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    print(f"[DataLoader] Split sizes - Train: {len(train_df)}, "
          f"Val: {len(val_df)}, Test: {len(test_df)}")
    return train_df, val_df, test_df
