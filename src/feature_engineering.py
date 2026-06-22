"""
Feature engineering: lag features, rolling statistics, Fourier terms, calendar features.
"""

import numpy as np
import pandas as pd

from config import FeatureConfig


def add_lag_features(
    df: pd.DataFrame, cfg: FeatureConfig, target_column: str = "OT"
) -> pd.DataFrame:
    """Add lagged versions of columns. If lag_target_only, only lag the target."""
    if cfg.lag_target_only:
        cols_to_lag = [target_column]
    else:
        cols_to_lag = df.select_dtypes(include=[np.number]).columns.tolist()

    new_cols = {}
    for col in cols_to_lag:
        for lag in cfg.lag_steps:
            new_cols[f"{col}_lag{lag}"] = df[col].shift(lag)
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_rolling_features(
    df: pd.DataFrame, cfg: FeatureConfig, target_column: str = "OT"
) -> pd.DataFrame:
    """Add rolling mean and std. If lag_target_only, only for the target."""
    if cfg.lag_target_only:
        cols_to_roll = [target_column]
    else:
        original_cols = [c for c in df.columns if "_lag" not in c and "_roll" not in c]
        cols_to_roll = df[original_cols].select_dtypes(include=[np.number]).columns.tolist()

    new_cols = {}
    for col in cols_to_roll:
        for w in cfg.rolling_windows:
            new_cols[f"{col}_rollmean{w}"] = df[col].rolling(window=w, min_periods=1).mean()
            new_cols[f"{col}_rollstd{w}"] = df[col].rolling(window=w, min_periods=1).std()
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_fourier_features(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Add Fourier terms for cyclical time patterns."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex for Fourier features")

    new_cols = {}
    periods = {
        "hour": (df.index.hour, 24),
        "dayofweek": (df.index.dayofweek, 7),
        "month": (df.index.month, 12),
    }
    for name, (values, period) in periods.items():
        for k in range(1, cfg.n_fourier_terms + 1):
            new_cols[f"fourier_{name}_sin{k}"] = np.sin(2 * np.pi * k * values / period)
            new_cols[f"fourier_{name}_cos{k}"] = np.cos(2 * np.pi * k * values / period)
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add basic calendar features."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex")

    new_cols = {
        "hour": df.index.hour,
        "day_of_week": df.index.dayofweek,
        "month": df.index.month,
        "is_weekend": (df.index.dayofweek >= 5).astype(int),
    }
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def engineer_features(
    df: pd.DataFrame, cfg: FeatureConfig, target_column: str = "OT"
) -> pd.DataFrame:
    """
    Run the full feature engineering pipeline.
    Returns a new DataFrame with all engineered features, NaN rows dropped.
    """
    df = df.copy()
    print(f"[Features] Original shape: {df.shape}")

    df = add_calendar_features(df)
    df = add_fourier_features(df, cfg)
    df = add_lag_features(df, cfg, target_column)
    df = add_rolling_features(df, cfg, target_column)

    # Drop rows with NaNs introduced by lag/rolling operations
    n_before = len(df)
    df = df.dropna()
    print(f"[Features] Dropped {n_before - len(df)} NaN rows")
    print(f"[Features] Final shape: {df.shape}")
    return df
