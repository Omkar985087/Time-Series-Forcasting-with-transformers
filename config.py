"""
Central configuration for the Time Series Forecasting & Anomaly Detection project.
All hyperparameters, paths, and settings are defined here.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class DataConfig:
    """Data-related configuration."""
    data_dir: Path = PROJECT_ROOT / "data"
    dataset_url: str = (
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/"
        "main/ETT-small/ETTh1.csv"
    )
    dataset_filename: str = "ETTh1.csv"
    target_column: str = "OT"
    date_column: str = "date"
    # Chronological split ratios (train / val / test)
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2


@dataclass
class FeatureConfig:
    """Feature engineering configuration."""
    lag_steps: List[int] = field(default_factory=lambda: [1, 3, 6, 12, 24])
    rolling_windows: List[int] = field(default_factory=lambda: [6, 12, 24])
    n_fourier_terms: int = 3
    # Only create lag/rolling features for the target column to keep feature count manageable
    lag_target_only: bool = True


@dataclass
class TransformerConfig:
    """PatchTST-style Transformer hyperparameters."""
    d_model: int = 64
    n_heads: int = 4
    n_encoder_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    patch_len: int = 16
    stride: int = 8
    # Activation inside TransformerEncoder feed-forward
    activation: str = "gelu"


@dataclass
class LSTMConfig:
    """LSTM baseline hyperparameters."""
    hidden_size: int = 64
    n_layers: int = 2
    dropout: float = 0.2


@dataclass
class TrainingConfig:
    """Training loop configuration."""
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 30
    patience: int = 5          # Early stopping patience
    seq_len: int = 96          # Lookback window (96 h = 4 days)
    pred_lens: List[int] = field(default_factory=lambda: [24, 48, 96])
    seed: int = 42


@dataclass
class AnomalyConfig:
    """Anomaly detection configuration."""
    percentile_threshold: float = 95.0
    # Synthetic anomaly injection
    anomaly_fraction: float = 0.05   # Fraction of test points to corrupt
    spike_magnitude: float = 5.0     # Std-devs for point anomalies
    level_shift_magnitude: float = 3.0
    level_shift_duration: int = 12   # Hours


@dataclass
class OutputConfig:
    """Output paths."""
    output_dir: Path = PROJECT_ROOT / "outputs"
    models_dir: Path = PROJECT_ROOT / "outputs" / "models"
    figures_dir: Path = PROJECT_ROOT / "outputs" / "figures"
    results_dir: Path = PROJECT_ROOT / "outputs" / "results"

    def makedirs(self):
        """Create all output directories."""
        for d in [self.output_dir, self.models_dir, self.figures_dir, self.results_dir]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    """Top-level project configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def __post_init__(self):
        self.output.makedirs()
        self.data.data_dir.mkdir(parents=True, exist_ok=True)
