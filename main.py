"""
Main entry point — orchestrates the full Time Series Forecasting & Anomaly Detection pipeline.

Usage:
    uv run python main.py
"""

import sys
import time
import warnings

import numpy as np
import torch

from config import Config
from src.data_loader import load_dataset, split_data
from src.feature_engineering import engineer_features
from src.preprocessing import preprocess_splits
from src.dataset import create_dataloaders
from src.models.transformer import PatchTSTModel
from src.models.lstm import LSTMModel
from src.trainer import Trainer
from src.evaluator import evaluate_model, compare_models
from src.anomaly import run_anomaly_pipeline, inject_synthetic_anomalies, compute_reconstruction_errors
from src.visualizer import (
    plot_dataset_overview,
    plot_correlation_heatmap,
    plot_seasonal_decomposition,
    plot_training_curves,
    plot_predictions_vs_actual,
    plot_scatter_pred_vs_actual,
    plot_model_comparison,
    plot_anomaly_detection,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """Run the full pipeline."""
    t_start = time.time()
    cfg = Config()
    set_seed(cfg.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Device: {device}")
    print(f"[*] Config: seq_len={cfg.training.seq_len}, "
          f"horizons={cfg.training.pred_lens}, "
          f"epochs={cfg.training.epochs}\n")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 1: Load and explore data
    # ══════════════════════════════════════════════════════════════════════
    print("=" * 60)
    print("STEP 1: DATA LOADING & EXPLORATION")
    print("=" * 60)

    raw_df = load_dataset(cfg.data)
    plot_dataset_overview(raw_df, cfg.output.figures_dir)
    plot_correlation_heatmap(raw_df, cfg.output.figures_dir)
    plot_seasonal_decomposition(raw_df, cfg.data.target_column, cfg.output.figures_dir)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 2: Feature engineering
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 60)

    featured_df = engineer_features(raw_df, cfg.features, cfg.data.target_column)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 3: Split & preprocess
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("STEP 3: SPLIT & PREPROCESSING")
    print("=" * 60)

    train_df, val_df, test_df = split_data(featured_df, cfg.data)
    train_norm, val_norm, test_norm, normalizer = preprocess_splits(train_df, val_df, test_df)
    normalizer.save(cfg.output.models_dir / "scaler.pkl")

    n_features = train_norm.shape[1]
    target_idx = train_norm.columns.get_loc(cfg.data.target_column)
    print(f"  Number of input features: {n_features}")
    print(f"  Target column index: {target_idx}")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 4 & 5: Train and evaluate across horizons
    # ══════════════════════════════════════════════════════════════════════
    all_results = []
    all_histories = {}

    for pred_len in cfg.training.pred_lens:
        print(f"\n{'='*60}")
        print(f"HORIZON: {pred_len}h")
        print(f"{'='*60}")

        # Create DataLoaders for this horizon
        train_loader, val_loader, test_loader = create_dataloaders(
            train_norm, val_norm, test_norm,
            target_column=cfg.data.target_column,
            seq_len=cfg.training.seq_len,
            pred_len=pred_len,
            batch_size=cfg.training.batch_size,
        )

        # ── Train Transformer ────────────────────────────────────────
        transformer = PatchTSTModel(
            n_features=n_features,
            seq_len=cfg.training.seq_len,
            pred_len=pred_len,
            target_idx=target_idx,
            d_model=cfg.transformer.d_model,
            n_heads=cfg.transformer.n_heads,
            n_encoder_layers=cfg.transformer.n_encoder_layers,
            d_ff=cfg.transformer.d_ff,
            dropout=cfg.transformer.dropout,
            patch_len=cfg.transformer.patch_len,
            stride=cfg.transformer.stride,
            activation=cfg.transformer.activation,
        )

        t_trainer = Trainer(
            model=transformer,
            train_loader=train_loader,
            val_loader=val_loader,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            epochs=cfg.training.epochs,
            patience=cfg.training.patience,
            checkpoint_path=cfg.output.models_dir / f"transformer_h{pred_len}.pt",
            device=device,
            model_name=f"Transformer (h={pred_len})",
        )
        t_history = t_trainer.train()

        # Evaluate Transformer
        t_result = evaluate_model(
            transformer, test_loader, "Transformer", pred_len, device
        )
        all_results.append(t_result)

        # ── Train LSTM ────────────────────────────────────────────────
        lstm = LSTMModel(
            n_features=n_features,
            seq_len=cfg.training.seq_len,
            pred_len=pred_len,
            hidden_size=cfg.lstm.hidden_size,
            n_layers=cfg.lstm.n_layers,
            dropout=cfg.lstm.dropout,
        )

        l_trainer = Trainer(
            model=lstm,
            train_loader=train_loader,
            val_loader=val_loader,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            epochs=cfg.training.epochs,
            patience=cfg.training.patience,
            checkpoint_path=cfg.output.models_dir / f"lstm_h{pred_len}.pt",
            device=device,
            model_name=f"LSTM (h={pred_len})",
        )
        l_history = l_trainer.train()

        # Evaluate LSTM
        l_result = evaluate_model(
            lstm, test_loader, "LSTM", pred_len, device
        )
        all_results.append(l_result)

        # Store histories for plotting
        all_histories[pred_len] = {
            "Transformer": t_history,
            "LSTM": l_history,
        }

        # Plot training curves for this horizon
        plot_training_curves(
            all_histories[pred_len], cfg.output.figures_dir, pred_len
        )

    # ══════════════════════════════════════════════════════════════════════
    # STEP 6: Compare models
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("STEP 6: MODEL COMPARISON")
    print("=" * 60)

    comparison_df = compare_models(
        all_results,
        output_path=cfg.output.results_dir / "metrics_comparison.csv",
    )

    # Plot comparisons
    plot_predictions_vs_actual(all_results, cfg.output.figures_dir)
    plot_scatter_pred_vs_actual(all_results, cfg.output.figures_dir)
    plot_model_comparison(comparison_df, cfg.output.figures_dir)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 7: Anomaly detection
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("STEP 7: ANOMALY DETECTION")
    print("=" * 60)

    # Use Transformer with shortest horizon (24h) for anomaly detection
    pred_len_anomaly = cfg.training.pred_lens[0]  # 24h
    _, _, test_loader_anom = create_dataloaders(
        train_norm, val_norm, test_norm,
        target_column=cfg.data.target_column,
        seq_len=cfg.training.seq_len,
        pred_len=pred_len_anomaly,
        batch_size=cfg.training.batch_size,
    )

    # Load best Transformer for this horizon
    transformer_anom = PatchTSTModel(
        n_features=n_features,
        seq_len=cfg.training.seq_len,
        pred_len=pred_len_anomaly,
        target_idx=target_idx,
        d_model=cfg.transformer.d_model,
        n_heads=cfg.transformer.n_heads,
        n_encoder_layers=cfg.transformer.n_encoder_layers,
        d_ff=cfg.transformer.d_ff,
        dropout=cfg.transformer.dropout,
        patch_len=cfg.transformer.patch_len,
        stride=cfg.transformer.stride,
        activation=cfg.transformer.activation,
    )
    ckpt_path = cfg.output.models_dir / f"transformer_h{pred_len_anomaly}.pt"
    if ckpt_path.exists():
        transformer_anom.load_state_dict(torch.load(ckpt_path, weights_only=True))
    transformer_anom = transformer_anom.to(device)

    # 1. Compute clean test errors using clean data
    clean_errors, _ = compute_reconstruction_errors(transformer_anom, test_loader_anom, device)

    # 2. Get clean test target values and inject anomalies
    test_target = test_norm[cfg.data.target_column].values
    corrupted_target, true_labels = inject_synthetic_anomalies(test_target, cfg.anomaly)

    # 3. Create corrupted test DataFrame copy
    test_norm_corrupted = test_norm.copy()
    test_norm_corrupted[cfg.data.target_column] = corrupted_target

    # 4. Create DataLoader for corrupted test set
    _, _, test_loader_anom_corrupted = create_dataloaders(
        train_norm, val_norm, test_norm_corrupted,
        target_column=cfg.data.target_column,
        seq_len=cfg.training.seq_len,
        pred_len=pred_len_anomaly,
        batch_size=cfg.training.batch_size,
    )

    # 5. Compute corrupted errors
    corrupted_errors, _ = compute_reconstruction_errors(
        transformer_anom, test_loader_anom_corrupted, device
    )

    # 6. Run the anomaly pipeline
    anomaly_results = run_anomaly_pipeline(
        clean_errors=clean_errors,
        corrupted_errors=corrupted_errors,
        true_labels=true_labels,
        clean_actuals=test_target,
        corrupted_actuals=corrupted_target,
        cfg=cfg.anomaly,
        seq_len=cfg.training.seq_len,
    )

    plot_anomaly_detection(anomaly_results, cfg.output.figures_dir)

    # ══════════════════════════════════════════════════════════════════════
    # DONE
    # ══════════════════════════════════════════════════════════════════════
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"[OK] PIPELINE COMPLETE -- {elapsed:.1f}s")
    print(f"{'='*60}")
    print(f"  [Models]  saved to: {cfg.output.models_dir}")
    print(f"  [Figures] saved to: {cfg.output.figures_dir}")
    print(f"  [Results] saved to: {cfg.output.results_dir}")


if __name__ == "__main__":
    main()
