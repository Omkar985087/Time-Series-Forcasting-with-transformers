"""
Evaluation: compute MAE, RMSE, MAPE on test set across multiple horizons.
"""

from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path


@torch.no_grad()
def predict(
    model: nn.Module,
    data_loader: DataLoader,
    device: Optional[torch.device] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate predictions for an entire DataLoader.

    Returns:
        predictions: (n_samples, pred_len)
        actuals: (n_samples, pred_len)
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    all_preds = []
    all_actuals = []

    for x_batch, y_batch in data_loader:
        x_batch = x_batch.to(device)
        pred = model(x_batch)
        all_preds.append(pred.cpu().numpy())
        all_actuals.append(y_batch.numpy())

    predictions = np.concatenate(all_preds, axis=0)
    actuals = np.concatenate(all_actuals, axis=0)
    return predictions, actuals


def compute_metrics(
    predictions: np.ndarray,
    actuals: np.ndarray,
) -> dict[str, float]:
    """
    Compute MAE, RMSE, and MAPE.

    Args:
        predictions: (n_samples, pred_len)
        actuals: (n_samples, pred_len)
    Returns:
        Dictionary with MAE, RMSE, MAPE values.
    """
    mae = np.mean(np.abs(predictions - actuals))
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))

    # MAPE — avoid division by zero
    mask = np.abs(actuals) > 1e-8
    if mask.sum() > 0:
        mape = np.mean(np.abs((actuals[mask] - predictions[mask]) / actuals[mask])) * 100
    else:
        mape = float("nan")

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    model_name: str,
    pred_len: int,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Evaluate a model on the test set.

    Returns:
        Dict with model_name, pred_len, metrics, predictions, actuals.
    """
    predictions, actuals = predict(model, test_loader, device)
    metrics = compute_metrics(predictions, actuals)

    print(f"  [{model_name}] Horizon={pred_len:3d}h | "
          f"MAE={metrics['MAE']:.4f}  RMSE={metrics['RMSE']:.4f}  "
          f"MAPE={metrics['MAPE']:.2f}%")

    return {
        "model_name": model_name,
        "pred_len": pred_len,
        "metrics": metrics,
        "predictions": predictions,
        "actuals": actuals,
    }


def compare_models(results: list[dict], output_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Compare results across models and horizons.

    Args:
        results: List of dicts from evaluate_model()
        output_path: Optional CSV path to save comparison table
    Returns:
        DataFrame with comparison metrics.
    """
    rows = []
    for r in results:
        rows.append({
            "Model": r["model_name"],
            "Horizon (h)": r["pred_len"],
            "MAE": round(r["metrics"]["MAE"], 4),
            "RMSE": round(r["metrics"]["RMSE"], 4),
            "MAPE (%)": round(r["metrics"]["MAPE"], 2),
        })

    df = pd.DataFrame(rows)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)

    # Compute improvement
    for horizon in df["Horizon (h)"].unique():
        subset = df[df["Horizon (h)"] == horizon]
        if len(subset) >= 2:
            transformer_mae = subset[subset["Model"].str.contains("Transformer")]["MAE"].values
            lstm_mae = subset[subset["Model"].str.contains("LSTM")]["MAE"].values
            if len(transformer_mae) > 0 and len(lstm_mae) > 0:
                improvement = (1 - transformer_mae[0] / lstm_mae[0]) * 100
                print(f"  Horizon {horizon}h: Transformer improvement over LSTM = {improvement:.1f}%")

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"\n  Results saved to {output_path}")

    return df
