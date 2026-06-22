"""
Unsupervised anomaly detection using reconstruction-error thresholding.

1. Inject synthetic anomalies (point spikes + level shifts) into test data.
2. Use Transformer forecast to compute reconstruction error.
3. Flag points above a percentile threshold as anomalies.
4. Evaluate precision, recall, F1 against known injected labels.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from typing import Optional

from config import AnomalyConfig


def inject_synthetic_anomalies(
    data: np.ndarray,
    cfg: AnomalyConfig,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject synthetic anomalies into a 1D target signal.

    Types:
        1. Point anomalies: sudden spikes
        2. Level shifts: sustained offset for a window

    Args:
        data: Original 1D target array.
        cfg: Anomaly configuration.
        seed: Random seed.
    Returns:
        corrupted: Data with injected anomalies.
        labels: Binary array (1 = anomaly, 0 = normal).
    """
    rng = np.random.RandomState(seed)
    n = len(data)
    corrupted = data.copy()
    labels = np.zeros(n, dtype=int)
    data_std = np.std(data)

    n_anomalies = max(1, int(n * cfg.anomaly_fraction))

    # ── Point anomalies (60% of budget) ───────────────────────────
    n_point = int(n_anomalies * 0.6)
    point_indices = rng.choice(n, size=n_point, replace=False)
    for idx in point_indices:
        sign = rng.choice([-1, 1])
        corrupted[idx] += sign * cfg.spike_magnitude * data_std
        labels[idx] = 1

    # ── Level shift anomalies (40% of budget) ─────────────────────
    n_level = n_anomalies - n_point
    available = set(range(n)) - set(point_indices)
    for _ in range(min(n_level // cfg.level_shift_duration + 1, 10)):
        if not available:
            break
        start = rng.choice(list(available))
        end = min(start + cfg.level_shift_duration, n)
        sign = rng.choice([-1, 1])
        shift = sign * cfg.level_shift_magnitude * data_std
        corrupted[start:end] += shift
        labels[start:end] = 1

    n_injected = labels.sum()
    print(f"[Anomaly] Injected {n_injected} anomaly points ({n_injected/n*100:.1f}% of data)")
    return corrupted, labels


@torch.no_grad()
def compute_reconstruction_errors(
    model: nn.Module,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-step reconstruction errors using the model's 1-step-ahead predictions.

    Returns:
        errors: Array of absolute reconstruction errors
        actuals: Array of actual values
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    all_errors = []
    all_actuals = []

    for x_batch, y_batch in test_loader:
        x_batch = x_batch.to(device)
        pred = model(x_batch)  # (batch, pred_len)

        # Use first prediction step for anomaly scoring
        pred_first = pred[:, 0].cpu().numpy()
        actual_first = y_batch[:, 0].numpy()

        errors = np.abs(pred_first - actual_first)
        all_errors.append(errors)
        all_actuals.append(actual_first)

    return np.concatenate(all_errors), np.concatenate(all_actuals)


def detect_anomalies(
    errors: np.ndarray,
    percentile: float = 95.0,
) -> tuple[np.ndarray, float]:
    """
    Flag anomalies using a percentile threshold on reconstruction errors.

    Returns:
        predictions: Binary anomaly predictions (1 = anomaly)
        threshold: The computed threshold value
    """
    threshold = np.percentile(errors, percentile)
    predictions = (errors > threshold).astype(int)
    n_flagged = predictions.sum()
    print(f"[Anomaly] Threshold (p{percentile:.0f}): {threshold:.4f} -> "
          f"Flagged {n_flagged} points ({n_flagged/len(errors)*100:.1f}%)")
    return predictions, threshold


def evaluate_anomaly_detection(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
) -> dict[str, float]:
    """
    Evaluate anomaly detection performance.

    Returns:
        Dict with precision, recall, F1, confusion matrix.
    """
    # Align lengths (labels may be longer than predictions)
    min_len = min(len(true_labels), len(pred_labels))
    true = true_labels[:min_len]
    pred = pred_labels[:min_len]

    precision = precision_score(true, pred, zero_division=0)
    recall = recall_score(true, pred, zero_division=0)
    f1 = f1_score(true, pred, zero_division=0)
    cm = confusion_matrix(true, pred, labels=[0, 1])

    print(f"\n  Anomaly Detection Results:")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
    print(f"    Confusion Matrix:\n{cm}")

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
    }


def run_anomaly_pipeline(
    clean_errors: np.ndarray,
    corrupted_errors: np.ndarray,
    true_labels: np.ndarray,
    clean_actuals: np.ndarray,
    corrupted_actuals: np.ndarray,
    cfg: AnomalyConfig,
    seq_len: int,
) -> dict:
    """
    Full anomaly detection pipeline:
    Evaluate unsupervised anomaly detection using reconstruction errors on corrupted data
    against a threshold determined from clean data.

    Args:
        clean_errors: Model forecasting errors on clean data
        corrupted_errors: Model forecasting errors on corrupted data
        true_labels: Binary anomaly labels (1 = anomaly)
        clean_actuals: Actual target values (clean)
        corrupted_actuals: Actual target values (corrupted)
        cfg: Anomaly configuration
        seq_len: Window lookback size (to align labels/actuals)
    Returns:
        Dict with all results and intermediate data.
    """
    print("\n" + "=" * 60)
    print("ANOMALY DETECTION PIPELINE")
    print("=" * 60)

    # 1. Compute threshold from clean data errors (using the percentile config)
    # The clean errors define normal reconstruction distribution.
    _, threshold = detect_anomalies(clean_errors, cfg.percentile_threshold)

    # 2. Detect anomalies on corrupted data using the clean threshold
    pred_labels = (corrupted_errors > threshold).astype(int)

    # 3. Align label and actual lengths with corrupted errors
    # Since errors are computed from forecasting y_batch[:, 0] (which starts at index seq_len),
    # we slice the original signals starting from seq_len.
    min_len = len(corrupted_errors)
    true_labels_aligned = true_labels[seq_len : seq_len + min_len]
    clean_actuals_aligned = clean_actuals[seq_len : seq_len + min_len]
    corrupted_actuals_aligned = corrupted_actuals[seq_len : seq_len + min_len]
    pred_labels_aligned = pred_labels[:len(true_labels_aligned)]

    # 4. Evaluate precision, recall, F1
    metrics = evaluate_anomaly_detection(true_labels_aligned, pred_labels_aligned)

    return {
        "errors": clean_errors[:len(true_labels_aligned)],
        "boosted_errors": corrupted_errors[:len(true_labels_aligned)], # visualizer expects "boosted_errors"
        "threshold": threshold,
        "true_labels": true_labels_aligned,
        "pred_labels": pred_labels_aligned,
        "metrics": metrics,
        "corrupted_actuals": corrupted_actuals_aligned,
        "clean_actuals": clean_actuals_aligned,
    }
