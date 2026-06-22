"""
Publication-quality visualizations for forecasting results.
All plots saved to outputs/figures/.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Global style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": "#2d2d44",
    "axes.labelcolor": "#e0e0e0",
    "text.color": "#e0e0e0",
    "xtick.color": "#b0b0b0",
    "ytick.color": "#b0b0b0",
    "grid.color": "#2d2d44",
    "grid.alpha": 0.5,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.titlesize": 16,
    "figure.titleweight": "bold",
    "legend.facecolor": "#1a1a2e",
    "legend.edgecolor": "#2d2d44",
    "legend.fontsize": 10,
})

# Color palette
COLORS = {
    "primary": "#6c5ce7",
    "secondary": "#00cec9",
    "accent": "#fd79a8",
    "warning": "#fdcb6e",
    "success": "#00b894",
    "danger": "#d63031",
    "info": "#74b9ff",
    "transformer": "#6c5ce7",
    "lstm": "#00cec9",
    "actual": "#dfe6e9",
    "anomaly": "#d63031",
    "normal": "#00b894",
}

GRADIENT_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "custom", ["#6c5ce7", "#00cec9", "#00b894"]
)


def _save_fig(fig: plt.Figure, path: Path, dpi: int = 150):
    """Save figure and close."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [PLOT] Saved: {path.name}")


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATASET EXPLORATION
# ═══════════════════════════════════════════════════════════════════════════

def plot_dataset_overview(df: pd.DataFrame, save_dir: Path):
    """Plot all features as time series subplots."""
    cols = df.select_dtypes(include=[np.number]).columns[:7]  # Original features
    n_cols = len(cols)
    fig, axes = plt.subplots(n_cols, 1, figsize=(16, 2.5 * n_cols), sharex=True)
    fig.suptitle("ETTh1 Dataset - All Features Over Time", y=1.01)

    colors = [COLORS["primary"], COLORS["secondary"], COLORS["accent"],
              COLORS["warning"], COLORS["success"], COLORS["info"], COLORS["danger"]]

    for i, (col, ax) in enumerate(zip(cols, axes)):
        ax.plot(df.index, df[col], color=colors[i % len(colors)], linewidth=0.7, alpha=0.9)
        ax.fill_between(df.index, df[col], alpha=0.1, color=colors[i % len(colors)])
        ax.set_ylabel(col, fontsize=10)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    _save_fig(fig, save_dir / "01_dataset_overview.png")


def plot_correlation_heatmap(df: pd.DataFrame, save_dir: Path):
    """Plot correlation heatmap of original features."""
    cols = df.select_dtypes(include=[np.number]).columns[:7]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="RdYlBu_r", aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)

    # Annotate cells
    for i in range(len(cols)):
        for j in range(len(cols)):
            color = "white" if abs(corr.values[i, j]) > 0.5 else "#b0b0b0"
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    color=color, fontsize=9)

    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation")
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    _save_fig(fig, save_dir / "02_correlation_heatmap.png")


def plot_seasonal_decomposition(df: pd.DataFrame, target_col: str, save_dir: Path):
    """Plot seasonal patterns: hourly, daily, monthly."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Seasonal Patterns in {target_col}", y=1.02)

    # Hourly pattern
    hourly = df.groupby(df.index.hour)[target_col].agg(["mean", "std"])
    axes[0].plot(hourly.index, hourly["mean"], color=COLORS["primary"], linewidth=2)
    axes[0].fill_between(hourly.index,
                         hourly["mean"] - hourly["std"],
                         hourly["mean"] + hourly["std"],
                         alpha=0.2, color=COLORS["primary"])
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel(target_col)
    axes[0].set_title("Hourly Pattern")
    axes[0].grid(True, alpha=0.3)

    # Day of week pattern
    daily = df.groupby(df.index.dayofweek)[target_col].agg(["mean", "std"])
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].bar(range(7), daily["mean"], color=COLORS["secondary"], alpha=0.8,
                yerr=daily["std"], capsize=3, error_kw={"color": "#b0b0b0", "linewidth": 0.8})
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(day_names)
    axes[1].set_title("Day of Week Pattern")
    axes[1].grid(True, alpha=0.3, axis="y")

    # Monthly pattern
    monthly = df.groupby(df.index.month)[target_col].agg(["mean", "std"])
    axes[2].plot(monthly.index, monthly["mean"], color=COLORS["accent"],
                 linewidth=2, marker="o", markersize=6)
    axes[2].fill_between(monthly.index,
                         monthly["mean"] - monthly["std"],
                         monthly["mean"] + monthly["std"],
                         alpha=0.2, color=COLORS["accent"])
    axes[2].set_xlabel("Month")
    axes[2].set_title("Monthly Pattern")
    axes[2].set_xticks(range(1, 13))
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, save_dir / "03_seasonal_patterns.png")


# ═══════════════════════════════════════════════════════════════════════════
# 2. TRAINING CURVES
# ═══════════════════════════════════════════════════════════════════════════

def plot_training_curves(
    histories: dict[str, dict],
    save_dir: Path,
    pred_len: int,
):
    """Plot train/val loss and MAE curves for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training Curves - Horizon {pred_len}h", y=1.02)

    model_colors = {"Transformer": COLORS["transformer"], "LSTM": COLORS["lstm"]}

    for name, history in histories.items():
        color = model_colors.get(name, COLORS["info"])
        epochs = range(1, len(history["train_losses"]) + 1)

        # Loss
        axes[0].plot(epochs, history["train_losses"], color=color, linestyle="-",
                     linewidth=1.5, alpha=0.8, label=f"{name} Train")
        axes[0].plot(epochs, history["val_losses"], color=color, linestyle="--",
                     linewidth=1.5, alpha=0.8, label=f"{name} Val")

        # MAE
        axes[1].plot(epochs, history["train_maes"], color=color, linestyle="-",
                     linewidth=1.5, alpha=0.8, label=f"{name} Train")
        axes[1].plot(epochs, history["val_maes"], color=color, linestyle="--",
                     linewidth=1.5, alpha=0.8, label=f"{name} Val")

    for ax, title in zip(axes, ["MSE Loss", "MAE"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, save_dir / f"04_training_curves_h{pred_len}.png")


# ═══════════════════════════════════════════════════════════════════════════
# 3. FORECASTING RESULTS
# ═══════════════════════════════════════════════════════════════════════════

def plot_predictions_vs_actual(
    results: list[dict],
    save_dir: Path,
    n_samples: int = 300,
):
    """Plot predictions vs ground truth for each model/horizon."""
    for r in results:
        model_name = r["model_name"]
        pred_len = r["pred_len"]
        preds = r["predictions"]
        actuals = r["actuals"]

        # Show a subset for clarity
        show_n = min(n_samples, len(preds))

        fig, axes = plt.subplots(2, 1, figsize=(16, 8), gridspec_kw={"height_ratios": [3, 1]})
        fig.suptitle(f"{model_name} - Predictions vs Actual (Horizon {pred_len}h)", y=1.01)

        # Use mean prediction across horizon for visualization
        pred_mean = preds[:show_n, 0]  # First step prediction
        actual_mean = actuals[:show_n, 0]

        # Main prediction plot
        x = np.arange(show_n)
        axes[0].plot(x, actual_mean, color=COLORS["actual"], linewidth=1.2,
                     alpha=0.9, label="Actual", zorder=2)
        color = COLORS["transformer"] if "Transformer" in model_name else COLORS["lstm"]
        axes[0].plot(x, pred_mean, color=color, linewidth=1.0,
                     alpha=0.8, label="Predicted", zorder=3)
        axes[0].fill_between(x, actual_mean, pred_mean, alpha=0.15, color=color)
        axes[0].set_ylabel("Value (normalized)")
        axes[0].legend(loc="upper right")
        axes[0].grid(True, alpha=0.3)

        # Residual plot
        residuals = pred_mean - actual_mean
        axes[1].bar(x, residuals, color=color, alpha=0.6, width=1.0)
        axes[1].axhline(0, color=COLORS["actual"], linewidth=0.8)
        axes[1].set_ylabel("Residual")
        axes[1].set_xlabel("Time Step")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        tag = model_name.lower().replace(" ", "_")
        _save_fig(fig, save_dir / f"05_predictions_{tag}_h{pred_len}.png")


def plot_scatter_pred_vs_actual(results: list[dict], save_dir: Path):
    """Scatter plot of predicted vs actual for all results."""
    n_results = len(results)
    fig, axes = plt.subplots(1, n_results, figsize=(6 * n_results, 5))
    if n_results == 1:
        axes = [axes]
    fig.suptitle("Predicted vs Actual (Scatter)", y=1.02)

    for ax, r in zip(axes, results):
        preds_flat = r["predictions"].flatten()
        actuals_flat = r["actuals"].flatten()
        # Subsample for performance
        if len(preds_flat) > 5000:
            idx = np.random.choice(len(preds_flat), 5000, replace=False)
            preds_flat = preds_flat[idx]
            actuals_flat = actuals_flat[idx]

        color = COLORS["transformer"] if "Transformer" in r["model_name"] else COLORS["lstm"]
        ax.scatter(actuals_flat, preds_flat, alpha=0.2, s=5, color=color)
        lims = [min(actuals_flat.min(), preds_flat.min()),
                max(actuals_flat.max(), preds_flat.max())]
        ax.plot(lims, lims, "--", color=COLORS["warning"], linewidth=1.5, label="Perfect")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{r['model_name']} (h={r['pred_len']})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")

    fig.tight_layout()
    _save_fig(fig, save_dir / "06_scatter_pred_vs_actual.png")


# ═══════════════════════════════════════════════════════════════════════════
# 4. MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def plot_model_comparison(comparison_df: pd.DataFrame, save_dir: Path):
    """Grouped bar chart comparing MAE/RMSE/MAPE across models and horizons."""
    metrics = ["MAE", "RMSE", "MAPE (%)"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Model Comparison Across Forecast Horizons", y=1.02)

    horizons = sorted(comparison_df["Horizon (h)"].unique())
    models = comparison_df["Model"].unique()
    x = np.arange(len(horizons))
    width = 0.35

    model_colors = {
        models[0]: COLORS["transformer"],
        models[1]: COLORS["lstm"] if len(models) > 1 else COLORS["info"],
    }

    for ax, metric in zip(axes, metrics):
        for i, model in enumerate(models):
            subset = comparison_df[comparison_df["Model"] == model]
            values = [subset[subset["Horizon (h)"] == h][metric].values[0] for h in horizons]
            bars = ax.bar(x + i * width - width / 2, values, width,
                         label=model, color=model_colors.get(model, COLORS["info"]),
                         alpha=0.85, edgecolor="white", linewidth=0.5)
            # Value labels on bars
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                       f"{val:.2f}", ha="center", va="bottom", fontsize=8, color="#e0e0e0")

        ax.set_xlabel("Forecast Horizon (hours)")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h}h" for h in horizons])
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    _save_fig(fig, save_dir / "07_model_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════
# 5. ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════════════

def plot_anomaly_detection(anomaly_results: dict, save_dir: Path):
    """Plot time series with anomaly flags and error distribution."""
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 2, height_ratios=[2, 1, 1], hspace=0.35, wspace=0.3)

    clean = anomaly_results["clean_actuals"]
    corrupted = anomaly_results["corrupted_actuals"]
    errors = anomaly_results["boosted_errors"]
    true_labels = anomaly_results["true_labels"]
    pred_labels = anomaly_results["pred_labels"]
    threshold = anomaly_results["threshold"]
    n = len(clean)

    # ── Top: Time series with anomaly flags ──
    ax1 = fig.add_subplot(gs[0, :])
    x = np.arange(n)
    ax1.plot(x, clean, color=COLORS["actual"], linewidth=0.8, alpha=0.7, label="Clean Signal")

    # True anomalies
    true_anom_mask = true_labels == 1
    ax1.scatter(x[true_anom_mask], clean[true_anom_mask],
                color=COLORS["danger"], s=20, zorder=4, label="True Anomaly", marker="v")

    # Predicted anomalies
    pred_anom_mask = pred_labels == 1
    ax1.scatter(x[pred_anom_mask], clean[pred_anom_mask],
                color=COLORS["warning"], s=15, zorder=5, label="Detected", marker="^",
                edgecolors="white", linewidth=0.3)

    ax1.set_title("Anomaly Detection - Time Series with Flags")
    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Value")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # ── Middle left: Error distribution ──
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(errors, bins=60, color=COLORS["primary"], alpha=0.7, edgecolor="white",
             linewidth=0.3, density=True)
    ax2.axvline(threshold, color=COLORS["danger"], linewidth=2, linestyle="--",
                label=f"Threshold = {threshold:.3f}")
    ax2.set_title("Reconstruction Error Distribution")
    ax2.set_xlabel("Absolute Error")
    ax2.set_ylabel("Density")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # ── Middle right: Error over time ──
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(x, errors, color=COLORS["info"], linewidth=0.5, alpha=0.8)
    ax3.axhline(threshold, color=COLORS["danger"], linewidth=1.5, linestyle="--",
                label=f"Threshold")
    ax3.fill_between(x, 0, errors, where=errors > threshold,
                     color=COLORS["danger"], alpha=0.3)
    ax3.set_title("Reconstruction Error Over Time")
    ax3.set_xlabel("Time Step")
    ax3.set_ylabel("Error")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # ── Bottom: Confusion matrix ──
    ax4 = fig.add_subplot(gs[2, 0])
    cm = anomaly_results["metrics"]["confusion_matrix"]
    im = ax4.imshow(cm, cmap="Blues", aspect="auto")
    ax4.set_xticks([0, 1])
    ax4.set_yticks([0, 1])
    ax4.set_xticklabels(["Normal", "Anomaly"])
    ax4.set_yticklabels(["Normal", "Anomaly"])
    ax4.set_xlabel("Predicted")
    ax4.set_ylabel("True")
    ax4.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax4.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#333",
                    fontsize=14, fontweight="bold")

    # ── Bottom right: Metrics summary ──
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    m = anomaly_results["metrics"]
    metrics_text = (
        f"Precision:  {m['precision']:.4f}\n"
        f"Recall:     {m['recall']:.4f}\n"
        f"F1-Score:   {m['f1']:.4f}\n"
        f"\n"
        f"Total Points:     {n}\n"
        f"True Anomalies:   {true_labels.sum()}\n"
        f"Detected:         {pred_labels.sum()}"
    )
    ax5.text(0.1, 0.5, metrics_text, transform=ax5.transAxes, fontsize=14,
            verticalalignment="center", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1a1a2e",
                     edgecolor=COLORS["primary"], linewidth=2))
    ax5.set_title("Detection Metrics", pad=20)

    fig.suptitle("Unsupervised Anomaly Detection Results", fontsize=16, fontweight="bold", y=1.01)
    _save_fig(fig, save_dir / "08_anomaly_detection.png")
