# 🔮 Time Series Forecasting & Anomaly Detection with Transformers

A production-quality **PatchTST-style Transformer** for long-horizon time series forecasting on the **ETTh1** (Electricity Transformer Temperature) dataset, with an LSTM baseline comparison and unsupervised anomaly detection.

## ✨ Features

- **PatchTST Transformer**: State-of-the-art patch-based Transformer with RevIN normalization, channel-independent processing, and direct forecast head
- **LSTM Baseline**: Multi-layer LSTM for performance comparison
- **Multi-Horizon Forecasting**: Evaluate across 24h, 48h, and 96h prediction horizons
- **Rich Feature Engineering**: Lag features, rolling statistics, Fourier terms, calendar features
- **Anomaly Detection**: Unsupervised detection using reconstruction error thresholding with synthetic anomaly injection for evaluation
- **Publication-Quality Visualizations**: Dark-themed plots with modern aesthetics

## 🏗️ Architecture

```mermaid
graph LR
    A[Raw ETTh1 Data] --> B[Feature Engineering]
    B --> C[Preprocessing & Normalization]
    C --> D[Sliding Window Dataset]
    D --> E[PatchTST Transformer]
    D --> F[LSTM Baseline]
    E --> G[Multi-Horizon Evaluation]
    F --> G
    G --> H[Model Comparison]
    E --> I[Anomaly Detection]
    I --> J[Reconstruction Error Thresholding]
```

## 🚀 Quick Start

### Prerequisites
- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager

### Setup & Run

```bash
# Install dependencies
uv sync

# Run the full pipeline
uv run python main.py
```

The pipeline will:
1. Download the ETTh1 dataset automatically
2. Engineer temporal features (lag, rolling, Fourier, calendar)
3. Train Transformer & LSTM models across 3 horizons
4. Evaluate and compare both models
5. Run anomaly detection pipeline
6. Generate all visualizations

### Output
```
outputs/
├── models/          # Saved model checkpoints & scaler
├── figures/         # 8+ publication-quality plots
└── results/         # Metrics comparison CSV
```

## 📊 Results

| Model | Horizon | MAE | RMSE | MAPE (%) |
|-------|---------|-----|------|----------|
| Transformer | 24h | — | — | — |
| LSTM | 24h | — | — | — |
| Transformer | 48h | — | — | — |
| LSTM | 48h | — | — | — |
| Transformer | 96h | — | — | — |
| LSTM | 96h | — | — | — |

> Results will be populated after running the pipeline.

## 📁 Project Structure

```
├── config.py                  # Central configuration
├── main.py                    # Pipeline orchestrator
├── src/
│   ├── data_loader.py         # Download & load ETTh1
│   ├── feature_engineering.py # Lag, rolling, Fourier, calendar
│   ├── preprocessing.py       # Missing values, StandardScaler
│   ├── dataset.py             # PyTorch Dataset & DataLoader
│   ├── models/
│   │   ├── components.py      # RevIN, PatchEmbedding, PositionalEncoding
│   │   ├── transformer.py     # PatchTST Transformer
│   │   └── lstm.py            # LSTM baseline
│   ├── trainer.py             # Training loop with early stopping
│   ├── evaluator.py           # MAE, RMSE, MAPE evaluation
│   ├── anomaly.py             # Anomaly detection pipeline
│   └── visualizer.py          # All matplotlib visualizations
└── outputs/                   # Generated results
```

## 🔬 Technical Details

### Transformer (PatchTST)
- **Patch-based tokenization**: Groups contiguous time steps into patches (patch_len=16, stride=8)
- **Channel independence**: Each feature processed separately through shared Transformer weights
- **RevIN**: Handles non-stationary data by normalizing/denormalizing per instance
- **Pre-norm architecture**: Layer normalization before attention for stable training
- **Direct forecast head**: MLP head for non-autoregressive prediction

### Feature Engineering
- **Lag features**: 1, 2, 3, 6, 12, 24 hour lags
- **Rolling statistics**: Mean & std over 6, 12, 24 hour windows
- **Fourier terms**: sin/cos for hour, day-of-week, month periodicities
- **Calendar features**: Hour, day-of-week, month, is_weekend

### Anomaly Detection
- **Method**: Reconstruction error thresholding (95th percentile)
- **Synthetic injection**: Point spikes (5σ) + level shifts (3σ, 12h duration)
- **Target**: ≥91% precision on injected anomalies

## 🛠️ Tech Stack

- **Python 3.13** | **PyTorch** | **NumPy** | **pandas** | **matplotlib** | **scikit-learn**
