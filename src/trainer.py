"""
Training loop with early stopping, LR scheduling, and checkpoint saving.
"""

import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: Optional[float] = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class Trainer:
    """Generic trainer for time-series forecasting models."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 50,
        patience: int = 7,
        checkpoint_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
        model_name: str = "model",
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.checkpoint_path = checkpoint_path
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = self.model.to(self.device)

        # Loss function
        self.criterion = nn.MSELoss()

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # LR scheduler
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=learning_rate,
            epochs=epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.3,
        )

        # Early stopping
        self.early_stopping = EarlyStopping(patience=patience)

        # History
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.train_maes: list[float] = []
        self.val_maes: list[float] = []

    def train(self) -> dict:
        """Run the full training loop. Returns training history."""
        print(f"\n{'='*60}")
        print(f"Training {self.model_name} on {self.device}")
        print(f"{'='*60}")

        best_val_loss = float("inf")

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            # ── Train epoch ──
            train_loss, train_mae = self._train_epoch()

            # ── Validate epoch ──
            val_loss, val_mae = self._validate_epoch()

            elapsed = time.time() - t0
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_maes.append(train_mae)
            self.val_maes.append(val_mae)

            print(
                f"  Epoch {epoch:3d}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} MAE: {train_mae:.4f} | "
                f"Val Loss: {val_loss:.4f} MAE: {val_mae:.4f} | "
                f"{elapsed:.1f}s"
            )

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if self.checkpoint_path:
                    torch.save(self.model.state_dict(), self.checkpoint_path)

            # Early stopping
            if self.early_stopping(val_loss):
                print(f"  [STOP] Early stopping at epoch {epoch} (patience={self.early_stopping.patience})")
                break

        # Load best checkpoint
        if self.checkpoint_path and self.checkpoint_path.exists():
            self.model.load_state_dict(torch.load(self.checkpoint_path, weights_only=True))
            print(f"  [OK] Loaded best checkpoint (val_loss={best_val_loss:.4f})")

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "train_maes": self.train_maes,
            "val_maes": self.val_maes,
            "best_val_loss": best_val_loss,
        }

    def _train_epoch(self) -> tuple[float, float]:
        """One training epoch. Returns (avg_loss, avg_mae)."""
        self.model.train()
        total_loss = 0.0
        total_mae = 0.0
        n_batches = 0

        for x_batch, y_batch in self.train_loader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(x_batch)
            loss = self.criterion(pred, y_batch)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            total_mae += torch.mean(torch.abs(pred - y_batch)).item()
            n_batches += 1

        return total_loss / n_batches, total_mae / n_batches

    @torch.no_grad()
    def _validate_epoch(self) -> tuple[float, float]:
        """One validation epoch. Returns (avg_loss, avg_mae)."""
        self.model.eval()
        total_loss = 0.0
        total_mae = 0.0
        n_batches = 0

        for x_batch, y_batch in self.val_loader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            pred = self.model(x_batch)
            loss = self.criterion(pred, y_batch)

            total_loss += loss.item()
            total_mae += torch.mean(torch.abs(pred - y_batch)).item()
            n_batches += 1

        return total_loss / n_batches, total_mae / n_batches
