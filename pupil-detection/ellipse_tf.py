"""Training callbacks shared by the temporal segmentation notebook."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


class CosineAnnealingCallback(tf.keras.callbacks.Callback):
    """Cosine annealing LR schedule with optional warmup."""

    def __init__(
        self,
        max_lr: float,
        total_epochs: int,
        warmup_epochs: int = 3,
        min_lr: float = 1e-6,
    ):
        super().__init__()
        self.max_lr = float(max_lr)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.min_lr = float(min_lr)

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.max_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs,
                1,
            )
            lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (
                1 + np.cos(np.pi * progress)
            )
        self.model.optimizer.learning_rate.assign(lr)
