"""Evaluation metrics for regression and classification."""

from mlfs.metrics._classification import accuracy_score, log_loss
from mlfs.metrics._regression import mean_squared_error, r2_score

__all__ = ["accuracy_score", "log_loss", "mean_squared_error", "r2_score"]
