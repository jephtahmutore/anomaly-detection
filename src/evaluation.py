from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def evaluate(y_true, predictions, scores) -> dict:
    """Precision, recall and F1 for the anomaly class, plus ranking metrics
    computed from the continuous scores."""
    y_true = np.asarray(y_true).astype(int)
    return {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "flagged": int(np.sum(predictions)),
        "anomalies": int(y_true.sum()),
    }
