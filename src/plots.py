from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc as area_under, roc_curve

COLORS = {"Isolation Forest": "#2a6fdb", "One Class SVM": "#e07b39", "Autoencoder (MLP)": "#3a9d5d"}


def roc_curves(y_true, detections, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for d in detections:
        fpr, tpr, _ = roc_curve(y_true, d.scores)
        auc = area_under(fpr, tpr)
        ax.plot(fpr, tpr, color=COLORS.get(d.name), lw=2, label=f"{d.name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title, xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_distributions(y_true, detections, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(detections), figsize=(4.2 * len(detections), 3.6))
    for ax, d in zip(np.atleast_1d(axes), detections):
        bins = np.histogram_bin_edges(d.scores, bins=50)
        ax.hist(d.scores[y_true == 0], bins=bins, alpha=0.7, color="#8c99a6", label="normal", density=True)
        ax.hist(d.scores[y_true == 1], bins=bins, alpha=0.7, color="#d64545", label="anomaly", density=True)
        ax.set(title=d.name, xlabel="anomaly score", yticks=[])
        ax.spines[["top", "right", "left"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def metric_bars(results: dict, path: Path) -> None:
    """results: {dataset: {model: metrics}}"""
    metrics = ["precision", "recall", "f1", "roc_auc"]
    datasets = list(results)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4), sharey=True)
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        models = list(results[ds])
        width = 0.8 / len(models)
        x = np.arange(len(metrics))
        for i, m in enumerate(models):
            vals = [results[ds][m][k] for k in metrics]
            ax.bar(x + i * width - 0.4 + width / 2, vals, width, color=COLORS.get(m), label=m)
        ax.set_xticks(x, ["Precision", "Recall", "F1", "ROC AUC"])
        ax.set(ylim=(0, 1.05), title=f"{ds} dataset (test split)")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
