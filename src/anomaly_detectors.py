"""The three detectors. Every detector is fitted without labels and returns an
anomaly score where higher means more anomalous, plus a hard 0/1 prediction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM


@dataclass
class Detection:
    name: str
    scores: np.ndarray          # higher = more anomalous
    predictions: np.ndarray     # 1 = anomaly
    extra: dict = field(default_factory=dict)


def isolation_forest(X_train, X_test, contamination: float, seed: int = 42) -> Detection:
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed, n_jobs=-1)
    model.fit(X_train)
    return Detection("Isolation Forest", -model.score_samples(X_test),
                     (model.predict(X_test) == -1).astype(int))


def one_class_svm(X_train, X_test, contamination: float, max_train: int = 5000, seed: int = 42) -> Detection:
    """RBF One Class SVM. nu is set to the expected anomaly share. Training is
    capped at max_train rows because the fit time grows quadratically."""
    rng = np.random.default_rng(seed)
    if len(X_train) > max_train:
        X_train = X_train[rng.choice(len(X_train), max_train, replace=False)]
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=max(contamination, 1e-3))
    model.fit(X_train)
    return Detection("One Class SVM", -model.score_samples(X_test),
                     (model.predict(X_test) == -1).astype(int))


class Autoencoder:
    """A small dense autoencoder built from scikit-learn's MLPRegressor: it is
    trained to reproduce its input through a narrow bottleneck, so rows it
    reconstructs badly are flagged as anomalies."""

    def __init__(self, n_features: int, bottleneck: int | None = None, seed: int = 42, max_iter: int = 200):
        bottleneck = bottleneck or max(2, n_features // 4)
        hidden = max(bottleneck * 2, n_features // 2)
        self.model = MLPRegressor(hidden_layer_sizes=(hidden, bottleneck, hidden), activation="relu",
                                  max_iter=max_iter, early_stopping=True, random_state=seed)
        self.threshold: float | None = None

    def reconstruction_error(self, X) -> np.ndarray:
        return np.mean((X - self.model.predict(X)) ** 2, axis=1)

    def fit(self, X, contamination: float) -> "Autoencoder":
        self.model.fit(X, X)
        self.threshold = float(np.quantile(self.reconstruction_error(X), 1 - contamination))
        return self


def autoencoder(X_train, X_test, contamination: float, seed: int = 42) -> Detection:
    ae = Autoencoder(X_train.shape[1], seed=seed).fit(X_train, contamination)
    errors = ae.reconstruction_error(X_test)
    return Detection("Autoencoder (MLP)", errors, (errors > ae.threshold).astype(int),
                     {"loss_curve": list(ae.model.loss_curve_), "threshold": ae.threshold})


DETECTORS = {"isolation_forest": isolation_forest, "one_class_svm": one_class_svm, "autoencoder": autoencoder}
