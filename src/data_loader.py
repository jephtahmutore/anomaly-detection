"""Loading, splitting and scaling the datasets.

Both datasets in data/raw are synthetic and labelled (label 1 = anomaly):

* network_data.csv: 20,000 rows of 20 traffic style features. Anomalies come
  from a shifted, wider Gaussian, so they are easy to separate.
* timeseries_data.csv: 10,000 hourly rows of 15 signals (sine waves, trends
  and random walks). About 5% of rows are scaled by 3 to 5 times, which is a
  much harder, more realistic case.

generate_network_data and generate_timeseries_data can rebuild similar files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATASETS = {"network": "network_data.csv", "timeseries": "timeseries_data.csv"}


@dataclass
class Split:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    features: list[str]

    @property
    def contamination(self) -> float:
        """Share of anomalies in the training data."""
        return float(self.y_train.mean())


def load_frame(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, choose from {sorted(DATASETS)}")
    return pd.read_csv(Path(data_dir) / DATASETS[name])


def split_and_scale(df: pd.DataFrame, name: str, test_size: float = 0.3, seed: int = 42) -> Split:
    """Stratified train/test split. The scaler is fitted on the training part only."""
    y = df["label"].astype(int).to_numpy()
    X = df.drop(columns=["label", "timestamp"], errors="ignore")
    features = list(X.columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X.to_numpy(dtype=float), y, test_size=test_size, stratify=y, random_state=seed
    )
    scaler = StandardScaler().fit(X_train)
    return Split(name, scaler.transform(X_train), scaler.transform(X_test), y_train, y_test, features)


def load_split(name: str, data_dir: Path = DATA_DIR, test_size: float = 0.3, seed: int = 42) -> Split:
    return split_and_scale(load_frame(name, data_dir), name, test_size, seed)


def generate_network_data(n_samples: int = 20_000, n_features: int = 20,
                          contamination: float = 0.1, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_anom = int(n_samples * contamination)
    normal = rng.normal(0, 1, size=(n_samples - n_anom, n_features))
    anomalies = rng.normal(3, np.sqrt(2), size=(n_anom, n_features))
    X = np.vstack([normal, anomalies])
    y = np.r_[np.zeros(len(normal)), np.ones(n_anom)]
    order = rng.permutation(len(X))
    df = pd.DataFrame(X[order], columns=[f"feature_{i}" for i in range(n_features)])
    df["label"] = y[order]
    return df


def generate_timeseries_data(n_samples: int = 10_000, n_features: int = 15,
                             anomaly_rate: float = 0.05, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples)
    cols = {}
    for i in range(n_features):
        if i % 3 == 0:
            cols[f"feature_{i}"] = 10 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, n_samples)
        elif i % 3 == 1:
            cols[f"feature_{i}"] = 0.01 * t + rng.normal(0, 2, n_samples)
        else:
            cols[f"feature_{i}"] = np.cumsum(rng.normal(0, 0.5, n_samples))
    df = pd.DataFrame(cols)
    idx = rng.choice(n_samples, size=int(anomaly_rate * n_samples), replace=False)
    df.iloc[idx] = df.iloc[idx].to_numpy() * rng.uniform(3, 5, size=(len(idx), 1))
    df["label"] = 0.0
    df.loc[idx, "label"] = 1.0
    df["timestamp"] = pd.date_range("2023-01-01", periods=n_samples, freq="h")
    return df
