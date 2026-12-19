# Anomaly Detection for Network Security

[![CI](https://github.com/jephtahmutore/anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jephtahmutore/anomaly-detection/actions/workflows/ci.yml)

Three unsupervised anomaly detectors (Isolation Forest, One Class SVM and a small
autoencoder) compared on two labelled datasets, with precision, recall, F1 and
ROC AUC on a held out test split. One command reproduces every number and chart
in this README.

## Overview

The detectors are fitted **without labels**. The labels are only used to
evaluate them afterwards. Each detector gives every row an anomaly score where
higher means more suspicious, plus a hard yes/no decision from a threshold.

| Detector | How it scores a row | Threshold |
| --- | --- | --- |
| Isolation Forest | How few random splits it takes to isolate the row (200 trees) | `contamination` set to the expected anomaly share |
| One Class SVM | Distance outside an RBF boundary drawn around the training data | `nu` set to the expected anomaly share (fit on at most 5,000 rows) |
| Autoencoder (MLP) | Mean squared reconstruction error of a scikit-learn `MLPRegressor` trained to copy its input through a narrow bottleneck | Quantile of the training errors |

### Datasets

Both datasets in `data/raw` are **synthetic** and labelled (`label` 1 = anomaly).
`src/data_loader.py` has the generators.

* **network** (`network_data.csv`): 20,000 rows, 20 traffic style features. The
  10% anomalies come from a shifted, wider Gaussian.
* **timeseries** (`timeseries_data.csv`): 10,000 hourly rows of 15 signals (sine
  waves, trends and random walks). 5% of the rows are scaled up 3 to 5 times.

Each dataset gets a stratified 70/30 train/test split, and the scaler is fitted
on the training part only.

## Results

Run with `python main.py` (seed 42, test split). Training data includes the
anomalies, as it would in a real unlabelled log.

| Dataset | Detector | Precision | Recall | F1 | ROC AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| network | Isolation Forest | 1.000 | 0.998 | 0.999 | 1.000 |
| network | One Class SVM | 0.583 | 0.630 | 0.606 | 0.893 |
| network | Autoencoder (MLP) | 0.615 | 0.648 | 0.631 | 0.913 |
| timeseries | Isolation Forest | 0.973 | 0.973 | 0.973 | 0.999 |
| timeseries | One Class SVM | 0.936 | 0.980 | 0.958 | 0.998 |
| timeseries | Autoencoder (MLP) | 0.921 | 0.933 | 0.927 | 0.999 |

![Metrics per detector](docs/figures/metrics.png)

![Score distributions on the network data](docs/figures/scores_network.png)

ROC curves: [network](docs/figures/roc_network.png), [timeseries](docs/figures/roc_timeseries.png).
Score histograms for the time series data: [scores_timeseries.png](docs/figures/scores_timeseries.png).

### What the numbers show

* **Isolation Forest is robust to polluted training data.** On the network
  data, 10% of the training rows are anomalies that sit together in one dense
  cluster. Isolation Forest still isolates them quickly, but the One Class SVM
  and the autoencoder treat that cluster as part of "normal" and learn to
  accept it, so their F1 drops to about 0.6.
* **Training on clean data fixes that.** With `--clean-train`, the detectors are
  fitted on the normal training rows only (a semi supervised setting) and the
  alarm threshold sits at the 99th percentile of normal scores. Every detector
  then ranks the anomalies almost perfectly (ROC AUC 0.999 to 1.000). The F1
  that remains below 1 comes from the 1% false alarm budget:

| Dataset | Detector | Precision | Recall | F1 | ROC AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| network | Isolation Forest | 0.902 | 1.000 | 0.949 | 1.000 |
| network | One Class SVM | 0.752 | 1.000 | 0.858 | 1.000 |
| network | Autoencoder (MLP) | 0.916 | 1.000 | 0.956 | 1.000 |
| timeseries | Isolation Forest | 0.837 | 0.993 | 0.909 | 0.999 |
| timeseries | One Class SVM | 0.739 | 1.000 | 0.850 | 1.000 |
| timeseries | Autoencoder (MLP) | 0.802 | 1.000 | 0.890 | 1.000 |

  Charts: [metrics_clean.png](docs/figures/metrics_clean.png), and the `*_clean.png` ROC and score charts in `docs/figures`.
* **These datasets are easy.** The anomalies are well separated by design, so
  the near perfect scores say more about the data than about real world
  performance. The next step is a real intrusion dataset such as CIC IDS 2017
  or UNSW NB15.

The raw metrics, including run times, are in [docs/results.json](docs/results.json)
and [docs/results_clean.json](docs/results_clean.json).

## Usage

```bash
pip install -r requirements.txt
python main.py                      # both datasets, all three detectors, charts in docs/figures
python main.py --clean-train        # fit on normal rows only
python main.py --datasets network --models isolation_forest autoencoder --json results.json
python main.py --help
```

The full run takes about 10 seconds on a laptop.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover data generation, the split and scaling, each detector on easy
data, the autoencoder threshold, the metrics, and the CLI end to end. GitHub
Actions runs them on Python 3.11 and 3.13 and then runs the full pipeline.

## Project Structure

```
anomaly-detection/
├── main.py                   # CLI: load, fit, evaluate, plot
├── src/
│   ├── data_loader.py        # loading, splitting, scaling, data generators
│   ├── anomaly_detectors.py  # Isolation Forest, One Class SVM, autoencoder
│   ├── evaluation.py         # precision, recall, F1, ROC AUC, PR AUC
│   └── plots.py              # ROC curves, score histograms, metric bars
├── data/raw/                 # network_data.csv, timeseries_data.csv
├── docs/
│   ├── figures/              # charts written by main.py
│   ├── results.json
│   └── results_clean.json
├── tests/test_pipeline.py
├── requirements.txt
├── requirements-dev.txt
├── .github/workflows/ci.yml
└── LICENSE
```

## Technologies Used

Python, scikit-learn, NumPy, pandas, Matplotlib, pytest and GitHub Actions.

## License

MIT, see [LICENSE](LICENSE).
