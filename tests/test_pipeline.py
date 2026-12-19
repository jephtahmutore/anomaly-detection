import json

import numpy as np
import pytest

import main
from src.anomaly_detectors import DETECTORS, Autoencoder
from src.data_loader import generate_network_data, generate_timeseries_data, load_split, split_and_scale
from src.evaluation import evaluate


@pytest.fixture(scope="module")
def small_split():
    return split_and_scale(generate_network_data(n_samples=1200, seed=0), "network")


def test_generated_data_has_expected_shape_and_anomaly_rate():
    df = generate_network_data(n_samples=1000, contamination=0.1)
    assert df.shape == (1000, 21)
    assert df["label"].mean() == pytest.approx(0.1)
    ts = generate_timeseries_data(n_samples=500)
    assert ts["label"].sum() == 25
    assert "timestamp" in ts


def test_split_is_stratified_and_scaled_on_train_only(small_split):
    s = small_split
    assert s.y_train.mean() == pytest.approx(s.y_test.mean(), abs=0.01)
    np.testing.assert_allclose(s.X_train.mean(axis=0), 0, atol=1e-9)
    assert abs(s.X_test.mean()) > 0  # test data is transformed, not refitted


def test_raw_datasets_load():
    for name, rows, cols in [("network", 20_000, 20), ("timeseries", 10_000, 15)]:
        s = load_split(name)
        assert len(s.X_train) + len(s.X_test) == rows
        assert len(s.features) == cols
        assert 0 < s.contamination < 0.2


@pytest.mark.parametrize("key", list(DETECTORS))
def test_each_detector_separates_easy_anomalies(small_split, key):
    s = small_split
    det = DETECTORS[key](s.X_train[s.y_train == 0], s.X_test, 0.01)
    assert det.scores.shape == det.predictions.shape == s.y_test.shape
    assert set(np.unique(det.predictions)) <= {0, 1}
    assert evaluate(s.y_test, det.predictions, det.scores)["roc_auc"] > 0.95


def test_autoencoder_threshold_flags_requested_share():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 8))
    ae = Autoencoder(8, max_iter=50).fit(X, contamination=0.05)
    flagged = (ae.reconstruction_error(X) > ae.threshold).mean()
    assert flagged == pytest.approx(0.05, abs=0.01)


def test_evaluate_known_values():
    m = evaluate([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.9])
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["flagged"] == 3 and m["anomalies"] == 2


def test_cli_end_to_end(tmp_path):
    out = tmp_path / "m.json"
    results = main.main(["--datasets", "timeseries", "--models", "isolation_forest",
                         "--figures", str(tmp_path), "--json", str(out)])
    assert results["timeseries"]["Isolation Forest"]["roc_auc"] > 0.95
    assert json.loads(out.read_text()) == results
    assert (tmp_path / "roc_timeseries.png").stat().st_size > 0
    assert (tmp_path / "metrics.png").exists()
