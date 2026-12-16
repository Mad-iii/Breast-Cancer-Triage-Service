import json

import numpy as np
import pytest

from training import train


def test_wilson_interval_known_values():
    lo, hi = train.wilson_interval(39, 40)
    assert lo == pytest.approx(0.8712, abs=1e-3)
    assert hi == pytest.approx(0.9956, abs=1e-3)


def test_wilson_interval_edges():
    assert train.wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = train.wilson_interval(10, 10)
    assert hi == 1.0 and 0.0 < lo < 1.0


def test_select_threshold_meets_recall_target():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(100), np.zeros(200)].astype(int)
    proba = np.r_[rng.beta(5, 2, 100), rng.beta(2, 5, 200)]
    t = train.select_threshold(y, proba, target_recall=0.95)
    recall = ((proba >= t) & (y == 1)).sum() / y.sum()
    assert recall >= 0.95
    assert 0.0 <= t <= 1.0


def test_select_threshold_separable_data_sits_between_classes():
    y = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.05, 0.1, 0.2, 0.7, 0.8, 0.9])
    t = train.select_threshold(y, proba, target_recall=1.0)
    assert 0.2 < t <= 0.7


def test_evaluate_confusion_matrix_adds_up():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.2, 0.1, 0.3, 0.6, 0.05])
    m = train.evaluate(y, proba, 0.5)
    assert m["confusion"] == {"tp": 2, "fn": 1, "fp": 1, "tn": 3}
    assert m["malignant_recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)


def test_training_writes_card_and_metrics(trained):
    card = json.loads((trained / "model_card.json").read_text())
    metrics = json.loads((trained / "metrics.json").read_text())
    assert (trained / "model.joblib").is_file()
    assert len(card["feature_names"]) == 30
    assert 0.0 < card["decision_threshold"] < 1.0
    assert metrics["selected"] == card["model_family"]
    d = metrics["decision"]
    assert d["oof"]["malignant_recall"] >= d["target_recall"] - 0.02   # threshold was fit on this data
    assert d["test"]["threshold"] == card["decision_threshold"]


def test_recall_gate_blocks_a_weak_model(tmp_path, dataset, monkeypatch):
    from tests.conftest import ROOT
    csv = tmp_path / "d.csv"
    dataset.to_csv(csv, index=False)
    monkeypatch.setattr(train, "MIN_TEST_RECALL", 1.01)   # impossible, so the gate must trip
    with pytest.raises(SystemExit) as e:
        train.main(["--data-path", str(csv), "--output-dir", str(tmp_path / "out"),
                    "--params", str(ROOT / "params.yaml")])
    assert e.value.code == 1
    assert not (tmp_path / "out" / "model.joblib").exists()
