import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(trained, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained / "model.joblib"))
    monkeypatch.delenv("DECISION_THRESHOLD", raising=False)
    monkeypatch.delenv("REDIS_HOST", raising=False)
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_label_probability_and_version(client, sample):
    r = client.post("/predict", json=sample)
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("malignant", "benign")
    assert 0.0 <= body["malignant_probability"] <= 1.0
    assert body["model_version"] == "test"


def test_malignant_row_is_flagged(client, sample):
    assert client.post("/predict", json=sample).json()["label"] == "malignant"


def test_threshold_comes_from_model_card_by_default(client, card):
    info = client.get("/model/info").json()
    assert info["decision_threshold"] == card["decision_threshold"]
    assert info["threshold_source"] == "model_card"


def test_env_threshold_overrides_card(trained, monkeypatch, sample):
    monkeypatch.setenv("MODEL_PATH", str(trained / "model.joblib"))
    monkeypatch.setenv("DECISION_THRESHOLD", "0.999")
    from app.main import app
    with TestClient(app) as c:
        info = c.get("/model/info").json()
        assert info["decision_threshold"] == 0.999 and info["threshold_source"] == "env"
        assert c.post("/predict", json=sample).json()["threshold"] == 0.999


@pytest.mark.parametrize("mutate", [
    lambda s: {k: v for k, v in s.items() if k != "mean_radius"},   # missing field
    lambda s: {**s, "mean_radius": -1.0},                            # negative value
    lambda s: {**s, "mean_radius": "abc"},                           # wrong type
])
def test_bad_input_is_rejected(client, sample, mutate):
    assert client.post("/predict", json=mutate(sample)).status_code == 422


def test_nan_is_rejected(client, sample):
    raw = json.dumps({**sample, "mean_radius": float("nan")})
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_stats_without_redis(client):
    assert client.get("/stats").json() == {"redis_enabled": False, "predictions_served": None}


def test_startup_fails_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    from app.main import app
    with pytest.raises(RuntimeError):
        with TestClient(app):
            pass
