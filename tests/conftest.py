"""Shared fixtures. Tests use scikit-learn's bundled copy of the same dataset, so they need no DVC pull."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import FEATURES  # noqa: E402
from training import train  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=FEATURES)   # sklearn lists mean, error, worst in the same order
    df["target"] = data.target                       # 0 = malignant, as in the repo's CSV
    return df


@pytest.fixture(scope="session")
def trained(tmp_path_factory, dataset):
    out = tmp_path_factory.mktemp("model")
    csv = out / "data.csv"
    dataset.to_csv(csv, index=False)
    train.main([
        "--data-path", str(csv), "--output-dir", str(out / "artifacts"),
        "--model-version", "test", "--params", str(ROOT / "params.yaml"),
    ])
    return out / "artifacts"


@pytest.fixture()
def sample(dataset):
    row = dataset[dataset["target"] == 0].iloc[0].drop("target")
    return {k: float(v) for k, v in row.items()}


@pytest.fixture()
def card(trained):
    return json.loads((trained / "model_card.json").read_text())
