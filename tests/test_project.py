import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data import FEATURES, load  # noqa: E402
from train import make_model, score  # noqa: E402


def test_patient_counts():
    X, y = load("cleveland")
    assert len(X) == 303
    assert y.sum() == 139
    assert "num" not in X


def test_zeros_become_missing():
    X, _ = load("switzerland")
    assert X["chol"].isna().all()
    assert not (X["trestbps"] == 0).any()


def test_model_copes_with_missing_values():
    X, y = load("cleveland")
    X = X[FEATURES]
    blank = X.head(1) * np.nan
    risk = make_model().fit(X, y).predict_proba(blank)[0, 1]
    assert 0 < risk < 1


def test_score():
    y = np.array([0, 0, 0, 1, 1])
    risk = np.array([0.1, 0.2, 0.9, 0.8, 0.3])
    result = score(y, risk)
    assert result["accuracy"] == 3 / 5
    assert result["sensitivity"] == 1 / 2
    assert result["specificity"] == 2 / 3


def test_page_shows_the_latest_results():
    model = json.loads((ROOT / "web/model.json").read_text())
    results = json.loads((ROOT / "results.json").read_text())
    assert model["results"] == results
