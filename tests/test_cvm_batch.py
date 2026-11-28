"""End-to-end synthetic transaction tests for the CVM batch workflow."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ds import cvm_batch as B


@pytest.fixture
def transactions(tmp_path):
    rows = []
    for customer in range(1, 13):
        dates = ["2010-12-01", "2011-01-15"]
        if customer % 2:
            dates += ["2011-04-01", "2011-07-01"]
        for i, date in enumerate(dates):
            rows.append([f"{customer}-{i}", "A1", date, 1, float(customer), customer, "United Kingdom"])
    path = tmp_path / "transactions.csv"
    pd.DataFrame(rows, columns=B.RAW_COLUMNS).to_csv(path, index=False)
    return path


def test_train_score_cli_and_json_contract(transactions, tmp_path):
    artifact = tmp_path / "model.json"
    output = tmp_path / "scores.csv"
    B.main(["train", "--transactions", str(transactions), "--train-date", "2011-03-01",
            "--holdout-date", "2011-06-01", "--observed-until", "2011-09-01", "--output", str(artifact)])
    B.main(["score", "--transactions", str(transactions), "--as-of", "2011-06-01", "--model", str(artifact), "--output", str(output)])
    model = json.loads(artifact.read_text())
    scores = pd.read_csv(output)
    assert len(scores) == 12
    assert scores["customer_id"].is_unique
    assert scores["churn_probability_90d"].between(0, 1).all()
    assert scores["churn_probability_90d"].is_monotonic_decreasing
    assert scores["model_id"].eq(model["model_id"]).all()
    assert 0 <= model["holdout_metrics"]["roc_auc"] <= 1
    assert "churn" not in scores


def test_scoring_ignores_future_transactions(transactions, tmp_path):
    model = B.train(transactions, ["2011-03-01"], "2011-06-01", "2011-09-01")
    prior = B.score(transactions, "2011-06-01", model)
    raw = pd.read_csv(transactions)
    raw.loc[len(raw)] = ["future", "Z9", "2011-06-01", 1000, 1000, 2, "France"]
    changed = tmp_path / "changed.csv"
    raw.to_csv(changed, index=False)
    pd.testing.assert_frame_equal(prior, B.score(changed, "2011-06-01", model))


def test_maturity_and_artifact_checks(transactions):
    with pytest.raises(ValueError, match="mature"):
        B.train(transactions, ["2011-05-01"], "2011-06-01", "2011-09-01")
    with pytest.raises(ValueError, match="mature"):
        B.train(transactions, ["2011-03-01"], "2011-06-01", "2011-07-01")
    model = B.train(transactions, ["2011-03-01"], "2011-06-01", "2011-09-01")
    with pytest.raises(ValueError, match="precedes"):
        B.score(transactions, "2011-05-01", model)
    model["coef"][0] += 1
    with pytest.raises(ValueError, match="artifact"):
        B.score(transactions, "2011-06-01", model)


def test_json_scoring_matches_sklearn(transactions):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    lines = B.load_transactions(transactions, "2011-09-01")
    train = B.F.snapshot(lines, "2011-03-01")
    holdout = B.F.snapshot(lines, "2011-06-01")
    scaler = StandardScaler().fit(B.matrix(train))
    model = LogisticRegression(C=0.01, max_iter=3000, random_state=42).fit(scaler.transform(B.matrix(train)), train["churn"])
    expected = model.predict_proba(scaler.transform(B.matrix(holdout)))[:, 1]
    artifact = B.train(transactions, ["2011-03-01"], "2011-06-01", "2011-09-01")
    np.testing.assert_allclose(B.probabilities(holdout, artifact), expected)
