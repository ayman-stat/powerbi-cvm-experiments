"""Offline, reproducible CVM churn training and batch scoring on public retail data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ds import features as F

SCHEMA = "cvm-logistic-v1"
RAW_COLUMNS = ["Invoice", "StockCode", "InvoiceDate", "Quantity", "Price", "Customer ID", "Country"]


def day(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tz is not None or timestamp != timestamp.normalize():
        raise ValueError("Use a timezone-naive calendar date (YYYY-MM-DD)")
    return timestamp


def load_transactions(path: Path, before) -> pd.DataFrame:
    """Read source-format CSV, keeping only records before the exclusive observation cutoff."""
    raw = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str})
    missing = set(RAW_COLUMNS) - set(raw)
    if missing:
        raise ValueError(f"Missing transaction columns: {sorted(missing)}")
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], errors="raise")
    if raw["InvoiceDate"].isna().any():
        raise ValueError("InvoiceDate must not be missing")
    raw = raw.loc[raw["InvoiceDate"] < day(before)].copy()
    for name in ("Quantity", "Price", "Customer ID"):
        raw[name] = pd.to_numeric(raw[name], errors="raise")
    if not np.isfinite(raw[["Quantity", "Price"]].to_numpy()).all():
        raise ValueError("Quantity and Price must be finite")
    identified = raw["Customer ID"].dropna()
    if not np.isfinite(identified).all() or (identified % 1 != 0).any():
        raise ValueError("Customer ID must be an integer when present")
    if raw.loc[raw["Customer ID"].notna(), ["Invoice", "StockCode", "Country"]].isna().any().any():
        raise ValueError("Identified transactions require invoice, stock code and country")
    if raw.empty:
        raise ValueError("No transactions before the observation cutoff")
    lines, _ = F.clean_lines(raw)
    if lines.empty:
        raise ValueError("No eligible transactions after cleaning")
    return lines


def matrix(frame: pd.DataFrame) -> np.ndarray:
    values = frame.loc[:, F.FEATS].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Feature matrix must be non-empty and finite")
    return F.signed_log1p(values)


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def model_id(payload) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def probabilities(frame, artifact) -> np.ndarray:
    payload = {k: v for k, v in artifact.items() if k != "model_id"}
    if payload.get("schema") != SCHEMA or payload.get("features") != F.FEATS or artifact.get("model_id") != model_id(payload):
        raise ValueError("Invalid or incompatible model artifact")
    mean, scale, coef = (np.asarray(payload[k], dtype=float) for k in ("mean", "scale", "coef"))
    intercept = float(payload["intercept"])
    if any(v.shape != (len(F.FEATS),) or not np.isfinite(v).all() for v in (mean, scale, coef)):
        raise ValueError("Invalid model parameter shape or value")
    if (scale <= 0).any() or not np.isfinite(intercept):
        raise ValueError("Invalid scale or intercept")
    return expit(((matrix(frame) - mean) / scale) @ coef + intercept)


def train(path: Path, training_dates, holdout_date, observed_until) -> dict:
    dates = sorted(day(d) for d in training_dates)
    holdout, end = day(holdout_date), day(observed_until)
    horizon = pd.Timedelta(days=F.HORIZON)
    if not dates or len(set(dates)) != len(dates):
        raise ValueError("Provide distinct training snapshot dates")
    if dates[-1] + horizon > holdout or holdout + horizon > end:
        raise ValueError("Training labels must mature before holdout; holdout labels must mature before observation cutoff")
    lines = load_transactions(path, end)
    orders = F.build_orders(lines)
    training = pd.concat([F.snapshot(lines, t, orders) for t in dates])
    validation = F.snapshot(lines, holdout, orders)
    if training["churn"].nunique() != 2 or validation["churn"].nunique() != 2:
        raise ValueError("Training and holdout snapshots require both churn classes")
    scaler = StandardScaler().fit(matrix(training))
    model = LogisticRegression(C=0.01, max_iter=3000, random_state=42)
    model.fit(scaler.transform(matrix(training)), training["churn"])
    p = model.predict_proba(scaler.transform(matrix(validation)))[:, 1]
    payload = {
        "schema": SCHEMA,
        "features": F.FEATS,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "training_dates": [t.date().isoformat() for t in dates],
        "holdout_date": holdout.date().isoformat(),
        "observed_until_exclusive": end.date().isoformat(),
        "horizon_days": F.HORIZON,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "training_rows": len(training),
        "holdout_rows": len(validation),
        "holdout_metrics": {
            "roc_auc": float(roc_auc_score(validation["churn"], p)),
            "average_precision": float(average_precision_score(validation["churn"], p)),
            "brier": float(brier_score_loss(validation["churn"], p)),
            "observed_rate": float(validation["churn"].mean()),
            "mean_prediction": float(p.mean()),
        },
    }
    return {**payload, "model_id": model_id(payload)}


def score(path: Path, as_of, artifact) -> pd.DataFrame:
    date = day(as_of)
    if date < day(artifact["holdout_date"]):
        raise ValueError("Scoring date precedes the model's training-label maturity boundary")
    # Restrict the input to history before the scoring date. Snapshot labels are not used or exported.
    lines = load_transactions(path, date)
    frame = F.snapshot(lines, date)
    p = probabilities(frame, artifact)
    result = pd.DataFrame({
        "customer_id": frame.index,
        "as_of": date.date().isoformat(),
        "churn_probability_90d": p,
        "model_id": artifact["model_id"],
    })
    return result.sort_values(["churn_probability_90d", "customer_id"], ascending=[False, True]).reset_index(drop=True)


def write_json(path: Path, artifact) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--transactions", type=Path, required=True)
    fit.add_argument("--train-date", action="append", required=True)
    fit.add_argument("--holdout-date", required=True)
    fit.add_argument("--observed-until", required=True)
    fit.add_argument("--output", type=Path, required=True)
    predict = commands.add_parser("score")
    predict.add_argument("--transactions", type=Path, required=True)
    predict.add_argument("--as-of", required=True)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "train":
        artifact = train(args.transactions, args.train_date, args.holdout_date, args.observed_until)
        write_json(args.output, artifact)
        print(json.dumps(artifact["holdout_metrics"], indent=2))
    else:
        artifact = json.loads(args.model.read_text(encoding="utf-8"))
        result = score(args.transactions, args.as_of, artifact)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"Scored {len(result)} customers")


if __name__ == "__main__":
    main()
