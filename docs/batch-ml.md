# CVM churn: batch ML workflow

[Project overview](../README.md) · [Research notebooks](../ds/README.md) · [Model card](../ds/model_card.md)

A separate, executable portfolio implementation of the regularized logistic churn challenger. It does not modify the existing Power BI report, its published benchmark, or the original notebooks. It is not a deployed service.

## Architecture

```mermaid
flowchart LR
    A[Transaction CSV] --> B[Point-in-time features]
    B --> C[Temporal training and holdout]
    C --> D[Versioned JSON model and metrics]
    E[Transaction history] --> F[Batch scoring at as-of date]
    D --> F
    F --> G[Ranked customer score CSV]
```

## Quick start

From the repository root, use Python 3.12 and an activated virtual environment:

```bash
python -m pip install -r requirements-ci.txt
python -m pytest -q tests/test_cvm_batch.py
```

For the historical Online Retail II example, obtain the workbook from the dataset link in the project README. Install the research requirements for Excel support. The following converts the two sheets to a local source-format CSV, keeping the overlapping week from the second sheet only, as in the research loader. Run in a Python interpreter:

```python
from pathlib import Path
import pandas as pd

path = Path(".raw/onlineretail/online_retail_II.xlsx")
types = {"Invoice": str, "StockCode": str}
a = pd.read_excel(path, sheet_name="Year 2009-2010", dtype=types)
b = pd.read_excel(path, sheet_name="Year 2010-2011", dtype=types)
pd.concat([a[a["InvoiceDate"] < "2010-12-01"], b], ignore_index=True).to_csv(
    ".raw/onlineretail/transactions.csv", index=False
)
```

Train on matured March and June snapshots, evaluate on September, and write a local model artifact:

```bash
python -m ds.cvm_batch train --transactions .raw/onlineretail/transactions.csv --train-date 2011-03-01 --train-date 2011-06-01 --holdout-date 2011-09-01 --observed-until 2011-12-01 --output artifacts/cvm-model.json
python -m ds.cvm_batch score --transactions .raw/onlineretail/transactions.csv --as-of 2011-09-01 --model artifacts/cvm-model.json --output artifacts/cvm-scores.csv
```

The scoring example is a retrospective replay, not a deployment or independent confirmation of the challenger. The regularization setting was informed by the existing research.

## Data and artifact contracts

- Required CSV columns: Invoice, StockCode, InvoiceDate, Quantity, Price, Customer ID, Country.
- Dates are timezone-naive; the caller must ensure the source is complete through the exclusive observation cutoff. The code enforces label maturity but cannot prove source completeness.
- Eligibility: at least one purchase in the previous 365 days. Target: no purchase during the next 90 days. All scoring features use only transactions strictly before the as-of date, including country.
- The output contains customer ID, as-of date, 90-day churn probability and model ID. No labels are exported. The probability is an uncalibrated model estimate, not incremental retention uplift.
- Model artifact: ordered feature schema, numeric scaler and logistic parameters, training and holdout dates, input SHA-256 and aggregate evaluation metrics. The model ID hashes the canonical payload. JSON avoids executable pickle deserialization; the digest detects accidental changes but is not a signature or proof of provenance.
- Artifacts and customer-level scores are local and ignored by Git. Use approved storage, access control and retention policy for any real customer data.

## Validation and operations

The CI tests use synthetic transactions and verify CLI train/score, exact numerical parity with scikit-learn, point-in-time feature isolation, label maturity and artifact integrity. Full historical reproduction and prospective validation are separate.

Before operational use: validate data completeness and calibration on a new matured snapshot, compare with the current baseline, review segment performance, define contact eligibility and measure incremental retention value via an approved experiment. No automated campaign action is taken by this workflow.
