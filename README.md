# Retail Transaction Anomaly Detection

An end-to-end **unsupervised machine-learning application** that uses an Isolation Forest model to flag unusual retail transaction lines for human review.

> **Important:** A flagged record is a potential anomaly, not proof of fraud, error, or financial loss. The dataset does not contain verified anomaly labels for this task.

![Python checks](https://github.com/Kangna137/retail-transaction-anomaly-detection/actions/workflows/python-checks.yml/badge.svg)

## Project overview

| Item | Details |
|---|---|
| Problem | Unsupervised anomaly detection |
| Dataset used during model development | UCI Online Retail |
| Modeling rows reported during development | 524,878 |
| Algorithm | Isolation Forest |
| Main library | scikit-learn |
| Application | Streamlit |
| Output | Prediction label and anomaly score |

## What the application does

1. Accepts a retail transaction file in CSV or XLSX format.
2. Checks for the required transaction columns.
3. Removes duplicate rows and cleans numeric/date fields.
4. Engineers transaction-level features.
5. Loads the saved Isolation Forest model and product-price reference medians.
6. Predicts normal (1) or potential anomaly (-1) records.
7. Displays summary metrics, flagged transactions, filters, and downloadable CSV reports.

## Features used by the model

| Feature | Meaning |
|---|---|
| Revenue | Quantity × UnitPrice for a transaction line |
| Hour | Hour derived from InvoiceDate |
| DayOfWeek | Day of week derived from InvoiceDate |
| InvoiceTotal | Sum of revenue within an invoice |
| PriceDeviation | Relative difference from the product's reference median price |

The application expects the uploaded file to contain InvoiceNo, StockCode, Quantity, InvoiceDate, and UnitPrice.

## Model configuration and interpretation

The model was developed with sklearn.ensemble.IsolationForest using n_estimators=100, contamination=0.01, and random_state=42.

The contamination setting is a model parameter, not a measured real-world anomaly rate. The AnomalyScore comes from the model's decision function and is **not a probability**. More negative values indicate records considered more unusual by the model.

The development run recorded 524,878 modeling rows: 519,629 normal predictions and 5,249 potential anomalies. These are historical outputs from that run, not a guarantee for a new upload.

## Repository contents

| File | Purpose |
|---|---|
| deployment.py | Streamlit application |
| requirements.txt | Python dependencies |
| anomaly_detection.pkl | Saved Isolation Forest model |
| product_medians.pkl | Product-level reference median prices |
| .github/workflows/python-checks.yml | Automated Python syntax check |

The original exploratory notebooks and raw dataset are not included in the current repository snapshot.

## Run locally

Create and activate a Python virtual environment, then install dependencies:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the application:

```bash
streamlit run deployment.py
```

Open the local URL printed by Streamlit, upload a CSV or XLSX file with the required columns, and select **Run Anomaly Detection**.

The two model artifact files must remain in the repository root beside deployment.py, or the model-loading paths must be updated.

## Validation

The repository has an automated GitHub Actions workflow that compiles deployment.py on pushes and pull requests. This catches Python syntax errors; it does not replace an end-to-end test with the saved model artifacts and a representative transaction file.

## Limitations and next steps

- There are no verified anomaly labels, so accuracy, precision, recall, and F1-score are not reported.
- Flagged transactions require domain review.
- Non-positive quantities and prices are excluded by the current application workflow; returns and cancellations need a separate analysis.
- Invoice totals and product-price reference values must be computed only from information available at prediction time in a prospective monitoring system.
- Future improvements should include time-based validation, threshold sensitivity analysis, and tests against representative input files.

## Responsible interpretation

This tool is intended to help analysts prioritize unusual records for review. It should not automatically label transactions as fraudulent or make financial decisions without human validation.

## Security and data handling

- The application loads the repository's serialized scikit-learn model and product-median reference file with `joblib.load`. Only use model artifacts from a trusted source: loading an untrusted pickle/joblib file can execute arbitrary code.
- Uploaded transaction files are processed in the Streamlit session. Do not upload confidential customer or payment data to a deployment unless its access controls, retention behavior, and privacy requirements have been reviewed.
- The app does not provide user authentication or per-user authorization. Add platform authentication and appropriate data isolation before using it for multiple users or sensitive business data.
