# Retail Transaction Anomaly Detection

An end-to-end **unsupervised machine-learning project** that analyzes retail transaction records and flags unusual transaction patterns for further investigation.

> **Important:** A flagged transaction is a potential anomaly, not proof of fraud, error, or financial loss. The dataset does not contain verified anomaly labels for this task.

## Project at a glance

| Item | Details |
|---|---|
| Problem type | Unsupervised anomaly detection |
| Dataset | UCI Online Retail |
| Modeling rows | 524,878 transaction lines |
| Algorithm | Isolation Forest |
| Main library | scikit-learn |
| Output | Prediction label and anomaly score |

## Objective

Identify transaction lines that differ from common patterns so an analyst can prioritize records for manual review. Potentially unusual behavior may involve transaction value, quantity, invoice totals, timing, or product-price behavior.

## Dataset and preparation

The project uses the UCI Online Retail dataset, which includes fields such as invoice number, stock code, description, quantity, invoice date, unit price, customer ID, and country.

The working modeling subset was prepared by:
- Parsing date information.
- Removing duplicate records.
- Excluding records with non-positive quantity or unit price from this first modeling version.
- Preparing a cleaned dataset of **524,878 rows**.

Returns and cancellation-related records should be analyzed separately in a future iteration.

## Workflow

1. Load the source data.
2. Clean records and prepare date fields.
3. Explore distributions, missing values, products, countries, revenue, and time patterns.
4. Engineer transaction-level features.
5. Select numeric inputs for the model.
6. Fit the Isolation Forest.
7. Generate prediction labels and anomaly scores.
8. Inspect flagged transactions and compare group summaries.
9. Validate saved outputs and export results.

## Features used

| Feature | Meaning |
|---|---|
| Revenue | Quantity × UnitPrice for a transaction line |
| Hour | Hour of day derived from InvoiceDate |
| DayOfWeek | Day of week derived from InvoiceDate |
| InvoiceTotal | Total revenue across an invoice, repeated on its transaction lines |
| PriceDeviation | Product-price deviation feature created during feature engineering |

These features represent transaction value, timing, invoice size, and price behavior.

## Model configuration

The project uses `sklearn.ensemble.IsolationForest` with:

- `n_estimators=100`
- `contamination=0.01`
- `random_state=42`

Model labels:
- `1`: normal transaction
- `-1`: potential anomaly

The `contamination=0.01` value is a model setting that estimates approximately 1% outliers in the training observations. It is not a measured real-world anomaly rate.

The exported `AnomalyScore` is based on the model's decision function; it is **not a probability**. More negative values indicate records considered more unusual by the model.

## Results

Saved predictions for the 524,878-row modeling dataset:

| Model label | Count |
|---|---:|
| Normal | 519,629 |
| Potential anomaly | 5,249 |
| **Total** | **524,878** |

The flagged share is approximately 1%, consistent with the configured contamination setting.

In this dataset, flagged records had higher average and median revenue, quantity, and invoice totals than the normal group. This can guide investigation, but does not prove that each flagged record is erroneous or fraudulent.

## Project files

The notebooks and generated artifacts in this repository cover:
- Data cleaning.
- Feature engineering.
- Model training and saving.
- Model evaluation and anomaly investigation.
- Validation of exported results.

Main files include `deployment.py`, `requirements.txt`, `anomaly_detection.pkl`, and `product_medians.pkl`. The notebook workflow and generated data files may be maintained locally; see the repository contents for the files currently committed.

## Run the notebook workflow

1. Install Python and Jupyter.
2. Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib openpyxl
```

3. Place the UCI Online Retail dataset where the notebooks expect it, or update the notebook paths.
4. Open and run the notebooks in workflow order, ensuring each stage creates the artifacts required by the next stage.

## Limitations and responsible interpretation

- There are no verified anomaly labels, so accuracy, precision, recall, and F1-score cannot be meaningfully reported for anomaly detection from this dataset alone.
- Flagged records require domain review.
- The contamination setting influences the number of records flagged.
- Non-positive quantities and prices are excluded from this modeling subset; returns and cancellations are outside the current scope.
- Invoice-level and product-price features must use only information available at prediction time for prospective monitoring. Future time-based validation should prevent information leakage.
- Useful next steps include time-based validation, expert review of sampled flagged records, threshold sensitivity analysis, and separate analysis of returns/cancellations.

## Learning outcomes

- Data loading and cleaning with Pandas.
- Exploratory data analysis.
- Feature engineering.
- Unsupervised learning and Isolation Forest.
- Interpreting anomaly labels and scores.
- Saving/loading models and validating exported results.

**Project status:** First end-to-end exploratory anomaly-detection workflow completed. Results should be reviewed before operational use.
