# Customer churn prediction

**Who should a telecom retention team contact if it wants to reach as many customers at risk of leaving as possible while keeping precision at 60% or higher?**

This project compares three classifiers, selects a decision threshold and serves the fitted model in a Streamlit app. You can score a single customer or upload a CSV and download predictions for a batch.

In five-fold validation, the selected Random Forest identified **1,002 of 1,495 churners** while flagging 1,670 of 5,625 customers for outreach. That translates to **67.02% recall and 60.00% precision**. The precision target is a hypothetical campaign requirement.

[Run locally](#run-locally) · [Try batch predictions](#try-batch-predictions) · [Explore the notebooks](#explore-the-notebooks)

## How the threshold changes the campaign

The same fitted model can produce very different contact lists depending on the cutoff. The table compares three rules using pooled out-of-fold predictions on the training set.

| Random Forest rule | Threshold | Customers flagged | Churners identified | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Default cutoff | 0.5000 | 1,101 | 745 | 67.67% | 49.83% |
| **Highest recall at ≥60% precision** | **0.3856** | **1,670** | **1,002** | **60.00%** | **67.02%** |
| Highest F2 score | 0.1733 | 2,995 | 1,355 | 45.24% | 90.64% |

Compared with the default cutoff, the selected rule flagged **569 additional customers**. Of those, 257 churned and 312 stayed. The F2 rule found another 353 churners but required 1,325 more contacts and fell below the precision target.

Thresholds are rounded for display. The training script reads the full value from `reports/results/threshold_evaluation.csv`.

## Why Random Forest?

XGBoost ranked customers slightly better overall. Random Forest identified the most churners under the campaign's precision constraint.

| Tuned model | Average precision | Precision at selected cutoff | Recall at selected cutoff |
|---|---:|---:|---:|
| Logistic Regression | 0.6574 | 60.01% | 64.75% |
| Random Forest | 0.6640 | 60.00% | **67.02%** |
| XGBoost | **0.6668** | 60.02% | 66.09% |

Each model used its own cutoff. Random Forest identified 14 more churners than XGBoost, a small difference that could change on another sample.

### Data and evaluation

- The [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) contains 7,043 customer records. Eleven zero-tenure records had blank total charges and were excluded. The model uses 19 features after removing the customer ID and separating the target.
- A stratified split assigned 5,625 customers to training and 1,407 to the held-out test set. An always-predict-stay baseline achieved about 73.4% accuracy on the training folds and missed every churner.
- Each scikit-learn pipeline fits the scaler, categorical encoder and classifier within each training fold. Hyperparameter searches used average precision. Threshold selection used out-of-fold probabilities.
- Both tables show **model-selection results**. Tuning and threshold selection used the same training data, so these estimates may be optimistic. Running `python -m src.evaluate` writes the separate held-out metrics to `reports/results/test_metrics.csv`.

## Run locally

Use PowerShell from the repository root. The commands below use the virtual environment directly, so activation is optional.

### 1. Install the dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you already have the trained `models/churn_model.joblib` from this project, skip to step 3 to open the app. Training, evaluation and sample generation require the dataset.

### 2. Prepare the data and train

Download and extract the [Telco Customer Churn CSV](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Save it as `data/raw/telco_churn.csv` without changing the row order.

Check that `reports/results/threshold_evaluation.csv` is present. If it is missing, run the notebooks below in order to generate it. The script uses the selected hyperparameters and threshold without repeating the search.

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
```

Training writes the fitted pipeline and threshold to `models/churn_model.joblib`. Evaluation saves metrics in `reports/results/` and charts in `reports/figures/`.

### 3. Start Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open [localhost:8501](http://localhost:8501). Use **Individual Prediction** to score a customer, **Batch Prediction** to process a CSV, or **Model Overview** to inspect the model settings and available test metrics.

## Try batch predictions

In a second PowerShell terminal at the repository root, generate a sample and score it from the command line.

```powershell
.\.venv\Scripts\python.exe -m src.create_sample --size 100
.\.venv\Scripts\python.exe -m src.predict --input data/processed/sample_customers.csv
```

The sample contains held-out customer records with generated identifiers and no target column. Upload the same file in Streamlit to try the batch workflow. The command-line output in `reports/results/predictions.csv` includes the customer ID, churn probability and predicted class (`1` means flagged for outreach).

## Explore the notebooks

| Notebook | Question |
|---|---|
| [01 · Exploratory analysis](notebooks/01_eda.ipynb) | How do tenure, contract type and charges relate to churn? |
| [02 · Model experiments](notebooks/02_model_experiments.ipynb) | Which models improve on the baseline, and where do they overfit? |
| [03 · Hyperparameter tuning](notebooks/03_hyperparameter_tuning.ipynb) | Can simpler trees improve validation performance? |
| [04 · Threshold optimization](notebooks/04_threshold_optimization.ipynb) | How many customers would each campaign rule flag? |

## Limitations

The model estimates churn risk in one historical dataset. It cannot tell us whether an offer would persuade someone to stay. Measuring that effect would require an intervention study. A real campaign would also need current data, outreach costs and a fresh check that precision meets its target.
