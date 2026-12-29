from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "telco_churn.csv"

MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"

REPORTS_DIR = ROOT_DIR / "reports"
RESULTS_DIR = REPORTS_DIR / "results"
FIGURES_DIR = REPORTS_DIR / "figures"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Target and identifier
TARGET = "Churn"
ID_COLUMN = "customerID"

# Feature groups
NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

PASSTHROUGH_FEATURES = [
    "SeniorCitizen"
]

# Optimized random forest parameters
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "min_samples_split": 40,
    "min_samples_leaf": 1,
    "max_features": "sqrt"
}

# Final model configuration
MODEL_NAME = "Random Forest"
THRESHOLD_RESULTS_PATH = RESULTS_DIR / "threshold_evaluation.csv"
THRESHOLD_STRATEGY = "Min Precision 60%"
