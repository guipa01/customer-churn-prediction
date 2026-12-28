from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    TARGET,
    ID_COLUMN,
    RANDOM_STATE,
    TEST_SIZE
)


def load_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the customer churn dataset from a CSV file."""

    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataset and encode the target variable."""

    df = df.copy()

    # Convert TotalCharges to numerical values
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Remove observations with missing total charges
    df = df.dropna(subset=["TotalCharges"])

    # Remove customer identifier
    df = df.drop(columns=[ID_COLUMN])

    # Encode the target variable
    df[TARGET] = df[TARGET].map({
        "No": 0,
        "Yes": 1
    })

    # Validate target encoding
    if df[TARGET].isna().any():
        raise ValueError("Unexpected or missing target values.")

    return df


def split_features_target(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictive features from the target variable."""

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create reproducible stratified training and testing sets."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def prepare_data(
    path: Path = RAW_DATA_PATH
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load, clean and split the customer churn dataset."""

    df = load_data(path)
    df = clean_data(df)

    X, y = split_features_target(df)

    return split_data(X, y)