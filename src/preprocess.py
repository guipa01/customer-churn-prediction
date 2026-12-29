import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    NUMERICAL_FEATURES,
    PASSTHROUGH_FEATURES
)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing transformer for customer features."""

    # Identify categorical features
    categorical_features = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    # Combine all feature groups
    all_features = (
        NUMERICAL_FEATURES
        + categorical_features
        + PASSTHROUGH_FEATURES
    )

    # Validate feature assignments
    if len(all_features) != len(set(all_features)):
        raise ValueError("Duplicate feature assignments detected.")

    if set(all_features) != set(X.columns):
        raise ValueError("Unexpected or missing feature columns.")

    # Define numerical transformer
    numerical_transformer = StandardScaler()

    # Define categorical transformer
    categorical_transformer = OneHotEncoder(
        drop="if_binary",
        handle_unknown="ignore",
        sparse_output=False
    )

    # Combine preprocessing transformations
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                NUMERICAL_FEATURES
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            ),
            (
                "bin",
                "passthrough",
                PASSTHROUGH_FEATURES
            )
        ],
        remainder="drop" # drop remaining features
    )

    return preprocessor.set_output(transform="pandas")