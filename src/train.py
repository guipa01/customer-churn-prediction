from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import (
    MODEL_NAME,
    MODEL_PATH,
    RANDOM_STATE,
    RF_PARAMS,
    THRESHOLD_RESULTS_PATH,
    THRESHOLD_STRATEGY
)

from src.data import prepare_data
from src.preprocess import build_preprocessor


def load_threshold(
    path: Path = THRESHOLD_RESULTS_PATH
) -> float:
    """Load the optimized classification threshold."""

    results = pd.read_csv(
        path,
        index_col=[0, 1],
        float_precision="round_trip"
    )

    threshold = float(
        results.loc[
            (MODEL_NAME, THRESHOLD_STRATEGY),
            "Threshold"
        ]
    )

    if not 0 <= threshold <= 1:
        raise ValueError("Classification threshold must be between 0 and 1.")

    return threshold


def build_model(X_train: pd.DataFrame) -> Pipeline:
    """Build the preprocessing and classification pipeline."""

    preprocessor = build_preprocessor(X_train)

    classifier = RandomForestClassifier(
        **RF_PARAMS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model


def train_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Pipeline:
    """Fit the classification pipeline on the training dataset."""

    model.fit(X_train, y_train)

    return model


def save_model(
    model: Pipeline,
    threshold: float,
    features: list[str],
    path: Path = MODEL_PATH
) -> None:
    """Serialize the trained pipeline and its configuration."""

    path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "threshold": threshold,
        "model_name": MODEL_NAME,
        "features": features,
        "hyperparameters": RF_PARAMS
    }

    joblib.dump(artifact, path)

    print(f"Model saved to {path}")


def main() -> None:
    """Execute the complete model training workflow."""

    print("Loading and preparing data...")

    X_train, _, y_train, _ = prepare_data()

    print(f"Training observations: {len(X_train)}")
    print(f"Number of features: {X_train.shape[1]}")

    print("\nLoading optimized threshold...")

    threshold = load_threshold()

    print(f"Classification threshold: {threshold:.6f}")

    print("\nBuilding model pipeline...")

    model = build_model(X_train)

    print("Training Random Forest...")

    model = train_model(model, X_train, y_train)

    print("Training completed successfully.")

    print("\nSaving model artifact...")

    save_model(
        model=model,
        threshold=threshold,
        features=X_train.columns.tolist()
    )

    print("\nTraining workflow completed.")


if __name__ == "__main__":
    main()