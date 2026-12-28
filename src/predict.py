import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODEL_PATH,
    RESULTS_DIR,
    ID_COLUMN,
    NUMERICAL_FEATURES,
    PASSTHROUGH_FEATURES
)


def load_model(path: Path = MODEL_PATH) -> dict:
    """Load the trained model artifact."""

    return joblib.load(path)


def validate_input(
    data: pd.DataFrame,
    features: list[str]
) -> pd.DataFrame:
    """Validate and prepare customer data for inference."""

    data = data.copy()

    if data.empty:
        raise ValueError("Input data cannot be empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate input columns detected.")

    # Check for missing features
    missing_features = set(features) - set(data.columns)

    if missing_features:
        raise ValueError(
            f"Missing required features: {sorted(missing_features)}"
        )

    # Select and reorder features
    data = data[features].copy()

    numerical_columns = NUMERICAL_FEATURES + PASSTHROUGH_FEATURES

    # Convert numerical features
    for column in numerical_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Validate missing values
    if data.isna().any().any():
        invalid_columns = data.columns[
            data.isna().any()
        ].tolist()

        raise ValueError(
            f"Missing or invalid values in: {invalid_columns}"
        )

    # Validate numerical values
    if not np.isfinite(data[numerical_columns].to_numpy(dtype=float)).all():
        raise ValueError("Numerical values must be finite.")

    if (data[numerical_columns] < 0).any().any():
        raise ValueError("Numerical values cannot be negative.")

    # Validate binary indicator
    if not data["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen must be either 0 or 1.")

    return data


def predict_batch(
    data: pd.DataFrame,
    artifact: dict
) -> pd.DataFrame:
    """Generate churn probabilities and predictions for multiple customers."""

    model = artifact["model"]
    threshold = artifact["threshold"]
    features = artifact["features"]

    # Validate input data
    X = validate_input(data, features)

    # Generate probabilities
    probabilities = model.predict_proba(X)[:, 1]

    # Apply optimized classification threshold
    predictions = (probabilities >= threshold).astype(int)

    # Create prediction results
    results = pd.DataFrame(
        {
            "ChurnProbability": probabilities,
            "ChurnPrediction": predictions
        },
        index=data.index
    )

    # Preserve customer identifiers when available
    if ID_COLUMN in data.columns:
        results.insert(0, ID_COLUMN, data[ID_COLUMN])

    return results


def predict_customer(
    customer: dict,
    artifact: dict
) -> dict:
    """Generate a churn prediction for an individual customer."""

    data = pd.DataFrame([customer])

    results = predict_batch(data, artifact)

    return {
        "churn_probability": float(
            results["ChurnProbability"].iloc[0]
        ),
        "churn_prediction": int(
            results["ChurnPrediction"].iloc[0]
        ),
        "threshold": float(artifact["threshold"])
    }


def predict_csv(
    input_path: Path,
    output_path: Path,
    artifact: dict
) -> None:
    """Generate predictions from a CSV file and save the results."""

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different.")

    data = pd.read_csv(input_path, dtype={ID_COLUMN: str})

    results = predict_batch(data, artifact)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_path, index=False)

    total_customers = len(results)
    predicted_churners = results["ChurnPrediction"].sum()
    predicted_rate = predicted_churners / total_customers

    print("\n--- Prediction Summary ---")
    print(f"Customers processed: {total_customers}")
    print(f"Predicted churners: {predicted_churners}")
    print(f"Predicted non-churners: {total_customers - predicted_churners}")
    print(f"Predicted churn rate: {predicted_rate:.2%}")

    print(f"\nPredictions saved to {output_path}")


def main() -> None:
    """Execute batch inference from the command line."""

    parser = argparse.ArgumentParser(
        description="Predict customer churn from a CSV file."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the input CSV file."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "predictions.csv",
        help="Path to save prediction results."
    )

    args = parser.parse_args()

    print("Loading trained model...")

    artifact = load_model()

    print(f"Model: {artifact['model_name']}")
    print(f"Threshold: {artifact['threshold']:.6f}")

    print("\nGenerating predictions...")

    predict_csv(
        input_path=args.input,
        output_path=args.output,
        artifact=artifact
    )

    print("\nPrediction workflow completed successfully.")


if __name__ == "__main__":
    main()