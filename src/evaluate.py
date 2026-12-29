from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from src.config import (
    MODEL_NAME,
    RESULTS_DIR,
    FIGURES_DIR
)

from src.data import prepare_data
from src.predict import load_model, predict_batch


def calculate_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray
) -> dict:
    """Calculate classification performance metrics."""

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "F2": fbeta_score(
            y_true, y_pred, beta=2, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        
        "Average Precision": average_precision_score(
            y_true, y_proba
        )
    }


def calculate_business_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray
) -> dict:
    """Calculate customer retention campaign metrics."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Total Customers": len(y_true),
        "Actual Churners": tp + fn,
        "Customers Contacted": tp + fp,
        "Correctly Identified Churners": tp,
        "Missed Churners": fn,
        "Unnecessary Interventions": fp,
        "Correctly Identified Non-Churners": tn,
        "Population Targeted (%)": (
            (tp + fp) / len(y_true) * 100
        ),
        "Churners Identified (%)": (
            recall_score(y_true, y_pred, zero_division=0) * 100
        ),
        "Campaign Precision (%)": (
            precision_score(y_true, y_pred, zero_division=0) * 100
        )
    }


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_dir: Path = FIGURES_DIR
) -> None:
    """Generate and save the confusion matrix."""

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["No Churn", "Churn"],
        cmap="Blues",
        values_format="d",
        colorbar=False,
        ax=ax
    )

    ax.set_title("Customer Churn - Confusion Matrix")
    ax.grid(False)

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def save_roc_curve(
    y_true: pd.Series,
    y_proba: np.ndarray,
    output_dir: Path = FIGURES_DIR
) -> None:
    """Generate and save the ROC curve."""

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))

    RocCurveDisplay.from_predictions(
        y_true,
        y_proba,
        name=MODEL_NAME,
        ax=ax
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random baseline"
    )

    ax.set_title("ROC Curve")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def save_precision_recall_curve(
    y_true: pd.Series,
    y_proba: np.ndarray,
    output_dir: Path = FIGURES_DIR
) -> None:
    """Generate and save the precision-recall curve."""

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))

    PrecisionRecallDisplay.from_predictions(
        y_true,
        y_proba,
        name=MODEL_NAME,
        ax=ax
    )

    ax.axhline(
        y=y_true.mean(),
        linestyle="--",
        color="gray",
        label="Random baseline"
    )

    ax.set_title("Precision-Recall Curve")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def save_results(
    metrics: dict,
    business_metrics: dict,
    output_dir: Path = RESULTS_DIR
) -> None:
    """Export model performance and business metrics to CSV files."""

    output_dir.mkdir(parents=True, exist_ok=True)

    pd.Series(
        metrics,
        name="Value"
    ).to_csv(output_dir / "test_metrics.csv")

    pd.Series(
        business_metrics,
        name="Value"
    ).to_csv(output_dir / "business_metrics.csv")


def main() -> None:
    """Execute the complete model evaluation workflow."""

    print("Loading trained model...")

    artifact = load_model()

    print(f"Model: {artifact['model_name']}")
    print(f"Threshold: {artifact['threshold']:.6f}")

    print("\nLoading test dataset...")

    _, X_test, _, y_test = prepare_data()

    print(f"Test observations: {len(X_test)}")

    print("\nGenerating predictions...")

    predictions = predict_batch(X_test, artifact)

    y_proba = predictions["ChurnProbability"].to_numpy()
    y_pred = predictions["ChurnPrediction"].to_numpy()

    # Calculate evaluation metrics
    metrics = calculate_metrics(
        y_test,
        y_pred,
        y_proba
    )

    business_metrics = calculate_business_metrics(
        y_test,
        y_pred
    )

    # Display model performance
    print("\n--- Model Performance ---")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Display classification report
    print("\n--- Classification Report ---")

    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        digits=4,
        zero_division=0
    ))

    # Display business metrics
    print("--- Business Metrics ---")

    for name, value in business_metrics.items():
        if name.endswith("(%)"):
            print(f"{name}: {value:.2f}")
        else:
            print(f"{name}: {value}")

    # Generate evaluation figures
    print("\nGenerating evaluation figures...")

    save_confusion_matrix(y_test, y_pred)
    save_roc_curve(y_test, y_proba)
    save_precision_recall_curve(y_test, y_proba)

    # Export results
    print("Saving evaluation results...")

    save_results(metrics, business_metrics)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()