import argparse
from pathlib import Path

import pandas as pd

from src.config import (
    DATA_DIR,
    RANDOM_STATE,
    ID_COLUMN
)

from src.data import prepare_data


def create_sample(
    size: int = 100,
    random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Create a reproducible sample of customers for inference."""

    _, X_test, _, _ = prepare_data()

    if size <= 0:
        raise ValueError("Sample size must be greater than zero.")

    if size > len(X_test):
        raise ValueError(
            f"Sample size cannot exceed {len(X_test)} observations."
        )

    # Randomly select customers
    sample = X_test.sample(
        n=size,
        random_state=random_state
    ).copy()

    # Generate demonstration customer identifiers
    sample.insert(
        0,
        ID_COLUMN,
        [f"CUST-{i:04d}" for i in range(1, size + 1)]
    )

    return sample.reset_index(drop=True)


def save_sample(
    sample: pd.DataFrame,
    output_path: Path
) -> None:
    """Save the customer sample to a CSV file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    sample.to_csv(output_path, index=False)

    print(f"Sample saved to {output_path}")


def main() -> None:
    """Generate a sample dataset for batch prediction."""

    parser = argparse.ArgumentParser(
        description="Generate a sample customer dataset."
    )

    parser.add_argument(
        "--size",
        type=int,
        default=100,
        help="Number of customers to sample."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "processed" / "sample_customers.csv",
        help="Path to save the generated sample."
    )

    args = parser.parse_args()

    print("Generating customer sample...")

    sample = create_sample(size=args.size)

    print(f"Customers sampled: {len(sample)}")
    print(f"Number of columns: {sample.shape[1]}")

    save_sample(sample, args.output)

    print("\nSample generation completed successfully.")


if __name__ == "__main__":
    main()