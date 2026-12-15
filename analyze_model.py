
"""
Analyse the real fashion sentiment model's test predictions.

Run:
    python analyze_model.py
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report


BASE_DIR = Path(__file__).resolve().parent

PREDICTIONS_PATH = (
    BASE_DIR / "models" / "real_test_predictions.csv"
)


def main():

    print("Starting model error analysis...")

    if not PREDICTIONS_PATH.exists():
        print("Test predictions file not found.")
        return

    df = pd.read_csv(PREDICTIONS_PATH)

    required_columns = [
        "cleaned_review",
        "actual_sentiment",
        "predicted_sentiment",
    ]

    for column in required_columns:
        if column not in df.columns:
            print("Missing column:", column)
            return

    print("\nTotal test reviews:", len(df))

    # --------------------------------
    # Overall classification report
    # --------------------------------

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            df["actual_sentiment"],
            df["predicted_sentiment"],
            labels=["Negative", "Neutral", "Positive"],
            zero_division=0,
        )
    )

    # --------------------------------
    # Correct predictions
    # --------------------------------

    correct = df[
        df["actual_sentiment"]
        == df["predicted_sentiment"]
    ]

    print("Correct predictions:", len(correct))

    # --------------------------------
    # Incorrect predictions
    # --------------------------------

    incorrect = df[
        df["actual_sentiment"]
        != df["predicted_sentiment"]
    ].copy()

    print("Incorrect predictions:", len(incorrect))

    print("\n========== MISCLASSIFIED REVIEWS ==========")

    if incorrect.empty:
        print("No incorrect predictions in this test set.")

    else:
        for index, row in incorrect.head(20).iterrows():

            print(f"\nReview {index + 1}")

            print("Review:", row["cleaned_review"])

            print("Actual:", row["actual_sentiment"])

            print("Predicted:", row["predicted_sentiment"])

            print("-" * 50)

    # --------------------------------
    # Class-wise prediction comparison
    # --------------------------------

    print("\n========== SENTIMENT COMPARISON ==========")

    comparison = pd.crosstab(
        df["actual_sentiment"],
        df["predicted_sentiment"],
        rownames=["Actual"],
        colnames=["Predicted"],
    )

    print(comparison)

    # --------------------------------
    # Save misclassified reviews
    # --------------------------------

    output_path = (
        BASE_DIR / "models" / "misclassified_reviews.csv"
    )

    incorrect.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    print("\nError analysis saved to:")
    print(output_path)

    print("\nModel analysis completed!")


if __name__ == "__main__":
    main()
