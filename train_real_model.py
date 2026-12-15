
"""
Train an improved sentiment model using real fashion reviews.

Run from the project root:
    python train_real_model.py
"""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# --------------------------------
# File locations
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned_fashion_reviews.csv"

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "real_sentiment_model.pkl"

REPORT_PATH = MODEL_DIR / "real_evaluation.txt"

JSON_PATH = MODEL_DIR / "real_evaluation.json"

MATRIX_PATH = MODEL_DIR / "real_confusion_matrix.png"

PREDICTIONS_PATH = MODEL_DIR / "real_test_predictions.csv"


# --------------------------------
# Main training function
# --------------------------------

def main():

    print("Starting real fashion sentiment model training...")

    # Check dataset.
    if not DATA_PATH.exists():
        print("Cleaned dataset not found:", DATA_PATH)
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load cleaned dataset.
    df = pd.read_csv(DATA_PATH)

    print("\nDataset shape:", df.shape)

    # Check required columns.
    required_columns = ["cleaned_review", "sentiment"]

    for column in required_columns:
        if column not in df.columns:
            print("Required column missing:", column)
            return

    # Remove missing values.
    df = df.dropna(
        subset=["cleaned_review", "sentiment"]
    ).copy()

    df["cleaned_review"] = (
        df["cleaned_review"].astype(str).str.strip()
    )

    df["sentiment"] = (
        df["sentiment"].astype(str).str.strip()
    )

    df = df[df["cleaned_review"] != ""]

    # Keep the three expected sentiment labels.
    labels = ["Negative", "Neutral", "Positive"]

    df = df[df["sentiment"].isin(labels)]

    X = df["cleaned_review"]
    y = df["sentiment"]

    print("\nUsable reviews:", len(df))

    print("\nSentiment distribution:")
    print(y.value_counts())

    # Make sure every class has enough examples.
    if y.nunique() != 3 or y.value_counts().min() < 2:
        print("\nNot enough examples in each sentiment class.")
        print("Please inspect the cleaned dataset.")
        return

    # --------------------------------
    # Split into training and testing
    # --------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining reviews:", len(X_train))
    print("Testing reviews:", len(X_test))

    # --------------------------------
    # Create machine-learning pipeline
    # --------------------------------

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    # --------------------------------
    # Train model
    # --------------------------------

    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    # --------------------------------
    # Make predictions
    # --------------------------------

    predictions = model.predict(X_test)

    # --------------------------------
    # Calculate evaluation metrics
    # --------------------------------

    accuracy = accuracy_score(y_test, predictions)

    precision_weighted = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    recall_weighted = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    f1_weighted = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    f1_macro = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0,
    )

    # --------------------------------
    # Print evaluation results
    # --------------------------------

    print("\n========== MODEL EVALUATION ==========")

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Weighted Precision: {precision_weighted:.4f}")
    print(f"Weighted Recall:    {recall_weighted:.4f}")
    print(f"Weighted F1-score:  {f1_weighted:.4f}")
    print(f"Macro F1-score:     {f1_macro:.4f}")

    print("\nClassification Report:")
    print(report)

    # --------------------------------
    # Confusion matrix
    # --------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels,
    )

    display.plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title("Real Fashion Reviews - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(MATRIX_PATH, dpi=150)
    plt.close()

    # --------------------------------
    # Save model
    # --------------------------------

    joblib.dump(model, MODEL_PATH)

    # --------------------------------
    # Save text evaluation report
    # --------------------------------

    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        file.write("REAL FASHION SENTIMENT MODEL EVALUATION\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Usable reviews: {len(df)}\n")
        file.write(f"Training reviews: {len(X_train)}\n")
        file.write(f"Testing reviews: {len(X_test)}\n\n")

        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(
            f"Weighted Precision: {precision_weighted:.4f}\n"
        )
        file.write(
            f"Weighted Recall: {recall_weighted:.4f}\n"
        )
        file.write(f"Weighted F1-score: {f1_weighted:.4f}\n")
        file.write(f"Macro F1-score: {f1_macro:.4f}\n\n")

        file.write("Classification Report:\n")
        file.write(report)

        file.write(
            "\n\nNote: Sentiment labels are derived from customer ratings."
        )

    # --------------------------------
    # Save JSON metrics
    # --------------------------------

    evaluation = {
        "dataset": "Women's Clothing E-Commerce Reviews",
        "usable_reviews": int(len(df)),
        "training_reviews": int(len(X_train)),
        "testing_reviews": int(len(X_test)),
        "accuracy": float(accuracy),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "macro_f1": float(f1_macro),
        "sentiment_distribution": {
            str(key): int(value)
            for key, value in y.value_counts().items()
        },
        "note": (
            "Sentiment labels are derived from customer ratings "
            "and are not independently verified sentiment annotations."
        ),
    }

    with open(JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=4)

    # --------------------------------
    # Save test predictions for inspection
    # --------------------------------

    test_results = pd.DataFrame(
        {
            "cleaned_review": X_test.values,
            "actual_sentiment": y_test.values,
            "predicted_sentiment": predictions,
        }
    )

    test_results.to_csv(
        PREDICTIONS_PATH,
        index=False,
        encoding="utf-8",
    )

    # --------------------------------
    # Final output
    # --------------------------------

    print("\n========== FILES SAVED ==========")

    print("New model:", MODEL_PATH)
    print("Evaluation report:", REPORT_PATH)
    print("JSON metrics:", JSON_PATH)
    print("Confusion matrix:", MATRIX_PATH)
    print("Test predictions:", PREDICTIONS_PATH)

    print("\nModel training and evaluation completed!")


if __name__ == "__main__":
    main()
