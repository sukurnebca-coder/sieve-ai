
"""
Compare machine-learning models for fashion review sentiment.

Run:
    python compare_models.py
"""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix,
)


# --------------------------------
# File paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned_fashion_reviews.csv"

MODEL_DIR = BASE_DIR / "models"

BEST_MODEL_PATH = MODEL_DIR / "real_sentiment_model_v2.pkl"

RESULTS_PATH = MODEL_DIR / "model_comparison.csv"

REPORT_PATH = MODEL_DIR / "best_model_evaluation.txt"

MATRIX_PATH = MODEL_DIR / "best_model_confusion_matrix.png"

METRICS_PATH = MODEL_DIR / "best_model_metrics.json"

LABELS = ["Negative", "Neutral", "Positive"]


# --------------------------------
# Define model configurations
# --------------------------------

def create_models():

    models = {

        "Logistic Regression - Unigrams and Bigrams": Pipeline([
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
        ]),

        "Logistic Regression - Unigrams Only": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 1),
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
        ]),

        "Logistic Regression - Higher Minimum Frequency": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    C=0.5,
                    random_state=42,
                ),
            ),
        ]),

        "Linear SVC - Unigrams and Bigrams": Pipeline([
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
                LinearSVC(
                    random_state=42,
                ),
            ),
        ]),
    }

    return models


# --------------------------------
# Main function
# --------------------------------

def main():

    print("Starting model comparison...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        print("Cleaned dataset not found:", DATA_PATH)
        return

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(
        subset=["cleaned_review", "sentiment"]
    ).copy()

    df["cleaned_review"] = (
        df["cleaned_review"].astype(str).str.strip()
    )

    df = df[df["cleaned_review"] != ""]

    df = df[df["sentiment"].isin(LABELS)]

    X = df["cleaned_review"]
    y = df["sentiment"]

    if y.nunique() != 3 or y.value_counts().min() < 3:
        print("Not enough examples in each sentiment category.")
        return

    print("\nTotal usable reviews:", len(df))
    print("\nSentiment distribution:")
    print(y.value_counts())

    # --------------------------------
    # Split: 70% training, 15% validation,
    # 15% final testing
    # --------------------------------

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=42,
        stratify=y,
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val,
        y_train_val,
        test_size=(0.15 / 0.85),
        random_state=42,
        stratify=y_train_val,
    )

    print("\nTraining reviews:", len(X_train))
    print("Validation reviews:", len(X_validation))
    print("Final test reviews:", len(X_test))

    # --------------------------------
    # Train and compare configurations
    # --------------------------------

    model_configurations = create_models()

    comparison_results = []

    best_validation_f1 = -1
    best_model_name = None

    print("\n========== VALIDATION COMPARISON ==========")

    for name, model in model_configurations.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        accuracy = accuracy_score(
            y_validation, predictions
        )

        precision = precision_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0,
        )

        recall = recall_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0,
        )

        macro_f1 = f1_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0,
        )

        comparison_results.append({
            "Model": name,
            "Validation Accuracy": accuracy,
            "Validation Precision": precision,
            "Validation Recall": recall,
            "Validation Weighted F1": weighted_f1,
            "Validation Macro F1": macro_f1,
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

        if macro_f1 > best_validation_f1:
            best_validation_f1 = macro_f1
            best_model_name = name

    # --------------------------------
    # Save comparison results
    # --------------------------------

    comparison_df = pd.DataFrame(comparison_results)

    comparison_df = comparison_df.sort_values(
        by="Validation Macro F1",
        ascending=False,
    )

    comparison_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    print("\n========== MODEL RANKING ==========")

    print(comparison_df.to_string(index=False))

    print("\nSelected model:", best_model_name)

    # --------------------------------
    # Retrain selected model using
    # training + validation data
    # --------------------------------

    final_model = create_models()[best_model_name]

    final_model.fit(X_train_val, y_train_val)

    # --------------------------------
    # Evaluate once on untouched test set
    # --------------------------------

    test_predictions = final_model.predict(X_test)

    test_accuracy = accuracy_score(
        y_test, test_predictions
    )

    test_precision = precision_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0,
    )

    test_recall = recall_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0,
    )

    test_weighted_f1 = f1_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0,
    )

    test_macro_f1 = f1_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        test_predictions,
        labels=LABELS,
        zero_division=0,
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print("Selected model:", best_model_name)
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Weighted Precision: {test_precision:.4f}")
    print(f"Weighted Recall: {test_recall:.4f}")
    print(f"Weighted F1: {test_weighted_f1:.4f}")
    print(f"Macro F1: {test_macro_f1:.4f}")

    print("\nClassification report:")
    print(report)

    # --------------------------------
    # Save final model
    # --------------------------------

    joblib.dump(final_model, BEST_MODEL_PATH)

    # --------------------------------
    # Save confusion matrix
    # --------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=LABELS,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=LABELS,
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("Best Fashion Sentiment Model - Test Set")
    plt.tight_layout()
    plt.savefig(MATRIX_PATH, dpi=150)
    plt.close()

    # --------------------------------
    # Save evaluation report
    # --------------------------------

    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        file.write("BEST FASHION SENTIMENT MODEL\n")
        file.write("=" * 40 + "\n\n")

        file.write(f"Selected configuration: {best_model_name}\n")
        file.write(f"Training and validation reviews: {len(X_train_val)}\n")
        file.write(f"Final test reviews: {len(X_test)}\n\n")

        file.write(f"Accuracy: {test_accuracy:.4f}\n")
        file.write(f"Weighted Precision: {test_precision:.4f}\n")
        file.write(f"Weighted Recall: {test_recall:.4f}\n")
        file.write(f"Weighted F1: {test_weighted_f1:.4f}\n")
        file.write(f"Macro F1: {test_macro_f1:.4f}\n\n")

        file.write("Classification Report:\n")
        file.write(report)

        file.write(
            "\n\nSentiment labels are derived from customer ratings."
        )

    # --------------------------------
    # Save final metrics
    # --------------------------------

    metrics = {
        "selected_model": best_model_name,
        "training_and_validation_reviews": int(len(X_train_val)),
        "test_reviews": int(len(X_test)),
        "accuracy": float(test_accuracy),
        "weighted_precision": float(test_precision),
        "weighted_recall": float(test_recall),
        "weighted_f1": float(test_weighted_f1),
        "macro_f1": float(test_macro_f1),
        "note": "Labels are derived from customer ratings.",
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== FILES SAVED ==========")

    print("Comparison:", RESULTS_PATH)
    print("Best model:", BEST_MODEL_PATH)
    print("Evaluation:", REPORT_PATH)
    print("Confusion matrix:", MATRIX_PATH)
    print("Metrics:", METRICS_PATH)

    print("\nModel comparison completed successfully!")


if __name__ == "__main__":
    main()
