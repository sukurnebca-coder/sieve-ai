"""
train_model.py
--------------
Stage 2 of Brand Sentiment Intelligence.

This file teaches a model to read a cleaned review and answer:
Positive, Neutral, or Negative.

What happens, in order:
  1. Load dataset/cleaned_reviews.csv (created by preprocess.py).
  2. Keep the cleaned text as the input and the sentiment as the answer.
  3. Hold some reviews back as a test set. The model does not study those.
  4. Turn words into numbers with TF-IDF, then train Logistic Regression.
  5. Score the model on the reviews it did not study.
  6. Save the whole pipeline with Joblib so the dashboard can reuse it.

TF-IDF and the classifier live in one Pipeline. The pipeline is fitted
on the training reviews only. That stops the test reviews from leaking
into the word list the model learns. This is the same reason preprocess.py
does not build TF-IDF itself.

The practice file is small and made up. The numbers this script prints
are real for that file, and they are not a real-world accuracy.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "cleaned_reviews.csv"
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
EVALUATION_TEXT_PATH = BASE_DIR / "models" / "evaluation.txt"
EVALUATION_JSON_PATH = BASE_DIR / "models" / "evaluation.json"
CONFUSION_MATRIX_PATH = BASE_DIR / "models" / "confusion_matrix.png"

# Fixed label order so the confusion matrix always uses the same columns.
LABELS = ["Negative", "Neutral", "Positive"]
RANDOM_STATE = 42
TEST_SIZE = 0.25
# A class needs two rows before a stratified split can put one in train and one in test.
MIN_ROWS = 9
MIN_PER_CLASS_TO_STRATIFY = 2

WARNING = (
    "These scores come from a tiny made-up practice set of fashion and shopping reviews. "
    "They show that the training script runs. They are not a real-world accuracy, "
    "and they should not be quoted on a resume as a business result. "
    "Train again on a larger public dataset before you cite a score."
)


def load_cleaned_reviews(csv_path):
    """Load the table Stage 1 saved, and refuse to train on a broken file."""
    if not csv_path.exists():
        raise SystemExit(
            "Could not find dataset/cleaned_reviews.csv. "
            "From the project folder, run: python preprocess.py"
        )

    df = pd.read_csv(csv_path)
    required = {"cleaned_review", "sentiment"}
    missing = required - set(df.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise SystemExit(
            "cleaned_reviews.csv is missing: "
            + missing_text
            + ". Run python preprocess.py again."
        )

    df = df.dropna(subset=["cleaned_review", "sentiment"]).copy()
    df["cleaned_review"] = df["cleaned_review"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()
    df = df[df["cleaned_review"] != ""]

    unknown = ~df["sentiment"].isin(LABELS)
    unknown_count = int(unknown.sum())
    if unknown_count:
        print(f"Ignored {unknown_count} rows with a sentiment outside {LABELS}.")
        df = df[~unknown]

    df = df.reset_index(drop=True)
    if len(df) < MIN_ROWS:
        raise SystemExit(
            f"Only {len(df)} usable reviews. Need at least {MIN_ROWS} "
            "so there is a training set and a separate test set."
        )

    counts = df["sentiment"].value_counts()
    if counts.shape[0] < 2:
        found = ", ".join(counts.index.astype(str))
        raise SystemExit(
            "Training needs at least two sentiment classes. This file only has: " + found
        )
    return df


def split_reviews(df):
    """Split reviews into train and test. Stratify when every class has enough rows."""
    counts = df["sentiment"].value_counts()
    rare = counts[counts < MIN_PER_CLASS_TO_STRATIFY]
    stratify = df["sentiment"]
    stratified = True
    if len(rare):
        stratified = False
        stratify = None
        print("These sentiments appear only once, so the split is not stratified:")
        print(rare.to_string())

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            df["cleaned_review"],
            df["sentiment"],
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=stratify,
        )
    except ValueError as error:
        print("Stratified split failed (" + str(error) + ").")
        print("Splitting again without stratification, using the same random_state.")
        stratified = False
        x_train, x_test, y_train, y_test = train_test_split(
            df["cleaned_review"],
            df["sentiment"],
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )
    return x_train, x_test, y_train, y_test, stratified


def build_pipeline():
    """TF-IDF turns words into numbers. Logistic Regression learns from those numbers.

    ngram_range=(1, 2) keeps single words and pairs such as "not comfortable".
    min_df=1 keeps words that appear once. That matters on a very small file.
    class_weight="balanced" stops a larger class from drowning out a smaller one.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=1),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def save_confusion_matrix(matrix, path):
    """Draw the test-set confusion matrix and save it as a PNG."""
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted sentiment")
    ax.set_ylabel("Actual sentiment")
    ax.set_title("Test set confusion matrix")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            ax.text(
                column_index,
                row_index,
                str(int(matrix[row_index, column_index])),
                ha="center",
                va="center",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    print(WARNING)
    print()

    df = load_cleaned_reviews(DATA_PATH)
    class_counts = {label: int((df["sentiment"] == label).sum()) for label in LABELS}
    print(f"Usable reviews: {len(df)}")
    print("Class counts:", class_counts)
    print()

    x_train, x_test, y_train, y_test, stratified = split_reviews(df)
    print(f"Training reviews: {len(x_train)}")
    print(f"Test reviews: {len(x_test)}")
    print(f"Stratified split: {stratified}")
    print(f"random_state: {RANDOM_STATE}")
    print()

    # fit() learns the TF-IDF vocabulary from x_train only, then learns the classifier.
    model = build_pipeline()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    accuracy = float(accuracy_score(y_test, predictions))
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="weighted",
        labels=LABELS,
        zero_division=0,
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        labels=LABELS,
        zero_division=0,
    )
    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)

    print("Accuracy:", round(accuracy, 4))
    print("Precision (weighted):", round(float(precision_weighted), 4))
    print("Recall (weighted):", round(float(recall_weighted), 4))
    print("F1 (weighted):", round(float(f1_weighted), 4))
    print("Precision (macro):", round(float(precision_macro), 4))
    print("Recall (macro):", round(float(recall_macro), 4))
    print("F1 (macro):", round(float(f1_macro), 4))
    print()
    print("Classification report")
    print(report)
    print("Confusion matrix (rows are actual, columns are predicted)")
    print("Labels:", LABELS)
    print(matrix)
    print()

    # Show a few real test reviews so you can see a sentence and the prediction together.
    print("Example predictions on the test set")
    preview = pd.DataFrame(
        {
            "cleaned_review": x_test.astype(str).values,
            "actual": y_test.astype(str).values,
            "predicted": predictions,
        }
    ).head(5)
    print(preview.to_string(index=False))
    print()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    save_confusion_matrix(matrix, CONFUSION_MATRIX_PATH)

    evaluation = {
        "warning": WARNING,
        "rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "stratified": bool(stratified),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "accuracy": accuracy,
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": LABELS,
        "class_counts": class_counts,
    }
    EVALUATION_JSON_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    lines = [
        "Brand Sentiment Intelligence — practice evaluation",
        "",
        WARNING,
        "",
        f"Usable reviews: {len(df)}",
        f"Class counts: {class_counts}",
        f"Training reviews: {len(x_train)}",
        f"Test reviews: {len(x_test)}",
        f"Stratified split: {stratified}",
        f"random_state: {RANDOM_STATE}",
        f"test_size: {TEST_SIZE}",
        "",
        f"Accuracy: {accuracy:.4f}",
        f"Precision (weighted): {float(precision_weighted):.4f}",
        f"Recall (weighted): {float(recall_weighted):.4f}",
        f"F1 (weighted): {float(f1_weighted):.4f}",
        f"Precision (macro): {float(precision_macro):.4f}",
        f"Recall (macro): {float(recall_macro):.4f}",
        f"F1 (macro): {float(f1_macro):.4f}",
        "",
        "Classification report",
        report.rstrip(),
        "",
        "Confusion matrix rows are actual labels. Columns are predicted labels.",
        "Label order: " + ", ".join(LABELS),
        str(matrix.tolist()),
        "",
        "Example predictions on the test set",
        preview.to_string(index=False),
        "",
    ]
    EVALUATION_TEXT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved evaluation to {EVALUATION_TEXT_PATH}")
    print(f"Saved confusion matrix to {CONFUSION_MATRIX_PATH}")
    print()
    print(WARNING)


if __name__ == "__main__":
    main()
