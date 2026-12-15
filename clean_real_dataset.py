
"""
Clean the real Women's Clothing E-Commerce Reviews dataset.

Run from the project root:
    python clean_real_dataset.py
"""

from pathlib import Path

import pandas as pd

from preprocess import clean_text, get_stopwords


# --------------------------------
# File locations
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = BASE_DIR / "dataset" / "raw" / "fashion_reviews.csv"

OUTPUT_PATH = BASE_DIR / "dataset" / "cleaned_fashion_reviews.csv"


# --------------------------------
# Main cleaning function
# --------------------------------

def main():

    print("Starting fashion review dataset cleaning...")

    # Check whether the input file exists.
    if not INPUT_PATH.exists():
        print(f"Dataset not found: {INPUT_PATH}")
        return

    # Load the original dataset.
    df = pd.read_csv(INPUT_PATH)

    print("\nOriginal dataset shape:", df.shape)

    # Check required columns.
    required_columns = ["Review Text", "Rating"]

    for column in required_columns:
        if column not in df.columns:
            print(f"Required column missing: {column}")
            print("Available columns:", df.columns.tolist())
            return

    # Keep only the columns needed for our project.
    columns_to_keep = ["Review Text", "Rating"]

    if "Class Name" in df.columns:
        columns_to_keep.append("Class Name")

    if "Department Name" in df.columns:
        columns_to_keep.append("Department Name")

    df = df[columns_to_keep].copy()

    # Rename columns to simpler names.
    df = df.rename(
        columns={
            "Review Text": "review",
            "Rating": "rating",
            "Class Name": "product_category",
            "Department Name": "department",
        }
    )

    # --------------------------------
    # Remove missing reviews
    # --------------------------------

    before_missing = len(df)

    df = df.dropna(subset=["review"])

    missing_reviews_removed = before_missing - len(df)

    # Remove reviews that contain only spaces.
    df["review"] = df["review"].astype(str).str.strip()

    before_empty = len(df)

    df = df[df["review"] != ""]

    empty_reviews_removed = before_empty - len(df)

    # --------------------------------
    # Clean rating values
    # --------------------------------

    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce"
    )

    before_rating = len(df)

    df = df.dropna(subset=["rating"])

    missing_ratings_removed = before_rating - len(df)

    # Keep only valid ratings from 1 to 5.
    before_invalid = len(df)

    df = df[df["rating"].between(1, 5)]

    invalid_ratings_removed = before_invalid - len(df)

    # --------------------------------
    # Remove duplicate reviews
    # --------------------------------

    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=["review", "rating"]
    )

    duplicates_removed = before_duplicates - len(df)

    # --------------------------------
    # Convert ratings to sentiment
    # --------------------------------

    def assign_sentiment(rating):

        if rating <= 2:
            return "Negative"

        elif rating == 3:
            return "Neutral"

        else:
            return "Positive"

    df["sentiment"] = df["rating"].apply(assign_sentiment)

    # --------------------------------
    # Clean review text
    # --------------------------------

    stopwords = get_stopwords()

    df["cleaned_review"] = df["review"].apply(
        lambda review: clean_text(review, stopwords)
    )

    # Remove reviews that become empty after cleaning.
    before_cleaning = len(df)

    df = df[df["cleaned_review"].str.strip() != ""]

    empty_after_cleaning = before_cleaning - len(df)

    # Reset row numbering.
    df = df.reset_index(drop=True)

    # --------------------------------
    # Save cleaned dataset
    # --------------------------------

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    # --------------------------------
    # Display cleaning report
    # --------------------------------

    print("\n========== CLEANING REPORT ==========")

    print("Original rows:", before_missing)
    print("Missing reviews removed:", missing_reviews_removed)
    print("Empty reviews removed:", empty_reviews_removed)
    print("Missing ratings removed:", missing_ratings_removed)
    print("Invalid ratings removed:", invalid_ratings_removed)
    print("Duplicate reviews removed:", duplicates_removed)
    print("Empty after text cleaning:", empty_after_cleaning)

    print("\nFinal cleaned rows:", len(df))

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    print("\nFinal dataset columns:")
    print(df.columns.tolist())

    print("\nFirst five cleaned reviews:")
    print(
        df[
            ["review", "rating", "sentiment", "cleaned_review"]
        ].head()
    )

    print("\nCleaned dataset saved successfully:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
