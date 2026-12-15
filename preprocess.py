
"""
preprocess.py
-------------
Stage 1 of the Brand Sentiment Intelligence project.
"""

import re
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["brand", "review", "rating"]

KEEP_WORDS = {"not", "no", "nor", "never"}

FALLBACK_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "from", "by", "as", "is", "are", "was", "were", "be", "been",
    "being", "it", "its", "this", "that", "these", "those", "i", "me", "my",
    "we", "our", "you", "your", "they", "them", "their", "he", "she", "his",
    "her", "so", "too", "very", "just", "about", "into", "over", "after",
    "before", "than", "then", "there", "here", "when", "what", "which", "who",
    "how", "do", "does", "did", "have", "has", "had", "can", "could", "would",
    "should", "will", "am",
}


def load_reviews(csv_path):
    """Load a training CSV and check its required columns."""
    df = pd.read_csv(csv_path)

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(
            "This CSV is missing required columns: "
            + missing_text
            + ". Please use the column names: brand, review, rating."
        )

    return df


def remove_unusable_rows(df):
    """Remove duplicate, empty and invalid training rows."""
    rows_loaded = len(df)

    df = df.drop_duplicates().copy()
    duplicates_removed = rows_loaded - len(df)

    df["review"] = df["review"].fillna("").astype(str).str.strip()
    df["brand"] = df["brand"].fillna("Unknown").astype(str).str.strip()
    df.loc[df["brand"] == "", "brand"] = "Unknown"

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    empty_review = df["review"] == ""
    bad_rating = ~df["rating"].between(1, 5)

    empty_reviews_removed = int(empty_review.sum())
    bad_ratings_removed = int((~empty_review & bad_rating).sum())

    df = df[~(empty_review | bad_rating)].copy()
    df["rating"] = df["rating"].astype(int)
    df = df.reset_index(drop=True)

    report = {
        "rows_loaded": rows_loaded,
        "duplicates_removed": duplicates_removed,
        "empty_reviews_removed": empty_reviews_removed,
        "bad_ratings_removed": bad_ratings_removed,
        "rows_after_row_cleaning": len(df),
    }

    return df, report


def rating_to_sentiment(rating):
    """Convert star ratings into sentiment labels."""
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    return "Positive"


def get_stopwords():
    """Load English stopwords or use the fallback list."""
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            words = stopwords.words("english")
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = stopwords.words("english")

        return set(words) - KEEP_WORDS

    except Exception:
        return set(FALLBACK_STOPWORDS)


def clean_text(text, stopwords):
    """Clean a customer review."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.replace("n't", " not ")
    text = re.sub(r"[^a-z\s]", " ", text)

    words = []

    for word in text.split():
        if word in stopwords:
            continue

        if len(word) <= 2 and word not in KEEP_WORDS:
            continue

        words.append(word)

    return " ".join(words)


def prepare_dataset(csv_path):
    """Prepare the training dataset."""
    df = load_reviews(csv_path)
    df, report = remove_unusable_rows(df)

    df["sentiment"] = df["rating"].apply(rating_to_sentiment)

    stopwords = get_stopwords()

    df["cleaned_review"] = df["review"].apply(
        lambda review: clean_text(review, stopwords)
    )

    before_text_filter = len(df)

    df = df[
        df["cleaned_review"].str.strip() != ""
    ].reset_index(drop=True)

    report["empty_after_text_cleaning"] = before_text_filter - len(df)
    report["rows_kept"] = len(df)

    return df, report


REVIEW_COLUMN_CANDIDATES = [
    "review",
    "text",
    "review_text",
    "review text",
    "customer review",
]

BRAND_COLUMN_CANDIDATES = [
    "brand",
    "brand_name",
    "brand name",
]


def find_column(df, candidates):
    """Find a column without depending on capitalisation."""
    lookup = {}

    for column in df.columns:
        lookup[str(column).strip().lower()] = column

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    return None


def prepare_uploaded_reviews(df):
    """
    Prepare uploaded reviews for dashboard predictions.

    Important:
    All original columns are preserved, including product_category
    and department, so the dashboard can perform category analysis.
    """

    if df is None or len(df) == 0:
        raise ValueError(
            "This CSV has no rows. Add some reviews and upload it again."
        )

    # Work on a copy of the original uploaded data.
    # This preserves product_category, department and other columns.
    working = df.copy()

    # Identify the review column.
    review_column = find_column(
        working,
        REVIEW_COLUMN_CANDIDATES
    )

    if review_column is None:
        raise ValueError(
            "This CSV needs a column of review text. "
            "Name that column 'review' or 'Text', then upload it again."
        )

    notes = []

    if str(review_column).strip().lower() != "review":
        notes.append(
            f"Using the '{review_column}' column as the review text."
        )

    # Standardise the review column name.
    working["review"] = (
        working[review_column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Standardise the brand column if one exists.
    brand_column = find_column(
        working,
        BRAND_COLUMN_CANDIDATES
    )

    if brand_column is None:
        notes.append(
            "No brand column was found, so the brand chart "
            "and brand filter stay hidden."
        )
        working["brand"] = "Unknown"

    else:
        working["brand"] = (
            working[brand_column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        working.loc[
            working["brand"] == "",
            "brand"
        ] = "Unknown"

    # Preserve category and department columns.
    category_column = find_column(
        working,
        ["product_category", "product category", "category", "class name"]
    )

    department_column = find_column(
        working,
        ["department", "department_name", "department name"]
    )

    if category_column is not None:
        if category_column != "product_category":
            working["product_category"] = working[category_column]

        working["product_category"] = (
            working["product_category"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        working.loc[
            working["product_category"] == "",
            "product_category"
        ] = "Unknown"

    else:
        notes.append(
            "No product category column was found in the uploaded CSV."
        )

    if department_column is not None:
        if department_column != "department":
            working["department"] = working[department_column]

        working["department"] = (
            working["department"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        working.loc[
            working["department"] == "",
            "department"
        ] = "Unknown"

    else:
        notes.append(
            "No department column was found in the uploaded CSV."
        )

    # Preserve the optional rating column.
    rating_column = find_column(working, ["rating"])

    if rating_column is not None and rating_column != "rating":
        working["rating"] = working[rating_column]

    # Remove exact duplicate rows without losing other columns.
    before_duplicates = len(working)

    working = working.drop_duplicates().copy()

    duplicate_count = before_duplicates - len(working)

    if duplicate_count == 1:
        notes.append("Removed 1 duplicate row.")

    elif duplicate_count > 1:
        notes.append(
            f"Removed {duplicate_count} duplicate rows."
        )

    # Remove empty reviews.
    empty_review = working["review"] == ""

    empty_count = int(empty_review.sum())

    working = working[~empty_review].copy()

    if empty_count == 1:
        notes.append("Removed 1 empty review.")

    elif empty_count > 1:
        notes.append(
            f"Removed {empty_count} empty reviews."
        )

    # Clean review text.
    stopwords = get_stopwords()

    working["cleaned_review"] = working["review"].apply(
        lambda review: clean_text(review, stopwords)
    )

    # Remove reviews that become empty after cleaning.
    blank_after_cleaning = (
        working["cleaned_review"].str.strip() == ""
    )

    blank_count = int(blank_after_cleaning.sum())

    working = working[~blank_after_cleaning].copy()

    if blank_count == 1:
        notes.append(
            "Removed 1 review that had no useful words after cleaning."
        )

    elif blank_count > 1:
        notes.append(
            f"Removed {blank_count} reviews that had no useful words after cleaning."
        )

    if len(working) == 0:
        raise ValueError(
            "None of the reviews had any useful words left after cleaning. "
            "Check that the review column contains real sentences."
        )

    working = working.reset_index(drop=True)

    return working, notes


def main():
    """Clean the sample dataset and save the result."""
    base_dir = Path(__file__).resolve().parent

    input_path = base_dir / "dataset" / "sample_reviews.csv"
    output_path = base_dir / "dataset" / "cleaned_reviews.csv"

    df, report = prepare_dataset(input_path)

    print("Stage 1 cleaning report")
    print("-----------------------")

    for name, value in report.items():
        print(f"{name}: {value}")

    print()
    print("How many reviews of each sentiment?")
    print(df["sentiment"].value_counts().to_string())

    print()
    print("Five examples (original review vs cleaned review)")

    preview = df[
        ["brand", "rating", "sentiment", "review", "cleaned_review"]
    ].head(5)

    print(preview.to_string(index=False))

    df.to_csv(output_path, index=False)

    print()
    print(f"Saved the cleaned table to {output_path}")
    print(
        "Open that file in Excel or VS Code and compare it with sample_reviews.csv."
    )


if __name__ == "__main__":
    main()
