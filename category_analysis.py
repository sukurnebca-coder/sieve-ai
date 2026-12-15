
import pandas as pd


def analyse_categories(df):
    """
    Analyse sentiment across product categories.
    """

    required_columns = [
        "product_category",
        "predicted_sentiment"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    category_summary = (
        df.groupby(["product_category", "predicted_sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            columns=["Positive", "Neutral", "Negative"],
            fill_value=0
        )
    )

    category_summary["Total Reviews"] = (
        category_summary.sum(axis=1)
    )

    category_summary["Negative Percentage"] = (
        category_summary["Negative"]
        / category_summary["Total Reviews"]
        * 100
    ).round(2)

    category_summary = category_summary.sort_values(
        "Negative Percentage",
        ascending=False
    )

    return category_summary


def detect_complaints(df):
    """
    Identify possible complaint themes using simple keyword matching.

    These are rule-based indicators, not verified complaint classifications.
    """

    complaint_keywords = {
        "Sizing and Fit": [
            "size", "sizing", "small", "large", "tight",
            "loose", "fit", "short", "long"
        ],

        "Fabric and Material Quality": [
            "fabric", "material", "cheap", "thin",
            "quality", "transparent", "scratchy"
        ],

        "Comfort": [
            "uncomfortable", "itchy", "painful",
            "stiff", "uncomfortable", "soft"
        ],

        "Stitching and Design": [
            "stitch", "seam", "zipper", "button",
            "design flaw", "tear", "broken"
        ],

        "Colour and Appearance": [
            "colour", "color", "faded", "different",
            "picture", "photo", "shade"
        ]
    }

    complaint_results = []

    for _, row in df.iterrows():

        review = str(row.get("review", "")).lower()

        sentiment = row.get(
            "predicted_sentiment",
            "Unknown"
        )

        if sentiment != "Negative":
            continue

        for complaint, keywords in complaint_keywords.items():

            matched_keywords = [
                word for word in keywords
                if word in review
            ]

            if matched_keywords:

                complaint_results.append({
                    "product_category": row.get(
                        "product_category", "Unknown"
                    ),
                    "complaint": complaint,
                    "matched_keywords": ", ".join(
                        matched_keywords
                    ),
                    "review": row.get("review", "")
                })

    return pd.DataFrame(complaint_results)
