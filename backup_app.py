"""
Brand Sentiment Intelligence
Stage 3: Streamlit dashboard

Run from the project root:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text, get_stopwords, prepare_uploaded_reviews


# -----------------------------
# Page setup and project paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"

st.set_page_config(
    page_title="Brand Sentiment Intelligence",
    page_icon="🛍️",
    layout="wide",
)

st.title("🛍️ Brand Sentiment Intelligence")
st.caption("Explore customer feedback with machine-learning sentiment analysis.")

# -----------------------------
# Load the trained model
# -----------------------------
@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


if not MODEL_PATH.exists():
    st.error(
        "The trained model was not found at "
        f"`{MODEL_PATH}`. Make sure models/sentiment_model.pkl exists."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as error:
    st.error(f"The model could not be loaded: {error}")
    st.stop()


# -----------------------------
# Sidebar information
# -----------------------------
st.sidebar.header("About this project")
st.sidebar.write(
    "This dashboard uses a TF-IDF + Logistic Regression model "
    "to classify customer reviews as Positive, Neutral, or Negative."
)
st.sidebar.info(
    "The current model was trained on only 44 small, made-up practice reviews. "
    "Its predictions are for demonstration and learning, not reliable "
    "real-world business decisions."
)

# -----------------------------
# Individual review prediction
# -----------------------------
st.subheader("1. Analyse one review")

with st.form("single_review_form"):
    review_text = st.text_area(
        "Enter a customer review",
        placeholder="Example: The jacket looks great, but the zip broke after one use.",
        height=110,
    )
    predict_button = st.form_submit_button("Predict sentiment")

if predict_button:
    if not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        stopwords = get_stopwords()
        cleaned_text = clean_text(review_text, stopwords)

        if not cleaned_text.strip():
            st.warning(
                "There are no useful words left after cleaning. "
                "Please enter a longer review."
            )
        else:
            try:
                prediction = model.predict([cleaned_text])[0]
                st.success(f"Predicted sentiment: **{prediction}**")
                with st.expander("See how the review was cleaned"):
                    st.write(cleaned_text)
            except Exception as error:
                st.error(f"Could not predict this review: {error}")

st.divider()

# -----------------------------
# CSV upload and batch analysis
# -----------------------------
st.subheader("2. Analyse a CSV of customer reviews")
st.write(
    "Upload a CSV containing a review column. A brand column is optional. "
    "Accepted review column names are defined in the project's "
    "`preprocess.py` file."
)

uploaded_file = st.file_uploader(
    "Choose a customer review CSV file",
    type=["csv"],
    help="Your CSV should contain customer review text. Brand information is optional.",
)

if uploaded_file is not None:
    try:
        uploaded_df = pd.read_csv(uploaded_file)
        prepared_df, cleaning_notes = prepare_uploaded_reviews(uploaded_df)

        # The saved pipeline expects the same cleaned text used during training.
        predictions = model.predict(prepared_df["cleaned_review"].tolist())

        results = prepared_df.copy()
        results["predicted_sentiment"] = predictions

        st.success(f"Successfully analysed {len(results)} reviews.")

        if cleaning_notes:
            with st.expander("Data preparation notes"):
                for note in cleaning_notes:
                    st.write(f"- {note}")

        # -----------------------------
        # Summary metrics
        # -----------------------------
        sentiment_counts = (
            results["predicted_sentiment"]
            .value_counts()
            .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        )
        total_reviews = len(results)

        positive_count = int(sentiment_counts["Positive"])
        neutral_count = int(sentiment_counts["Neutral"])
        negative_count = int(sentiment_counts["Negative"])

        st.subheader("Review overview")
        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Total reviews", total_reviews)
        metric2.metric("Positive", positive_count, f"{positive_count / total_reviews:.1%}")
        metric3.metric("Neutral", neutral_count, f"{neutral_count / total_reviews:.1%}")
        metric4.metric("Negative", negative_count, f"{negative_count / total_reviews:.1%}")

        # -----------------------------
        # Sentiment distribution
        # -----------------------------
        st.subheader("Sentiment distribution")
        chart_data = sentiment_counts.rename_axis("Sentiment").reset_index(name="Reviews")
        st.bar_chart(chart_data, x="Sentiment", y="Reviews")

        # -----------------------------
        # Filters
        # -----------------------------
        st.subheader("Explore analysed reviews")
        filtered_results = results.copy()

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            selected_sentiments = st.multiselect(
                "Filter by sentiment",
                options=["Positive", "Neutral", "Negative"],
                default=["Positive", "Neutral", "Negative"],
            )

        filtered_results = filtered_results[
            filtered_results["predicted_sentiment"].isin(selected_sentiments)
        ]

        if "brand" in filtered_results.columns:
            brand_options = sorted(
                filtered_results["brand"].fillna("Unknown").astype(str).unique().tolist()
            )
            with filter_col2:
                selected_brands = st.multiselect(
                    "Filter by brand",
                    options=brand_options,
                    default=brand_options,
                )
            filtered_results = filtered_results[
                filtered_results["brand"].fillna("Unknown").astype(str).isin(selected_brands)
            ]

            # Brand-wise comparison uses all analysed rows, not the filtered table.
            st.subheader("Brand-wise sentiment comparison")
            brand_chart = (
                results.groupby(["brand", "predicted_sentiment"])
                .size()
                .unstack(fill_value=0)
                .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
            )
            st.bar_chart(brand_chart)
        else:
            with filter_col2:
                st.caption("No brand column was found, so brand filtering is unavailable.")

        # -----------------------------
        # Results table and download
        # -----------------------------
        st.subheader("Analysed review details")
        st.dataframe(filtered_results, use_container_width=True, hide_index=True)

        csv_data = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download all analysed results as CSV",
            data=csv_data,
            file_name="brand_sentiment_analysis.csv",
            mime="text/csv",
        )

        st.caption(
            "Predictions are generated by the project's current practice model. "
            "Review them critically, especially before using a larger or different dataset."
        )

    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV is empty.")
    except UnicodeDecodeError:
        st.error("The CSV encoding could not be read. Try saving it as UTF-8 and uploading again.")
    except ValueError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Something went wrong while analysing the CSV: {error}")

else:
    st.info(
        "Upload a CSV above to see review totals, sentiment charts, filters, "
        "and downloadable results. You can also test one review in the section above."
    )

st.divider()
st.caption("Brand Sentiment Intelligence | Educational portfolio project")
