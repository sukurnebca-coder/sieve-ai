# SIEVE | Brand Intelligence
**Live Dashboard:** (https://sieve-ai.streamlit.app)

**SIEVE** is an AI-powered fashion customer sentiment analysis and brand intelligence dashboard built using Python, Machine Learning, Natural Language Processing, Generative AI, and Streamlit.

The application analyses fashion e-commerce customer reviews, classifies customer sentiment, identifies recurring product complaints, and generates AI-powered insights to help transform customer feedback into meaningful business intelligence.

## Features

- **Sentiment Classification:** Classifies customer reviews as Positive, Neutral, or Negative using a TF-IDF and Logistic Regression-based machine learning pipeline.
- **Review Analysis:** Supports individual review predictions and bulk CSV uploads.
- **Sentiment Visualisation:** Displays sentiment distribution and review analytics through interactive charts.
- **Category Analysis:** Compares customer sentiment across product categories and departments.
- **Complaint Detection:** Identifies potential issues related to sizing, fabric quality, comfort, stitching, and appearance using keyword-based analysis of negative reviews.
- **Generative AI Insights:** Uses Google's Gemini API to summarise customer feedback and generate business recommendations.
- **Data Export:** Allows users to download analysed review results as CSV files.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas, NumPy | Data processing |
| Scikit-learn | Machine learning and model evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| NLTK | Text preprocessing |
| Google Gemini API | Generative AI insights |
| Streamlit | Interactive dashboard |
| Matplotlib | Data visualisation |
| Joblib | Model persistence |

## Dataset

The project uses the Women's Clothing E-Commerce Reviews dataset, a publicly available collection of fashion product reviews.

Customer ratings are converted into sentiment labels:

- Ratings 1–2: Negative
- Rating 3: Neutral
- Ratings 4–5: Positive

The model is trained on labelled review data and evaluated using a held-out test set.

## Model Evaluation

The machine learning pipeline uses TF-IDF text features and Logistic Regression for three-class sentiment classification.

Model configurations were compared using validation macro F1-score, and the selected model was evaluated on a separate test set.

Evaluation metrics and confusion matrices are available in the `models/` directory.

## Project Structure

```text
sieve/
│
├── app.py
├── preprocess.py
├── category_analysis.py
├── train_model.py
├── train_real_model.py
├── compare_models.py
├── analyze_model.py
├── clean_real_dataset.py
├── requirements.txt
├── README.md
│
├── assets/
│   └── sieve_logo.png
│
├── dataset/
│   ├── sample_reviews.csv
│   ├── cleaned_reviews.csv
│   └── cleaned_fashion_reviews.csv
│
├── models/
│   ├── real_sentiment_model_v2.pkl
│   ├── best_model_metrics.json
│   ├── best_model_evaluation.txt
│   └── confusion matrix and evaluation files
│
└── screenshots/
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/sukurnebca-coder/sieve.git
```

2. Navigate to the project directory:

```bash
cd sieve
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure the Gemini API key using Streamlit secrets.

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

5. Run the application:

```bash
streamlit run app.py
```

## Try the Live Dashboard

1. Open the deployed SIEVE application.
2. Download the sample dataset: [cleaned_fashion_reviews.csv](https://github.com/sukurnebca-coder/sieve/blob/main/dataset/cleaned_fashion_reviews.csv).
3. Upload the CSV using the dashboard's file uploader.
4. Explore sentiment predictions, category analysis, complaint detection, and AI-generated insights.

You can also upload your own compatible customer review CSV.

## Limitations

- Sentiment predictions may not always reflect the actual meaning or context of a review.
- Complaint detection uses keyword matching and is not a separately trained classification model.
- Gemini-generated insights depend on the quality and representativeness of the uploaded reviews.
- Model performance may vary across different datasets and product categories.

## Future Improvements

- Expand sentiment analysis to additional fashion and lifestyle datasets.
- Improve complaint detection using dedicated machine learning or NLP models.
- Explore transformer-based sentiment classification.
- Add more advanced brand and product-level analytics.

## Author

Developed as a Machine Learning and Generative AI portfolio project.roject.
