# Brand Sentiment Intelligence Dashboard

A beginner-friendly machine learning project that reads customer reviews of fashion, lifestyle, and e-commerce brands and labels each review as **Positive**, **Neutral**, or **Negative**.

This repository is being built in stages so each part can be understood and tested on its own.

| Stage | What it does | Status |
| --- | --- | --- |
| 1. Preprocessing | Load reviews, clean rows, create sentiment labels, clean text | Ready to run |
| 2. Model training | TF-IDF + Logistic Regression, evaluation, save with Joblib | Next |
| 3. Streamlit dashboard | Upload a CSV, charts, filters, download a report | Later |
| 4. Generative AI | Summarise only what the uploaded reviews actually say | Later |

## What is in this folder

```
myapp/
├── dataset/
│   ├── sample_reviews.csv      # small practice dataset (already included)
│   └── cleaned_reviews.csv     # created when you run preprocess.py
├── models/                     # the trained model will be saved here in Stage 2
├── screenshots/                # dashboard screenshots for your resume / GitHub
├── preprocess.py               # Stage 1: cleaning
├── requirements.txt            # Python libraries this project needs
└── README.md
```

`train_model.py` and `app.py` are added in the next stages. They are not here yet, on purpose, so you can test cleaning before any model exists.

## What the sample file contains

`dataset/sample_reviews.csv` is a small made-up set of fashion and shopping reviews. It is only for learning the pipeline. It is **not** a real customer dataset, and it is too small to quote as a real accuracy score later.

It includes a few bad rows on purpose, so you can see the cleaner working:

- one exact duplicate of the Zara denim jacket review
- one Nike row with an empty review
- one Adidas review that is only filler words (`It is a the`)
- one Zara row with a missing rating
- one Myntra row whose rating is the word `five` instead of a number

## Column names

Every CSV this project reads must have these columns:

| Column | Meaning | Example |
| --- | --- | --- |
| `brand` | Fashion, lifestyle, or shopping brand | `Zara` |
| `review` | The customer's words | `The shirt shrank after one wash` |
| `rating` | Stars from 1 to 5 | `2` |

Sentiment is **not** stored in the CSV. The code creates it from the rating:

- 1–2 → Negative
- 3 → Neutral
- 4–5 → Positive

## Where to put a larger dataset later

Keep every CSV inside the `dataset/` folder.

1. Download a public review dataset (for example from Kaggle).
2. Save the file as `dataset/your_file_name.csv`.
3. Make sure the columns are named `brand`, `review`, and `rating`.

Many public files use different column names. You can rename them in Excel or pandas before training. Example: a file with `Review Text` and `Rating` needs those renamed to `review` and `rating`. If the file has no brand column, add one (the shop or brand the reviews belong to).

Do not put API keys in this folder. Generative AI keys will be stored in an environment variable or Streamlit secrets in Stage 4, never inside the code.

## How to run Stage 1

You need Python 3.10 or newer. On this PC, `python` was not installed yet (Windows only has the Store shortcut). Install Python from [python.org](https://www.python.org/downloads/windows/) and tick **Add python.exe to PATH**.

Open a terminal in this project folder (`C:\Users\siddh\Desktop\myapp`) and run:

```powershell
python -m pip install -r requirements.txt
python preprocess.py
```

You should see a cleaning report, sentiment counts, five before/after examples, and a new file: `dataset/cleaned_reviews.csv`.

## How to explain this stage in an interview

> "Before training, I clean the reviews in one shared function. I drop duplicates, empty text, and invalid ratings. I map 1–2 stars to negative, 3 to neutral, and 4–5 to positive. I lowercase the text and remove punctuation and stopwords. I do not fit TF-IDF on the full dataset, because that would leak test reviews into the vocabulary. The vectorizer is fitted only on the training split in the training script, and prediction uses that same saved vectorizer."

## What comes next

After you run `python preprocess.py` and the report looks right, the next file is `train_model.py`: split the cleaned reviews, convert text with TF-IDF, train Logistic Regression, print real evaluation scores, and save the model with Joblib.
