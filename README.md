# Simple NLP Text Classifier (TF-IDF + Naive Bayes + FastAPI)

A beginner-friendly sentiment classifier trained on the public Cornell Movie Review Polarity dataset (`rt-polarity.pos` and `rt-polarity.neg`) using TF-IDF and Multinomial Naive Bayes, served via FastAPI (`POST /classify-text`) to tag incoming chatbot messages (such as detecting complaints).

## Files
- `preprocess.py` – Basic text cleaning (lowercasing, punctuation removal, whitespace normalization)
- `train.py` – Loads the dataset, trains `TfidfVectorizer` + `MultinomialNB`, prints precision/recall, and saves `model/sentiment_model.joblib`
- `app.py` – FastAPI server exposing `POST /classify-text` to classify sentiment and assign a `chatbot_tag` (`complaint` or `positive_feedback`)

## Quick Start

1. Train the model and print the precision/recall report:
   ```bash
   python train.py
   ```

2. Start the FastAPI server:
   ```bash
   uvicorn app:app --reload
   ```

3. Test `POST /classify-text`:
   ```bash
   curl -X POST http://127.0.0.1:8000/classify-text \
     -H "Content-Type: application/json" \
     -d '{"text": "Your app crashed and my order is still missing!"}'
   ```
