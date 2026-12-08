from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import clean_text

DATA_DIR = Path("data")
MODEL_PATH = Path("model/sentiment_model.joblib")


def load_movie_reviews(data_dir: Path) -> tuple[list[str], list[str]]:
    """Load positive and negative movie reviews from the public Cornell dataset."""
    pos_lines = (data_dir / "rt-polarity.pos").read_text(encoding="latin-1").splitlines()
    neg_lines = (data_dir / "rt-polarity.neg").read_text(encoding="latin-1").splitlines()

    texts = [clean_text(line) for line in pos_lines + neg_lines]
    labels = ["positive"] * len(pos_lines) + ["negative"] * len(neg_lines)
    return texts, labels


def main() -> None:
    texts, labels = load_movie_reviews(DATA_DIR)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # Pipeline: Tokenisation + Stop-word removal + TF-IDF -> Naive Bayes
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english")),
            ("clf", MultinomialNB()),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print("Precision / Recall Report:")
    print(classification_report(y_test, y_pred, digits=4))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
