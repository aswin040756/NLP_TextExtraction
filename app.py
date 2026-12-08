from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from preprocess import clean_text

MODEL_PATH = Path("model/sentiment_model.joblib")

app = FastAPI(title="Simple Sentiment & Chatbot Tagging API")
model = None


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Incoming message or review text")


class TextClassificationResponse(BaseModel):
    text: str
    cleaned_text: str
    sentiment: str
    confidence: float
    chatbot_tag: str


def get_model():
    """Load the trained TF-IDF + Naive Bayes model once and cache it."""
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=500,
                detail="Model file not found. Run 'python train.py' first.",
            )
        model = joblib.load(MODEL_PATH)
    return model


def tag_chatbot_message(sentiment: str) -> str:
    """Map predicted sentiment to an incoming chatbot message tag."""
    return "complaint" if sentiment == "negative" else "positive_feedback"


@app.get("/")
def health_check() -> dict[str, str]:
    return {"status": "ok", "message": "Send POST /classify-text to classify text."}


@app.post("/classify-text", response_model=TextClassificationResponse)
def classify_text(payload: TextRequest) -> TextClassificationResponse:
    cleaned = clean_text(payload.text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text must contain alphanumeric characters.")

    clf = get_model()
    sentiment = str(clf.predict([cleaned])[0])
    probabilities = clf.predict_proba([cleaned])[0]
    confidence = round(float(max(probabilities)), 4)

    return TextClassificationResponse(
        text=payload.text,
        cleaned_text=cleaned,
        sentiment=sentiment,
        confidence=confidence,
        chatbot_tag=tag_chatbot_message(sentiment),
    )
