import re
import string


def clean_text(text: str) -> str:
    """Clean raw text by lowercasing, removing punctuation, and normalizing spaces."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text
