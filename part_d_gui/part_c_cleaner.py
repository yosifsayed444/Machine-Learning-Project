"""Self-contained Arabic text cleaner matching part_c_text/src/arabic_text_preprocessing.py."""

import re
from sklearn.base import BaseEstimator, TransformerMixin

HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+")
DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
TATWEEL = "\u0640"
NON_ARABIC_RE = re.compile(r"[^\u0621-\u064A\s]")


def normalize_arabic(text: str) -> str:
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    return text


def clean_arabic_text(text: str, stopwords_set: set[str] | None = None) -> str:
    text = str(text).lower()
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = DIACRITICS_RE.sub("", text)
    text = text.replace(TATWEEL, "")
    text = normalize_arabic(text)
    text = NON_ARABIC_RE.sub(" ", text)
    tokens = text.split()
    if stopwords_set:
        tokens = [w for w in tokens if len(w) > 1 and w not in stopwords_set]
    else:
        tokens = [w for w in tokens if len(w) > 1]
    return " ".join(tokens)


class ArabicTextCleaner(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer that stores normalized stopwords inside the pipeline."""

    def __init__(self, stopwords_set: set[str] | None = None):
        self.stopwords_set = stopwords_set or set()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_arabic_text(t, self.stopwords_set) for t in X]
