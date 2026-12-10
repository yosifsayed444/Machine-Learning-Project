"""Arabic text cleaning used by Part C (training notebook) and Part D (GUI)."""
import re
from pathlib import Path

# ---------- Regex patterns  ----------
HTML_RE = re.compile(r'<[^>]+>')                              # HTML
URL_RE = re.compile(r'(https?://\S+|www\.\S+)')               # URLs
EMAIL_RE = re.compile(r'\S+@\S+')                              # Email addresses
DIACRITICS_RE = re.compile(r'[\u0617-\u061A\u064B-\u0652\u0670]')  # Arabic diacritics
TATWEEL = '\u0640'                                             # Tatweel character
NON_ARABIC_RE = re.compile(r'[^\u0621-\u064A\s]')             # Characters that are neither Arabic letters nor whitespace


def normalize_arabic(text: str) -> str:
    """Normalize common variants of Arabic letters."""
    text = re.sub('[إأآٱ]', 'ا', text)   # إ, أ, آ, ٱ -> ا
    text = text.replace('ى', 'ي')        # Alef maksura -> Yeh
    text = text.replace('ة', 'ه')        # Teh marbuta -> Heh
    return text


def _load_stopwords() -> set:
    path = Path(__file__).with_name('arabic_stopwords.txt')
    words = path.read_text(encoding='utf-8').split()
    return {normalize_arabic(DIACRITICS_RE.sub('', w)) for w in words}


ARABIC_STOPWORDS = _load_stopwords()


def clean_text(text: str) -> str:
    """Clean a single Arabic text and return space-separated words."""
    text = str(text).lower()                 # lowercase
    text = HTML_RE.sub(' ', text)            # HTML tags
    text = URL_RE.sub(' ', text)             # URLs
    text = EMAIL_RE.sub(' ', text)           # Email addresses
    text = DIACRITICS_RE.sub('', text)       # Remove diacritics
    text = text.replace(TATWEEL, '')         # Remove tatweel
    text = normalize_arabic(text)            # Normalize Arabic letters
    text = NON_ARABIC_RE.sub(' ', text)      # Remove punctuation, digits, and non-Arabic letters
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 1 and t not in ARABIC_STOPWORDS]   # Filter out stop words and short tokens
    return ' '.join(tokens)


def clean_texts(texts):
    """Accept a list, Series, or array for use by the pipeline."""
    return [clean_text(t) for t in texts]
