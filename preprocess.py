"""
preprocess.py
-------------
Text cleaning and feature engineering for the Fake News Detection system.
Handles:
  - Raw text cleaning
  - Handcrafted feature extraction (caps ratio, sentiment, subjectivity)
  - Tokenization and sequence padding
"""

import re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from textblob import TextBlob
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download required NLTK data
nltk.download("stopwords", quiet=True)

# ─── Constants ────────────────────────────────────────────────────────────────
VOCAB_SIZE     = 10_000
MAX_SEQ_LEN    = 200
STOP_WORDS     = set(stopwords.words("english"))


# ─── Text Cleaning ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Remove non-alphabetic characters, convert to lowercase,
    and strip stopwords.
    """
    text = str(text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)   # keep only letters
    text = text.lower().strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)


# ─── Handcrafted Feature Engineering ─────────────────────────────────────────

def capitalization_ratio(raw_text: str) -> float:
    """Fraction of uppercase letters in the original (uncleaned) text."""
    raw_text = str(raw_text)
    total = len(raw_text)
    if total == 0:
        return 0.0
    upper = sum(1 for c in raw_text if c.isupper())
    return upper / total


def sentiment_features(text: str):
    """
    Return (polarity, subjectivity) via TextBlob.
    polarity    : -1.0 (very negative) to +1.0 (very positive)
    subjectivity: 0.0 (objective) to 1.0 (subjective)
    """
    blob = TextBlob(text)
    return blob.sentiment.polarity, blob.sentiment.subjectivity


def extract_handcrafted_features(df: pd.DataFrame,
                                  text_col: str = "text") -> np.ndarray:
    """
    Build a (N, 3) feature matrix with:
      col 0 – capitalization ratio
      col 1 – sentiment polarity
      col 2 – subjectivity score
    """
    features = []
    for raw in df[text_col]:
        cap   = capitalization_ratio(raw)
        pol, sub = sentiment_features(str(raw))
        features.append([cap, pol, sub])
    return np.array(features, dtype=np.float32)


# ─── Tokenization & Padding ───────────────────────────────────────────────────

def build_tokenizer(texts: list) -> Tokenizer:
    """Fit a Keras Tokenizer on the provided texts."""
    tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    return tok


def texts_to_padded_sequences(tokenizer: Tokenizer,
                               texts: list) -> np.ndarray:
    """Convert a list of cleaned texts to padded integer sequences."""
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=MAX_SEQ_LEN, padding="post",
                         truncating="post")


# ─── Full Pipeline ────────────────────────────────────────────────────────────

def preprocess_dataframe(df: pd.DataFrame,
                          text_col: str = "text",
                          label_col: str = "label",
                          tokenizer: Tokenizer = None):
    """
    Run the full preprocessing pipeline on a DataFrame.

    Returns
    -------
    X_seq      : padded sequences   shape (N, MAX_SEQ_LEN)
    X_feats    : handcrafted feats  shape (N, 3)
    y          : labels             shape (N,)
    tokenizer  : fitted Tokenizer (returned so train tokenizer can be reused)
    """
    # 1. Extract handcrafted features from raw text
    X_feats = extract_handcrafted_features(df, text_col)

    # 2. Clean text
    df["clean_text"] = df[text_col].apply(clean_text)

    # 3. Tokenize
    if tokenizer is None:
        tokenizer = build_tokenizer(df["clean_text"].tolist())

    X_seq = texts_to_padded_sequences(tokenizer, df["clean_text"].tolist())

    # 4. Labels
    y = df[label_col].values.astype(np.float32)

    return X_seq, X_feats, y, tokenizer


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample = pd.DataFrame({
        "text": [
            "Scientists Discover New Planet in Solar System with advanced telescope.",
            "WAKE UP!! The government is secretly injecting microchips in VACCINES!!!"
        ],
        "label": [1, 0]
    })

    X_seq, X_feats, y, tok = preprocess_dataframe(sample)

    print("Sequence shape  :", X_seq.shape)
    print("Features shape  :", X_feats.shape)
    print("Labels          :", y)
    print("Sample features :", X_feats)
