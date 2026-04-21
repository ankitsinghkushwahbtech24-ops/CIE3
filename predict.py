"""
predict.py
----------
Inference script — classify a custom news article as Fake or Real.

Usage:
    python src/predict.py --text "Your news article text here"
    python src/predict.py --file path/to/article.txt
"""

import os
import argparse
import pickle
import numpy as np
import tensorflow as tf
from textblob import TextBlob

# Local module
from preprocess import (clean_text, capitalization_ratio,
                         sentiment_features, texts_to_padded_sequences)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR     = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR  = os.path.join(ROOT_DIR, "results")
MODEL_PATH   = os.path.join(RESULTS_DIR, "model.keras")
TOK_PATH     = os.path.join(RESULTS_DIR, "tokenizer.pkl")


# ─── Load Artefacts ───────────────────────────────────────────────────────────

def load_model_and_tokenizer():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}.\n"
            "Run `python src/train.py` first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(TOK_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    return model, tokenizer


# ─── Feature Extraction for a Single Text ────────────────────────────────────

def featurise(raw_text: str, tokenizer) -> tuple:
    """
    Returns (X_seq, X_feat) ready for model.predict().
    """
    # Handcrafted features from raw text
    cap               = capitalization_ratio(raw_text)
    polarity, subj    = sentiment_features(raw_text)
    X_feat = np.array([[cap, polarity, subj]], dtype=np.float32)

    # Tokenised + padded sequence
    cleaned = clean_text(raw_text)
    X_seq   = texts_to_padded_sequences(tokenizer, [cleaned])

    return X_seq, X_feat


# ─── Predict ─────────────────────────────────────────────────────────────────

def predict(text: str) -> dict:
    """
    Classify a news article and return a result dictionary.
    """
    model, tokenizer = load_model_and_tokenizer()
    X_seq, X_feat    = featurise(text, tokenizer)

    prob  = float(model.predict([X_seq, X_feat], verbose=0)[0][0])
    label = "REAL" if prob >= 0.5 else "FAKE"

    return {
        "label":       label,
        "confidence":  prob if label == "REAL" else 1 - prob,
        "probability": prob,
    }


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict whether a news article is Fake or Real."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Raw news text as a string")
    group.add_argument("--file", type=str, help="Path to a .txt file")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            raw = f.read()
    else:
        raw = args.text

    result = predict(raw)

    print("\n" + "=" * 50)
    print(f"  Prediction  : {result['label']}")
    print(f"  Confidence  : {result['confidence'] * 100:.2f}%")
    print("=" * 50 + "\n")
