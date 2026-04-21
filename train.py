"""
train.py
--------
Training script for the Hybrid CNN-BiLSTM-Attention fake news detector.

Usage:
    python src/train.py                         # uses full dataset
    python src/train.py --data data/sample_data.csv  # uses sample data
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report,
                              confusion_matrix, accuracy_score)

# Local modules
from preprocess import preprocess_dataframe
from model import build_model

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR     = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR     = os.path.join(ROOT_DIR, "data")
RESULTS_DIR  = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Training Config ──────────────────────────────────────────────────────────
EPOCHS        = 5
BATCH_SIZE    = 64
VAL_SPLIT     = 0.10
TEST_SIZE     = 0.20
RANDOM_SEED   = 42


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_dataset(data_path: str) -> pd.DataFrame:
    """
    Accepts either:
      - A single CSV with a 'label' column
      - A directory containing True.csv and Fake.csv (Kaggle format)
    """
    if os.path.isfile(data_path):
        df = pd.read_csv(data_path)
        print(f"Loaded {len(df)} rows from {data_path}")
    else:
        # Kaggle format: two separate files
        true_path = os.path.join(data_path, "True.csv")
        fake_path = os.path.join(data_path, "Fake.csv")
        true_df = pd.read_csv(true_path)
        fake_df = pd.read_csv(fake_path)
        true_df["label"] = 1
        fake_df["label"] = 0
        df = pd.concat([true_df, fake_df], ignore_index=True)
        df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"Loaded {len(df)} rows (True: {len(true_df)}, Fake: {len(fake_df)})")

    return df


# ─── Plotting Helpers ─────────────────────────────────────────────────────────

def plot_training_curves(history):
    """Save accuracy and loss curves to results/."""
    epochs = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["accuracy"],    label="Train")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation")
    plt.title("Training Accuracy vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "accuracy_curve.png"), dpi=150)
    plt.close()

    # Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["loss"],    label="Train")
    plt.plot(epochs, history.history["val_loss"], label="Validation")
    plt.title("Training Loss vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "loss_curve.png"), dpi=150)
    plt.close()

    print("Saved accuracy_curve.png and loss_curve.png")


def plot_confusion_matrix(y_true, y_pred):
    """Save confusion matrix heatmap to results/."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fake", "Real"],
                yticklabels=["Fake", "Real"])
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    print("Saved confusion_matrix.png")


# ─── Main Training Loop ───────────────────────────────────────────────────────

def train(data_path: str):
    # 1. Load data
    df = load_dataset(data_path)

    # 2. Train / test split
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=df["label"]
    )
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    # 3. Preprocess
    print("Preprocessing training data…")
    X_seq_train, X_feat_train, y_train, tokenizer = preprocess_dataframe(train_df)

    print("Preprocessing test data…")
    X_seq_test, X_feat_test, y_test, _ = preprocess_dataframe(
        test_df, tokenizer=tokenizer
    )

    # 4. Build model
    model = build_model()
    model.summary()

    # 5. Train
    print(f"\nTraining for {EPOCHS} epochs…")
    history = model.fit(
        [X_seq_train, X_feat_train], y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        verbose=1
    )

    # 6. Evaluate
    print("\nEvaluating on test set…")
    y_prob = model.predict([X_seq_test, X_feat_test]).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%")

    report = classification_report(y_test, y_pred,
                                    target_names=["Fake", "Real"])
    print(report)

    # 7. Save results
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)
    print(f"Saved classification_report.txt")

    plot_training_curves(history)
    plot_confusion_matrix(y_test, y_pred)

    # 8. Save model and tokenizer
    model.save(os.path.join(RESULTS_DIR, "model.keras"))
    with open(os.path.join(RESULTS_DIR, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    print("Saved model.keras and tokenizer.pkl")


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the fake news detector.")
    parser.add_argument(
        "--data",
        default=os.path.join(DATA_DIR, "sample_data.csv"),
        help="Path to CSV file or directory containing True.csv & Fake.csv"
    )
    args = parser.parse_args()
    train(args.data)
