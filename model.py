"""
model.py
--------
Defines the Hybrid CNN-BiLSTM with Multi-Head Attention architecture
for fake news detection.

Architecture:
  Text Input ──► Embedding ──► CNN + MaxPool ──► BiLSTM
                ──► Multi-Head Attention + Residual + LayerNorm
                ──► GlobalAvgPool ──┐
  Feature Input ──► Dense ──────────┤
                                    ▼
                               Concatenate ──► Dropout ──► Sigmoid
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, Input

# ─── Hyperparameters ──────────────────────────────────────────────────────────
VOCAB_SIZE       = 10_000
MAX_SEQ_LEN      = 200
EMBED_DIM        = 64
CNN_FILTERS      = 64
KERNEL_SIZE      = 5
LSTM_UNITS       = 64
NUM_HEADS        = 4          # multi-head attention heads
KEY_DIM          = 32         # key dimension per attention head
HANDCRAFTED_DIM  = 3          # caps ratio, sentiment polarity, subjectivity
DROPOUT_RATE     = 0.3


# ─── Custom Attention Block ───────────────────────────────────────────────────

def attention_block(x, num_heads: int = NUM_HEADS, key_dim: int = KEY_DIM):
    """
    Multi-Head Self-Attention with residual connection and layer normalization.
    """
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim
    )(x, x)
    x = layers.Add()([x, attn_out])          # residual connection
    x = layers.LayerNormalization()(x)       # layer normalization
    return x


# ─── Model Builder ────────────────────────────────────────────────────────────

def build_model(vocab_size:      int = VOCAB_SIZE,
                max_seq_len:     int = MAX_SEQ_LEN,
                embed_dim:       int = EMBED_DIM,
                cnn_filters:     int = CNN_FILTERS,
                kernel_size:     int = KERNEL_SIZE,
                lstm_units:      int = LSTM_UNITS,
                num_heads:       int = NUM_HEADS,
                key_dim:         int = KEY_DIM,
                handcrafted_dim: int = HANDCRAFTED_DIM,
                dropout_rate:    float = DROPOUT_RATE) -> Model:
    """
    Build and return the compiled Hybrid CNN-BiLSTM-Attention model.

    Parameters
    ----------
    vocab_size       : size of the tokenizer vocabulary
    max_seq_len      : fixed input sequence length (padding)
    embed_dim        : word embedding dimension
    cnn_filters      : number of convolutional filters
    kernel_size      : CNN kernel size
    lstm_units       : BiLSTM units (per direction)
    num_heads        : attention heads
    key_dim          : key dimension per head
    handcrafted_dim  : number of handcrafted features
    dropout_rate     : dropout probability

    Returns
    -------
    model : compiled tf.keras.Model
    """

    # ── Stream 1: Deep Learning (Text) ──────────────────────────────────────
    text_input = Input(shape=(max_seq_len,), name="text_input")

    x = layers.Embedding(input_dim=vocab_size,
                         output_dim=embed_dim,
                         input_length=max_seq_len,
                         name="embedding")(text_input)

    # CNN: extract local n-gram patterns
    x = layers.Conv1D(filters=cnn_filters,
                      kernel_size=kernel_size,
                      activation="relu",
                      padding="same",
                      name="cnn")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool")(x)

    # BiLSTM: capture bidirectional contextual dependencies
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True),
        name="bilstm"
    )(x)

    # Multi-Head Attention with residual + layer norm
    x = attention_block(x, num_heads=num_heads, key_dim=key_dim)

    # Global Average Pooling → fixed-length vector
    text_features = layers.GlobalAveragePooling1D(name="gap")(x)

    # ── Stream 2: Handcrafted Features ───────────────────────────────────────
    feat_input   = Input(shape=(handcrafted_dim,), name="feat_input")
    feat_dense   = layers.Dense(16, activation="relu",
                                 name="feat_dense")(feat_input)

    # ── Feature Fusion ───────────────────────────────────────────────────────
    merged = layers.Concatenate(name="fusion")([text_features, feat_dense])
    merged = layers.Dropout(dropout_rate, name="dropout")(merged)

    # ── Output: Sigmoid for binary classification ─────────────────────────
    output = layers.Dense(1, activation="sigmoid", name="output")(merged)

    # ── Compile ──────────────────────────────────────────────────────────────
    model = Model(inputs=[text_input, feat_input], outputs=output,
                  name="CNN_BiLSTM_Attention")

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = build_model()
    model.summary()
