# =============================================================================
# Author  : Yohan Cha
# License : MIT License — free to use, modify, and distribute with credit.
#           See LICENSE file in the repository root for full terms.
# =============================================================================
"""
ann_train.py
============
Artificial Neural Network (ANN) surrogate model for PEMFC performance prediction.

Predicts cell voltage [mV] from four geometric/operating design variables
using a fully-connected deep network trained on CFD simulation data augmented
with SMOTE (Synthetic Minority Oversampling Technique).

Network architecture
--------------------
  Input  : 4 features  (x1: GDL thickness, x2: channel height,
                         x3: channel length, x4: land width ratio)
  Hidden : 6 × Dense(20, ReLU) + BatchNormalization + Dropout(0.3)
  Output : 1 (cell voltage [mV])

Training details
----------------
  - Loss     : Mean Absolute Error (MAE)
  - Optimizer: Adam with exponential learning rate decay
  - Epochs   : up to 1000 with early stopping (patience=100)
  - Data split: 80 % train / 20 % test (after SMOTE augmentation)

Usage
-----
    # Train a new model
    python ann_train.py --mode train --data smote_data.xlsx

    # Predict from a saved model
    python ann_train.py --mode predict --model best_model.keras \
        --input "0.2,1.0,1.2,0.6"
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

EPOCHS              = 1000
INITIAL_LR          = 0.01
PATIENCE            = 100
DROPOUT_RATE        = 0.3
TRAIN_SPLIT         = 0.8
BATCH_SIZE          = 64
MODEL_SAVE_PATH     = "best_model.keras"


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

def build_model(input_dim: int = 4) -> tf.keras.Model:
    """
    Build a fully-connected ANN with batch normalization and dropout.

    Architecture inspired by:
      Leshno, M. et al. (1993). Multilayer feedforward networks with a
      nonpolynomial activation function can approximate any function.
      Neural Networks, 6(6), 861-867.
    """
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=INITIAL_LR,
        decay_steps=100,
        decay_rate=0.96,
        staircase=True
    )

    model = Sequential([
        Dense(20, input_shape=(input_dim,), activation="relu"),
        BatchNormalization(),
        Dense(20, activation="relu"),
        BatchNormalization(),
        Dense(20, activation="relu"),
        Dropout(DROPOUT_RATE),
        BatchNormalization(),
        Dense(20, activation="relu"),
        BatchNormalization(),
        Dense(20, activation="relu"),
        BatchNormalization(),
        Dense(20, activation="relu"),
        BatchNormalization(),
        Dense(1)
    ])

    model.compile(
        loss="mean_absolute_error",
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    )
    return model


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(data_path: str):
    """
    Load and split the SMOTE-augmented dataset.
    Expected Excel columns: [x1, x2, x3, x4, voltage_mV]
    """
    df = pd.read_excel(data_path).sample(frac=1, random_state=42).reset_index(drop=True)
    n_train = int(len(df) * TRAIN_SPLIT)

    X_train = df.values[:n_train, :4].astype(np.float32)
    y_train = df.values[:n_train, 4].astype(np.float32)
    X_test  = df.values[n_train:, :4].astype(np.float32)
    y_test  = df.values[n_train:, 4].astype(np.float32)

    print(f"Data loaded: {len(df)} total samples  "
          f"| train={len(X_train)}, test={len(X_test)}")
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(data_path: str, model_path: str = MODEL_SAVE_PATH) -> None:
    """Train the ANN and save the best model."""
    X_train, y_train, X_test, y_test = load_data(data_path)

    model = build_model(input_dim=X_train.shape[1])
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    plot_loss(history)

    # Final evaluation
    mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest MAE: {mae:.3f} mV")


def plot_loss(history) -> None:
    """Plot training and validation loss curves."""
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"],     label="Train MAE", color="steelblue")
    plt.plot(history.history["val_loss"], label="Val MAE",   color="tomato")
    plt.xlabel("Epoch"); plt.ylabel("MAE [mV]")
    plt.title("ANN Training History — PEMFC Voltage Prediction")
    plt.legend(); plt.grid(True, alpha=0.4); plt.tight_layout()
    plt.savefig("training_loss.png", dpi=150)
    plt.show()
    print("Loss curve saved to training_loss.png")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict(model_path: str, x_input: list) -> float:
    """Load a saved model and predict cell voltage for one design point."""
    model = tf.keras.models.load_model(model_path)
    x = np.array(x_input, dtype=np.float32).reshape(1, -1)
    voltage = model.predict(x, verbose=0)[0, 0]
    print(f"Predicted voltage: {voltage:.2f} mV")
    return voltage


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PEMFC ANN surrogate model")
    parser.add_argument("--mode",  choices=["train", "predict"], default="train")
    parser.add_argument("--data",  default="smote_data.xlsx",
                        help="Excel file with training data (train mode)")
    parser.add_argument("--model", default=MODEL_SAVE_PATH,
                        help="Path to saved model (.keras)")
    parser.add_argument("--input", default=None,
                        help='Comma-separated design point, e.g. "0.2,1.0,1.2,0.6"')
    args = parser.parse_args()

    if args.mode == "train":
        train(args.data, args.model)
    elif args.mode == "predict":
        if args.input is None:
            raise ValueError("Provide --input for predict mode.")
        x = [float(v) for v in args.input.split(",")]
        predict(args.model, x)
