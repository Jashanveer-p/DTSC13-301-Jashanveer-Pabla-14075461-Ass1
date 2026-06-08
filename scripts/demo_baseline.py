#!/usr/bin/env python3
"""Quick smoke test: load data and train the baseline ANN for a few epochs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import keras
import numpy as np
import pandas as pd
from keras.layers import Dense, Dropout, Input
from keras.losses import BinaryCrossentropy
from keras.metrics import AUC, BinaryAccuracy
from keras.models import Sequential
from keras.optimizers import Adam

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "Term_Deposit_Campaign.csv"
EPOCHS = int(os.environ.get("DEMO_EPOCHS", "3"))


def ternary_split(inputs, targets, ratios, seed=123):
    rng = np.random.default_rng(seed)
    n = len(inputs)
    order = rng.permutation(n)
    inputs, targets = inputs[order], targets[order]
    n_train = int(ratios[0] * n)
    n_val = int(ratios[1] * n)
    train_x, train_y = inputs[:n_train], targets[:n_train]
    val_x, val_y = inputs[n_train : n_train + n_val], targets[n_train : n_train + n_val]
    test_x, test_y = inputs[n_train + n_val :], targets[n_train + n_val :]
    return (train_x, train_y), (val_x, val_y), (test_x, test_y)


def main() -> None:
    np.random.seed(301)
    keras.utils.set_random_seed(301)

    df = pd.read_csv(DATA_PATH)
    print("Dataset shape:", df.shape)

    df = df.drop(columns=["duration"])
    y = (df["y"] == "yes").astype(int).values
    x_df = df.drop(columns=["y"])
    x_encoded = pd.get_dummies(x_df, columns=x_df.select_dtypes(include="object").columns, drop_first=True)
    x = x_encoded.values.astype(np.float32)

    (x_train, y_train), (x_val, y_val), _ = ternary_split(x, y, ratios=[0.7, 0.2, 0.1], seed=301)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    model = Sequential(
        [
            Input(shape=(x_train.shape[1],)),
            Dense(128, activation="relu"),
            Dense(64, activation="relu"),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=BinaryCrossentropy(),
        metrics=[BinaryAccuracy(name="accuracy"), AUC(name="auc")],
    )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=256,
        verbose=1,
    )
    val_auc = max(history.history["val_auc"])
    print(f"Baseline smoke test complete. Best validation AUROC over {EPOCHS} epoch(s): {val_auc:.4f}")


if __name__ == "__main__":
    main()
