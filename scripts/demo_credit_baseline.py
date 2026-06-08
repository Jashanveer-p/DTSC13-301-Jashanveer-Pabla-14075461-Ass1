#!/usr/bin/env python3
"""Smoke test: load credit data and train a small ANN for a few epochs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from keras.layers import Dense, Dropout, Input
from keras.losses import BinaryCrossentropy
from keras.metrics import AUC, BinaryAccuracy
from keras.models import Sequential
from keras.optimizers import Adam

DATA = Path("data/credit_default.csv")
EPOCHS = 3


def main() -> None:
    df = pd.read_csv(DATA)
    work = df.drop(columns=["ID"])
    y = work["Y"].astype(int).values
    X_df = work.drop(columns=["Y"])

    bill_cols = [f"X{i}" for i in range(12, 18)]
    pay_cols = [f"X{i}" for i in range(18, 24)]
    pay_status = [f"X{i}" for i in range(6, 12)]
    limit_bal = X_df["X1"].astype(float)
    avg_bill = X_df[bill_cols].mean(axis=1)
    avg_pay = X_df[pay_cols].mean(axis=1)
    X_df = X_df.assign(
        utilisation_ratio=(avg_bill / limit_bal.replace(0, np.nan)).fillna(0.0),
        payment_ratio=(avg_pay / avg_bill.replace(0, np.nan)).fillna(0.0),
        late_months=(X_df[pay_status] > 0).sum(axis=1),
    )
    X = X_df.values.astype(np.float64)

    n = X.shape[0]
    idx = np.random.default_rng(75461).permutation(n)
    split = int(0.7 * n)
    X_train, y_train = X[idx[:split]], y[idx[:split]]
    X_val, y_val = X[idx[split : split + 500]], y[idx[split : split + 500]]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    model = Sequential([
        Input((X_train.shape[1],)),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=BinaryCrossentropy(),
        metrics=[BinaryAccuracy(), AUC(name="auc", curve="ROC")],
    )
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=256, validation_data=(X_val, y_val), verbose=1)
    loss, acc, auc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Smoke test OK — val loss={loss:.4f}, acc={acc:.4f}, auc={auc:.4f}")


if __name__ == "__main__":
    main()
