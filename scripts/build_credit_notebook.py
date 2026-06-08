#!/usr/bin/env python3
"""Build the personalized credit-default ANN notebook (class tutorial + HD tweaks)."""

from __future__ import annotations

import json
from pathlib import Path

OUTPUT = Path("/workspace/DTSC13-301 Jashanveer Pabla 14075461 Credit Default.ipynb")
CLASS_BASE = Path("/workspace/class_tutorial_credit_default.ipynb")


def src(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines or ["\n"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src(text),
    }


def build_cells() -> list[dict]:
    return [
        code(
            """import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy
from keras.metrics import BinaryAccuracy, AUC
from keras import regularizers
from keras.callbacks import EarlyStopping, ModelCheckpoint

# --- my run settings (reproducible but tied to my student number) ---
STUDENT_ID = "14075461"
RANDOM_SEED = int(STUDENT_ID[-5:])
SPLIT_RATIOS = (0.70, 0.20, 0.10)
BATCH_SIZE = 256
EPOCHS = 40

np.random.seed(RANDOM_SEED)
keras.utils.set_random_seed(RANDOM_SEED)

COLOUR_NO = "#1a3a5c"
COLOUR_YES = "#d4a017"

print("Keras version:", keras.__version__)
print("Random seed:", RANDOM_SEED)"""
        ),
        md(
            """# DTSC301 — Default of Credit Card Clients (Jashanveer Pabla, 14075461)

## Problem
A bank needs to predict whether a cardholder will **default next month** using billing and
repayment history. I build an ANN and compare regularisation strategies from our class tutorial
(baseline, L1, L2, dropout).

**Why AUROC?** Only ~22% of clients default. Accuracy is misleading when the model predicts
"no default" for everyone, so I track AUROC through every experiment."""
        ),
        code(
            """# GPU check (lecture snippet — harmless on CPU-only machines)
gpus = keras.config.list_physical_devices("GPU")
print("GPUs available:", gpus if gpus else "none (CPU training)")"""
        ),
        code(
            """# Load data — UCI id=350 online OR cached CSV in ./data/
REPO_DATA = Path.cwd() / "data" / "credit_default.csv"

if REPO_DATA.exists():
    df = pd.read_csv(REPO_DATA)
    print("Loaded local copy:", REPO_DATA)
else:
    from ucimlrepo import fetch_ucirepo

    credit = fetch_ucirepo(id=350)
    df = credit.data.original.copy()
    REPO_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPO_DATA, index=False)
    print("Fetched from UCI and cached to:", REPO_DATA)

print("Shape:", df.shape)
df.head()"""
        ),
        md(
            """## Exploratory analysis

The target `Y` is imbalanced (~78% no default, ~22% default). I check that before training
so I know why accuracy alone is not enough."""
        ),
        code(
            """counts = df["Y"].value_counts().sort_index()
props = df["Y"].value_counts(normalize=True).sort_index()

print(counts.rename({0: "No default", 1: "Default"}))
print(props.round(4))

fig, ax = plt.subplots(figsize=(5, 4))
labels = ["No default", "Default"]
ax.bar(labels, counts.values, color=[COLOUR_NO, COLOUR_YES])
ax.set_title("Target balance (Y)")
ax.set_ylabel("Clients")
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{props.values[i]*100:.1f}%", ha="center", va="bottom")
plt.tight_layout()
plt.show()"""
        ),
        code(
            """# Extra EDA: default rate by education band (X3)
# UCI codes: 1=grad school, 2=university, 3=high school, 4=others
edu_labels = {1: "Grad", 2: "University", 3: "High school", 4: "Other"}
edu_rate = df.groupby("X3")["Y"].mean().rename(index=edu_labels)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(edu_rate.index.astype(str), edu_rate.values * 100, color=COLOUR_YES)
ax.set_title("Default rate by education level")
ax.set_ylabel("Default rate (%)")
plt.tight_layout()
plt.show()

print("Highest default band:", edu_rate.idxmax(), f"({edu_rate.max()*100:.1f}%)")"""
        ),
        md(
            """## Preprocessing

- Drop `ID` (not predictive).
- Keep repayment status columns `X6`–`X11` (PAY_0 … PAY_6) — they are **past** behaviour, not leakage.
- Engineer two ratios the raw columns hide: utilisation and payment intensity."""
        ),
        code(
            """work = df.drop(columns=["ID"]).copy()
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
print("Feature matrix:", X.shape)
print("Positive rate:", y.mean())"""
        ),
        code(
            """def three_way_split(features, labels, train_pct, val_pct, test_pct, seed=RANDOM_SEED):
    \"\"\"Train / validation / test split with shuffled row indices.\"\"\"
    assert abs(train_pct + val_pct + test_pct - 1.0) < 1e-9
    n = features.shape[0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)

    n_train = int(train_pct * n)
    n_val = int(val_pct * n)

    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val :]

    return (
        (features[train_idx], labels[train_idx]),
        (features[val_idx], labels[val_idx]),
        (features[test_idx], labels[test_idx]),
    )"""
        ),
        md(
            """## Data splitting

70% train / 20% validation / 10% test with seed tied to my student ID. Validation is only for
comparing models; the test set is touched once at the end."""
        ),
        code(
            """train_pct, val_pct, test_pct = SPLIT_RATIOS
(X_train, y_train), (X_val, y_val), (X_test, y_test) = three_way_split(
    X, y, train_pct, val_pct, test_pct, seed=RANDOM_SEED
)

print("Train:", X_train.shape, " Val:", X_val.shape, " Test:", X_test.shape)
print(
    "Default rate — train: {:.3f}, val: {:.3f}, test: {:.3f}".format(
        y_train.mean(), y_val.mean(), y_test.mean()
    )
)"""
        ),
        code(
            """train_mean = X_train.mean(axis=0)
train_std = X_train.std(axis=0)
train_std[train_std == 0] = 1.0

X_train = (X_train - train_mean) / train_std
X_val = (X_val - train_mean) / train_std
X_test = (X_test - train_mean) / train_std

n_features = X_train.shape[1]
print("Input features:", n_features)"""
        ),
        code(
            """def plot_training(history, title=""):
    h = history.history
    ep = range(1, len(h["loss"]) + 1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))

    axs[0].plot(ep, h["loss"], "o-", color=COLOUR_NO, label="Train loss", markersize=3)
    axs[0].plot(ep, h["val_loss"], "-", color=COLOUR_YES, label="Val loss")
    axs[0].set_title("Loss")
    axs[0].set_xlabel("Epoch")
    axs[0].legend()

    axs[1].plot(ep, h["auc"], "o-", color=COLOUR_NO, label="Train AUROC", markersize=3)
    axs[1].plot(ep, h["val_auc"], "-", color=COLOUR_YES, label="Val AUROC")
    axs[1].set_title("AUROC")
    axs[1].set_xlabel("Epoch")
    axs[1].legend()

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def best_val_auc(history):
    vals = history.history["val_auc"]
    return max(vals), int(np.argmax(vals)) + 1"""
        ),
        md(
            """## Model 1 — Baseline (no regularisation)

Large 128→128 network on purpose so I can **see** overfitting in the loss/AUROC curves."""
        ),
        code(
            """keras.backend.clear_session()

baseline = Sequential([
    Input((n_features,)),
    Dense(128, activation="relu"),
    Dense(128, activation="relu"),
    Dense(1, activation="sigmoid"),
])

baseline.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=BinaryCrossentropy(),
    metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
)

hist_baseline = baseline.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    verbose=0,
)

plot_training(hist_baseline, "Baseline")
best_auc, best_epoch = best_val_auc(hist_baseline)
print(f"Best val AUROC: {best_auc:.4f} (epoch {best_epoch})")"""
        ),
        md(
            """## Model 2 — L1 regularisation (λ = 0.001)

L1 pushes small weights to zero — useful if many PAY/BILL columns are redundant."""
        ),
        code(
            """keras.backend.clear_session()

model_l1 = Sequential([
    Input((n_features,)),
    Dense(128, activation="relu", kernel_regularizer=regularizers.l1(0.001)),
    Dense(128, activation="relu", kernel_regularizer=regularizers.l1(0.001)),
    Dense(1, activation="sigmoid"),
])

model_l1.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=BinaryCrossentropy(),
    metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
)

hist_l1 = model_l1.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    verbose=0,
)

plot_training(hist_l1, "L1 (lambda=0.001)")
best_auc, best_epoch = best_val_auc(hist_l1)
print(f"Best val AUROC: {best_auc:.4f} (epoch {best_epoch})")"""
        ),
        md(
            """## Model 3 — L2 regularisation (λ = 0.001)

Same architecture as baseline but penalises large weights smoothly (class tutorial default)."""
        ),
        code(
            """keras.backend.clear_session()

model_l2 = Sequential([
    Input((n_features,)),
    Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
    Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
    Dense(1, activation="sigmoid"),
])

model_l2.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=BinaryCrossentropy(),
    metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
)

hist_l2 = model_l2.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    verbose=0,
)

plot_training(hist_l2, "L2 (lambda=0.001)")
best_auc, best_epoch = best_val_auc(hist_l2)
print(f"Best val AUROC: {best_auc:.4f} (epoch {best_epoch})")"""
        ),
        md(
            """## Model 4 — Dropout (p = 0.5)

Dropout randomly disables half the nodes each step — strong regularisation when L2 is not enough."""
        ),
        code(
            """keras.backend.clear_session()

model_dropout = Sequential([
    Input((n_features,)),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid"),
])

model_dropout.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=BinaryCrossentropy(),
    metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
)

hist_dropout = model_dropout.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    verbose=0,
)

plot_training(hist_dropout, "Dropout p=0.5")
best_auc, best_epoch = best_val_auc(hist_dropout)
print(f"Best val AUROC: {best_auc:.4f} (epoch {best_epoch})")"""
        ),
        md(
            """## Model 5 — Smaller network + lighter dropout (64→32, p=0.3)

After the class experiments I shrink capacity and use dropout 0.3 — often the sweet spot on tabular data."""
        ),
        code(
            """keras.backend.clear_session()

model_small = Sequential([
    Input((n_features,)),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])

model_small.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=BinaryCrossentropy(),
    metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
)

hist_small = model_small.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    verbose=0,
)

plot_training(hist_small, "Smaller net + dropout 0.3")
best_auc, best_epoch = best_val_auc(hist_small)
print(f"Best val AUROC: {best_auc:.4f} (epoch {best_epoch})")"""
        ),
        md(
            """## Callbacks (class extension)

`EarlyStopping` restores the best validation AUROC weights. `ModelCheckpoint` saves them to disk
so I can reload without retraining."""
        ),
        code(
            """keras.backend.clear_session()

callbacks_dir = Path("output/checkpoints")
callbacks_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = callbacks_dir / f"credit_best_{STUDENT_ID}.keras"

cb_model = Sequential([
    Input((n_features,)),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])

cb_model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=BinaryCrossentropy(),
    metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
)

cbs = [
    EarlyStopping(monitor="val_auc", mode="max", patience=8, restore_best_weights=True),
    ModelCheckpoint(filepath=str(ckpt_path), monitor="val_auc", mode="max", save_best_only=True),
]

hist_cb = cb_model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    callbacks=cbs,
    verbose=0,
)

plot_training(hist_cb, "Callbacks (early stop + checkpoint)")
best_auc, best_epoch = best_val_auc(hist_cb)
print(f"Best val AUROC: {best_auc:.4f} (epoch {best_epoch})")
print("Checkpoint:", ckpt_path, "exists:", ckpt_path.exists())"""
        ),
        md(
            """## Final model (train + validation)

I merge train and validation, recompute scaling on the combined set, and train the chosen
architecture for a fixed number of epochs (from where val AUROC peaked above)."""
        ),
        code(
            """(X_train, y_train), (X_val, y_val), (X_test, y_test) = three_way_split(
    X, y, train_pct, val_pct, test_pct, seed=RANDOM_SEED
)

X_tv = np.concatenate([X_train, X_val], axis=0)
y_tv = np.concatenate([y_train, y_val])

tv_mean = X_tv.mean(axis=0)
tv_std = X_tv.std(axis=0)
tv_std[tv_std == 0] = 1.0

X_tv = (X_tv - tv_mean) / tv_std
X_test_scaled = (X_test - tv_mean) / tv_std

print("Train+Val:", X_tv.shape, " Test:", X_test_scaled.shape)"""
        ),
        code(
            """keras.backend.clear_session()

FINAL_EPOCHS = 35

final_model = Sequential([
    Input((n_features,)),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])

final_model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=BinaryCrossentropy(),
    metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
)

final_model.fit(X_tv, y_tv, epochs=FINAL_EPOCHS, batch_size=BATCH_SIZE, verbose=0)
print("Final model trained.")
final_model.summary()"""
        ),
        md(
            """## Test evaluation (once)

Probabilities at threshold 0.5 for the confusion matrix; the table below shows other operating points."""
        ),
        code(
            """test_probs = final_model.predict(X_test_scaled, verbose=0).reshape(-1)

THRESHOLD = 0.5
tp = int(np.sum((test_probs >= THRESHOLD) & (y_test == 1)))
fp = int(np.sum((test_probs >= THRESHOLD) & (y_test == 0)))
tn = int(np.sum((test_probs < THRESHOLD) & (y_test == 0)))
fn = int(np.sum((test_probs < THRESHOLD) & (y_test == 1)))

print(f"True Positives : {tp}")
print(f"False Positives: {fp}")
print(f"True Negatives : {tn}")
print(f"False Negatives: {fn}")"""
        ),
        code(
            """accuracy = (tp + tn) / (tp + fp + tn + fn)
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
specificity = tn / (tn + fp) if (tn + fp) else 0.0
npv = tn / (tn + fn) if (tn + fn) else 0.0
auroc = float(AUC()(y_test, test_probs).numpy())

print(f"Accuracy             : {accuracy:.4f}")
print(f"Precision            : {precision:.4f}")
print(f"Recall               : {recall:.4f}")
print(f"Specificity          : {specificity:.4f}")
print(f"Negative Pred. Value : {npv:.4f}")
print(f"AUROC                : {auroc:.4f}")

naive_acc = max(y_test.mean(), 1 - y_test.mean())
print(f"Naive majority acc   : {naive_acc:.4f}")"""
        ),
        code(
            """cm = np.array([[tn, fp], [fn, tp]])
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred No", "Pred Default"])
ax.set_yticklabels(["Actual No", "Actual Default"])
for r in range(2):
    for c in range(2):
        ax.text(
            c,
            r,
            cm[r, c],
            ha="center",
            va="center",
            color="white" if cm[r, c] > cm.max() / 2 else "black",
            fontsize=14,
        )
ax.set_title(f"Confusion matrix (threshold={THRESHOLD})")
plt.tight_layout()
plt.show()"""
        ),
        code(
            """print(f"{'Threshold':>9} | {'Recall':>7} | {'Precision':>9} | {'Flagged':>9}")
print("-" * 44)
for t in [0.5, 0.4, 0.3, 0.2, 0.15, 0.1]:
    p_tp = np.sum((test_probs >= t) & (y_test == 1))
    p_fp = np.sum((test_probs >= t) & (y_test == 0))
    p_fn = np.sum((test_probs >= t) & (y_test == 1))
    rec_t = p_tp / (p_tp + p_fn) if (p_tp + p_fn) else 0
    prec_t = p_tp / (p_tp + p_fp) if (p_tp + p_fp) else 0
    flagged = int(p_tp + p_fp)
    print(f"{t:>9.2f} | {rec_t:>7.3f} | {prec_t:>9.3f} | {flagged:>9}")"""
        ),
        md(
            """## Use cases (from class discussion)

| Scenario | Goal | Threshold stance |
|----------|------|------------------|
| **Loan approval (origination)** | Avoid approving high-risk applicants | Higher threshold → fewer false approvals, more false rejections |
| **Early warning system** | Flag existing customers before default | Lower threshold → catch more defaults, more false alarms |

For early warning I would pick ~0.2–0.3 from the table above; for strict origination I would lean toward 0.5+."""
        ),
        md(
            """## Optional: automated tuning (keras-tuner)

The tutorial briefly uses `keras_tuner` to search layer sizes and dropout. I kept manual experiments
above so each plot is explainable in the report; uncomment below for a quick search if needed."""
        ),
        code(
            """# Uncomment to run hyperparameter search (adds several minutes)
# import keras_tuner as kt
#
# def build_tuner_model(hp):
#     model = Sequential([
#         Input((n_features,)),
#         Dense(hp.Int("units_1", 32, 128, step=32), activation="relu"),
#         Dropout(hp.Float("dropout_1", 0.1, 0.5, step=0.1)),
#         Dense(hp.Int("units_2", 16, 64, step=16), activation="relu"),
#         Dropout(hp.Float("dropout_2", 0.1, 0.5, step=0.1)),
#         Dense(1, activation="sigmoid"),
#     ])
#     model.compile(
#         optimizer=Adam(learning_rate=hp.Choice("lr", [1e-2, 1e-3, 3e-4])),
#         loss=BinaryCrossentropy(),
#         metrics=[AUC(name="auc", curve="ROC")],
#     )
#     return model
#
# tuner = kt.RandomSearch(
#     build_tuner_model,
#     objective=kt.Objective("val_auc", direction="max"),
#     max_trials=5,
#     executions_per_trial=1,
#     directory="output/keras_tuner",
#     project_name=f"credit_{STUDENT_ID}",
#     overwrite=True,
# )
# tuner.search(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=BATCH_SIZE, verbose=0)
# print(tuner.get_best_models(1)[0].summary())"""
        ),
    ]


def build_class_tutorial_cells() -> list[dict]:
    """Minimal class-style version (seed=123, ternary_split, ucimlrepo only)."""
    cells = build_cells()
    # Replace personalized header/settings with lecture defaults in a copy
    cells[0] = code(
        """import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy
from keras.metrics import BinaryAccuracy, AUC
from keras import regularizers

np.random.seed(123)
keras.utils.set_random_seed(123)
print("Keras version:", keras.__version__)"""
    )
    cells[1] = md(
        """# Class tutorial — Default of Credit Card Clients

Predict `Y` (default next month) with ANNs. Compare baseline, L1, L2, and dropout regularisation."""
    )
    return cells


def write_notebook(cells: list[dict], path: Path) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "cells": cells,
    }
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {path}")


def main() -> None:
    write_notebook(build_cells(), OUTPUT)
    write_notebook(build_class_tutorial_cells(), CLASS_BASE)


if __name__ == "__main__":
    main()
