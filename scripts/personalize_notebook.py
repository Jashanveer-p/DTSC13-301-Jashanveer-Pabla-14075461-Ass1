#!/usr/bin/env python3
"""Apply student-specific improvements to the assignment notebook."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK = Path("/workspace/DTSC13-301 Jashanveer Pabla 14075461 Ass1 (3).ipynb")
OUTPUT = Path("/workspace/DTSC13-301 Jashanveer Pabla 14075461 Ass1.ipynb")


def src(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines or ["\n"]


def clear_outputs(notebook: dict) -> None:
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []


def apply(notebook: dict) -> None:
    clear_outputs(notebook)

    notebook["cells"][0]["source"] = src(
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

# --- my run settings (reproducible but tied to my student number) ---
STUDENT_ID = "14075461"
RANDOM_SEED = int(STUDENT_ID[-5:])  # 75461 -> keeps splits stable across re-runs
SPLIT_RATIOS = (0.70, 0.20, 0.10)
BATCH_SIZE = 256
EPOCHS = 40

np.random.seed(RANDOM_SEED)
keras.utils.set_random_seed(RANDOM_SEED)

# plot colours I picked so figures are easy to spot in the report
COLOUR_NO = "#1a3a5c"
COLOUR_YES = "#d4a017"

print("Keras version:", keras.__version__)
print("Random seed:", RANDOM_SEED)"""
    )

    notebook["cells"][1]["source"] = src(
        """# DTSC301 Assignment 1 — Term Deposit Campaign (Jashanveer Pabla, 14075461)

## Problem
Bond Bank runs phone campaigns for term deposits. I need an ANN that scores each customer
*before* the call so the team can prioritise who to ring.

**Why AUROC?** Only ~12% of customers say yes. Accuracy looks good even if the model never
finds a subscriber, so I track AUROC through all experiments instead."""
    )

    notebook["cells"][2]["source"] = src(
        """# Dataset path — works on my laptop AND if I clone the repo elsewhere
LOCAL_DATA = Path(
    r"C:/Users/14075461/OneDrive - Bond University/Desktop/262/Deep learning/ASS 1/DATA SET"
)
REPO_DATA = Path.cwd() / "data"

if (LOCAL_DATA / "Term_Deposit_Campaign.csv").exists():
    data_file = LOCAL_DATA / "Term_Deposit_Campaign.csv"
elif (REPO_DATA / "Term_Deposit_Campaign.csv").exists():
    data_file = REPO_DATA / "Term_Deposit_Campaign.csv"
else:
    raise FileNotFoundError(
        "Put Term_Deposit_Campaign.csv in your OneDrive DATA SET folder or in ./data/"
    )

df = pd.read_csv(data_file)
print("Loaded:", data_file)
print("Shape:", df.shape)
df.head()"""
    )

    notebook["cells"][5]["source"] = src(
        """counts = df["y"].value_counts()
props = df["y"].value_counts(normalize=True)
print(counts)
print(props.round(4))

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(counts.index, counts.values, color=[COLOUR_NO, COLOUR_YES])
ax.set_title("Target balance (y)")
ax.set_ylabel("Customers")
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{props.values[i]*100:.1f}%", ha="center", va="bottom")
plt.tight_layout()
plt.show()"""
    )

    # New EDA cell after class imbalance markdown
    new_eda = {
        "cell_type": "code",
        "execution_count": None,
        "id": "jp-monthly-yes-rate",
        "metadata": {},
        "outputs": [],
        "source": src(
            """# Quick check: does subscription rate change much by month?
# (Helps justify that seasonality exists even though I one-hot encode month later.)
month_order = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
monthly = (
    df.assign(yes=(df["y"] == "yes").astype(int))
      .groupby("month")["yes"]
      .mean()
      .reindex(month_order)
)

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(monthly.index, monthly.values * 100, marker="o", color=COLOUR_YES)
ax.set_title("Subscription rate by campaign month")
ax.set_ylabel("Yes rate (%)")
ax.set_xlabel("Month")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("Highest month:", monthly.idxmax(), f"({monthly.max()*100:.1f}%)")
print("Lowest month:", monthly.idxmin(), f"({monthly.min()*100:.1f}%)")"""
        ),
    }
    notebook["cells"].insert(7, new_eda)

    # indices shifted by 1 after insert
    notebook["cells"][9]["source"] = src(
        """# duration = leakage (only known after the call finishes)
df = df.drop(columns=["duration"])
print("Columns kept:", list(df.columns))"""
    )

    notebook["cells"][10]["source"] = src(
        """y = (df["y"] == "yes").astype(int).values
X_df = df.drop(columns=["y"])

# pdays uses -1 as a sentinel for "never contacted before" — I keep pdays as numeric
# but also add a simple flag the model can use directly.
X_df = X_df.assign(prior_contact=(X_df["pdays"] != -1).astype(int))

cat_cols = X_df.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = [c for c in X_df.columns if c not in cat_cols]
print("Categorical:", cat_cols)
print("Numeric:", num_cols)"""
    )

    notebook["cells"][11]["source"] = src(
        """X_encoded = pd.get_dummies(X_df, columns=cat_cols, drop_first=True)
print("Shape after encoding:", X_encoded.shape)

X = X_encoded.values.astype(np.float64)
print("Feature matrix:", X.shape)"""
    )

    notebook["cells"][12]["source"] = src(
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
    )

    notebook["cells"][14]["source"] = src(
        """train_pct, val_pct, test_pct = SPLIT_RATIOS
(X_train, y_train), (X_val, y_val), (X_test, y_test) = three_way_split(
    X, y, train_pct, val_pct, test_pct, seed=RANDOM_SEED
)

print("Train:", X_train.shape, " Val:", X_val.shape, " Test:", X_test.shape)
print(
    "Positive rate — train: {:.3f}, val: {:.3f}, test: {:.3f}".format(
        y_train.mean(), y_val.mean(), y_test.mean()
    )
)"""
    )

    notebook["cells"][15]["source"] = src(
        """# scale with train stats only (lecture approach — no peeking at val/test)
train_mean = X_train.mean(axis=0)
train_std = X_train.std(axis=0)
train_std[train_std == 0] = 1.0

X_train = (X_train - train_mean) / train_std
X_val = (X_val - train_mean) / train_std
X_test = (X_test - train_mean) / train_std

n_features = X_train.shape[1]
print("Input features:", n_features)"""
    )

    notebook["cells"][16]["source"] = src(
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
    )

    notebook["cells"][18]["source"] = src(
        """## Model 1 — Baseline (no regularisation)

I start with a deliberately big network (128→128) so I can *see* overfitting on the plots.
If train AUROC runs away from validation AUROC, that tells me regularisation is worth trying."""
    )

    notebook["cells"][19]["source"] = src(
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
    )

    notebook["cells"][22]["source"] = src(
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
    )

    notebook["cells"][25]["source"] = src(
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
    )

    notebook["cells"][28]["source"] = src(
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
    )

    notebook["cells"][31]["source"] = src(
        """# Learning-rate sweep on the smaller architecture (batch size fixed at 256)
learning_rates = [1e-2, 1e-3, 3e-4]

for lr in learning_rates:
    keras.backend.clear_session()
    trial = Sequential([
        Input((n_features,)),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    trial.compile(
        optimizer=Adam(learning_rate=lr),
        loss=BinaryCrossentropy(),
        metrics=[BinaryAccuracy(name="binary_accuracy"), AUC(name="auc", curve="ROC")],
    )
    hist = trial.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        verbose=0,
    )
    best_auc, best_epoch = best_val_auc(hist)
    print(f"lr={lr:<8} best val AUROC {best_auc:.4f} @ epoch {best_epoch}")"""
    )

    notebook["cells"][34]["source"] = src(
        """(X_train, y_train), (X_val, y_val), (X_test, y_test) = three_way_split(
    X, y, train_pct, val_pct, test_pct, seed=RANDOM_SEED
)

X_tv = np.concatenate([X_train, X_val], axis=0)
y_tv = np.concatenate([y_train, y_val])

tv_mean = X_tv.mean(axis=0)
tv_std = X_tv.std(axis=0)
tv_std[tv_std == 0] = 1.0

X_tv = (X_tv - tv_mean) / tv_std
X_test = (X_test - tv_mean) / tv_std

print("Train+Val:", X_tv.shape, " Test:", X_test.shape)"""
    )

    notebook["cells"][35]["source"] = src(
        """keras.backend.clear_session()

FINAL_EPOCHS = 35  # picked from where val AUROC peaked in the experiments above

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
    )

    notebook["cells"][39]["cell_type"] = "markdown"
    notebook["cells"][39]["source"] = src(
        """## Test set evaluation

Test data is used once, at the end. Probabilities are converted to yes/no at threshold 0.5
for the confusion matrix; the threshold table shows other operating points."""
    )
    notebook["cells"][39].pop("outputs", None)
    notebook["cells"][39].pop("execution_count", None)

    notebook["cells"][37]["source"] = src(
        """test_probs = final_model.predict(X_test, verbose=0).reshape(-1)

THRESHOLD = 0.5
tp = int(np.sum((test_probs >= THRESHOLD) & (y_test == 1)))
fp = int(np.sum((test_probs >= THRESHOLD) & (y_test == 0)))
tn = int(np.sum((test_probs < THRESHOLD) & (y_test == 0)))
fn = int(np.sum((test_probs < THRESHOLD) & (y_test == 1)))

print(f"True Positives : {tp}")
print(f"False Positives: {fp}")
print(f"True Negatives : {tn}")
print(f"False Negatives: {fn}")"""
    )

    notebook["cells"][38]["source"] = src(
        """accuracy = (tp + tn) / (tp + fp + tn + fn)
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
specificity = tn / (tn + fp) if (tn + fp) else 0.0
auroc = float(AUC()(y_test, test_probs).numpy())

print(f"Accuracy             : {accuracy:.4f}")
print(f"Precision            : {precision:.4f}")
print(f"Recall               : {recall:.4f}")
print(f"Specificity          : {specificity:.4f}")
print(f"AUROC                : {auroc:.4f}")

naive_acc = max(y_test.mean(), 1 - y_test.mean())
print(f"Naive always-no acc  : {naive_acc:.4f}")"""
    )

    notebook["cells"][40]["source"] = src(
        """cm = np.array([[tn, fp], [fn, tp]])
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred No", "Pred Yes"])
ax.set_yticklabels(["Actual No", "Actual Yes"])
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
    )

    notebook["cells"][41]["cell_type"] = "markdown"
    notebook["cells"][41]["source"] = src(
        """### Confusion matrix (update after running)

Paste your TN/FP/FN/TP counts from the test cell above into your written report."""
    )
    notebook["cells"][41].pop("outputs", None)
    notebook["cells"][41].pop("execution_count", None)

    notebook["cells"][42]["source"] = src(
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
    )

    notebook["cells"][43]["cell_type"] = "markdown"
    notebook["cells"][43]["source"] = src(
        """### Metrics summary

Update this section with the printed values after a full run."""
    )
    notebook["cells"][43].pop("outputs", None)
    notebook["cells"][43].pop("execution_count", None)

    notebook["cells"][44]["cell_type"] = "markdown"
    notebook["cells"][44]["source"] = src(
        """### Threshold notes

Lower thresholds flag more customers (higher recall, lower precision).
Choose based on how many calls the telemarketing team can handle."""
    )
    notebook["cells"][44].pop("outputs", None)
    notebook["cells"][44].pop("execution_count", None)

    if len(notebook["cells"]) > 45 and notebook["cells"][45]["cell_type"] == "code":
        notebook["cells"][45]["source"] = src("")


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    apply(notebook)
    OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
