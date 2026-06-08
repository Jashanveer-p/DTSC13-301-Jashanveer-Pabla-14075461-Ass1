#!/usr/bin/env python3
"""Download UCI Default of Credit Card Clients dataset (id=350) to ./data/."""

from __future__ import annotations

import tempfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT = DATA_DIR / "credit_default.csv"

UCI_XLS_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)
HF_CSV_URL = (
    "https://huggingface.co/datasets/scikit-learn/credit-card-clients/"
    "resolve/main/UCI_Credit_Card.csv"
)


def _from_ucimlrepo() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    credit = fetch_ucirepo(id=350)
    return credit.data.original.copy()


def _from_xls() -> pd.DataFrame:
    with tempfile.NamedTemporaryFile(suffix=".xls", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        urlretrieve(UCI_XLS_URL, path)
        return pd.read_excel(path, header=1)
    finally:
        path.unlink(missing_ok=True)


def _from_hf_csv() -> pd.DataFrame:
    return pd.read_csv(HF_CSV_URL)


def download_and_prepare() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    for name, loader in (
        ("ucimlrepo", _from_ucimlrepo),
        ("UCI xls", _from_xls),
        ("HuggingFace csv", _from_hf_csv),
    ):
        try:
            df = loader()
            df.to_csv(OUTPUT, index=False)
            print(f"Saved {len(df):,} rows via {name} -> {OUTPUT}")
            return OUTPUT
        except Exception as exc:  # noqa: BLE001 — collect fallbacks
            errors.append(f"{name}: {exc}")

    raise RuntimeError("All download methods failed:\n" + "\n".join(errors))


if __name__ == "__main__":
    download_and_prepare()
