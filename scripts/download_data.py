#!/usr/bin/env python3
"""Download and prepare Term_Deposit_Campaign.csv from the UCI Bank Marketing dataset."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / "Term_Deposit_Campaign.csv"
    if target.exists():
        print(f"Dataset already present: {target}")
        return

    zip_path = DATA_DIR / "bank-marketing.zip"
    print(f"Downloading {UCI_ZIP_URL} ...")
    urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(DATA_DIR)

    bank_full = DATA_DIR / "bank-full.csv"
    if not bank_full.exists():
        nested = next(DATA_DIR.rglob("bank-full.csv"), None)
        if nested is None:
            raise FileNotFoundError("bank-full.csv not found in downloaded archive")
        bank_full = nested

    import pandas as pd

    df = pd.read_csv(bank_full, sep=";")
    df.to_csv(target, index=False)
    print(f"Wrote {target} ({df.shape[0]} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
