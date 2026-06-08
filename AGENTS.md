# DTSC13-301 — Cloud Agent notes

## What this repo is

Jupyter notebooks for DTSC13-301 deep learning assignments:

- **Term deposit** (`DTSC13-301 Jashanveer Pabla 14075461 Ass1 (3).ipynb`) — original upload
- **Credit card default** — built from the class tutorial via `scripts/build_credit_notebook.py`

## Environment

Python 3.12 venv at `.venv/`. Install deps:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Data

| Dataset | Script | Output |
|---------|--------|--------|
| Bank marketing (term deposit) | `python scripts/download_data.py` | `data/Term_Deposit_Campaign.csv` |
| Credit card default (UCI 350) | `python scripts/download_credit_data.py` | `data/credit_default.csv` |

If `ucimlrepo` fails (502), `download_credit_data.py` falls back to the UCI `.xls` URL or HuggingFace CSV.

## Notebooks

Generate the personalized credit-default submission:

```bash
python scripts/build_credit_notebook.py
# -> DTSC13-301 Jashanveer Pabla 14075461 Credit Default.ipynb
```

Personalize the term-deposit assignment from the original upload:

```bash
python scripts/personalize_notebook.py
# -> DTSC13-301 Jashanveer Pabla 14075461 Ass1.ipynb
```

## Smoke tests

```bash
python scripts/demo_baseline.py          # term deposit (needs download_data.py)
python scripts/demo_credit_baseline.py   # credit default (3 epochs)
```

Full notebook training (40 epochs × several models) takes several minutes on CPU.

## Cursor Cloud specific instructions

- Always activate `.venv` or call `.venv/bin/python` / `.venv/bin/pip`.
- Credit notebook loads `./data/credit_default.csv` first; only hits UCI if the file is missing.
- Keras 3 uses `keras.config.list_physical_devices("GPU")` — empty list on CPU VMs is expected.
- Checkpoints write to `output/checkpoints/` (gitignored).
- Do not commit generated notebooks listed in `.gitignore`; regenerate with the scripts above.
