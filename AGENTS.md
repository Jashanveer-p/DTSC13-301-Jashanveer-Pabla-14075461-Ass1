# DTSC301 Assignment 1 — Agent Notes

Single Jupyter notebook for predicting term-deposit subscriptions with Keras/TensorFlow ANNs.

## Cursor Cloud specific instructions

### What runs here

| Component | Purpose |
|-----------|---------|
| Python 3.12 venv (`.venv/`) | Runtime for notebook and helper scripts |
| `data/Term_Deposit_Campaign.csv` | UCI Bank Marketing dataset (45211 rows); not committed |
| JupyterLab | Interactive notebook development |
| `scripts/demo_baseline.py` | Fast smoke test (loads data, trains baseline ANN) |
| `scripts/run_notebook.py` | Executes the full notebook with a patched Linux data path |

There is no web app, API, database, or Docker stack.

### System dependency (one-time on fresh VMs)

Ubuntu images need `python3.12-venv` before creating the virtualenv:

```bash
sudo apt-get install -y python3.12-venv unzip
```

### Standard commands

Activate the environment:

```bash
source .venv/bin/activate
```

Install / refresh Python packages (also used by the VM update script):

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

Quick verification (3-epoch baseline train, ~5s on CPU):

```bash
python scripts/demo_baseline.py
```

Run the full assignment notebook headlessly (long on CPU — multiple models × 40 epochs):

```bash
python scripts/run_notebook.py
```

Optional faster notebook run (reduces all `epochs=40` / final epochs in a temp copy only):

```bash
DEMO_EPOCHS=3 python scripts/run_notebook.py
```

Start JupyterLab:

```bash
jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

### Gotchas

1. **Hardcoded Windows data path** — The notebook reads from a Windows OneDrive path. Do not edit the notebook for Cloud runs; use `scripts/run_notebook.py`, which patches the path to `data/` in a temporary copy.
2. **Keras version** — The notebook was authored with Keras 2.10. Current installs use Keras 3.x bundled with TensorFlow 2.21; imports still work, but metric names/values may differ slightly from saved outputs.
3. **Dataset format** — UCI `bank-full.csv` uses `;` separators. `scripts/download_data.py` converts it to comma-separated `Term_Deposit_Campaign.csv` as expected by `pd.read_csv`.
4. **Training time** — Full notebook execution on CPU can take 30+ minutes. Use `scripts/demo_baseline.py` for environment checks.
