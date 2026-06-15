# Amber Deposit Analysis

A bachelor-work prototype for an automated system that generates or imports exploration-well data, validates it, estimates amber reserves, and applies AI-assisted analysis.

## Setup

Install all dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Running the App

```powershell
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser.

The app supports two modes:
- **Generate** — create a synthetic well dataset on the fly
- **Upload** — load your own CSV or Excel file

## Generating Data Files

Generate all demo datasets and a sample report in one command:

```powershell
python scripts/build_demo_artifacts.py
```

This creates:
- `data/generated_wells_clean.csv` — 150 wells, no anomalies
- `data/generated_wells.csv` — 150 wells with controlled anomalies
- `data/processed_wells.csv` — processed dataset with reserve and AI columns
- `docs/sample_report.md` — sample Markdown analysis report

To generate datasets manually:

```powershell
# Clean dataset
python generator.py --n 150 --seed 42 --anomaly-rate 0 --output data/generated_wells_clean.csv

# Dataset with anomalies
python generator.py --n 150 --seed 42 --anomaly-rate 0.05 --output data/generated_wells.csv
```

## Running Tests

```powershell
# Without pytest:
python -m unittest discover -s tests -v

# With pytest:
python -m pytest -q
```

## Project Structure

```
streamlit_app.py              — interactive dashboard
generator.py                  — synthetic data generator

src/amber_system/
  schema.py                   — shared column-name constants
  validation.py               — data validation
  reserves.py                 — reserve calculations (V0, V1, M)
  ai.py                       — anomaly detection, clustering, classification, regression
  report.py                   — Markdown report generation

scripts/
  build_demo_artifacts.py     — generates all demo data files
  build_explanatory_note.py   — generates the bachelor-work DOCX

data/                         — generated datasets
docs/                         — sample report and implementation logs
tests/                        — test suite
contexts/                     — academic context documents
```

## Notes

- The core pipeline (validation → reserves → report) works without `scikit-learn`, `streamlit`, or `plotly` — fallback methods are used automatically.
- Full AI mode (IsolationForest, RandomForest) requires `scikit-learn` from `requirements.txt`.
- The dashboard requires `streamlit` and `plotly`.
