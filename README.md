# Muhamamd Farhan | 539859 `\n` Muhammad Osaid Ansari | 539259


# CS-808 | CO₂Watch
Fall 2026 — Tools and Techniques for Data Science. Historical atmospheric CO₂ next-week direction prediction. Based on the supplied starter structure, with real public-domain data and CSV outputs.

## Quickstart
Use Python 3.11–3.13 in a fresh virtual environment. From repository root:
```bash
pip install -r requirements.txt
python src/prepare.py && python src/train.py && pytest
streamlit run app.py
```
For older Windows PowerShell, execute the three commands on the middle line separately and stop on failure. Data is bundled; after dependencies are installed no internet is needed. Open the localhost URL printed by Streamlit. Do not load untrusted joblib files.

## Structure
- `data/raw/co2.csv`: immutable public-domain weekly observations
- `src/config.py`, `prepare.py`, `train.py`: paths, gap-aware preparation, train-only pipeline
- `tests/test_pipeline.py`: seven verification tests
- `outputs/`: prepared CSV, health CSV, reconciliation, fitted model, predictions, experiment log and execution reports
- `app.py`: four interactive dashboard tabs
- `DATA_CONTRACT.md`, `SYSTEM_CARD.md`: engineering documentation

## Team contributions — confirm actual work before submission
| Member | ID | Proposed review
|---|---|---|
| Muhammad Farhan | 539859 | Data preparation and contract |
| M Osaid Ansari | 539259 | Model pipeline and tests |



