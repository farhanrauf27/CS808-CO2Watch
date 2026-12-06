from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/co2.csv'
OUT=ROOT/'outputs'
FEATURES=['co2','lag1','lag2','lag52','roll4','change','season']
NUM=FEATURES[:-1]
CAT=['season']
SEED=42
