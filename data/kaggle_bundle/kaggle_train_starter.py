"""SIRPS Kaggle Heavy Modeling Starter (Experiment A, A', B, C, P).
Upload the contents of data/kaggle_bundle/ as a Kaggle Dataset and attach it to your notebook.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

DATA_DIR = Path("/kaggle/input/sirps-dataset") if Path("/kaggle/input/sirps-dataset").exists() else Path(".")
df = pd.read_parquet(DATA_DIR / "model_dataset.parquet")
print("Loaded model_dataset:", df.shape, "date range:", df["date"].min(), "..", df["date"].max())
print("ESG eligible rows:", int(df["has_esg"].sum()), "Holdout >=2026 rows:", int((df["date"] >= "2026-01-01").sum()))

# Note: Run full 15-30 company universe here once Gate 3 data expansion is complete!
# Experiment A: expanding annual walk-forward 2019-2025 with 63-day purge + 5-day embargo.
# Experiment A'/B/C/P: matched rows where has_esg == True, 100 within-year ESG permutations for P.
