"""Loading and cleaning the Telco customer churn data.

Known quirks of the public IBM/Kaggle file (7,043 rows, about 26.5% churn):
  * TotalCharges is TEXT, and 11 rows (all with tenure 0) contain a blank space.
    pd.to_numeric(errors="coerce") turns those blanks into NaN. These customers
    have not been billed yet, so FeatureBuilder fills their TotalCharges with 0.
  * SeniorCitizen is 0/1 while the other yes/no columns are text.
  * "No internet service" / "No phone service" are valid levels, not missing values.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CSV_NAME, ID_COL, RANDOM_SEED, RAW_DIR, SAMPLE_DIR, TARGET, TEST_SIZE

EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

NUMERIC_RAW = ["tenure", "MonthlyCharges", "TotalCharges"]


def find_csv(path: str | Path | None = None) -> Path:
    """Use the given path, else data/raw, else (with a warning) the synthetic sample."""
    if path:
        return Path(path)
    raw = RAW_DIR / CSV_NAME
    if raw.exists():
        return raw
    sample = SAMPLE_DIR / CSV_NAME
    if sample.exists():
        print("WARNING: real data not found in data/raw. Using the SYNTHETIC sample. "
              "Do not quote any result from it.")
        return sample
    raise FileNotFoundError(
        f"Put the Kaggle file '{CSV_NAME}' into data/raw/ "
        "(or run `python -m src.generate_sample_data` for a synthetic test file).")


def load_clean(path: str | Path | None = None) -> pd.DataFrame:
    """Read the CSV and return a tidy DataFrame (still containing the ID and the target)."""
    csv = find_csv(path)
    df = pd.read_csv(csv)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv.name} is missing expected columns: {missing}")

    # strip stray spaces in text columns, then convert the numeric-looking text column
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("string").str.strip()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    for c in ("tenure", "MonthlyCharges"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.drop_duplicates(subset=ID_COL).reset_index(drop=True)
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    if df[TARGET].isna().any():
        raise ValueError("Churn column has values other than Yes/No.")
    df[TARGET] = df[TARGET].astype(int)

    # plain python strings keep scikit-learn happy across pandas versions
    for c in df.columns:
        if str(df[c].dtype) in ("string", "str", "object"):
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


def split_xy(df: pd.DataFrame):
    """Return X (features, no id), y (0/1) and the customer ids."""
    ids = df[ID_COL]
    y = df[TARGET].to_numpy()
    X = df.drop(columns=[ID_COL, TARGET])
    return X, y, ids


def train_test(df: pd.DataFrame):
    """Stratified 80/20 split. Stratify keeps the churn share the same in both parts."""
    X, y, ids = split_xy(df)
    return train_test_split(X, y, ids, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)
