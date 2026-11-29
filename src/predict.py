"""Score customers with the saved model.

    python -m src.predict                       # scores three example customers
    python -m src.predict --csv new_customers.csv   # same columns as the training CSV (Churn/customerID optional)

Risk bands use the business threshold chosen in training (reports/churn_metrics.json).
"""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from src.config import MODELS_DIR, REPORTS_DIR
from src.data import EXPECTED_COLUMNS

EXAMPLES = [
    {"customerID": "EXAMPLE-LOYAL", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
     "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL", "OnlineSecurity": "Yes",
     "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
     "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
     "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 64.9, "TotalCharges": 3890.0},
    {"customerID": "EXAMPLE-RISKY", "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
     "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
     "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
     "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
     "PaymentMethod": "Electronic check", "MonthlyCharges": 95.7, "TotalCharges": 190.5},
    {"customerID": "EXAMPLE-NEW-BLANK", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
     "tenure": 0, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "No",
     "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
     "StreamingMovies": "No", "Contract": "One year", "PaperlessBilling": "Yes",
     "PaymentMethod": "Mailed check", "MonthlyCharges": 52.0, "TotalCharges": " "},
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="CSV of customers to score")
    args = ap.parse_args()

    model_path = MODELS_DIR / "churn_model.joblib"
    if not model_path.exists():
        raise SystemExit("No trained model found. Run `python -m src.train` first.")
    model = joblib.load(model_path)
    meta = json.loads((REPORTS_DIR / "churn_metrics.json").read_text(encoding="utf-8"))
    threshold = meta["threshold"]

    df = pd.read_csv(args.csv) if args.csv else pd.DataFrame(EXAMPLES)
    ids = df["customerID"] if "customerID" in df else pd.Series(range(len(df)))
    for c in ("customerID", "Churn"):
        if c in df:
            df = df.drop(columns=c)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    needed = [c for c in EXPECTED_COLUMNS if c not in ("customerID", "Churn")]
    missing = [c for c in needed if c not in df]
    if missing:
        raise SystemExit(f"Missing columns: {missing}")

    p = model.predict_proba(df[needed])[:, 1]
    out = pd.DataFrame({"customer": ids, "churn_probability": p.round(3),
                        "risk": pd.cut(p, [-1, threshold, 0.5, 2], labels=["Low", "Elevated (contact)", "High"]),
                        "contact_with_offer": p >= threshold})
    print(f"Model: {meta['final_model']}   contact threshold: {threshold:.2f}\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
