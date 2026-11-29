"""Create a SYNTHETIC file with the same columns as the real Telco churn data.

Purpose: test that your setup and every script work BEFORE you download the real data.
The rows are made up (random numbers with plausible relationships), so NEVER quote any
result computed from this file. Output: data/sample/WA_Fn-UseC_-Telco-Customer-Churn.csv

    python -m src.generate_sample_data
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CSV_NAME, RANDOM_SEED, SAMPLE_DIR


def make(n: int = 7043, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pick = lambda options, p: rng.choice(options, n, p=p)

    contract = pick(["Month-to-month", "One year", "Two year"], [0.55, 0.21, 0.24])
    internet = pick(["DSL", "Fiber optic", "No"], [0.34, 0.44, 0.22])
    has_net = internet != "No"
    phone = pick(["Yes", "No"], [0.90, 0.10])
    tenure = np.clip(rng.gamma(1.6, 22, n).astype(int) + (contract != "Month-to-month") * rng.integers(0, 20, n), 0, 72)
    tenure[rng.random(n) < 0.0016] = 0

    def addon(p_yes):
        v = np.where(rng.random(n) < p_yes, "Yes", "No").astype(object)
        v[~has_net] = "No internet service"
        return v

    security, backup, device, support = addon(0.29), addon(0.34), addon(0.34), addon(0.29)
    tv, movies = addon(0.38), addon(0.39)
    lines = np.where(phone == "Yes", np.where(rng.random(n) < 0.47, "Yes", "No"), "No phone service").astype(object)
    payment = pick(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                   [0.34, 0.23, 0.22, 0.21])
    paperless = pick(["Yes", "No"], [0.59, 0.41])
    senior = (rng.random(n) < 0.16).astype(int)

    monthly = (18 + 8 * (phone == "Yes") + 22 * (internet == "DSL") + 45 * (internet == "Fiber optic")
               + 5 * ((tv == "Yes").astype(int) + (movies == "Yes").astype(int))
               + 4 * ((security == "Yes").astype(int) + (backup == "Yes").astype(int)
                      + (device == "Yes").astype(int) + (support == "Yes").astype(int))
               + rng.normal(0, 2.5, n))
    monthly = np.round(np.clip(monthly, 18.25, 118.75), 2)
    total = np.round(monthly * tenure * rng.uniform(0.92, 1.05, n), 2)

    def churn_probability(intercept):
        z = (intercept + np.select([contract == "Month-to-month", contract == "One year"], [1.1, -0.2], -1.2)
             - 0.032 * tenure + 0.75 * (internet == "Fiber optic") - 0.5 * (internet == "No")
             + 0.55 * (payment == "Electronic check") + 0.30 * (support == "No") + 0.25 * (security == "No")
             + 0.012 * (monthly - 65) + 0.30 * senior + 0.20 * (paperless == "Yes"))
        return 1 / (1 + np.exp(-z))

    lo, hi = -6.0, 3.0                     # bisection: find the intercept giving about 26.5% churn
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if churn_probability(mid).mean() < 0.265 else (lo, mid)
    churn = rng.random(n) < churn_probability((lo + hi) / 2)

    ids = [f"{1000 + i * 7 + int(rng.integers(0, 7))}-{''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}"
           for i in range(n)]                      # the running number makes every id unique
    df = pd.DataFrame({
        "customerID": ids,
        "gender": pick(["Female", "Male"], [0.5, 0.5]), "SeniorCitizen": senior,
        "Partner": pick(["Yes", "No"], [0.48, 0.52]), "Dependents": pick(["Yes", "No"], [0.30, 0.70]),
        "tenure": tenure, "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": device,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": total.astype(object), "Churn": np.where(churn, "Yes", "No"),
    })
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "      # the real file has a blank here, as text
    return df


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    df = make()
    path = SAMPLE_DIR / CSV_NAME
    df.to_csv(path, index=False)
    print(f"Wrote {len(df):,} SYNTHETIC rows to {path}")
    print(f"Churn share: {(df['Churn'] == 'Yes').mean():.1%}. Remember: made-up data, never quote results.")


if __name__ == "__main__":
    main()
