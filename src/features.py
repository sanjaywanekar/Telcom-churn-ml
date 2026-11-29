"""Feature engineering as a scikit-learn transformer.

Because FeatureBuilder is a step INSIDE the Pipeline:
  * the exact same code runs in training, cross-validation, testing and prediction,
  * nothing can be forgotten when a new customer is scored,
  * every engineered column is derived row by row from that customer's own columns
    (no statistics are learned from the data here), so nothing can leak between folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ADDON_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                  "StreamingTV", "StreamingMovies"]

# Columns the model expects, grouped by how they are preprocessed (see pipeline.py)
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "n_addons",
                    "avg_monthly_paid", "charge_gap", "monthly_per_service"]
BINARY_FEATURES = ["SeniorCitizen", "has_internet", "auto_pay", "is_new_customer"]
CATEGORICAL_FEATURES = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                        "PaperlessBilling", "PaymentMethod", "tenure_band"]

NEW_COLUMNS = ["n_addons", "has_internet", "auto_pay", "is_new_customer", "tenure_band",
               "avg_monthly_paid", "charge_gap", "monthly_per_service"]
NEW_CUSTOMER_MONTHS = 6


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Adds engineered columns to the raw customer table.

    New columns
      n_addons             how many of the 6 add-on services the customer has (0-6)
      has_internet         1 if the customer has DSL or fibre internet
      auto_pay             1 if the payment method is an automatic one (bank transfer / credit card)
      is_new_customer      1 if tenure <= 6 months (early-life churn is common)
      tenure_band          0-12, 13-24, 25-48, 49+ months (lets linear models see non-linear tenure)
      avg_monthly_paid     TotalCharges / tenure: what the customer has really paid per month
      charge_gap           MonthlyCharges - avg_monthly_paid: positive = bill is now higher than
                           their historical average (a price-increase signal)
      monthly_per_service  MonthlyCharges / (1 + n_addons): price relative to what they get
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(list(X.columns), dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        tenure = pd.to_numeric(X["tenure"], errors="coerce")
        monthly = pd.to_numeric(X["MonthlyCharges"], errors="coerce")
        total = pd.to_numeric(X["TotalCharges"], errors="coerce")
        # customers with tenure 0 have not been billed yet: TotalCharges blank -> 0
        total = total.where(total.notna(), np.where(tenure.fillna(0) == 0, 0.0, monthly * tenure))
        X["TotalCharges"] = total

        X["n_addons"] = sum((X[c] == "Yes").astype(int) for c in ADDON_SERVICES)
        X["has_internet"] = (X["InternetService"] != "No").astype(int)
        X["auto_pay"] = X["PaymentMethod"].astype(str).str.contains("automatic", case=False).astype(int)
        X["is_new_customer"] = (tenure <= NEW_CUSTOMER_MONTHS).astype(int)
        X["tenure_band"] = pd.cut(tenure, bins=[-1, 12, 24, 48, np.inf],
                                  labels=["0-12", "13-24", "25-48", "49+"]).astype(object)
        months = tenure.clip(lower=1)
        X["avg_monthly_paid"] = total / months
        X["charge_gap"] = monthly - X["avg_monthly_paid"]
        X["monthly_per_service"] = monthly / (1 + X["n_addons"])
        return X

    def get_feature_names_out(self, input_features=None):
        """Output columns = all input columns followed by the engineered ones."""
        return np.array(list(self.feature_names_in_) + NEW_COLUMNS, dtype=object)
