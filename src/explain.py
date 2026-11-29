"""Explain individual predictions: why does THIS customer have a high or low churn risk?

Method 1 (best): SHAP values (package `shap`). Each engineered column gets a contribution; the
contributions of all one-hot columns that belong to one original column are summed, so the result
reads "Contract: +0.9" instead of "Contract_Month-to-month: +0.6, Contract_Two year: +0.3".
  * logistic regression -> shap.LinearExplainer (exact), units = log-odds
  * tree models         -> shap.TreeExplainer, units = log-odds (random forest: probability)
  * anything else       -> model-agnostic shap.Explainer on the predict_proba function, units = probability
Method 2 (fallback, no extra package): "occlusion". Replace one original column at a time with the
typical training value (median or most common) and measure how much the predicted probability moves.
Simple and honest, but it ignores interactions between columns.

Positive contribution = pushes the customer toward churn; negative = toward staying.

    from src.explain import ChurnExplainer
    ex = ChurnExplainer(model, X_train)
    table = ex.explain(one_row_dataframe)       # DataFrame: feature, value, contribution
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED
from src.features import CATEGORICAL_FEATURES

try:                                    # optional dependency
    import shap
    HAS_SHAP = True
except Exception:                       # pragma: no cover
    shap = None
    HAS_SHAP = False


def unwrap_pipeline(model):
    """Return the plain Pipeline inside a CalibratedClassifierCV (or the model itself)."""
    if isinstance(model, CalibratedClassifierCV):
        return model.calibrated_classifiers_[0].estimator
    return model


def group_of(feature_name: str) -> str:
    """Map an engineered column name back to its parent column, e.g. 'Contract_One year' -> 'Contract'."""
    for col in CATEGORICAL_FEATURES:
        if feature_name.startswith(col + "_"):
            return col
    return feature_name


def _class1(values) -> np.ndarray:
    """Different shap versions return a list, or (n, features) or (n, features, 2). Return (n, features)."""
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


class ChurnExplainer:
    def __init__(self, model, X_background: pd.DataFrame, n_background: int = 100, prefer_shap: bool = True):
        self.model = model
        self.pipe = unwrap_pipeline(model)
        self.X_background = X_background.sample(min(n_background, len(X_background)), random_state=RANDOM_SEED)
        self.feats = self.pipe[:-1]
        self.clf = self.pipe[-1]
        self.names = list(self.feats.get_feature_names_out())
        self.groups = [group_of(n) for n in self.names]
        bg = np.asarray(self.feats.transform(self.X_background), dtype=float)
        self.method, self.units, self._explainer = "occlusion", "probability", None
        self._typical = {c: (self.X_background[c].median() if pd.api.types.is_numeric_dtype(self.X_background[c])
                             else self.X_background[c].mode().iloc[0]) for c in self.X_background.columns}
        if prefer_shap and HAS_SHAP:
            try:
                if isinstance(self.clf, LogisticRegression):
                    self._explainer = shap.LinearExplainer(self.clf, bg)
                    self.method, self.units = "SHAP (linear, exact)", "log-odds"
                else:
                    self._explainer = shap.TreeExplainer(self.clf)
                    self.method = "SHAP (tree)"
                    self.units = "probability" if isinstance(self.clf, RandomForestClassifier) else "log-odds"
            except Exception:
                try:
                    f = lambda a: self.clf.predict_proba(a)[:, 1]
                    self._explainer = shap.Explainer(f, bg)
                    self.method, self.units = "SHAP (model-agnostic)", "probability"
                except Exception:
                    self._explainer = None

    # ------------------------------------------------------------------ per customer
    def _shap_values(self, X: pd.DataFrame) -> np.ndarray:
        A = np.asarray(self.feats.transform(X), dtype=float)
        ex = self._explainer
        values = ex.shap_values(A) if hasattr(ex, "shap_values") and not self.method.endswith("model-agnostic)") \
            else ex(A).values
        return _class1(values)

    def explain(self, row: pd.DataFrame) -> pd.DataFrame:
        """Contribution of every ORIGINAL column for the one customer in `row` (a 1-row DataFrame)."""
        if len(row) != 1:
            raise ValueError("explain() takes exactly one customer")
        if self._explainer is not None:
            v = self._shap_values(row)[0]
            by_group = pd.Series(v, index=self.groups).groupby(level=0).sum()
            rows = []
            for g, c in by_group.items():
                rows.append((g, c))
            tbl = pd.DataFrame(rows, columns=["feature", "contribution"])
        else:
            tbl = self._occlusion(row)
        built = self.feats.named_steps["features"].transform(row)       # includes engineered columns
        tbl["value"] = [built[f].iloc[0] if f in built.columns else "" for f in tbl["feature"]]
        tbl["value"] = tbl["value"].map(lambda v: f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v))
        tbl["abs"] = tbl["contribution"].abs()
        return tbl.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)[
            ["feature", "value", "contribution"]]

    def _occlusion(self, row: pd.DataFrame) -> pd.DataFrame:
        base = float(self.model.predict_proba(row)[0, 1])
        raw_cols = list(row.columns)
        variants = []
        for c in raw_cols:
            r = row.copy()
            r[c] = self._typical[c]
            variants.append(r)
        probs = self.model.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]
        return pd.DataFrame({"feature": raw_cols, "contribution": base - probs})

    # ---------------------------------------------------------------------- global
    def global_importance(self, X: pd.DataFrame, n: int = 300) -> pd.DataFrame:
        """Mean absolute contribution per original column over a sample of customers."""
        X = X.sample(min(n, len(X)), random_state=RANDOM_SEED)
        if self._explainer is not None:
            v = self._shap_values(X)
            df = pd.DataFrame(np.abs(v), columns=self.groups).T.groupby(level=0).sum().T
            out = df.mean().sort_values(ascending=False)
        else:
            vals = [self._occlusion(X.iloc[[i]]).set_index("feature")["contribution"].abs() for i in range(min(len(X), 60))]
            out = pd.concat(vals, axis=1).mean(axis=1).sort_values(ascending=False)
        return out.rename("mean_abs_contribution").reset_index().rename(columns={"index": "feature"})
