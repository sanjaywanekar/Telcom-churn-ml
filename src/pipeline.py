"""Pipelines and the model families compared in this project.

Always available: logistic regression, random forest, gradient boosting, HistGradientBoosting.
Optional (used automatically when the package is installed): XGBoost and LightGBM.

    raw customer table
        -> FeatureBuilder            (adds engineered columns)
        -> ColumnTransformer         (impute / scale numbers, one-hot encode categories)
        -> classifier

Everything is one Pipeline object, so cross-validation fits the imputer, scaler and
encoder on the training folds only, and `joblib.dump(pipeline)` saves the whole thing.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED
from src.features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, FeatureBuilder

NAME_PRIOR = "Always predict the churn rate"
NAME_RULE = "Rule of thumb: contract type only"
NAME_LR = "Logistic regression"
NAME_RF = "Random forest"
NAME_GB = "Gradient boosting"
NAME_HGB = "HistGradientBoosting"
NAME_XGB = "XGBoost"
NAME_LGBM = "LightGBM"

try:                                    # optional dependency
    import xgboost  # noqa: F401
    HAS_XGB = True
except Exception:
    HAS_XGB = False
try:                                    # optional dependency
    import lightgbm  # noqa: F401
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


def model_names() -> list[str]:
    """The tunable model families, simplest first (used by the one-standard-error rule)."""
    names = [NAME_LR, NAME_RF, NAME_GB, NAME_HGB]
    if HAS_XGB:
        names.append(NAME_XGB)
    if HAS_LGBM:
        names.append(NAME_LGBM)
    return names


def make_preprocessor(scale: bool) -> ColumnTransformer:
    """scale=True for logistic regression (it needs comparable scales); trees do not need it."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(name: str) -> Pipeline:
    """Fresh, unfitted pipeline for one model family."""
    if name == NAME_PRIOR:
        return Pipeline([("clf", DummyClassifier(strategy="prior"))])
    if name == NAME_RULE:
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["Contract"])])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
    if name == NAME_LR:
        clf = LogisticRegression(max_iter=3000, solver="lbfgs")
        return Pipeline([("features", FeatureBuilder()), ("pre", make_preprocessor(True)), ("clf", clf)])
    if name == NAME_RF:
        clf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=RANDOM_SEED)
        return Pipeline([("features", FeatureBuilder()), ("pre", make_preprocessor(False)), ("clf", clf)])
    if name == NAME_GB:
        clf = GradientBoostingClassifier(random_state=RANDOM_SEED)
        return Pipeline([("features", FeatureBuilder()), ("pre", make_preprocessor(False)), ("clf", clf)])
    if name == NAME_HGB:
        clf = HistGradientBoostingClassifier(random_state=RANDOM_SEED)
        return Pipeline([("features", FeatureBuilder()), ("pre", make_preprocessor(False)), ("clf", clf)])
    if name == NAME_XGB and HAS_XGB:
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=200, eval_metric="logloss", tree_method="hist", n_jobs=1,
                            random_state=RANDOM_SEED)
        return Pipeline([("features", FeatureBuilder()), ("pre", make_preprocessor(False)), ("clf", clf)])
    if name == NAME_LGBM and HAS_LGBM:
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(n_estimators=200, n_jobs=1, random_state=RANDOM_SEED, verbose=-1)
        return Pipeline([("features", FeatureBuilder()), ("pre", make_preprocessor(False)), ("clf", clf)])
    raise ValueError(f"unknown or unavailable model: {name}")


def param_grid(name: str, fast: bool) -> dict:
    """Hyperparameter grids for GridSearchCV (kept small so a laptop finishes in minutes).

    No class_weight is used anywhere: it would distort the predicted probabilities, and the
    project cares about calibrated probabilities. Imbalance (about 27% churn) is handled by
    using ROC-AUC / PR-AUC and by choosing a decision threshold from business costs.
    """
    if name == NAME_LR:
        return {"clf__C": [0.1, 1.0] if fast else [0.01, 0.1, 1.0, 10.0]}
    if name == NAME_RF:
        return ({"clf__max_depth": [8, None], "clf__min_samples_leaf": [10]} if fast else
                {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [5, 10, 20]})
    if name == NAME_GB:
        return ({"clf__learning_rate": [0.1], "clf__max_depth": [2, 3], "clf__n_estimators": [100]} if fast else
                {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3],
                 "clf__n_estimators": [100, 200], "clf__subsample": [0.8, 1.0]})
    if name == NAME_HGB:
        return ({"clf__learning_rate": [0.1], "clf__max_depth": [3], "clf__max_iter": [100]} if fast else
                {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3, None],
                 "clf__max_iter": [100, 200], "clf__l2_regularization": [0.0, 1.0]})
    if name == NAME_XGB:
        return ({"clf__learning_rate": [0.1], "clf__max_depth": [2, 3], "clf__n_estimators": [100]} if fast else
                {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3, 4],
                 "clf__n_estimators": [100, 200], "clf__subsample": [0.8, 1.0]})
    if name == NAME_LGBM:
        return ({"clf__learning_rate": [0.1], "clf__num_leaves": [7], "clf__n_estimators": [100]} if fast else
                {"clf__learning_rate": [0.05, 0.1], "clf__num_leaves": [7, 15],
                 "clf__n_estimators": [100, 200], "clf__min_child_samples": [20, 50]})
    raise ValueError(name)
