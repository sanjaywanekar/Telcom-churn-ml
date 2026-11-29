"""Small automated checks. Run with:  pytest tests -q"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from src.evaluate import break_even_probability, profit, topk_table
from src.features import FeatureBuilder, NEW_COLUMNS
from src.generate_sample_data import make
from src.pipeline import NAME_GB, NAME_HGB, NAME_LR, NAME_RF, build_pipeline


@pytest.fixture(scope="module")
def data():
    raw = make(n=1500, seed=1)
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    y = (raw.pop("Churn") == "Yes").astype(int).to_numpy()
    return raw.drop(columns="customerID"), y


def test_feature_builder_adds_columns_and_no_blank_totals(data):
    X, _ = data
    out = FeatureBuilder().fit(X).transform(X)
    for c in NEW_COLUMNS:
        assert c in out.columns
    assert out["TotalCharges"].notna().all()           # blank TotalCharges (tenure 0) filled
    assert (out.loc[X["tenure"] == 0, "TotalCharges"] == 0).all()
    assert out["n_addons"].between(0, 6).all()
    assert set(out["has_internet"].unique()) <= {0, 1}


def test_feature_builder_does_not_change_input(data):
    X, _ = data
    before = X.copy()
    FeatureBuilder().fit(X).transform(X)
    pd.testing.assert_frame_equal(X, before)


@pytest.mark.parametrize("name", [NAME_LR, NAME_RF, NAME_GB, NAME_HGB])
def test_each_pipeline_beats_chance_in_cv(data, name):
    X, y = data
    auc = cross_val_score(clone(build_pipeline(name)), X, y, cv=3, scoring="roc_auc").mean()
    assert auc > 0.65


def test_pipeline_handles_unseen_category_and_missing_value(data):
    X, y = data
    pipe = build_pipeline(NAME_LR).fit(X, y)
    row = X.iloc[[0]].copy()
    row["PaymentMethod"] = "Something new"
    row["TotalCharges"] = np.nan
    p = pipe.predict_proba(row)[0, 1]
    assert 0 <= p <= 1


def test_break_even_and_profit_logic():
    assert break_even_probability() == pytest.approx(20 / (0.30 * 300))
    y = np.array([1, 0])
    p = np.array([0.9, 0.9])
    # contact both: one true churner (+70) and one non-churner (-20)
    assert profit(y, p, 0.5) == pytest.approx(0.30 * 300 - 20 - 20)


def test_topk_lift_is_one_when_flagging_everyone():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    p = np.linspace(0, 1, 10)
    t = topk_table(y, p, fractions=(1.0,))
    assert t.loc[0, "lift_vs_random"] == pytest.approx(1.0)
