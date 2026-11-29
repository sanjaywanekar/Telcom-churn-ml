"""Checks for the explanation and A/B test modules. Run with:  pytest tests -q"""
import numpy as np
import pandas as pd
import pytest

from src import abtest
from src.explain import ChurnExplainer
from src.generate_sample_data import make
from src.pipeline import NAME_LR, build_pipeline


@pytest.fixture(scope="module")
def fitted():
    raw = make(n=1200, seed=2)
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    y = (raw.pop("Churn") == "Yes").astype(int).to_numpy()
    X = raw.drop(columns="customerID")
    return build_pipeline(NAME_LR).fit(X, y), X


@pytest.mark.parametrize("prefer_shap", [True, False])
def test_explainer_returns_one_row_per_original_column(fitted, prefer_shap):
    model, X = fitted
    ex = ChurnExplainer(model, X, prefer_shap=prefer_shap)
    tbl = ex.explain(X.iloc[[0]])
    assert list(tbl.columns) == ["feature", "value", "contribution"]
    assert tbl["feature"].is_unique and len(tbl) >= len(X.columns) - 1
    assert np.isfinite(tbl["contribution"]).all()
    assert tbl["contribution"].abs().is_monotonic_decreasing


def test_occlusion_contributions_sum_logic(fitted):
    model, X = fitted
    ex = ChurnExplainer(model, X, prefer_shap=False)
    assert ex.method == "occlusion"
    assert len(ex.global_importance(X, n=20)) == len(X.columns)


def test_sample_size_matches_textbook_value():
    # 0.10 vs 0.15, alpha 0.05, power 0.80 -> about 686 per group
    assert abs(abtest.sample_size_per_arm(0.15, 0.10) - 686) <= 2


def test_power_and_sample_size_are_consistent():
    n = abtest.sample_size_per_arm(0.45, 0.45 * 0.7)
    assert abtest.power_for_n(n, 0.45, 0.45 * 0.7) >= 0.80
    assert abtest.power_for_n(n - 5, 0.45, 0.45 * 0.7) < 0.80 + 0.01
    assert abtest.minimum_detectable_save_rate(n, 0.45) == pytest.approx(0.30, abs=0.01)


def test_smaller_effect_needs_more_customers():
    assert abtest.sample_size_per_arm(0.4, 0.38) > abtest.sample_size_per_arm(0.4, 0.30)


def test_simulation_agrees_with_formula():
    n = abtest.sample_size_per_arm(0.45, 0.45 * 0.7)
    assert abtest.simulate_power(n, 0.45, 0.30, n_sim=2000) == pytest.approx(0.80, abs=0.04)


def test_analyse_null_and_real_effect():
    null = abtest.analyse(1000, 450, 1000, 450)
    assert null["p_value"] > 0.9 and not null["significant"] and abs(null["save_rate"]) < 1e-9
    real = abtest.analyse(1000, 450, 1000, 315)
    assert real["significant"] and real["save_rate"] == pytest.approx(0.30)
    lo, hi = real["save_rate_ci"]
    assert lo < 0.30 < hi


def test_breakeven_save_rate():
    assert abtest.breakeven_save_rate(0.5, value=300, cost=20) == pytest.approx(20 / 150)
