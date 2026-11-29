"""Exploratory data analysis: who churns? Charts plus simple statistical tests.

    python -m src.eda

Writes reports/eda_summary.md and reports/figures/01a_churn_rates.png, 01b_numeric_distributions.png.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy import stats

from src.config import REPORTS_DIR, TABLES_DIR, TARGET
from src.data import load_clean
from src.features import FeatureBuilder
from src.plots import BLUE, INK2, MUTED, ORANGE, apply_style, headline, plt, save


def cramers_v(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    table = pd.crosstab(a, b)
    chi2, p, _, _ = stats.chi2_contingency(table)
    return float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))), float(p)


def main() -> None:
    apply_style()
    REPORTS_DIR.mkdir(exist_ok=True, parents=True)
    TABLES_DIR.mkdir(exist_ok=True, parents=True)
    raw = load_clean()
    df = FeatureBuilder().fit(raw).transform(raw)         # adds tenure_band etc. for the charts
    base = df[TARGET].mean()
    print(f"Rows {len(df):,}, columns {df.shape[1]}, churn rate {base:.2%}")
    print("Missing values per column (after cleaning, before filling):")
    miss = raw.isna().sum()
    print(miss[miss > 0].to_string() if miss.any() else "      none")

    # -------------------------------------------------- churn rate by category
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    panels = ["Contract", "InternetService", "PaymentMethod", "tenure_band", "TechSupport", "PaperlessBilling"]
    for ax, col in zip(axes.ravel(), panels):
        g = df.groupby(col)[TARGET].agg(["mean", "size"])
        g = g.sort_values("mean", ascending=True) if col != "tenure_band" else g.loc[["0-12", "13-24", "25-48", "49+"]]
        ax.barh(g.index.astype(str), g["mean"], color=[ORANGE if v > base else BLUE for v in g["mean"]], height=0.6)
        ax.axvline(base, color=INK2, ls="--", lw=1)
        for i, (v, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(v + 0.008, i, f"{v:.0%}  (n={n:,})", va="center", fontsize=8.5, color=INK2,
                    bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1.2))
        ax.set_xlim(0, min(1.0, g["mean"].max() * 1.45))
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", visible=False)
        ax.set_title(col, loc="left", fontsize=10.5, color=INK2)
    fig.suptitle(f"Churn rate by customer group (dashed line = overall {base:.1%}; orange = above average)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    save(fig, "01a_churn_rates.png")

    # ------------------------------------------------- numeric distributions
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        for val, color, label in ((0, BLUE, "Stayed"), (1, ORANGE, "Churned")):
            ax.hist(df.loc[df[TARGET] == val, col].dropna(), bins=30, density=True, alpha=0.6, color=color, label=label)
        ax.set_title(col, loc="left", fontsize=10.5, color=INK2)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="upper right")
    fig.suptitle("Churners are newer customers with higher monthly bills", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", y=1.0)
    save(fig, "01b_numeric_distributions.png")

    # ------------------------------------------------------------ statistics
    cat_cols = [c for c in ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
                            "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", "tenure_band"]]
    rows = []
    for c in cat_cols:
        v, p = cramers_v(df[c], df[TARGET])
        rows.append({"feature": c, "cramers_v": v, "p_value": p})
    assoc = pd.DataFrame(rows).sort_values("cramers_v", ascending=False)
    assoc.to_csv(TABLES_DIR / "eda_categorical_association.csv", index=False)

    num_rows = []
    for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
        a, b = df.loc[df[TARGET] == 1, c].dropna(), df.loc[df[TARGET] == 0, c].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        num_rows.append({"feature": c, "median_churned": a.median(), "median_stayed": b.median(),
                         "rank_biserial": 2 * u / (len(a) * len(b)) - 1, "p_value": p})
    num = pd.DataFrame(num_rows)
    num.to_csv(TABLES_DIR / "eda_numeric_tests.csv", index=False)

    fp = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
    md = f"""# Exploratory analysis

Rows: {len(df):,}. Overall churn rate: {base:.1%}. Blank TotalCharges values: {int(raw['TotalCharges'].isna().sum())}
(customers with tenure 0; filled with 0 inside `FeatureBuilder`).

## Categorical columns vs churn (chi-square test, Cramer's V = strength 0 to 1)

| Feature | Cramer's V | p-value |
|---|---|---|
""" + "\n".join(f"| {r.feature} | {r.cramers_v:.3f} | {fp(r.p_value)} |" for r in assoc.itertuples()) + f"""

## Numeric columns vs churn (Mann-Whitney U, rank-biserial effect size -1 to 1)

| Feature | Median churned | Median stayed | Rank-biserial | p-value |
|---|---|---|---|---|
""" + "\n".join(f"| {r.feature} | {r.median_churned:.1f} | {r.median_stayed:.1f} | {r.rank_biserial:.3f} | {fp(r.p_value)} |"
                for r in num.itertuples()) + """

Reading guide: with thousands of rows almost every p-value is tiny, so judge the SIZE of the effect
(Cramer's V about 0.1 small, 0.3 medium; rank-biserial about 0.1 small, 0.3 medium, 0.5 large).
These are associations, not causes. If the data came from `data/sample`, all of this is made up.
"""
    (REPORTS_DIR / "eda_summary.md").write_text(md, encoding="utf-8")
    print(assoc.head(6).round(3).to_string(index=False))
    print(num.round(3).to_string(index=False))
    print("Saved reports/eda_summary.md")


if __name__ == "__main__":
    main()
