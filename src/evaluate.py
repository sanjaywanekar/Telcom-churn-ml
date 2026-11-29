"""Evaluation helpers: metrics with confidence intervals, business profit, thresholds, charts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)

from src.config import CUSTOMER_VALUE, OFFER_COST, RANDOM_SEED, SAVE_RATE
from src.plots import AQUA, BASELINE, BLUE, INK2, MUTED, ORANGE, headline, plt, save


# ------------------------------------------------------------------ metrics
def score_row(name: str, y, p) -> dict:
    return {"model": name, "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}


def bootstrap_ci(y, p, n_boot: int, seed: int = RANDOM_SEED):
    """95% percentile bootstrap intervals for ROC-AUC and PR-AUC (resample the test rows)."""
    rng = np.random.default_rng(seed)
    n, aucs, aps = len(y), [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5]), np.percentile(aps, [2.5, 97.5])


def topk_table(y, p, fractions=(0.05, 0.10, 0.20, 0.30)) -> pd.DataFrame:
    """If the retention team can only contact the riskiest X% of customers, what do they get?"""
    order = np.argsort(-p, kind="stable")
    n, base, total = len(y), y.mean(), y.sum()
    rows = []
    for f in fractions:
        k = max(1, int(round(n * f)))
        caught = int(y[order[:k]].sum())
        rows.append({"contact_top_pct": int(round(f * 100)), "customers_contacted": k, "churners_reached": caught,
                     "precision": caught / k, "recall": caught / total, "lift_vs_random": caught / k / base})
    return pd.DataFrame(rows)


# --------------------------------------------------------- business thresholds
def profit(y, p, threshold: float) -> float:
    """Net profit of contacting every customer with p >= threshold (see config.py for the logic)."""
    contact = p >= threshold
    tp = int((contact & (y == 1)).sum())
    fp = int((contact & (y == 0)).sum())
    return tp * (SAVE_RATE * CUSTOMER_VALUE - OFFER_COST) - fp * OFFER_COST


def threshold_curve(y, p, grid=None) -> pd.DataFrame:
    grid = np.round(np.arange(0.02, 0.98, 0.01), 2) if grid is None else grid
    rows = []
    for t in grid:
        contact = p >= t
        tp = int((contact & (y == 1)).sum())
        fp = int((contact & (y == 0)).sum())
        fn = int(((~contact) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if tp and prec + rec else 0.0
        rows.append({"threshold": t, "contacted": tp + fp, "precision": prec, "recall": rec, "f1": f1,
                     "profit": profit(y, p, t), "profit_per_1000": 1000 * profit(y, p, t) / len(y)})
    return pd.DataFrame(rows)


def break_even_probability() -> float:
    """With CALIBRATED probabilities, contact a customer when p * SAVE_RATE * VALUE > OFFER_COST."""
    return OFFER_COST / (SAVE_RATE * CUSTOMER_VALUE)


def strategy_table(y, p, threshold: float) -> pd.DataFrame:
    n = len(y)
    rows = []
    for label, t in (("Contact nobody", 1.01), ("Contact everybody", 0.0),
                     ("Model, default threshold 0.50", 0.50), (f"Model, chosen threshold {threshold:.2f}", threshold)):
        contact = p >= t
        rows.append({"strategy": label, "customers_contacted": int(contact.sum()),
                     "churners_reached": int((contact & (y == 1)).sum()),
                     "profit_per_1000_customers": 1000 * profit(y, p, t) / n})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- charts
def fig_roc_pr(y, probs: dict[str, np.ndarray], test_df: pd.DataFrame, colors: dict[str, str], base_rate: float):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for name, p in probs.items():
        row = test_df.loc[test_df["model"] == name].iloc[0]
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        a1.plot(fpr, tpr, color=colors[name], lw=2, label=f"{name} ({row['roc_auc']:.3f})")
        a2.plot(rec, prec, color=colors[name], lw=2, drawstyle="steps-post", label=f"{name} ({row['pr_auc']:.3f})")
    a1.plot([0, 1], [0, 1], color=BASELINE, ls="--", lw=1, label="No skill (0.500)")
    a2.axhline(base_rate, color=BASELINE, ls="--", lw=1, label=f"No skill ({base_rate:.3f} = churn rate)")
    a1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", xlim=(0, 1), ylim=(0, 1.01))
    a2.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    a1.set_title("ROC curve (AUC in brackets)", loc="left", fontsize=10.5, color=INK2)
    a2.set_title("Precision-recall curve (average precision in brackets)", loc="left", fontsize=10.5, color=INK2)
    a1.legend(loc="lower right", fontsize=8.5)
    a2.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Churn prediction: models compared on the held-out test set", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.0)
    save(fig, "03_roc_pr.png")


def fig_calibration(y, curves: dict[str, np.ndarray], hist_p: np.ndarray, hist_label: str):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.7), gridspec_kw={"width_ratios": [1.2, 1]})
    palette = [ORANGE, BLUE, AQUA]
    lim = 0.05
    for (name, p), c in zip(curves.items(), palette):
        frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        lim = max(lim, frac.max(), mean_pred.max())
        a1.plot(mean_pred, frac, color=c, lw=2, marker="o", ms=5, label=name)
    lim *= 1.08
    a1.plot([0, lim], [0, lim], color=BASELINE, ls="--", lw=1, label="Perfectly calibrated")
    a1.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted churn probability (bin average)",
           ylabel="Observed share who churned")
    for ax in (a1,):
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a1.set_title("Reliability curve: do predicted probabilities match reality?", loc="left", fontsize=10.5, color=INK2)
    a1.legend(loc="upper left", fontsize=8.5)
    a2.hist(hist_p, bins=25, color=BLUE, alpha=0.9)
    a2.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a2.set(xlabel="Predicted churn probability", ylabel="Customers")
    a2.set_title(f"How the predictions are spread ({hist_label})", loc="left", fontsize=10.5, color=INK2)
    a2.grid(axis="x", visible=False)
    fig.suptitle("Calibration check on the test set", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    save(fig, "04_calibration.png")


def fig_threshold(curve: pd.DataFrame, chosen: float, theory: float):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.7))
    a1.plot(curve["threshold"], curve["profit_per_1000"], color=BLUE, lw=2.2)
    a1.axhline(0, color=BASELINE, lw=1)
    a1.axvline(chosen, color=ORANGE, lw=1.6, ls="--", label=f"Chosen threshold {chosen:.2f}")
    a1.axvline(theory, color=AQUA, lw=1.6, ls=":", label=f"Break-even probability {theory:.2f}")
    a1.set(xlabel="Contact customers whose churn probability is at least...", ylabel="Net profit per 1,000 customers (currency units)")
    a1.set_title("Profit by decision threshold (training data, out-of-fold)", loc="left", fontsize=10.5, color=INK2)
    a1.legend(loc="upper right", fontsize=8.5)
    a2.plot(curve["threshold"], curve["precision"], color=BLUE, lw=2, label="Precision")
    a2.plot(curve["threshold"], curve["recall"], color=ORANGE, lw=2, label="Recall")
    a2.axvline(chosen, color=ORANGE, lw=1.2, ls="--")
    a2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a2.set(xlabel="Decision threshold", ylim=(0, 1.02))
    a2.set_title("Precision and recall trade off", loc="left", fontsize=10.5, color=INK2)
    a2.legend(loc="center right", fontsize=8.5)
    fig.suptitle("Choosing who to contact: a business decision, not 0.50 by default", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", y=1.0)
    save(fig, "05_threshold.png")


def fig_confusion(y, p, threshold: float):
    cm = confusion_matrix(y, p >= threshold)
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.7))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]:.0%} of row", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else INK2, fontsize=11)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actually stayed", "Actually churned"])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    headline(ax, "Confusion matrix on the test set", f"Threshold {threshold:.2f}; rows add to 100%")
    save(fig, "06_confusion_matrix.png")


def fig_importance(imp: pd.DataFrame, title: str, top: int = 12):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(d) + 1.9))
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color=BLUE, height=0.6,
            error_kw={"ecolor": MUTED, "lw": 1, "capsize": 2})
    ax.axvline(0, color=BASELINE, lw=1)
    ax.set_xlabel("Drop in ROC-AUC when the column is shuffled (higher = more important)")
    ax.grid(axis="y", visible=False)
    headline(ax, "What drives the churn prediction?", title)
    save(fig, "07_importance.png")


def fig_odds(coefs: pd.DataFrame, n_each: int = 9):
    d = pd.concat([coefs.head(n_each), coefs.tail(n_each)]).drop_duplicates("feature")
    d = d.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(8.8, 0.36 * len(d) + 1.9))
    colors = [ORANGE if v > 1 else BLUE for v in d["odds_ratio"]]
    ax.barh(d["feature"], d["odds_ratio"] - 1, left=1, color=colors, height=0.62)
    ax.axvline(1, color=INK2, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio (log scale): above 1 raises churn odds, below 1 lowers them")
    ax.grid(axis="y", visible=False)
    headline(ax, "Logistic regression: what moves the odds of churn?",
             "Numeric columns: per +1 standard deviation. Category levels: that level versus everyone else")
    save(fig, "08_odds_ratios.png")


def fig_model_comparison(comp: pd.DataFrame):
    d = comp.dropna(subset=["cv_roc_auc"]).copy()
    d = d.sort_values("cv_roc_auc")
    fig, ax = plt.subplots(figsize=(9.2, 0.5 * len(d) + 1.9))
    colors = [MUTED if ("churn rate" in m or "Rule" in m) else (AQUA if "tuned" in m else BLUE) for m in d["model"]]
    ax.barh(d["model"], d["cv_roc_auc"], xerr=d["cv_roc_auc_sd"], color=colors, height=0.6,
            error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
    ax.set_xlim(0.45, max(d["cv_roc_auc"]) + 0.06)
    for y_, (v, s) in enumerate(zip(d["cv_roc_auc"], d["cv_roc_auc_sd"])):
        ax.text(v + s + 0.004, y_, f"{v:.3f}", va="center", fontsize=9, color=INK2)
    ax.set_xlabel("Cross-validated ROC-AUC (5 folds, training data only; whiskers = 1 SD across folds)")
    ax.grid(axis="y", visible=False)
    headline(ax, "Model comparison by cross-validation", "Grey = baselines, blue = defaults, green = tuned with GridSearchCV")
    save(fig, "02_cv_comparison.png")
