"""A/B test design for the retention offer: how do we measure the REAL save rate?

The profit analysis in `train.py` ASSUMES that an offer saves 30% of would-be churners. That number
is a guess. A randomised experiment replaces the guess with a measurement:

  1. Take customers the model flags (probability >= threshold).
  2. Randomly split them: TREATMENT gets the offer, CONTROL gets nothing (a hold-out).
  3. After a fixed follow-up window (for example 90 days) count who churned in each group.
  4. save rate = (churn rate in control - churn rate in treatment) / churn rate in control
     = the share of would-be churners the offer prevented.

This module answers the planning questions: how many customers per group, how long it takes, what
effect is detectable, and afterwards how to analyse the result.

    python -m src.abtest                                   # plan with defaults from the trained model
    python -m src.abtest --baseline 0.45 --save-rate 0.25 --weekly 400
    python -m src.abtest --result 1200 540 1200 430       # analyse: n_control churned_control n_treat churned_treat
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.config import CUSTOMER_VALUE, FIGURES_DIR, OFFER_COST, RANDOM_SEED, REPORTS_DIR, SAVE_RATE, TABLES_DIR


# ------------------------------------------------------------------- planning
def treated_rate(p_control: float, save_rate: float) -> float:
    """Churn rate in the treatment group if the offer saves `save_rate` of would-be churners."""
    return p_control * (1.0 - save_rate)


def sample_size_per_arm(p_control: float, p_treat: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Customers needed in EACH group to detect p_control vs p_treat (two-sided test of two proportions).

        n = ( z_{1-a/2} * sqrt(2 * pbar * (1-pbar)) + z_{power} * sqrt(p1(1-p1) + p2(1-p2)) )^2 / (p1 - p2)^2
    """
    if not (0 < p_treat < p_control < 1):
        raise ValueError("need 0 < p_treat < p_control < 1")
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p_control + p_treat) / 2
    num = z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p_control * (1 - p_control) + p_treat * (1 - p_treat))
    return int(math.ceil(num ** 2 / (p_control - p_treat) ** 2))


def power_for_n(n_per_arm: int, p_control: float, p_treat: float, alpha: float = 0.05) -> float:
    """Probability that the test detects the effect if it is real, with n customers per group."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    pbar = (p_control + p_treat) / 2
    se0 = math.sqrt(2 * pbar * (1 - pbar) / n_per_arm)
    se1 = math.sqrt((p_control * (1 - p_control) + p_treat * (1 - p_treat)) / n_per_arm)
    return float(stats.norm.cdf((abs(p_control - p_treat) - z_a * se0) / se1))


def minimum_detectable_save_rate(n_per_arm: int, p_control: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest save rate the test can reliably detect with n customers per group."""
    f = lambda s: power_for_n(n_per_arm, p_control, treated_rate(p_control, s), alpha) - power
    if f(0.999) < 0:
        return float("nan")                      # even a huge effect would not be detected
    return float(optimize.brentq(f, 1e-4, 0.999))


def weeks_needed(n_per_arm: int, eligible_per_week: int, follow_up_weeks: int = 12) -> float:
    """Calendar time: enrol 2 x n customers at `eligible_per_week`, then wait for the follow-up window."""
    return 2 * n_per_arm / max(eligible_per_week, 1) + follow_up_weeks


def breakeven_save_rate(p_control: float, value: float = CUSTOMER_VALUE, cost: float = OFFER_COST) -> float:
    """Offer pays for itself when  p_control * save_rate * value > cost."""
    return cost / (p_control * value)


def plan_table(p_control: float, save_rates=(0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
               powers=(0.80, 0.90), alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for s in save_rates:
        p_t = treated_rate(p_control, s)
        row = {"true_save_rate": s, "control_churn": p_control, "treatment_churn": p_t}
        for pw in powers:
            row[f"n_per_group_power_{int(pw * 100)}"] = sample_size_per_arm(p_control, p_t, alpha, pw)
        rows.append(row)
    return pd.DataFrame(rows)


def simulate_power(n_per_arm: int, p_control: float, save_rate: float, alpha: float = 0.05,
                   n_sim: int = 4000, seed: int = RANDOM_SEED) -> float:
    """Monte-Carlo check of the formula: run the experiment n_sim times and count significant results."""
    rng = np.random.default_rng(seed)
    p_t = treated_rate(p_control, save_rate)
    c = rng.binomial(n_per_arm, p_control, n_sim)
    t = rng.binomial(n_per_arm, p_t, n_sim)
    hits = 0
    for ci, ti in zip(c, t):
        pooled = (ci + ti) / (2 * n_per_arm)
        se = math.sqrt(2 * pooled * (1 - pooled) / n_per_arm) if 0 < pooled < 1 else float("inf")
        z = (ci - ti) / n_per_arm / se if se else 0.0
        hits += (z > 0) and (2 * (1 - stats.norm.cdf(abs(z))) < alpha)
    return hits / n_sim


# ------------------------------------------------------------------- analysis
def analyse(n_control: int, churned_control: int, n_treat: int, churned_treat: int,
            alpha: float = 0.05, n_boot: int = 5000, seed: int = RANDOM_SEED,
            value: float = CUSTOMER_VALUE, cost: float = OFFER_COST) -> dict:
    """Analyse a finished experiment. Returns rates, test, intervals and the implied save rate."""
    pc, pt = churned_control / n_control, churned_treat / n_treat
    diff = pc - pt                                              # positive = fewer churners with the offer
    pooled = (churned_control + churned_treat) / (n_control + n_treat)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / n_control + 1 / n_treat))
    z = diff / se0 if se0 else 0.0
    p_value = float(2 * (1 - stats.norm.cdf(abs(z))))
    se1 = math.sqrt(pc * (1 - pc) / n_control + pt * (1 - pt) / n_treat)
    zc = stats.norm.ppf(1 - alpha / 2)
    rng = np.random.default_rng(seed)
    bc = rng.binomial(n_control, pc, n_boot) / n_control
    bt = rng.binomial(n_treat, pt, n_boot) / n_treat
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.where(bc > 0, (bc - bt) / bc, np.nan)
    lo, hi = np.nanpercentile(sr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    save_rate = diff / pc if pc else float("nan")
    be = breakeven_save_rate(pc, value, cost) if pc else float("nan")
    profit_per_customer = pc * save_rate * value - cost if pc else float("nan")
    return {"control_churn": pc, "treatment_churn": pt, "absolute_reduction": diff,
            "reduction_ci": (diff - zc * se1, diff + zc * se1), "z": z, "p_value": p_value,
            "significant": bool(p_value < alpha and diff > 0),
            "save_rate": float(save_rate), "save_rate_ci": (float(lo), float(hi)),
            "breakeven_save_rate": float(be),
            "pays_for_itself": bool(save_rate > be), "ci_excludes_breakeven": bool(lo > be),
            "profit_per_contacted_customer": float(profit_per_customer)}


def design_notes() -> list[str]:
    return [
        "Randomise at the customer level, only among customers the model flags (probability above the threshold).",
        "Keep a control group that gets NO offer; comparing with customers the model did not flag is not a fair test.",
        "Fix the sample size, the follow-up window (for example 90 days) and the primary metric (churn in the window) BEFORE starting.",
        "Do not stop early because the result 'looks good'; repeated peeking inflates false positives. Analyse once, at the end.",
        "Check balance: control and treatment should look alike on tenure, contract and charges (randomisation check).",
        "Measure other harms too: complaints, discounts given to customers who would have stayed anyway, later churn.",
        "The result applies to the flagged population and to this offer; a different offer needs its own test.",
    ]


def _fmt(v: float) -> str:
    return "n/a" if v != v else f"{v:.1%}"


def _default_baseline() -> float:
    """Churn rate among customers above the threshold (precision) from the trained model, else 0.45."""
    try:
        m = json.loads((REPORTS_DIR / "churn_metrics.json").read_text(encoding="utf-8"))["confusion_at_threshold"]
        return m["tp"] / (m["tp"] + m["fp"])
    except Exception:
        return 0.45


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=float, default=None, help="expected churn rate of flagged customers WITHOUT an offer")
    ap.add_argument("--save-rate", type=float, default=SAVE_RATE, help="save rate you hope for (default: config)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--weekly", type=int, default=300, help="flagged customers available per week")
    ap.add_argument("--follow-up-weeks", type=int, default=12)
    ap.add_argument("--result", nargs=4, type=int, metavar=("N_CONTROL", "CHURNED_CONTROL", "N_TREAT", "CHURNED_TREAT"),
                    help="analyse a finished experiment instead of planning one")
    args = ap.parse_args()

    if args.result:
        r = analyse(*args.result, alpha=args.alpha)
        print("\nA/B test result")
        print(f"  control churn   {_fmt(r['control_churn'])}   treatment churn {_fmt(r['treatment_churn'])}")
        print(f"  absolute reduction {_fmt(r['absolute_reduction'])}  (95% CI {_fmt(r['reduction_ci'][0])} to {_fmt(r['reduction_ci'][1])}),  p = {r['p_value']:.4f}")
        print(f"  measured save rate {_fmt(r['save_rate'])}  (95% CI {_fmt(r['save_rate_ci'][0])} to {_fmt(r['save_rate_ci'][1])})")
        print(f"  break-even save rate {_fmt(r['breakeven_save_rate'])}  -> offer {'pays for itself' if r['pays_for_itself'] else 'does NOT pay for itself'} "
              f"({'clearly' if r['ci_excludes_breakeven'] else 'not clearly: the interval includes break-even'})")
        print(f"  profit per contacted customer: {r['profit_per_contacted_customer']:.1f}")
        return

    p_c = args.baseline if args.baseline else _default_baseline()
    p_t = treated_rate(p_c, args.save_rate)
    n = sample_size_per_arm(p_c, p_t, args.alpha, args.power)
    print(f"\nPlanning an A/B test (alpha {args.alpha}, power {args.power:.0%})")
    print(f"  flagged customers' expected churn without an offer: {_fmt(p_c)}")
    print(f"  hoped-for save rate {_fmt(args.save_rate)} -> treatment churn {_fmt(p_t)}")
    print(f"  customers needed per group: {n:,}   (total {2 * n:,})")
    print(f"  at {args.weekly} flagged customers a week plus {args.follow_up_weeks} weeks follow-up: "
          f"about {weeks_needed(n, args.weekly, args.follow_up_weeks):.0f} weeks")
    print(f"  smallest save rate this size can detect: {_fmt(minimum_detectable_save_rate(n, p_c, args.alpha, args.power))}")
    print(f"  break-even save rate (offer covers its cost): {_fmt(breakeven_save_rate(p_c))}")
    print(f"  simulated power check: {simulate_power(n, p_c, args.save_rate, args.alpha):.0%} (should be close to {args.power:.0%})")
    table = plan_table(p_c, alpha=args.alpha)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "abtest_plan.csv", index=False)
    print("\nSample size per group for other true save rates:")
    print(table.round(3).to_string(index=False))
    print("\nDesign checklist:")
    for line in design_notes():
        print("  -", line)
    _plot(p_c, args.alpha)


def _plot(p_c: float, alpha: float) -> None:
    from src.plots import BLUE, ORANGE, apply_style, headline, plt, save
    apply_style()
    s = np.linspace(0.08, 0.6, 60)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for pw, color in ((0.8, BLUE), (0.9, ORANGE)):
        ax.plot(s, [sample_size_per_arm(p_c, treated_rate(p_c, x), alpha, pw) for x in s], color=color, lw=2.2,
                label=f"Power {pw:.0%}")
    ax.set_yscale("log")
    ax.set_xlabel("True save rate of the offer")
    ax.set_ylabel("Customers needed per group (log scale)")
    ax.xaxis.set_major_formatter(__import__("matplotlib.ticker", fromlist=["PercentFormatter"]).PercentFormatter(1.0, decimals=0))
    ax.legend()
    headline(ax, "Smaller effects need far more customers", f"Control churn {p_c:.0%}, significance level {alpha}")
    save(fig, "09_abtest_sample_size.png")


if __name__ == "__main__":
    main()
