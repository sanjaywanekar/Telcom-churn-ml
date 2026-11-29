"""Train, compare, tune, calibrate and evaluate churn models.

    python -m src.train            # full run (GridSearchCV), a few minutes
    python -m src.train --fast     # tiny grids, fewer bootstraps: a 1-2 minute smoke test
    python -m src.train --data path/to/file.csv

Order of work (the test set is touched only in step 6):
  1. stratified train/test split (80/20)
  2. cross-validate baselines and default models on the TRAIN part (5-fold, stratified)
  3. tune logistic regression, random forest and gradient boosting with GridSearchCV
  4. pick the model (one-standard-error rule), then decide whether to calibrate its probabilities,
     using out-of-fold predictions on the train part
  5. choose the decision threshold from business costs, again on out-of-fold predictions
  6. score everything ONCE on the test set, with bootstrap confidence intervals
  7. explain the model (permutation importance, logistic-regression odds ratios), save everything
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.metrics import brier_score_loss

from src import evaluate as ev
from src.config import (CUSTOMER_VALUE, CV_FOLDS, MODELS_DIR, N_BOOT, OFFER_COST, RANDOM_SEED, REPORTS_DIR,
                        SAVE_RATE, TABLES_DIR)
from src.data import load_clean, train_test
from src.pipeline import (NAME_GB, NAME_HGB, NAME_LGBM, NAME_LR, NAME_PRIOR, NAME_RF, NAME_RULE, NAME_XGB,
                          build_pipeline, model_names, param_grid)
from src.plots import AQUA, BLUE, MUTED, ORANGE, apply_style

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "brier": "neg_brier_score"}
MODELS = model_names()          # simplest first; used by the one-standard-error rule
MODEL_COLORS = {NAME_LR: BLUE, NAME_RF: ORANGE, NAME_GB: AQUA, NAME_HGB: "#8e6bd8", NAME_XGB: "#d4a017",
                NAME_LGBM: "#d6456b"}


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [fmt[c](r[c]) if c in fmt and pd.notna(r[c]) else ("" if pd.isna(r[c]) else str(r[c])) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cv_row(name: str, res: dict) -> dict:
    return {"model": name,
            "cv_roc_auc": res["test_roc_auc"].mean(), "cv_roc_auc_sd": res["test_roc_auc"].std(),
            "cv_pr_auc": res["test_pr_auc"].mean(), "cv_pr_auc_sd": res["test_pr_auc"].std(),
            "cv_brier": -res["test_brier"].mean()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="tiny grids and fewer bootstraps (smoke test)")
    ap.add_argument("--no-tune", action="store_true", help="skip GridSearchCV, use default models")
    ap.add_argument("--data", default=None, help="path to the churn CSV (default: data/raw, else sample)")
    args = ap.parse_args()
    t0 = time.time()
    apply_style()
    for d in (MODELS_DIR, REPORTS_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ 1. split
    df = load_clean(args.data)
    Xtr, Xte, ytr, yte, id_tr, id_te = train_test(df)
    base_tr, base_te = ytr.mean(), yte.mean()
    print(f"\nRows: {len(df):,}  (train {len(Xtr):,} | test {len(Xte):,})")
    print(f"Churn rate: train {base_tr:.2%} | test {base_te:.2%}  (stratified split keeps them equal)")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # ------------------------------------------- 2. cross-validate baselines + defaults
    print(f"\n[1/6] Cross-validation of baselines and default models ({CV_FOLDS}-fold, train part only)")
    cv_rows, fitted = [], {}
    for name in (NAME_PRIOR, NAME_RULE, *MODELS):
        res = cross_validate(build_pipeline(name), Xtr, ytr, cv=cv, scoring=SCORING, n_jobs=-1)
        cv_rows.append(cv_row(name + (" (default)" if name in MODELS else ""), res))
        r = cv_rows[-1]
        print(f"      {r['model']:<42} ROC-AUC {r['cv_roc_auc']:.3f} +/- {r['cv_roc_auc_sd']:.3f}   PR-AUC {r['cv_pr_auc']:.3f}")

    # ------------------------------------------------------ 3. GridSearchCV
    tuned: dict[str, GridSearchCV] = {}
    if args.no_tune:
        print("\n[2/6] Tuning skipped (--no-tune): default models are used")
        for name in MODELS:
            tuned[name] = None
    else:
        print("\n[2/6] GridSearchCV (scoring: ROC-AUC, same 5 folds)")
        for name in MODELS:
            grid = param_grid(name, args.fast)
            n_combo = int(np.prod([len(v) for v in grid.values()]))
            gs = GridSearchCV(build_pipeline(name), grid, cv=cv, scoring=SCORING, refit="roc_auc", n_jobs=-1)
            gs.fit(Xtr, ytr)
            tuned[name] = gs
            i = gs.best_index_
            res = gs.cv_results_
            cv_rows.append({"model": f"{name} (tuned)", "cv_roc_auc": res["mean_test_roc_auc"][i],
                            "cv_roc_auc_sd": res["std_test_roc_auc"][i], "cv_pr_auc": res["mean_test_pr_auc"][i],
                            "cv_pr_auc_sd": res["std_test_pr_auc"][i], "cv_brier": -res["mean_test_brier"][i],
                            "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                                                      default=str)})
            r = cv_rows[-1]
            print(f"      {name:<22} {n_combo:>3} combos  ROC-AUC {r['cv_roc_auc']:.3f} +/- {r['cv_roc_auc_sd']:.3f}   best: {r['best_params']}")
    cv_df = pd.DataFrame(cv_rows)

    def candidate_cv(name):
        key = f"{name} (tuned)" if tuned[name] is not None else f"{name} (default)"
        return cv_df.loc[cv_df["model"] == key].iloc[0]

    def candidate_est(name):
        return tuned[name].best_estimator_ if tuned[name] is not None else build_pipeline(name).fit(Xtr, ytr)

    # ------------------------------------------- 4. choose model + calibration
    print("\n[3/6] Choosing the model (one-standard-error rule) and checking calibration")
    scores = {n: candidate_cv(n) for n in MODELS}
    best_name = max(scores, key=lambda n: scores[n]["cv_roc_auc"])
    se = scores[best_name]["cv_roc_auc_sd"] / np.sqrt(CV_FOLDS)
    chosen = next(n for n in MODELS if scores[n]["cv_roc_auc"] >= scores[best_name]["cv_roc_auc"] - se)
    print(f"      best CV ROC-AUC: {best_name} ({scores[best_name]['cv_roc_auc']:.4f}); "
          f"within 1 SE ({se:.4f}) the simplest is: {chosen}")
    base_est = candidate_est(chosen)

    oof = {"No calibration": cross_val_predict(clone(base_est), Xtr, ytr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(clone(base_est), method=method, cv=3)
        oof[f"{method} calibration"] = cross_val_predict(cal, Xtr, ytr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    oof_brier = {k: brier_score_loss(ytr, v) for k, v in oof.items()}
    for k, v in oof_brier.items():
        print(f"      out-of-fold Brier score, {k:<20} {v:.4f}   (lower is better)")
    cal_choice = min(oof_brier, key=oof_brier.get)
    if cal_choice == "No calibration":
        final_est, final_label = base_est, chosen
    else:
        method = cal_choice.split()[0]
        final_est = CalibratedClassifierCV(clone(base_est), method=method, cv=3).fit(Xtr, ytr)
        final_label = f"{chosen} + {method} calibration"
    print(f"      FINAL MODEL: {final_label}")

    # ----------------------------------------------------- 5. threshold
    print("\n[4/6] Decision threshold from business costs (out-of-fold training predictions)")
    p_oof = oof[cal_choice]
    curve = ev.threshold_curve(ytr, p_oof)
    chosen_t = float(curve.loc[curve["profit"].idxmax(), "threshold"])
    theory_t = ev.break_even_probability()
    f1_t = float(curve.loc[curve["f1"].idxmax(), "threshold"])
    print(f"      profit-maximising threshold {chosen_t:.2f} | break-even probability {theory_t:.2f} "
          f"(= cost / (save rate x value)) | F1-maximising threshold {f1_t:.2f}")

    # ------------------------------------------------------- 6. test set
    print("\n[5/6] Scoring on the held-out test set (first and only time)")
    models_test = {NAME_PRIOR: build_pipeline(NAME_PRIOR).fit(Xtr, ytr),
                   NAME_RULE: build_pipeline(NAME_RULE).fit(Xtr, ytr)}
    for n in MODELS:
        models_test[f"{n} (tuned)" if tuned[n] is not None else f"{n} (default)"] = candidate_est(n)
    models_test[f"FINAL: {final_label}"] = final_est
    probs = {k: m.predict_proba(Xte)[:, 1] for k, m in models_test.items()}
    test_df = pd.DataFrame([ev.score_row(k, yte, p) for k, p in probs.items()])
    n_boot = 200 if args.fast else N_BOOT
    for k, p in probs.items():
        if k == NAME_PRIOR:
            continue
        a, b = ev.bootstrap_ci(yte, p, n_boot)
        i = test_df.index[test_df["model"] == k][0]
        test_df.loc[i, ["roc_auc_lo", "roc_auc_hi"]] = a
        test_df.loc[i, ["pr_auc_lo", "pr_auc_hi"]] = b
    for _, r in test_df.iterrows():
        ci = f" (95% CI {r['roc_auc_lo']:.3f}-{r['roc_auc_hi']:.3f})" if pd.notna(r.get("roc_auc_lo")) else ""
        print(f"      {r['model']:<48} ROC-AUC {r['roc_auc']:.3f}{ci}   PR-AUC {r['pr_auc']:.3f}   Brier {r['brier']:.3f}")
    print(f"      (no-skill reference: ROC-AUC 0.500, PR-AUC {base_te:.3f} = the churn rate)")

    final_key = f"FINAL: {final_label}"
    p_final = probs[final_key]
    topk = ev.topk_table(yte, p_final)
    strategies = ev.strategy_table(yte, p_final, chosen_t)
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(yte, p_final >= chosen_t).ravel()
    print(topk.round(3).to_string(index=False))
    print(strategies.round(1).to_string(index=False))

    # -------------------------------------------------- 7. explain + save
    print("\n[6/6] Explanations, charts, saving")
    imp_res = permutation_importance(final_est, Xte, yte, scoring="roc_auc", n_repeats=5 if args.fast else 10,
                                     random_state=RANDOM_SEED, n_jobs=-1)
    imp = (pd.DataFrame({"feature": Xte.columns, "importance": imp_res.importances_mean, "std": imp_res.importances_std})
           .sort_values("importance", ascending=False).reset_index(drop=True))
    print(imp.head(8).round(4).to_string(index=False))

    lr_pipe = candidate_est(NAME_LR)
    names = lr_pipe[:-1].get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coef": lr_pipe.named_steps["clf"].coef_[0]})
    coefs["odds_ratio"] = np.exp(coefs["coef"])
    coefs = coefs.sort_values("odds_ratio", ascending=False).reset_index(drop=True)

    suffix = lambda n: "tuned" if tuned[n] is not None else "default"
    colors = {NAME_RULE: MUTED, **{f"{n} ({suffix(n)})": MODEL_COLORS[n] for n in MODELS}}
    plot_probs = {k: probs[k] for k in colors}
    comp = cv_df.merge(test_df, on="model", how="outer")
    ev.fig_model_comparison(cv_df)
    ev.fig_roc_pr(yte, plot_probs, test_df, colors, base_te)
    cal_curves = {"No calibration": models_test[f"{chosen} (tuned)" if tuned[chosen] is not None else f"{chosen} (default)"].predict_proba(Xte)[:, 1]}
    if cal_choice != "No calibration":
        cal_curves[cal_choice.capitalize()] = p_final
    ev.fig_calibration(yte, cal_curves, p_final, final_label)
    ev.fig_threshold(curve, chosen_t, theory_t)
    ev.fig_confusion(yte, p_final, chosen_t)
    ev.fig_importance(imp, f"Permutation importance, {final_label}, test data (bars: mean, whiskers: 1 SD)")
    ev.fig_odds(coefs)

    comp.to_csv(TABLES_DIR / "model_comparison.csv", index=False)
    topk.to_csv(TABLES_DIR / "topk_lift.csv", index=False)
    strategies.to_csv(TABLES_DIR / "strategy_profit.csv", index=False)
    curve.to_csv(TABLES_DIR / "threshold_curve.csv", index=False)
    imp.to_csv(TABLES_DIR / "permutation_importance.csv", index=False)
    coefs.to_csv(TABLES_DIR / "logistic_odds_ratios.csv", index=False)
    joblib.dump(final_est, MODELS_DIR / "churn_model.joblib")
    preds = pd.DataFrame({"customerID": id_te.to_numpy(), "churn": yte})
    for k, p in probs.items():
        preds["p: " + k] = p
    preds.to_csv(TABLES_DIR / "test_predictions.csv", index=False)       # the dashboard reads this

    final_row = test_df.loc[test_df["model"] == final_key].iloc[0]
    meta = {
        "final_model": final_label, "threshold": chosen_t, "break_even_probability": theory_t,
        "f1_threshold": f1_t, "models_compared": MODELS, "final_key": final_key,
        "test_prediction_file": "reports/tables/test_predictions.csv", "n_rows": int(len(df)), "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "churn_rate_train": float(base_tr), "churn_rate_test": float(base_te),
        "test_roc_auc": float(final_row["roc_auc"]), "test_pr_auc": float(final_row["pr_auc"]),
        "assumptions": {"offer_cost": OFFER_COST, "customer_value": CUSTOMER_VALUE, "save_rate": SAVE_RATE},
        "confusion_at_threshold": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "synthetic_data_warning": "Results from data/sample are made up; never quote them.",
    }
    (REPORTS_DIR / "churn_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    pct, f3 = (lambda v: f"{v:.1%}"), (lambda v: f"{v:.3f}")
    show = comp.copy()
    show["Test ROC-AUC (95% CI)"] = [f"{r.roc_auc:.3f} ({r.roc_auc_lo:.3f}-{r.roc_auc_hi:.3f})" if pd.notna(r.roc_auc_lo)
                                     else (f"{r.roc_auc:.3f}" if pd.notna(r.roc_auc) else "") for r in show.itertuples()]
    show["Test PR-AUC (95% CI)"] = [f"{r.pr_auc:.3f} ({r.pr_auc_lo:.3f}-{r.pr_auc_hi:.3f})" if pd.notna(r.pr_auc_lo)
                                    else (f"{r.pr_auc:.3f}" if pd.notna(r.pr_auc) else "") for r in show.itertuples()]
    show = show.rename(columns={"model": "Model", "cv_roc_auc": "CV ROC-AUC", "cv_pr_auc": "CV PR-AUC", "brier": "Test Brier"})
    summary = f"""# Churn prediction: results

Rows: {len(df):,} (train {len(Xtr):,} | test {len(Xte):,}); churn rate train {base_tr:.2%}, test {base_te:.2%}.
A model with no skill scores ROC-AUC 0.500 and PR-AUC equal to the churn rate ({base_te:.3f}).

**Final model:** {final_label}. Chosen with the one-standard-error rule on cross-validated ROC-AUC
(simplest model within one standard error of the best), then calibrated only if that lowered the
out-of-fold Brier score ({', '.join(f'{k}: {v:.4f}' for k, v in oof_brier.items())}).

## Model comparison

CV = 5-fold stratified cross-validation on the training part. Test = the 20% hold-out, scored once.
Intervals are bootstrap 95% intervals over test customers.

{md_table(show[['Model', 'CV ROC-AUC', 'CV PR-AUC', 'Test ROC-AUC (95% CI)', 'Test PR-AUC (95% CI)', 'Test Brier']], {'CV ROC-AUC': f3, 'CV PR-AUC': f3, 'Test Brier': f3})}

## Who to contact (illustrative business assumptions)

Assumptions (edit in `src/config.py`): a contact costs {OFFER_COST:g}; if the customer was really going to
leave, the offer works with probability {SAVE_RATE:.0%} and keeps {CUSTOMER_VALUE:g} of future margin.
With calibrated probabilities the break-even is p > {theory_t:.2f}. The profit-maximising threshold on
out-of-fold training predictions is **{chosen_t:.2f}**; on the test set it gives TP {tp}, FP {fp}, FN {fn}, TN {tn}.

{md_table(strategies, {'profit_per_1000_customers': lambda v: f'{v:,.0f}'})}

If only the riskiest customers can be contacted:

{md_table(topk.rename(columns={'contact_top_pct': 'Contact top %', 'customers_contacted': 'Contacted', 'churners_reached': 'Churners reached', 'precision': 'Precision', 'recall': 'Recall', 'lift_vs_random': 'Lift'}), {'Precision': pct, 'Recall': pct, 'Lift': lambda v: f'{v:.1f}x'})}

## Most important features (permutation importance, drop in test ROC-AUC)

{md_table(imp.head(10).rename(columns={'feature': 'Feature', 'importance': 'Importance', 'std': 'SD'}), {'Importance': lambda v: f'{v:.4f}', 'SD': lambda v: f'{v:.4f}'})}

## Notes (read before quoting any number)

* The split is stratified random, not by time, because the public file has no dates. A deployed
  model would face a future that differs from its past, so expect real-world scores to be a little lower.
* Importance and odds ratios show **association**, not cause. Month-to-month contracts predict churn;
  that does not prove that moving people to yearly contracts would stop them leaving.
* The business numbers are assumptions, not facts. Change them and re-run to see the threshold move.
* If the data came from `data/sample`, everything above is made up. Never quote it.
"""
    (REPORTS_DIR / "churn_summary.md").write_text(summary, encoding="utf-8")
    print(f"      saved reports/churn_summary.md, models/churn_model.joblib")
    print(f"\nDone in {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    main()
