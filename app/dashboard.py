"""Streamlit dashboard for the Telco churn project.

    streamlit run app/dashboard.py

Run `python -m src.train` first (it creates models/ and reports/). Tabs:
Overview | Models | Business | Score a customer | Explain | A/B test | Batch scoring
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from src import abtest
from src.config import CUSTOMER_VALUE, MODELS_DIR, OFFER_COST, REPORTS_DIR, SAVE_RATE, TABLES_DIR, TARGET
from src.data import find_csv, load_clean, train_test
from src.explain import HAS_SHAP, ChurnExplainer
from src.features import CATEGORICAL_FEATURES

BLUE, ORANGE, AQUA, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
PALETTE = [BLUE, ORANGE, AQUA, "#8e6bd8", "#d4a017", "#d6456b", MUTED]
LAYOUT = dict(template=None, paper_bgcolor="#fcfcfb", plot_bgcolor="#fcfcfb", font=dict(color="#0b0b0b"),
              margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))

st.set_page_config(page_title="Telco churn", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_data
def load_data():
    df = load_clean()
    return df, train_test(df)


@st.cache_data
def load_reports():
    meta = json.loads((REPORTS_DIR / "churn_metrics.json").read_text(encoding="utf-8"))
    tab = lambda n: pd.read_csv(TABLES_DIR / n)
    return (meta, tab("model_comparison.csv"), tab("test_predictions.csv"), tab("topk_lift.csv"),
            tab("permutation_importance.csv"), tab("logistic_odds_ratios.csv"))


@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "churn_model.joblib")


@st.cache_resource
def load_explainer(_model, n_rows: int):
    _, (Xtr, *_rest) = load_data()
    return ChurnExplainer(_model, Xtr)


def fig_style(fig, title: str = "", height: int = 380):
    fig.update_layout(title=title, height=height, **LAYOUT)
    fig.update_xaxes(gridcolor="#ecebe6", zeroline=False)
    fig.update_yaxes(gridcolor="#ecebe6", zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, theme=None, width="stretch")


try:
    df, (Xtr, Xte, ytr, yte, id_tr, id_te) = load_data()
    meta, comp, preds, topk, perm, odds = load_reports()
    model = load_model()
except FileNotFoundError:
    st.error("Run `python -m src.train` first: models/ and reports/ are empty.")
    st.stop()

if "sample" in str(find_csv()).replace("\\", "/"):
    st.warning("Showing SYNTHETIC sample data (data/sample). Put the real Kaggle CSV in data/raw/ and retrain; "
               "never quote these numbers.")

final_key = meta["final_key"]
p_final = preds[f"p: {final_key}"].to_numpy()
y_test = preds["churn"].to_numpy()

st.title("Telco customer churn")
st.caption(f"{meta['n_rows']:,} customers · final model: {meta['final_model']} · test ROC-AUC {meta['test_roc_auc']:.3f} "
           f"· test PR-AUC {meta['test_pr_auc']:.3f}")

tabs = st.tabs(["Overview", "Models", "Business", "Score a customer", "Explain", "A/B test", "Batch scoring"])

# ================================================================== Overview
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churn rate", f"{df[TARGET].mean():.1%}")
    c3.metric("Median tenure (months)", f"{df['tenure'].median():.0f}")
    c4.metric("Median monthly charge", f"{df['MonthlyCharges'].median():.0f}")
    col = st.selectbox("Churn rate by", [c for c in CATEGORICAL_FEATURES] + ["SeniorCitizen"], index=0)
    g = df.groupby(col)[TARGET].agg(["mean", "size"]).reset_index().sort_values("mean")
    fig = go.Figure(go.Bar(x=g["mean"], y=g[col].astype(str), orientation="h", marker_color=BLUE,
                           customdata=g["size"], hovertemplate="%{y}: %{x:.1%} (n=%{customdata})<extra></extra>"))
    fig.add_vline(x=df[TARGET].mean(), line_dash="dash", line_color=MUTED, annotation_text="overall")
    fig.update_xaxes(tickformat=".0%")
    show(fig_style(fig, f"Churn rate by {col}", 360))
    num = st.selectbox("Distribution of", ["tenure", "MonthlyCharges", "TotalCharges"])
    fig = go.Figure()
    for val, name, color in ((0, "Stayed", BLUE), (1, "Churned", ORANGE)):
        fig.add_histogram(x=df.loc[df[TARGET] == val, num], name=name, marker_color=color, opacity=0.65,
                          histnorm="probability density", nbinsx=40)
    fig.update_layout(barmode="overlay")
    show(fig_style(fig, f"{num}: churned vs stayed", 340))

# ==================================================================== Models
with tabs[1]:
    st.subheader("Same split, same metrics, every model")
    show_cols = ["model", "cv_roc_auc", "cv_pr_auc", "roc_auc", "pr_auc", "brier", "roc_auc_lo", "roc_auc_hi"]
    st.dataframe(comp[[c for c in show_cols if c in comp.columns]].round(3), hide_index=True, width="stretch")
    st.caption("cv_* = 5-fold cross-validation on the training data; the others are on the untouched test set. "
               "The two baselines are what every model must beat.")
    pcols = [c for c in preds.columns if c.startswith("p: ")]
    names = [c[3:] for c in pcols]
    chosen = st.multiselect("Models to draw", names, default=[n for n in names if "Always" not in n][:5])
    a, b = st.columns(2)
    fr, fp_ = go.Figure(), go.Figure()
    for i, n in enumerate(chosen):
        p = preds[f"p: {n}"].to_numpy()
        fpr, tpr, _ = roc_curve(y_test, p)
        pr, rc, _ = precision_recall_curve(y_test, p)
        fr.add_scatter(x=fpr, y=tpr, name=n, line=dict(color=PALETTE[i % 7], width=2))
        fp_.add_scatter(x=rc, y=pr, name=n, line=dict(color=PALETTE[i % 7], width=2, shape="hv"))
    fr.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=MUTED, dash="dash"), showlegend=False)
    fp_.add_hline(y=y_test.mean(), line_dash="dash", line_color=MUTED)
    fr.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
    fp_.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    with a:
        show(fig_style(fr, "ROC curve"))
    with b:
        show(fig_style(fp_, "Precision-recall curve"))
    fc = go.Figure()
    for i, n in enumerate(chosen):
        p = preds[f"p: {n}"].to_numpy()
        fy, fx = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        fc.add_scatter(x=fx, y=fy, mode="lines+markers", name=n, line=dict(color=PALETTE[i % 7]))
    fc.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=MUTED, dash="dash"), showlegend=False)
    fc.update_layout(xaxis_title="Predicted probability", yaxis_title="Share who actually churned")
    show(fig_style(fc, "Calibration: on the dashed line = probabilities can be trusted"))
    st.subheader("If the team can only contact the riskiest customers")
    st.dataframe(topk.round(3), hide_index=True, width="stretch")

# =================================================================== Business
with tabs[2]:
    st.subheader("Who should get the retention offer?")
    c1, c2, c3 = st.columns(3)
    cost = c1.slider("Offer cost per customer", 1.0, 100.0, float(OFFER_COST), 1.0)
    value = c2.slider("Value of a retained customer", 50.0, 1000.0, float(CUSTOMER_VALUE), 10.0)
    save = c3.slider("Save rate (share of churners the offer keeps)", 0.05, 0.9, float(SAVE_RATE), 0.05)
    be = cost / (save * value)
    grid = np.round(np.arange(0.02, 0.98, 0.01), 2)
    rows = []
    for t in grid:
        contact = p_final >= t
        tp, fp = int((contact & (y_test == 1)).sum()), int((contact & (y_test == 0)).sum())
        rows.append((t, (tp * (save * value - cost) - fp * cost) / len(y_test) * 1000, contact.sum(), tp, fp))
    cur = pd.DataFrame(rows, columns=["threshold", "profit_per_1000", "contacted", "tp", "fp"])
    best = cur.loc[cur["profit_per_1000"].idxmax()]
    thr = st.slider("Contact customers with churn probability above", 0.02, 0.97, float(best["threshold"]), 0.01)
    fig = go.Figure(go.Scatter(x=cur["threshold"], y=cur["profit_per_1000"], line=dict(color=BLUE, width=2.5)))
    fig.add_vline(x=thr, line_color=ORANGE, annotation_text="your threshold")
    fig.add_vline(x=be, line_dash="dash", line_color=MUTED, annotation_text="break-even")
    fig.update_layout(xaxis_title="Threshold", yaxis_title="Profit per 1000 customers")
    show(fig_style(fig, "Profit by threshold (test set)"))
    sel = cur.loc[(cur["threshold"] - thr).abs().idxmin()]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers contacted", f"{int(sel['contacted']):,}")
    m2.metric("Churners reached", f"{int(sel['tp']):,}")
    m3.metric("Profit per 1000", f"{sel['profit_per_1000']:,.0f}")
    m4.metric("Break-even probability", f"{be:.2f}")
    cm = np.array([[len(y_test) - sel["contacted"] - (y_test.sum() - sel["tp"]), sel["fp"]],
                   [y_test.sum() - sel["tp"], sel["tp"]]], dtype=int)
    fig = go.Figure(go.Heatmap(z=cm, x=["Not contacted", "Contacted"], y=["Stayed", "Churned"], colorscale=[[0, "#f1f0ea"], [1, BLUE]],
                               text=cm, texttemplate="%{text}", showscale=False))
    show(fig_style(fig, "Who ends up where", 300))
    st.caption("Profit is an ASSUMPTION-driven estimate: it uses the save rate above, which is a guess until the A/B test measures it.")

# ============================================================ Score a customer
with tabs[3]:
    st.subheader("Score one customer")
    raw = pd.concat([Xtr, Xte])
    defaults = {c: (raw[c].median() if pd.api.types.is_numeric_dtype(raw[c]) else raw[c].mode().iloc[0]) for c in raw.columns}
    with st.form("customer"):
        cols = st.columns(4)
        vals = {}
        for i, c in enumerate(raw.columns):
            box = cols[i % 4]
            if c == "tenure":
                vals[c] = box.number_input("tenure (months)", 0, 120, int(defaults[c]))
            elif c in ("MonthlyCharges", "TotalCharges"):
                vals[c] = box.number_input(c, 0.0, 20000.0, float(round(defaults[c], 2)), step=1.0)
            elif c == "SeniorCitizen":
                vals[c] = box.selectbox(c, [0, 1], index=int(defaults[c]))
            else:
                opts = sorted(raw[c].dropna().astype(str).unique())
                vals[c] = box.selectbox(c, opts, index=opts.index(str(defaults[c])))
        go_btn = st.form_submit_button("Score customer", type="primary")
    row = pd.DataFrame([vals])[list(raw.columns)]
    for c in raw.columns:
        if raw[c].dtype == object and c != "SeniorCitizen":
            row[c] = row[c].astype(object)
    prob = float(model.predict_proba(row)[0, 1])
    thr_used = meta["threshold"]
    band = "High" if prob >= thr_used else ("Medium" if prob >= thr_used / 2 else "Low")
    a, b, c3 = st.columns(3)
    a.metric("Churn probability", f"{prob:.1%}")
    b.metric("Risk band", band)
    c3.metric("Offer decision", "Contact" if prob >= thr_used else "Do not contact", help=f"Threshold {thr_used:.2f}")
    ex = load_explainer(model, len(Xtr))
    tbl = ex.explain(row).head(10)
    unit = "log-odds" if ex.units == "log-odds" else "probability"
    colors = [ORANGE if v > 0 else BLUE for v in tbl["contribution"]]
    fig = go.Figure(go.Bar(x=tbl["contribution"][::-1], y=[f"{f} = {v}" for f, v in zip(tbl["feature"], tbl["value"])][::-1],
                           orientation="h", marker_color=colors[::-1]))
    fig.update_layout(xaxis_title=f"Push toward churn (right) or staying (left), in {unit}")
    show(fig_style(fig, f"Why this score? ({ex.method})", 420))
    st.caption("This explains the MODEL, not the cause of churn: it shows which inputs moved this prediction.")
    st.markdown("**What-if:** change one input and see the probability move.")
    wc = st.selectbox("Input to change", list(raw.columns), key="wi")
    if wc in ("tenure", "MonthlyCharges", "TotalCharges"):
        grid_vals = np.linspace(raw[wc].min(), raw[wc].max(), 25)
    else:
        grid_vals = sorted(raw[wc].dropna().unique())
    variants = pd.concat([row.assign(**{wc: v}) for v in grid_vals], ignore_index=True)
    pw = model.predict_proba(variants)[:, 1]
    fig = go.Figure(go.Scatter(x=[str(v) for v in grid_vals] if wc not in ("tenure", "MonthlyCharges", "TotalCharges") else grid_vals,
                               y=pw, mode="lines+markers", line=dict(color=BLUE)))
    fig.update_yaxes(tickformat=".0%", title="Churn probability")
    show(fig_style(fig, f"Churn probability as {wc} changes (everything else fixed)", 320))

# =================================================================== Explain
with tabs[4]:
    st.subheader("What drives churn overall?")
    ex = load_explainer(model, len(Xtr))
    gi = ex.global_importance(Xte, n=300).head(12)
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=gi["mean_abs_contribution"][::-1], y=gi["feature"][::-1], orientation="h", marker_color=BLUE))
        show(fig_style(fig, f"Average size of each column's effect ({ex.method})", 400))
    with b:
        pm = perm.head(12)
        fig = go.Figure(go.Bar(x=pm["importance"][::-1], y=pm["feature"][::-1], orientation="h", marker_color=AQUA,
                               error_x=dict(type="data", array=pm["std"][::-1])))
        show(fig_style(fig, "Permutation importance (drop in ROC-AUC when shuffled)", 400))
    o = pd.concat([odds.sort_values("odds_ratio").head(8), odds.sort_values("odds_ratio").tail(8)])
    fig = go.Figure(go.Bar(x=o["odds_ratio"], y=o["feature"], orientation="h",
                           marker_color=[ORANGE if v > 1 else BLUE for v in o["odds_ratio"]]))
    fig.add_vline(x=1, line_color=MUTED)
    fig.update_xaxes(type="log")
    show(fig_style(fig, "Logistic regression odds ratios (above 1 = more churn; log scale)", 460))
    st.caption("Importance and odds ratios describe associations in this data, not causes.")

# ==================================================================== A/B test
with tabs[5]:
    st.subheader("Measure the real save rate with an experiment")
    st.markdown("The profit numbers assume a save rate. An A/B test replaces the assumption with a measurement: "
                "randomly give the offer to half of the flagged customers, hold out the other half, compare churn.")
    cm_ = meta["confusion_at_threshold"]
    prec = cm_["tp"] / (cm_["tp"] + cm_["fp"])
    plan, res = st.tabs(["Plan the test", "Analyse results"])
    with plan:
        c1, c2, c3, c4 = st.columns(4)
        base = c1.slider("Churn rate of flagged customers without offer", 0.05, 0.95, float(round(prec, 2)), 0.01,
                         help="Defaults to the model's precision at the chosen threshold")
        hope = c2.slider("Save rate you hope for", 0.05, 0.8, float(SAVE_RATE), 0.01)
        alpha = c3.selectbox("Significance level", [0.05, 0.01, 0.10], index=0)
        power = c4.selectbox("Power", [0.8, 0.9, 0.95], index=0)
        weekly = st.number_input("Flagged customers available per week", 10, 100000, 300)
        follow = st.number_input("Follow-up window (weeks)", 1, 52, 12)
        pt = abtest.treated_rate(base, hope)
        n = abtest.sample_size_per_arm(base, pt, alpha, power)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Customers per group", f"{n:,}")
        m2.metric("Total customers", f"{2 * n:,}")
        m3.metric("Calendar time", f"{abtest.weeks_needed(n, weekly, follow):.0f} weeks")
        m4.metric("Break-even save rate", f"{abtest.breakeven_save_rate(base, CUSTOMER_VALUE, OFFER_COST):.1%}")
        mde = abtest.minimum_detectable_save_rate(n, base, alpha, power)
        st.write(f"Treatment churn would be **{pt:.1%}** vs **{base:.1%}** in control. With {n:,} per group the smallest "
                 f"save rate you can reliably detect is **{mde:.1%}**.")
        s = np.linspace(0.08, 0.6, 60)
        fig = go.Figure()
        for pw, colr in ((0.8, BLUE), (0.9, ORANGE)):
            fig.add_scatter(x=s, y=[abtest.sample_size_per_arm(base, abtest.treated_rate(base, x), alpha, pw) for x in s],
                            name=f"Power {pw:.0%}", line=dict(color=colr, width=2.5))
        fig.add_vline(x=hope, line_dash="dash", line_color=MUTED)
        fig.update_yaxes(type="log", title="Customers per group")
        fig.update_xaxes(tickformat=".0%", title="True save rate")
        show(fig_style(fig, "Smaller effects need far more customers", 340))
        if st.checkbox("Check by simulation"):
            st.write(f"Simulated power: **{abtest.simulate_power(n, base, hope, alpha):.0%}** (target {power:.0%})")
        st.markdown("**Design checklist**\n" + "\n".join(f"- {t}" for t in abtest.design_notes()))
    with res:
        c1, c2 = st.columns(2)
        nc = c1.number_input("Control: customers", 1, 10_000_000, 1200)
        cc = c1.number_input("Control: churned", 0, 10_000_000, 540)
        nt = c2.number_input("Treatment: customers", 1, 10_000_000, 1200)
        ct = c2.number_input("Treatment: churned", 0, 10_000_000, 430)
        if cc <= nc and ct <= nt:
            r = abtest.analyse(int(nc), int(cc), int(nt), int(ct))
            m1, m2, m3 = st.columns(3)
            m1.metric("Churn: control vs offer", f"{r['control_churn']:.1%} vs {r['treatment_churn']:.1%}")
            m2.metric("Measured save rate", f"{r['save_rate']:.1%}",
                      help=f"95% CI {r['save_rate_ci'][0]:.1%} to {r['save_rate_ci'][1]:.1%}")
            m3.metric("p-value", f"{r['p_value']:.4f}")
            verdict = ("pays for itself" if r["pays_for_itself"] else "does not pay for itself")
            clear = "clearly" if r["ci_excludes_breakeven"] else "but the interval includes break-even, so not clearly"
            st.write(f"95% CI for the save rate: **{r['save_rate_ci'][0]:.1%} to {r['save_rate_ci'][1]:.1%}**. "
                     f"Break-even is {r['breakeven_save_rate']:.1%}: the offer {verdict} ({clear}).")
        else:
            st.error("Churned customers cannot exceed customers.")

# ============================================================== Batch scoring
with tabs[6]:
    st.subheader("Score a CSV of customers")
    st.caption("Needs the same columns as the Telco file (customerID optional). Nothing is stored.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        new = pd.read_csv(up)
        new.columns = [c.strip() for c in new.columns]
        if "TotalCharges" in new:
            new["TotalCharges"] = pd.to_numeric(new["TotalCharges"], errors="coerce")
        ids = new["customerID"] if "customerID" in new else pd.Series(range(len(new)), name="row")
        need = list(Xtr.columns)
        missing = [c for c in need if c not in new.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            X = new[need].copy()
            for c in X.columns:
                if not pd.api.types.is_numeric_dtype(X[c]):
                    X[c] = X[c].astype(object)
            pr = model.predict_proba(X)[:, 1]
            out = pd.DataFrame({"id": ids, "churn_probability": pr.round(4),
                                "decision": np.where(pr >= meta["threshold"], "contact", "no action")})
            st.dataframe(out.sort_values("churn_probability", ascending=False), hide_index=True, width="stretch")
            st.download_button("Download scores", out.to_csv(index=False).encode(), "churn_scores.csv", "text/csv")
