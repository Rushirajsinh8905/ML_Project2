"""Streamlit app - Bank Term-Deposit Subscription Prediction (AIT511 Project-II, problem 3.2).

Run:  streamlit run app.py
Needs the artefacts produced by:  python ml_project.py --data data/bank-additional-full.csv
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import bank_utils  # noqa: F401  (required so the saved pipeline can be unpickled)
from bank_utils import CAT_RAW, NUM_RAW, positive_score

OUT = Path(__file__).parent / "outputs"
FIG = OUT / "figures"

st.set_page_config(page_title="Bank Term-Deposit Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(OUT / "best_model.joblib")
    meta = json.loads((OUT / "metadata.json").read_text())
    table = pd.read_csv(OUT / "model_comparison.csv")
    threshold_path = OUT / "operating_points.csv"
    if not threshold_path.exists():
        threshold_path = OUT / "threshold_comparison.csv"
    thresholds = pd.read_csv(threshold_path) if threshold_path.exists() else pd.DataFrame()
    chrono = pd.read_csv(OUT / "chronological_comparison.csv") if (OUT / "chronological_comparison.csv").exists() else pd.DataFrame()
    fairness = pd.read_csv(OUT / "fairness_age_group.csv") if (OUT / "fairness_age_group.csv").exists() else pd.DataFrame()
    calibration = pd.read_csv(OUT / "calibration_comparison.csv") if (OUT / "calibration_comparison.csv").exists() else pd.DataFrame()
    return model, meta, table, thresholds, chrono, fairness, calibration


if not (OUT / "best_model.joblib").exists():
    st.error("Model files not found. Run `python ml_project.py --data data/bank-additional-full.csv` first.")
    st.stop()

model, meta, table, thresholds, chrono_table, fairness, calibration = load_artifacts()
cats, nums = meta["categories"], meta["numeric_ranges"]
is_prob = meta["score_type"] == "probability"
thr = meta["tuned_threshold"]
calibration_method = meta.get("calibration_method", "none")


def show_img(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"{name} not found.")


st.title("🏦 Term-Deposit Subscription Predictor")
st.caption("AIT511 Machine Learning - Project II | UCI Bank Marketing (bank-additional-full) | "
           "Educational prediction only - not financial advice.")

tab_pred, tab_eda, tab_cmp, tab_eval, tab_imp, tab_about = st.tabs(
    ["🔮 Predict", "📊 Data & EDA", "🏆 Model comparison", "✅ Evaluation", "🧠 Feature importance", "ℹ️ About & limitations"])

# ---------------------------------------------------------------- Predict
with tab_pred:
    st.subheader("Will this client subscribe to a term deposit?")
    st.write("Enter what the bank knows **before** the call. (Call duration is deliberately not an input: "
             "it is only known after the call, so using it would be target leakage.)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Client**")
        age = st.slider("Age", int(nums["age"]["min"]), int(nums["age"]["max"]), 40)
        job = st.selectbox("Job", cats["job"], index=cats["job"].index("admin.") if "admin." in cats["job"] else 0)
        marital = st.selectbox("Marital status", cats["marital"])
        education = st.selectbox("Education", cats["education"])
        default = st.selectbox("Credit in default?", cats["default"])
        housing = st.selectbox("Housing loan?", cats["housing"])
        loan = st.selectbox("Personal loan?", cats["loan"])
    with c2:
        st.markdown("**Campaign contact**")
        contact = st.selectbox("Contact type", cats["contact"])
        month = st.selectbox("Month of contact", cats["month"])
        day_of_week = st.selectbox("Day of week", cats["day_of_week"])
        campaign = st.number_input("Contacts in this campaign (incl. this one)", 1, int(max(nums["campaign"]["max"], 60)), 2)
        prev_contacted = st.checkbox("Contacted in a previous campaign?", value=False)
        pdays = st.number_input("Days since previous contact", 0, 30, 5) if prev_contacted else 999
        previous = st.number_input("Contacts before this campaign", 0, int(max(nums["previous"]["max"], 10)),
                                   1 if prev_contacted else 0)
        default_outcome = "failure" if prev_contacted else "nonexistent"
        poutcome = st.selectbox("Outcome of previous campaign", cats["poutcome"],
                                index=cats["poutcome"].index(default_outcome) if default_outcome in cats["poutcome"] else 0,
                                help="Choose the actual outcome; previous contact does not imply success.")
    with c3:
        st.markdown("**Economic context** (indicators)")
        presets = meta.get("economic_presets", [])
        chosen_preset = st.selectbox("Economic period seen in the data", presets, index=max(len(presets) - 1, 0),
                                     format_func=lambda p: p["label"],
                                     help="Fills the five indicators with values that occurred together.") if presets else None

        def num(label, key, step):
            r = nums[key]
            value = chosen_preset[key] if chosen_preset else r["median"]
            return st.number_input(label, float(r["min"]), float(r["max"]), float(value), step=step, format="%.3f")

        emp_var_rate = num("Employment variation rate", "emp_var_rate", 0.1)
        cons_price_idx = num("Consumer price index", "cons_price_idx", 0.1)
        cons_conf_idx = num("Consumer confidence index", "cons_conf_idx", 0.1)
        euribor3m = num("Euribor 3-month rate", "euribor3m", 0.05)
        nr_employed = num("Number employed (thousands)", "nr_employed", 1.0)

    row = {"age": age, "job": job, "marital": marital, "education": education, "default": default,
           "housing": housing, "loan": loan, "contact": contact, "month": month, "day_of_week": day_of_week,
           "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome,
           "emp_var_rate": emp_var_rate, "cons_price_idx": cons_price_idx, "cons_conf_idx": cons_conf_idx,
           "euribor3m": euribor3m, "nr_employed": nr_employed}
    X_new = pd.DataFrame([row])[NUM_RAW + CAT_RAW]

    if st.button("Predict", type="primary"):
        score = float(positive_score(model, X_new)[0])
        subscribe = score >= thr
        st.divider()
        m1, m2 = st.columns(2)
        if subscribe:
            m1.success("### Likely to SUBSCRIBE")
        else:
            m1.error("### Unlikely to subscribe")
        if is_prob:
            m2.metric("Model score", f"{score:.1%}")
            st.progress(min(max(score, 0.0), 1.0))
            status = (f"Scores use {calibration_method} calibration." if calibration_method != "none"
                      else "No extra calibration was applied; reliability was checked on randomly split data only.")
            st.caption(f"Decision rule: score >= {thr:.3f}; threshold maximizes F1 on cross-validated training predictions. {status}")
        else:
            m2.metric("Decision score", f"{score:.3f}")
            st.caption(f"Subscribe if score >= {thr:.3f}. This model does not output calibrated probabilities.")
        st.warning("Performance was much weaker when the model was tested on later rows than it was trained on. "
                   "Do not rely on this score for future campaigns.")
        with st.expander("Inputs sent to the model"):
            st.dataframe(X_new.T.astype(str).rename(columns={0: "value"}))

# ---------------------------------------------------------------- EDA
with tab_eda:
    d = meta["dataset"]
    a, b, c, e = st.columns(4)
    a.metric("Rows used", f"{d['rows_used']:,}")
    b.metric("Input features", d["n_input_features"])
    c.metric("Subscription rate", f"{d['positive_rate']:.1%}")
    e.metric("Duplicates removed", d["duplicates_removed"])
    st.write(f"**Source:** UCI Machine Learning Repository - Bank Marketing, file `{d['file']}`. "
             f"**Target:** `y` (yes/no). **Dropped:** {', '.join(d['dropped_leaky_columns'])} (target leakage).")
    for f, cap in [("eda_target.png", "Class imbalance"), ("eda_rate_by_category.png", "Subscription rate by category"),
                   ("eda_numeric_distributions.png", "Numeric distributions by target"),
                   ("eda_correlation.png", "Correlations"), ("eda_outliers.png", "Outliers"),
                   ("eda_time_drift.png", "Subscription rate over file order")]:
        show_img(f, cap)
    st.subheader("PCA, K-Means and GMM (unsupervised support analysis)")
    u = meta["unsupervised"]
    gmm_range = u.get("gmm_tested_range", [1, len(u.get("gmm_tested_components", range(1, 9)))])
    gmm_edge = u.get("gmm_optimum_at_edge_of_range", u.get("gmm_minimum_at_search_boundary", False))
    st.write(f"PCA needs **{u['pca_components_for_95pct_variance']}** of {u['n_encoded_features']} encoded features for 95% variance. "
             f"K-Means silhouette is **{u.get('kmeans_best_silhouette', 'not recorded')}** at k = **{u['kmeans_best_k_by_silhouette']}** (weak separation); treat clusters as exploratory. "
             f"GMM BIC is lowest at **{u['gmm_best_components_by_bic']}** among {gmm_range[0]}–{gmm_range[1]} tested values"
             f"{' (search boundary)' if gmm_edge else ''}.")
    show_img("pca_analysis.png")
    show_img("kmeans_analysis.png")
    show_img("gmm_bic.png")

# ---------------------------------------------------------------- comparison
with tab_cmp:
    st.subheader("All models, 5-fold stratified cross-validation on the training portion")
    st.write("Primary metric: **PR-AUC** (average precision), because only about 1 in 9 clients subscribes. "
             "F1/recall/precision here use the default 0.5 threshold. "
             "SVC was trained on a smaller subsample.")
    show_cols = [c for c in table.columns if c != "Note"]
    st.dataframe(table[show_cols].style.format({c: "{:.4f}" for c in table.columns
                                                if c.startswith("CV")}), width="stretch")
    show_img("model_comparison.png")
    st.success(f"Top CV PR-AUC model: **{meta['final_model']}**. Random Forest and Gradient Boosting performed comparably.")

# ---------------------------------------------------------------- evaluation
with tab_eval:
    st.subheader(f"Held-out test set ({meta['split']['test_rows']:,} rows, used once)")
    cmp_df = pd.DataFrame({"Default threshold": meta["test_metrics_default_threshold"],
                           f"Tuned threshold ({thr:.3f})": meta["test_metrics_tuned_threshold"]}).T
    st.dataframe(cmp_df.style.format("{:.4f}"), width="stretch")
    show_img("confusion_matrix.png")
    show_img("roc_pr_curves.png", "ROC and precision-recall curves")
    cal_meta = meta.get("calibration", {})
    test_quality = cal_meta.get("test_deployed") or {}
    if test_quality:
        st.caption(f"Test Brier score: {test_quality['brier']:.4f}; ECE: {test_quality['ece']:.4f}; "
                   f"selected calibration: {calibration_method}.")
    show_img("calibration.png", "Probability calibration")
    if not calibration.empty:
        st.subheader("Calibration comparison (out-of-fold development scores)")
        st.dataframe(calibration.style.format({c: "{:.4f}" for c in calibration.select_dtypes(include="number").columns}), width="stretch")
    st.subheader("Threshold and call-cost trade-offs")
    if not thresholds.empty:
        st.dataframe(thresholds.style.format({c: "{:.3f}" for c in thresholds.select_dtypes(include="number").columns}), width="stretch")
        st.caption(f"Value-based rows use the illustrative assumption that one subscription is worth {meta.get('value_ratio_assumption', 'the configured number of')} calls.")
    st.subheader("Chronological validation")
    chrono = meta.get("chronological", {}).get("detail", {})
    if chrono:
        c1, c2 = st.columns(2)
        c1.metric("Subscription rate, earlier rows", f"{chrono['train_positive_rate']:.1%}")
        c2.metric("Subscription rate, later rows", f"{chrono['test_positive_rate']:.1%}")
        cm = chrono["metrics_tuned_threshold"]
        st.write(f"Final model on later rows: PR-AUC {cm['pr_auc']:.3f}, ROC-AUC {cm['roc_auc']:.3f}, "
                 f"precision {cm['precision']:.3f}, recall {cm['recall']:.3f}. CSV order is only a proxy for time.")
    if not chrono_table.empty:
        show_img("chronological_validation.png", "Random CV vs time-series CV vs later-row holdout")
        st.dataframe(chrono_table[[c for c in chrono_table.columns if c in ["Model", "Random-CV ROC-AUC", "TimeSeries-CV ROC-AUC", "Chrono-holdout ROC-AUC", "Random-CV lift (PR-AUC / base rate)", "TimeSeries-CV lift", "Chrono-holdout lift"]]].style.format({c: "{:.3f}" for c in chrono_table.select_dtypes(include="number").columns}), width="stretch")
    st.subheader("Descriptive age-group check")
    if not fairness.empty:
        st.dataframe(fairness.style.format({c: "{:.3f}" for c in fairness.select_dtypes(include="number").columns}), width="stretch")
        show_img("fairness_age_group.png")
        st.caption("Descriptive group metrics only; this is not a fairness certification.")

# ---------------------------------------------------------------- importance
with tab_imp:
    st.subheader("What drives the predictions?")
    show_img("feature_importance_permutation.png", "Permutation importance on cross-validation folds")
    show_img("feature_importance_compare.png", "Model-based and permutation importance")
    if (FIG / "feature_importance_model.png").exists():
        show_img("feature_importance_model.png", "Model-based importance on encoded features")
    st.caption("Importance shows association with the outcome, not causation.")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
### Problem
A Portuguese bank runs telephone campaigns to sell term deposits. The model predicts whether a client will subscribe,
so call effort can be focused on promising clients.

### Intended use
A teaching demo for a university machine-learning project: *estimating* subscription likelihood **before** a call.

### How it was built
- Data: UCI Bank Marketing, `bank-additional-full` (41,188 rows, 20 inputs), CC BY 4.0.
- `duration` removed (only known after the call). Duplicates removed.
- One pipeline (feature engineering, scaling, one-hot encoding, model) fitted on training data only; 15% stratified test set untouched until the end.
- 10 model configurations tuned with 5-fold stratified CV; final model: **{meta['final_model']}**.

### Limitations
- Data are Portuguese bank campaigns from 2008-2010; behaviour and the economy have changed, so the model may not transfer.
- A source-order validation is included because the file is ordered by contact date. Its large change in subscription rate (see the Evaluation tab) limits transfer; CSV order is a time proxy, not an explicit timestamp.
- Calibration method selected by out-of-fold Brier score: **{calibration_method}**. Calibration diagnostics are shown in the Evaluation tab.
- The threshold maximizes F1; a bank could choose a different threshold based on call capacity and call costs.
- Random Forest and Gradient Boosting CV results are close. K-Means clusters have different subscription rates but weak separation, so they are exploratory. GMM BIC was lowest at the largest tested value.
- Associations are not causal. Do not use to make real decisions about customers; the predictions are educational estimates.
- Using age, marital status or education for targeting raises fairness concerns that need review in a real setting.
""")