"""AIT511 Project-II - Bank Term-Deposit Subscription Prediction (problem 3.2).

Runs the whole workflow end to end:
  1. load + clean the UCI bank-additional-full data (drop `duration`: target leakage)
  2. EDA figures + dataset summary (incl. drift of the subscription rate over time)
  3. stratified hold-out test split (15%); 5-fold stratified CV on the rest for ALL model selection
  4. PCA / K-Means / GMM analysis (unsupervised, supports the main task; interpreted cautiously)
  5. train + tune 8 models (+ PCA variant, + majority baseline); per-fold scores and a corrected
     paired t-test show which models are statistically tied with the best one
  6. pick the final model by CV PR-AUC; check probability calibration (none / sigmoid / isotonic)
     on out-of-fold predictions and adopt calibration only if it helps; tune the F1 threshold and a
     table of alternative operating points (precision targets, call capacity, value-based)
  7. evaluate ONCE on the untouched test set (with bootstrap confidence intervals), plus
     gains/lift, calibration, fairness-by-age-group
  8. chronological validation (train on earlier rows, test on later rows) as a robustness check
  9. permutation importance computed on CV validation folds (the test set is NOT used for it)
 10. save model, metadata, tables, figures and a results_summary.md for report writing

Usage:
    python ml_project.py --data data/bank-additional-full.csv
    python ml_project.py --data data/bank-additional-full.csv --fast     # quick smoke test
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss, make_scorer,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, TimeSeriesSplit,
                                     cross_val_predict, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from bank_utils import (CAT_FE, CAT_RAW, LEAKY_COLUMNS, NUM_RAW, RANDOM_STATE, TARGET, load_data,
                        make_preprocessor, positive_score, split_xy)

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")

# zero_division=0 inside the scorers: folds where a model predicts no positives give 0, not a warning.
# (A global warnings filter cannot do this: GridSearchCV runs in worker processes.)
SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc",
           "f1": make_scorer(f1_score, zero_division=0),
           "recall": make_scorer(recall_score, zero_division=0),
           "precision": make_scorer(precision_score, zero_division=0),
           "accuracy": "accuracy"}

AGE_BINS, AGE_LABELS = [0, 29, 39, 49, 59, 200], ["<30", "30-39", "40-49", "50-59", "60+"]
ECO_COLS = ["emp_var_rate", "cons_price_idx", "cons_conf_idx", "nr_employed"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def log(msg):
    print(msg, flush=True)


def md_table(df, floatfmt="{:.4f}"):
    """Tiny markdown-table writer (avoids the optional `tabulate` dependency)."""
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("-" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def f1_from(prec, rec):
    return 2 * prec * rec / np.clip(prec + rec, 1e-12, None)


# --------------------------------------------------------------------------------------
# 1-2. data summary + EDA
# --------------------------------------------------------------------------------------
def dataset_summary(df_raw, df, n_dupes, path_csv, out):
    lines = []
    lines.append(f"Source file        : {path_csv}")
    lines.append(f"Rows x columns     : {df_raw.shape[0]} x {df_raw.shape[1]} (as downloaded)")
    lines.append(f"Duplicate rows     : {n_dupes} (removed) -> {df.shape[0]} rows used")
    lines.append(f"Target             : {TARGET} (yes=1 / no=0)")
    vc = df[TARGET].value_counts()
    lines.append(f"Class counts       : {vc.to_dict()}  | positive rate = {(df[TARGET] == 'yes').mean():.4f}")
    lines.append(f"Leaky column(s)    : {LEAKY_COLUMNS} dropped from inputs (known only after the call)")
    lines.append(f"Missing (NaN)      : {int(df.isna().sum().sum())} cells")
    lines.append("")
    lines.append("'unknown' counts per categorical column (this dataset codes missing values as 'unknown'):")
    for c in CAT_RAW:
        n = int((df[c] == "unknown").sum())
        if n:
            lines.append(f"  {c:12s}: {n:6d} ({n / len(df):.1%})")
    lines.append(f"pdays == 999 (never contacted before): {(df['pdays'] == 999).mean():.1%}")
    lines.append("")
    lines.append("Numeric describe():")
    lines.append(df[NUM_RAW + ["duration"] if "duration" in df else NUM_RAW].describe().T.round(3).to_string())
    (out / "dataset_summary.txt").write_text("\n".join(lines))
    log("\n".join(lines[:12]))


def run_eda(df, fig_dir):
    d = df.copy()
    d["y_bin"] = (d[TARGET] == "yes").astype(int)

    # target balance
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    vc = d[TARGET].value_counts()
    ax.bar(vc.index, vc.values, color=["#4C72B0", "#DD8452"])
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v}\n({v / len(d):.1%})", ha="center", va="bottom")
    ax.set_title("Target distribution (class imbalance)")
    ax.set_ylim(0, vc.max() * 1.18)
    savefig(fig, fig_dir / "eda_target.png")

    # subscription rate by categorical features
    cols = ["job", "month", "poutcome", "contact", "education", "marital"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.ravel(), cols):
        rate = d.groupby(c)["y_bin"].mean().sort_values(ascending=False)
        sns.barplot(x=rate.values, y=rate.index, ax=ax, color="#4C72B0")
        ax.axvline(d["y_bin"].mean(), color="red", ls="--", lw=1, label="overall rate")
        ax.set_title(f"Subscription rate by {c}")
        ax.set_xlabel("P(y = yes)")
        ax.set_ylabel("")
    axes[0, 0].legend()
    savefig(fig, fig_dir / "eda_rate_by_category.png")

    # numeric distributions split by target
    num_cols = ["age", "campaign", "previous", "euribor3m", "emp_var_rate", "nr_employed"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), num_cols):
        sns.histplot(data=d, x=c, hue=TARGET, bins=40, stat="density", common_norm=False,
                     element="step", ax=ax)
        ax.set_title(f"{c} by target")
    savefig(fig, fig_dir / "eda_numeric_distributions.png")

    # outliers (box plots)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, c in zip(axes, ["age", "campaign", "previous", "cons_conf_idx"]):
        sns.boxplot(y=d[c], ax=ax, color="#8172B3")
        ax.set_title(f"{c} (outliers)")
    savefig(fig, fig_dir / "eda_outliers.png")

    # correlation heatmap (numeric incl. binary target)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    cm = d[NUM_RAW + ["y_bin"]].corr()
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation matrix (numeric features + target)")
    savefig(fig, fig_dir / "eda_correlation.png")

    # leakage illustration: duration vs target
    if "duration" in d:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.boxplot(data=d, x=TARGET, y="duration", showfliers=False, ax=ax)
        ax.set_title("duration vs target (NOT used: only known after the call)")
        savefig(fig, fig_dir / "eda_duration_leakage.png")

    # drift over time: the file is ordered by contact date, so row order is a proxy for time
    chunks = pd.cut(d.index, 10, labels=False)
    g = d.groupby(chunks).agg(rate=("y_bin", "mean"), euribor=("euribor3m", "median"))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g.index + 1, g["rate"], color="#4C72B0")
    ax.axhline(d["y_bin"].mean(), color="red", ls="--", lw=1, label="overall rate")
    ax.set_xlabel("time period (file order, oldest -> newest, 10 equal chunks)")
    ax.set_ylabel("subscription rate")
    ax.set_title("The subscription rate drifts strongly over time")
    ax2 = ax.twinx()
    ax2.plot(g.index + 1, g["euribor"], color="#C44E52", marker="o", label="median euribor3m")
    ax2.set_ylabel("median euribor3m")
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    savefig(fig, fig_dir / "eda_time_drift.png")


def economic_presets(X, y, min_rows):
    """Distinct 'economic regimes' (combinations of the slowly-changing indicators), in time order.
    The app uses them so the five indicators are entered together, as they occur in reality."""
    g = (X.assign(_y=y.values).groupby(ECO_COLS, sort=False)
         .agg(n=("_y", "size"), euribor3m=("euribor3m", "median")).reset_index())
    g = g[g["n"] >= min_rows].reset_index(drop=True)
    presets = []
    for i, r in g.iterrows():
        presets.append({"label": f"Regime {i + 1}: euribor3m ~{r['euribor3m']:.2f}, emp.var {r['emp_var_rate']:+.1f} "
                                 f"(n={int(r['n']):,})",
                        "emp_var_rate": float(r["emp_var_rate"]), "cons_price_idx": float(r["cons_price_idx"]),
                        "cons_conf_idx": float(r["cons_conf_idx"]), "euribor3m": float(r["euribor3m"]),
                        "nr_employed": float(r["nr_employed"]), "n": int(r["n"])})
    return presets


# --------------------------------------------------------------------------------------
# 4. unsupervised analysis (PCA, K-Means, GMM) on training data only
# --------------------------------------------------------------------------------------
def unsupervised_analysis(X_dev, y_dev, fig_dir, out_dir, n_sample=6000):
    prep = make_preprocessor().fit(X_dev)
    Z = prep.transform(X_dev)
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(Z), size=min(n_sample, len(Z)), replace=False)
    Zs, ys = Z[idx], y_dev.values[idx]
    info = {}

    # PCA
    pca = PCA(random_state=RANDOM_STATE).fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    info["pca_components_for_95pct_variance"] = n95
    info["n_encoded_features"] = int(Z.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(range(1, len(cum) + 1), cum, marker="o", ms=3)
    axes[0].axhline(0.95, color="red", ls="--")
    axes[0].axvline(n95, color="red", ls="--")
    axes[0].set_xlabel("number of principal components")
    axes[0].set_ylabel("cumulative explained variance")
    axes[0].set_title(f"PCA: {n95} of {Z.shape[1]} components keep 95% variance")
    P = pca.transform(Zs)[:, :2]
    axes[1].scatter(P[ys == 0, 0], P[ys == 0, 1], s=5, alpha=0.35, label="no")
    axes[1].scatter(P[ys == 1, 0], P[ys == 1, 1], s=8, alpha=0.6, label="yes")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].set_title("First two principal components (sample)")
    axes[1].legend()
    savefig(fig, fig_dir / "pca_analysis.png")

    # K-Means: elbow + silhouette
    ks = list(range(2, 11))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=5, random_state=RANDOM_STATE).fit(Zs)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Zs, km.labels_, sample_size=3000, random_state=RANDOM_STATE))
    best_k = ks[int(np.argmax(sil))]
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Z)
    labels = km.labels_
    rates = pd.Series(y_dev.values).groupby(labels).agg(["mean", "size"])
    info["kmeans_best_k_by_silhouette"] = best_k
    info["kmeans_best_silhouette"] = round(float(max(sil)), 4)
    info["kmeans_silhouette_scores"] = {int(k): round(float(s), 4) for k, s in zip(ks, sil)}
    info["kmeans_cluster_subscription_rate"] = {int(c): round(float(r["mean"]), 4) for c, r in rates.iterrows()}
    info["kmeans_cluster_sizes"] = {int(c): int(r["size"]) for c, r in rates.iterrows()}

    # how reproducible is the clustering? (adjusted Rand index between runs with different seeds)
    runs = [KMeans(n_clusters=best_k, n_init=1, random_state=s).fit_predict(Zs) for s in range(5)]
    aris = [adjusted_rand_score(runs[i], runs[j]) for i in range(5) for j in range(i + 1, 5)]
    info["kmeans_seed_stability_ari_mean"] = round(float(np.mean(aris)), 4)
    info["kmeans_seed_stability_ari_min"] = round(float(np.min(aris)), 4)

    # what do the clusters actually look like? (profile on RAW columns)
    prof = X_dev.reset_index(drop=True).assign(cluster=labels)
    prof["share_cellular"] = (prof["contact"] == "cellular").astype(float)
    prof["share_prev_contacted"] = (prof["pdays"] != 999).astype(float)
    prof_cols = ["age", "campaign", "euribor3m", "emp_var_rate", "nr_employed", "cons_conf_idx",
                 "share_cellular", "share_prev_contacted"]
    profile = prof.groupby("cluster")[prof_cols].mean().round(3)
    profile.insert(0, "n_clients", prof.groupby("cluster").size())
    profile.insert(1, "subscription_rate", rates["mean"].round(4).values)
    profile.to_csv(out_dir / "kmeans_cluster_profile.csv")
    info["kmeans_cluster_profile"] = profile.reset_index().to_dict(orient="records")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    axes[0].plot(ks, inertia, marker="o")
    axes[0].set_title("K-Means elbow (inertia)")
    axes[0].set_xlabel("k")
    axes[1].plot(ks, sil, marker="o", color="green")
    axes[1].set_title(f"Silhouette score (best k = {best_k}, {max(sil):.2f})")
    axes[1].set_xlabel("k")
    axes[2].bar(rates.index.astype(str), rates["mean"], color="#DD8452")
    axes[2].axhline(y_dev.mean(), color="red", ls="--", label="overall rate")
    axes[2].set_title(f"Subscription rate per K-Means cluster (k={best_k})")
    axes[2].set_xlabel("cluster")
    axes[2].legend()
    savefig(fig, fig_dir / "kmeans_analysis.png")

    # GMM: BIC/AIC on a 10-component PCA projection (full covariance on 60+ dims is unstable).
    # The range is wide (1-20) so we can tell whether the optimum is real or just the edge of the grid.
    Zp = PCA(n_components=10, random_state=RANDOM_STATE).fit_transform(Zs)
    gs = list(range(1, 21))
    bic, aic = [], []
    for g in gs:
        m = GaussianMixture(n_components=g, covariance_type="full", n_init=2, random_state=RANDOM_STATE).fit(Zp)
        bic.append(m.bic(Zp))
        aic.append(m.aic(Zp))
    best_g = gs[int(np.argmin(bic))]
    info["gmm_best_components_by_bic"] = best_g
    info["gmm_best_components_by_aic"] = gs[int(np.argmin(aic))]
    info["gmm_tested_range"] = [gs[0], gs[-1]]
    info["gmm_optimum_at_edge_of_range"] = bool(best_g in (gs[0], gs[-1]))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(gs, bic, marker="o", color="purple", label="BIC")
    ax.plot(gs, aic, marker="s", color="teal", label="AIC")
    ax.axvline(best_g, color="purple", ls=":", lw=1)
    edge = " (edge of tested range!)" if info["gmm_optimum_at_edge_of_range"] else ""
    ax.set_title(f"GMM on 10 PCs: lowest BIC at {best_g}{edge}")
    ax.set_xlabel("components")
    ax.set_ylabel("information criterion")
    ax.legend()
    savefig(fig, fig_dir / "gmm_bic.png")
    return info


# --------------------------------------------------------------------------------------
# 5. model definitions
# --------------------------------------------------------------------------------------
def pipe_pca():
    return Pipeline([("prep", make_preprocessor()),
                     ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
                     ("clf", LogisticRegression(max_iter=2000))])


def build_models(fast):
    def pipe(clf):
        return Pipeline([("prep", make_preprocessor()), ("clf", clf)])

    cw = [None, "balanced"]
    models = {
        "Dummy (majority class)": dict(
            est=pipe(DummyClassifier(strategy="most_frequent")), grid={},
            note="Baseline: always predicts 'no'. Shows why accuracy alone is misleading."),
        "Logistic Regression (L2)": dict(
            est=pipe(LogisticRegression(penalty="l2", solver="lbfgs", max_iter=2000)),
            grid={"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": cw},
            note="Interpretable linear baseline with ridge penalty."),
        "Logistic Regression (L1)": dict(
            est=pipe(LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000)),
            grid={"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": cw},
            note="Lasso penalty: performs embedded feature selection."),
        "Logistic Regression (L2) + PCA": dict(
            est=pipe_pca(),
            grid={"clf__C": [0.1, 1, 10]},
            note="PCA (95% variance) inside the pipeline, then logistic regression."),
        "Naive Bayes (Gaussian)": dict(
            est=pipe(GaussianNB()),
            grid={"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]},
            note="Assumes independent, Gaussian features; one-hot inputs violate this."),
        "LDA": dict(
            est=pipe(LinearDiscriminantAnalysis()),
            grid=[{"clf__solver": ["svd"]},
                  {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto", 0.1, 0.5]}],
            note="Linear boundary assuming shared class covariance."),
        "Decision Tree": dict(
            est=pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)),
            grid={"clf__max_depth": [3, 5, 8, 12], "clf__min_samples_leaf": [20, 50, 100],
                  "clf__class_weight": cw},
            note="Rule-based and interpretable; depth/leaf size control overfitting."),
        "Random Forest": dict(
            est=pipe(RandomForestClassifier(n_estimators=100 if fast else 200, n_jobs=1,
                                            random_state=RANDOM_STATE)),
            grid={"clf__max_depth": [8, 14], "clf__min_samples_leaf": [5, 20],
                  "clf__class_weight": [None, "balanced_subsample"]},
            note="Bagged trees; reduces variance, handles non-linearity and interactions."),
        "Gradient Boosting": dict(
            est=pipe(GradientBoostingClassifier(subsample=0.8, random_state=RANDOM_STATE)),
            grid={"clf__n_estimators": [100] if fast else [100, 200],
                  "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3]},
            note="Sequential boosting of shallow trees; usually strongest on tabular data."),
        "Neural Network (MLP)": dict(
            est=pipe(MLPClassifier(max_iter=200, early_stopping=True, n_iter_no_change=10,
                                   validation_fraction=0.1, random_state=RANDOM_STATE)),
            grid={"clf__hidden_layer_sizes": [(32,), (64, 32)],
                  "clf__alpha": [1e-4, 1e-2, 1e-1]},
            note="Feed-forward network (ReLU, Adam) on scaled + one-hot inputs; early stopping and L2 "
                 "penalty (alpha) limit overfitting. Does not support class weights."),
        "SVC": dict(
            est=pipe(SVC(cache_size=500, random_state=RANDOM_STATE)),
            grid=[{"clf__kernel": ["rbf"], "clf__C": [0.5, 2], "clf__class_weight": cw},
                  {"clf__kernel": ["linear"], "clf__C": [0.1, 1]}],
            subsample=3000 if fast else 6000,
            note="Kernel SVM is O(n^2): tuned and trained on a stratified subsample of the training data."),
    }
    return models


def corrected_paired_t(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test for paired CV fold scores (two-sided p-value).
    Plain paired t-tests on CV folds are over-confident because the training sets overlap."""
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), k - 1))


def fit_all(models, X_dev, y_dev, cv):
    rows, fitted, fit_data, fold_scores = [], {}, {}, {}
    k = cv.get_n_splits()
    for name, spec in models.items():
        Xf, yf = X_dev, y_dev
        if spec.get("subsample") and len(X_dev) > spec["subsample"]:
            Xf, _, yf, _ = train_test_split(X_dev, y_dev, train_size=spec["subsample"],
                                            stratify=y_dev, random_state=RANDOM_STATE)
        t0 = time.time()
        gs = GridSearchCV(spec["est"], spec["grid"] or {}, scoring=SCORING, refit="pr_auc",
                          cv=cv, n_jobs=-1, error_score="raise")
        gs.fit(Xf, yf)
        secs = time.time() - t0
        i = gs.best_index_
        r = gs.cv_results_
        params = {kk.replace("clf__", ""): v for kk, v in gs.best_params_.items()}
        fold_scores[name] = np.array([r[f"split{f}_test_pr_auc"][i] for f in range(k)])
        rows.append({
            "Model": name,
            "Best hyperparameters": json.dumps(params, default=str) if params else "(none)",
            "CV PR-AUC": r["mean_test_pr_auc"][i], "CV PR-AUC std": r["std_test_pr_auc"][i],
            "CV ROC-AUC": r["mean_test_roc_auc"][i], "CV ROC-AUC std": r["std_test_roc_auc"][i],
            "CV F1 (thr 0.5)": r["mean_test_f1"][i],
            "CV Recall (thr 0.5)": r["mean_test_recall"][i],
            "CV Precision (thr 0.5)": r["mean_test_precision"][i],
            "CV Accuracy": r["mean_test_accuracy"][i],
            "Fit time (s)": round(secs, 1), "Trained on rows": len(Xf), "Note": spec["note"],
        })
        fitted[name] = gs.best_estimator_
        fit_data[name] = (Xf, yf)
        log(f"  {name:34s} CV PR-AUC={r['mean_test_pr_auc'][i]:.4f} (+/-{r['std_test_pr_auc'][i]:.4f})  "
            f"ROC-AUC={r['mean_test_roc_auc'][i]:.4f}  ({secs:.0f}s)")
    table = pd.DataFrame(rows).sort_values("CV PR-AUC", ascending=False).reset_index(drop=True)

    # statistical comparison with the best model (paired per fold, corrected for overlapping training sets)
    best_name = table.loc[0, "Model"]
    n_best = int(table.loc[0, "Trained on rows"])
    diffs, pvals, verdict = [], [], []
    for i, r in table.iterrows():
        diffs.append(float(r["CV PR-AUC"] - table.loc[0, "CV PR-AUC"]))
        if i == 0:
            pvals.append(np.nan)
            verdict.append("(best)")
        elif int(r["Trained on rows"]) != n_best:
            pvals.append(np.nan)
            verdict.append("not comparable (subsample)")
        else:
            p = corrected_paired_t(fold_scores[best_name], fold_scores[r["Model"]],
                                   n_train=n_best * (k - 1) / k, n_test=n_best / k)
            pvals.append(p)
            verdict.append("tied (p >= 0.05)" if p >= 0.05 else "worse (p < 0.05)")
    table["PR-AUC diff vs best"] = diffs
    table["Paired p-value vs best"] = pvals
    table["Verdict vs best"] = verdict
    fold_df = pd.DataFrame({n: s for n, s in fold_scores.items()})
    fold_df.index = [f"fold_{f + 1}" for f in range(k)]
    return table, fitted, fit_data, fold_df


# --------------------------------------------------------------------------------------
# probability quality, calibration, thresholds / operating points
# --------------------------------------------------------------------------------------
def reliability_table(y, p, n_bins=10):
    """Equal-frequency bins of the predicted score: mean prediction vs observed rate per bin."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="mergesort")
    rows = [(p[b].mean(), y[b].mean(), len(b)) for b in np.array_split(order, n_bins) if len(b)]
    return pd.DataFrame(rows, columns=["mean_pred", "obs_rate", "n"])


def prob_quality(y, p):
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    rel = reliability_table(y, p)
    ece = float((rel["n"] / rel["n"].sum() * (rel["obs_rate"] - rel["mean_pred"]).abs()).sum())
    brier = float(brier_score_loss(y, p))
    ref = float(y.mean() * (1 - y.mean()))  # Brier score of always predicting the base rate
    return {"brier": brier, "brier_skill_score": 1 - brier / ref if ref > 0 else float("nan"),
            "ece": ece, "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "mean_predicted": float(p.mean()), "observed_rate": float(y.mean())}


def calibration_study(best, Xf, yf, cv, oof_raw, is_proba, mode, margin=0.01):
    """Compare no calibration / sigmoid / isotonic using NESTED out-of-fold predictions on the
    development data (the test set plays no role). Calibration is adopted only if it lowers the
    Brier score by at least `margin` (relative) - unless the model has no probabilities at all."""
    cands = {}
    if is_proba:
        cands["none"] = np.asarray(oof_raw)
    for m in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(clone(best), method=m, cv=3)
        cands[m] = cross_val_predict(cal, Xf, yf, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    rows = []
    for name, s in cands.items():
        q = prob_quality(yf, s)
        q.update({"method": name, "pr_auc": average_precision_score(yf, s), "roc_auc": roc_auc_score(yf, s)})
        rows.append(q)
    tab = pd.DataFrame(rows)[["method", "brier", "brier_skill_score", "ece", "log_loss", "pr_auc", "roc_auc"]]
    if mode != "auto":
        if mode == "none" and not is_proba:
            log("  (model has no probabilities: cannot skip calibration; using sigmoid)")
            chosen = "sigmoid"
        else:
            chosen = mode
    else:
        b = tab.set_index("method")["brier"]
        top = b.idxmin()
        if "none" in b.index and (top == "none" or (b["none"] - b[top]) < margin * b["none"]):
            chosen = "none"
        else:
            chosen = top
    return tab, chosen, cands


def threshold_for_precision(y, s, target):
    """Smallest threshold whose precision reaches `target` (i.e. the highest recall that still meets it)."""
    p, _, t = precision_recall_curve(y, s)
    ok = np.where(p[:-1] >= target)[0]
    return float(t[ok[0]]) if len(ok) else None


def threshold_for_recall(y, s, target):
    """Largest threshold whose recall still reaches `target` (i.e. the highest precision that meets it)."""
    _, r, t = precision_recall_curve(y, s)
    ok = np.where(r[:-1] >= target)[0]
    return float(t[ok[-1]]) if len(ok) else None


def value_optimal_threshold(y, s, ratio):
    """Threshold maximising net value on out-of-fold scores, where one subscription is worth `ratio`
    times the cost of one call: value = ratio * TP - (TP + FP). Returns (threshold, call_everyone_is_better)."""
    p, r, t = precision_recall_curve(y, s)
    P = float(np.sum(y))
    tp = r[:-1] * P
    flagged = np.where(p[:-1] > 0, tp / np.clip(p[:-1], 1e-12, None), 0)
    net = ratio * tp - flagged
    i = int(np.argmax(net))
    everyone = ratio * P - len(y)
    return float(t[i]), bool(everyone >= net[i])


def eval_rule(y, s, thr):
    pred = (np.asarray(s) >= thr).astype(int)
    y = np.asarray(y)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"flagged_share": float(pred.mean()), "precision": prec, "recall": rec,
            "f1": float(f1_from(prec, rec)), "lift": prec / y.mean() if y.mean() > 0 else float("nan"),
            "tp": tp, "fp": fp, "fn": fn}


def build_operating_points(y_oof, s_oof, y_test, s_test, thr_f1, default_thr, ratio):
    """Alternative decision rules. Every threshold is chosen on OUT-OF-FOLD scores; the test set is
    only used to report how each rule performs on unseen clients."""
    rules = [("F1-optimal (balanced)", thr_f1), (f"Default threshold ({default_thr:g})", default_thr)]
    for p in (0.5, 0.6, 0.7):
        rules.append((f"Precision >= {p:.0%}", threshold_for_precision(y_oof, s_oof, p)))
    for r in (0.5, 0.7, 0.8):
        rules.append((f"Recall >= {r:.0%}", threshold_for_recall(y_oof, s_oof, r)))
    for q in (0.05, 0.10, 0.20, 0.30):
        rules.append((f"Call top {q:.0%} of clients", float(np.quantile(s_oof, 1 - q))))
    v_thr, everyone = value_optimal_threshold(y_oof, s_oof, ratio)
    rules.append((f"Value-optimal (1 subscription = {ratio:g} calls)",
                  float(np.min(s_oof)) if everyone else v_thr))
    rules.append(("Call every client (no model)", float(np.min(s_oof))))
    rows = []
    n_test = len(y_test)
    for name, thr in rules:
        if thr is None:
            rows.append({"Rule": name, "Threshold": np.nan})
            continue
        e = eval_rule(y_test, s_test, thr)
        eo = eval_rule(y_oof, s_oof, thr)
        net = 100.0 * (ratio * e["tp"] - (e["tp"] + e["fp"])) / n_test
        rows.append({"Rule": name, "Threshold": thr, "Clients flagged": e["flagged_share"],
                     "Precision": e["precision"], "Recall": e["recall"], "F1": e["f1"], "Lift": e["lift"],
                     "Net gain per 100 clients (call-cost units)": net,
                     "CV precision": eo["precision"], "CV recall": eo["recall"]})
    return pd.DataFrame(rows)


def curve_by_threshold(y, s):
    """Precision, recall, F1 and flagged share for every possible cut-off (vectorised)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(y) + 1)
    prec, rec = tp / k, tp / max(ys.sum(), 1)
    return pd.DataFrame({"threshold": ss, "precision": prec, "recall": rec, "f1": f1_from(prec, rec),
                         "flagged": k / len(y)})


def gains_table(y, s):
    c = curve_by_threshold(y, s)
    n = len(y)
    base = float(np.mean(y))
    rows = []
    for q in np.arange(0.1, 1.01, 0.1):
        i = max(int(np.ceil(q * n)) - 1, 0)
        rows.append({"top_share": round(q, 2), "capture": c["recall"].iloc[i],
                     "precision": c["precision"].iloc[i], "lift": c["precision"].iloc[i] / base})
    return pd.DataFrame(rows)


def bootstrap_ci(y, s, thr, prob, n_boot, seed=RANDOM_STATE):
    """95% percentile bootstrap intervals for the headline test metrics (resampling test clients)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    rng = np.random.RandomState(seed)
    keys = ["pr_auc", "roc_auc", "precision", "recall", "f1"] + (["brier"] if prob else [])
    acc = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yb, sb = y[idx], s[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pred = (sb >= thr).astype(int)
        acc["pr_auc"].append(average_precision_score(yb, sb))
        acc["roc_auc"].append(roc_auc_score(yb, sb))
        acc["precision"].append(precision_score(yb, pred, zero_division=0))
        acc["recall"].append(recall_score(yb, pred, zero_division=0))
        acc["f1"].append(f1_score(yb, pred, zero_division=0))
        if prob:
            acc["brier"].append(brier_score_loss(yb, np.clip(sb, 0, 1)))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acc.items()}


def metrics_at(y_true, y_pred, score, prob=True):
    d = {"accuracy": accuracy_score(y_true, y_pred),
         "precision": precision_score(y_true, y_pred, zero_division=0),
         "recall": recall_score(y_true, y_pred, zero_division=0),
         "f1": f1_score(y_true, y_pred, zero_division=0),
         "roc_auc": roc_auc_score(y_true, score), "pr_auc": average_precision_score(y_true, score)}
    if prob:
        d["brier"] = brier_score_loss(y_true, np.clip(score, 0, 1))
    return d


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def plot_confusions(y_test, pred_default, pred_tuned, thr, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, pred, title in zip(axes, [pred_default, pred_tuned],
                               ["Default threshold", f"Tuned threshold ({thr:.3f})"]):
        cm = confusion_matrix(y_test, pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["no", "yes"], yticklabels=["no", "yes"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
    savefig(fig, path)


def plot_curves(y_test, score, base_rate, path):
    fpr, tpr, _ = roc_curve(y_test, score)
    prec, rec, _ = precision_recall_curve(y_test, score)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, score):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve (test set)")
    axes[0].legend()
    axes[1].plot(rec, prec, label=f"PR-AUC = {average_precision_score(y_test, score):.3f}")
    axes[1].axhline(base_rate, color="k", ls="--", lw=1, label=f"no-skill = {base_rate:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve (test set)")
    axes[1].legend()
    savefig(fig, path)


def plot_comparison(table, path):
    t = table[table["Model"] != "Dummy (majority class)"].sort_values("CV PR-AUC")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, col, color in zip(axes, ["CV PR-AUC", "CV ROC-AUC"], ["#DD8452", "#4C72B0"]):
        ax.barh(t["Model"], t[col], xerr=t[col + " std"], color=color, capsize=3, error_kw={"lw": 1})
        for i, v in enumerate(t[col]):
            ax.text(v, i + 0.28, f" {v:.3f}", va="center", fontsize=8)
        ax.set_title(f"{col} (5-fold CV, mean +/- 1 SD over folds)")
        ax.set_xlim((t[col] - t[col + " std"]).min() * 0.95, min(1.0, (t[col] + t[col + " std"]).max() * 1.04))
    savefig(fig, path)


def plot_calibration(path, y_oof, cands, chosen, y_test, s_deployed, s_raw):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    colors = {"none": "#4C72B0", "sigmoid": "#55A868", "isotonic": "#DD8452"}
    lim = 0.0
    for name, s in cands.items():
        rel = reliability_table(y_oof, s)
        lim = max(lim, rel["mean_pred"].max(), rel["obs_rate"].max())
        axes[0].plot(rel["mean_pred"], rel["obs_rate"], marker="o", color=colors[name],
                     label=f"{name}  (Brier {brier_score_loss(y_oof, np.clip(s, 0, 1)):.4f})",
                     lw=2.5 if name == chosen else 1.2)
    rel = reliability_table(y_test, s_deployed)
    lim = max(lim, rel["mean_pred"].max(), rel["obs_rate"].max()) * 1.05
    axes[0].plot([0, lim], [0, lim], "k--", lw=1)
    axes[0].set_title("Selection evidence: out-of-fold reliability (dev data)")
    axes[0].set_xlabel("mean predicted probability (equal-count bins)")
    axes[0].set_ylabel("observed subscription rate")
    axes[0].legend(fontsize=8)
    if s_raw is not None:
        r0 = reliability_table(y_test, s_raw)
        axes[1].plot(r0["mean_pred"], r0["obs_rate"], marker="o", color="#4C72B0", label="uncalibrated")
    axes[1].plot(rel["mean_pred"], rel["obs_rate"], marker="s", color="#C44E52",
                 label=f"deployed model ({chosen})")
    axes[1].plot([0, lim], [0, lim], "k--", lw=1)
    axes[1].set_title("Held-out test set reliability")
    axes[1].set_xlabel("mean predicted probability (equal-count bins)")
    axes[1].set_ylabel("observed subscription rate")
    axes[1].legend(fontsize=8)
    axes[2].hist(s_deployed, bins=40, color="#8172B3")
    axes[2].set_yscale("log")
    axes[2].set_title("Distribution of deployed scores (test)")
    axes[2].set_xlabel("predicted probability")
    savefig(fig, path)


def plot_gains_lift(y, s, gains, path):
    c = curve_by_threshold(y, s)
    base = float(np.mean(y))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(np.r_[0, c["flagged"]], np.r_[0, c["recall"]], lw=2, label="model")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="random calling")
    for q in (0.1, 0.2, 0.3):
        row = gains.loc[np.isclose(gains["top_share"], q)].iloc[0]
        axes[0].scatter([q], [row["capture"]], color="red", zorder=5)
        axes[0].annotate(f"top {q:.0%} -> {row['capture']:.0%}", (q, row["capture"]),
                         textcoords="offset points", xytext=(8, -14), fontsize=9)
    axes[0].set_xlabel("share of clients contacted (highest score first)")
    axes[0].set_ylabel("share of all subscribers reached")
    axes[0].set_title("Cumulative gains (test set)")
    axes[0].legend(loc="lower right")
    dec = gains.copy()
    # lift per decile slice (not cumulative): precision within each 10% slice / base rate
    cum_hits = dec["capture"].to_numpy() * float(np.sum(y))
    slice_hits = np.diff(np.r_[0, cum_hits])
    slice_lift = (slice_hits / (0.1 * len(y))) / base
    axes[1].bar(np.arange(1, len(slice_lift) + 1), slice_lift, color="#DD8452")
    axes[1].axhline(1, color="k", ls="--", lw=1)
    axes[1].set_xlabel("decile of predicted score (1 = highest-scored 10%)")
    axes[1].set_ylabel("lift vs. overall rate")
    axes[1].set_title("Lift by decile (test set)")
    savefig(fig, path)


def plot_threshold_tradeoff(y_test, s_test, y_oof, s_oof, ops, path):
    ct, co = curve_by_threshold(y_test, s_test), curve_by_threshold(y_oof, s_oof)
    hi = float(np.quantile(s_test, 0.995))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for c, ls, tag in [(ct, "-", "test"), (co, ":", "CV")]:
        m = c["threshold"] <= hi
        ax.plot(c["threshold"][m], c["precision"][m], ls, color="#C44E52", label=f"precision ({tag})")
        ax.plot(c["threshold"][m], c["recall"][m], ls, color="#4C72B0", label=f"recall ({tag})")
        ax.plot(c["threshold"][m], c["flagged"][m], ls, color="#8C8C8C", label=f"share of clients called ({tag})")
    for _, r in ops.iterrows():
        if r["Rule"].startswith(("F1", "Precision >= 60", "Recall >= 80")) and not pd.isna(r["Threshold"]):
            ax.axvline(r["Threshold"], color="green", lw=0.8, ls="--")
            ax.text(r["Threshold"], 1.02, r["Rule"].split(" (")[0], rotation=0, fontsize=8, ha="center")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("decision threshold on the predicted score")
    ax.set_title("Threshold trade-off: solid = test set, dotted = cross-validated training predictions", pad=18)
    ax.legend(fontsize=8, ncol=2, loc="center right")
    savefig(fig, path)


def plot_fairness(tab, path):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(tab))
    w = 0.27
    ax.bar(x - w, tab["actual_rate"], w, label="actual subscription rate", color="#8C8C8C")
    ax.bar(x, tab["flagged_rate"], w, label="share flagged by model", color="#4C72B0")
    ax.bar(x + w, tab["recall"], w, label="recall (subscribers found)", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(tab["age_group"], tab["n"])])
    ax.set_title("Model behaviour by age group (test set, tuned threshold)")
    ax.legend(fontsize=8)
    savefig(fig, path)


# --------------------------------------------------------------------------------------
# feature importance (the TEST set is never used here)
# --------------------------------------------------------------------------------------
ENGINEERED_TO_RAW = {"campaign_log": "campaign", "pdays_clean": "pdays", "prev_contacted": "pdays",
                     "age_group": "age"}


def raw_column_of(encoded_name):
    prefix, name = encoded_name.split("__", 1)
    if prefix == "num":
        return ENGINEERED_TO_RAW.get(name, name)
    for c in sorted(CAT_FE, key=len, reverse=True):
        if name.startswith(c + "_"):
            return ENGINEERED_TO_RAW.get(c, c)
    return name


def cv_permutation_importance(best, X, y, cv, fig_dir, out_dir, n_val=2500, n_repeats=3):
    """Permutation importance measured on the VALIDATION part of every CV fold (model refitted on the
    training part), so each estimate uses data the fitted model has not seen - and the test set stays untouched."""
    rng = np.random.RandomState(RANDOM_STATE)
    rows = []
    for k, (tr, va) in enumerate(cv.split(X, y)):
        est = clone(best).fit(X.iloc[tr], y.iloc[tr])
        if len(va) > n_val:
            va = rng.choice(va, n_val, replace=False)
        pi = permutation_importance(est, X.iloc[va], y.iloc[va], scoring="average_precision",
                                    n_repeats=n_repeats, random_state=RANDOM_STATE + k, n_jobs=-1)
        rows.append(pd.Series(pi.importances_mean, index=X.columns))
    imp = pd.DataFrame(rows)
    mean, sd = imp.mean(), imp.std(ddof=1)
    s = mean.sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(s.index, s.values, xerr=sd[s.index], color="#C44E52", capsize=2)
    ax.set_title("Permutation importance on CV validation folds\n(drop in PR-AUC when a column is shuffled; "
                 "bars = SD over folds)")
    savefig(fig, fig_dir / "feature_importance_permutation.png")
    pd.DataFrame({"mean_drop_in_pr_auc": mean, "sd_over_folds": sd}).sort_values(
        "mean_drop_in_pr_auc", ascending=False).to_csv(out_dir / "permutation_importance_cv.csv")
    return {k: float(v) for k, v in s[::-1].head(10).items()}, mean


def model_importance(best, fig_dir, perm_mean):
    """Model-native importance (trees) or coefficients (linear). Fitted on training data only."""
    out = {}
    try:
        names = best.named_steps["prep"].named_steps["encode"].get_feature_names_out()
        clf = best.named_steps["clf"]
        vals, label = None, None
        if hasattr(clf, "feature_importances_") and "pca" not in best.named_steps:
            vals, label = clf.feature_importances_, "Model feature importance"
        elif hasattr(clf, "coef_") and "pca" not in best.named_steps and clf.coef_.ndim == 2:
            vals, label = clf.coef_[0], "Coefficient (standardised features)"
        if vals is not None:
            s = pd.Series(vals, index=names)
            top = s.reindex(s.abs().sort_values(ascending=False).index).head(20)[::-1]
            fig, ax = plt.subplots(figsize=(8, 6.5))
            ax.barh([n.replace("num__", "").replace("cat__", "") for n in top.index], top.values,
                    color="#55A868")
            ax.set_title(f"{label}: top 20 encoded features")
            savefig(fig, fig_dir / "feature_importance_model.png")
            out["model_importance_top"] = {k: float(v) for k, v in top[::-1].head(10).items()}

            # same quantity summed back to the raw columns, so it can be compared with permutation importance
            grouped = s.abs().groupby([raw_column_of(n) for n in names]).sum().sort_values()
            grouped = grouped / grouped.sum()
            pm = perm_mean.clip(lower=0)
            pm = pm / pm.sum() if pm.sum() > 0 else pm
            fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
            axes[0].barh(grouped.index, grouped.values, color="#55A868")
            axes[0].set_title("Model-based importance, summed per raw column\n(share of total)")
            ps = pm.sort_values()
            axes[1].barh(ps.index, ps.values, color="#C44E52")
            axes[1].set_title("Permutation importance on CV folds\n(share of total)")
            fig.suptitle("Two importance measures can rank correlated features differently", y=1.02)
            savefig(fig, fig_dir / "feature_importance_compare.png")
            out["model_importance_grouped_top"] = {k: float(v) for k, v in grouped[::-1].head(10).items()}
    except Exception as e:  # pragma: no cover
        log(f"  (model-native importance skipped: {e})")
    return out


# --------------------------------------------------------------------------------------
# chronological validation
# --------------------------------------------------------------------------------------
def _fit_eval(est, Xtr, ytr, Xte, yte, sub):
    est = clone(est)
    if sub and len(Xtr) > sub:
        Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=sub, stratify=ytr, random_state=RANDOM_STATE)
    est.fit(Xtr, ytr)
    s = positive_score(est, Xte)
    base = float(np.mean(yte))
    return {"pr_auc": average_precision_score(yte, s), "roc_auc": roc_auc_score(yte, s), "base_rate": base,
            "n_train": len(Xtr)}


def chronological_analysis(models, fitted, table, final_name, make_deployed, X, y, fig_dir, out_dir, n_boot):
    """Train on EARLIER rows, test on LATER rows (the file is ordered by contact date).
    (a) forward-chaining time-series CV inside the first 85% of rows, (b) one holdout on the last 15%.
    The model configurations are the ones tuned with random CV; they are not re-tuned here."""
    n = len(X)
    cut = int(round(n * 0.85))
    Xd, Xt, yd, yt = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    tscv = TimeSeriesSplit(n_splits=5)
    tasks, keys = [], []
    for name in fitted:
        sub = models[name].get("subsample")
        for k, (tr, te) in enumerate(tscv.split(Xd)):
            tasks.append((fitted[name], Xd.iloc[tr], yd.iloc[tr], Xd.iloc[te], yd.iloc[te], sub))
            keys.append((name, k))
        tasks.append((fitted[name], Xd, yd, Xt, yt, sub))
        keys.append((name, "holdout"))
    res = Parallel(n_jobs=-1)(delayed(_fit_eval)(*t) for t in tasks)
    byname = {}
    for (name, k), r in zip(keys, res):
        byname.setdefault(name, {})[k] = r

    rows, fold_rows = [], []
    for _, trow in table.iterrows():
        name = trow["Model"]
        folds = [byname[name][k] for k in range(5)]
        ho = byname[name]["holdout"]
        base_dev = float(yd.mean())
        rows.append({
            "Model": name,
            "Random-CV PR-AUC": trow["CV PR-AUC"],
            "Random-CV lift (PR-AUC / base rate)": trow["CV PR-AUC"] / float(y.mean()),
            "Random-CV ROC-AUC": trow["CV ROC-AUC"],
            "TimeSeries-CV PR-AUC": np.mean([f["pr_auc"] for f in folds]),
            "TimeSeries-CV PR-AUC std": np.std([f["pr_auc"] for f in folds], ddof=1),
            "TimeSeries-CV lift": np.mean([f["pr_auc"] / f["base_rate"] for f in folds]),
            "TimeSeries-CV ROC-AUC": np.mean([f["roc_auc"] for f in folds]),
            "Chrono-holdout PR-AUC": ho["pr_auc"],
            "Chrono-holdout lift": ho["pr_auc"] / ho["base_rate"],
            "Chrono-holdout ROC-AUC": ho["roc_auc"],
        })
        if name == final_name:
            for k, f in enumerate(folds):
                fold_rows.append({"fold": k + 1, "train_rows": f["n_train"], "test_base_rate": f["base_rate"],
                                  "pr_auc": f["pr_auc"], "lift": f["pr_auc"] / f["base_rate"], "roc_auc": f["roc_auc"]})
    comp = pd.DataFrame(rows)
    comp.to_csv(out_dir / "chronological_comparison.csv", index=False)
    fold_tab = pd.DataFrame(fold_rows)
    fold_tab.to_csv(out_dir / "chronological_folds_final_model.csv", index=False)

    # deep-dive: the deployed configuration trained on the early rows only, tested on the later rows
    est = make_deployed()
    sub = models[final_name].get("subsample")
    Xtr, ytr = (train_test_split(Xd, yd, train_size=sub, stratify=yd, random_state=RANDOM_STATE)[::2]
                if sub and len(Xd) > sub else (Xd, yd))
    est.fit(Xtr, ytr)
    method = "predict_proba" if hasattr(est, "predict_proba") else "decision_function"
    prob = method == "predict_proba"
    cvs = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(make_deployed(), Xtr, ytr, cv=cvs, method=method, n_jobs=-1)
    oof = oof[:, 1] if oof.ndim == 2 else oof
    p, r, t = precision_recall_curve(ytr, oof)
    thr = float(t[int(np.argmax(f1_from(p[:-1], r[:-1])))])
    default_thr = 0.5 if prob else 0.0
    s = positive_score(est, Xt)
    d_default = metrics_at(yt, (s >= default_thr).astype(int), s, prob)
    d_tuned = metrics_at(yt, (s >= thr).astype(int), s, prob)
    detail = {"train_rows": int(len(Xd)), "test_rows": int(len(Xt)),
              "train_positive_rate": float(yd.mean()), "test_positive_rate": float(yt.mean()),
              "tuned_threshold_on_early_rows": thr, "metrics_default_threshold": d_default,
              "metrics_tuned_threshold": d_tuned,
              "lift_pr_auc_over_base_rate": float(d_tuned["pr_auc"] / yt.mean()),
              "ci_tuned_threshold": bootstrap_ci(yt, s, thr, prob, n_boot)}
    if prob:
        detail["calibration_on_later_rows"] = prob_quality(yt, s)

    # figure
    plot = comp[comp["Model"] != "Dummy (majority class)"].sort_values("Random-CV PR-AUC")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
    yy = np.arange(len(plot))
    h = 0.27
    for ax, cols, title in [
        (axes[0], ["Random-CV ROC-AUC", "TimeSeries-CV ROC-AUC", "Chrono-holdout ROC-AUC"],
         "ROC-AUC (independent of base rate)"),
        (axes[1], ["Random-CV lift (PR-AUC / base rate)", "TimeSeries-CV lift", "Chrono-holdout lift"],
         "PR-AUC lift = PR-AUC / base rate")]:
        for j, (c, lab, colr) in enumerate(zip(cols, ["random CV", "time-series CV", "chronological holdout"],
                                               ["#4C72B0", "#55A868", "#C44E52"])):
            ax.barh(yy + (j - 1) * h, plot[c], h, label=lab, color=colr)
        ax.set_yticks(yy)
        ax.set_yticklabels(plot["Model"] if ax is axes[0] else [""] * len(plot))
        ax.set_title(title)
        ax.legend(fontsize=8)
    if prob:
        rel = reliability_table(yt, s)
        lim = max(rel["mean_pred"].max(), rel["obs_rate"].max()) * 1.05
        axes[2].plot(rel["mean_pred"], rel["obs_rate"], marker="o", color="#C44E52")
        axes[2].plot([0, lim], [0, lim], "k--", lw=1)
        axes[2].set_xlabel("mean predicted probability")
        axes[2].set_ylabel("observed rate on the later rows")
        axes[2].set_title(f"{final_name}: reliability on later rows\n(base rate {yt.mean():.0%} vs {yd.mean():.0%} in training)")
    savefig(fig, fig_dir / "chronological_validation.png")
    return comp, fold_tab, detail


# --------------------------------------------------------------------------------------
# results summary for report writing
# --------------------------------------------------------------------------------------
def write_results_summary(path, meta, table, ops, cal_tab, comp, fold_tab, fair, gains, prof):
    L = []
    d = meta["dataset"]
    L.append("# Results summary (auto-generated - every number below comes from the last training run)\n")
    L.append("## 1. Data and protocol")
    L.append(f"- File `{d['file']}`: {d['rows_raw']:,} rows -> {d['rows_used']:,} after removing {d['duplicates_removed']} duplicates; "
             f"{d['n_input_features']} input features; subscription rate {d['positive_rate']:.2%}.")
    L.append(f"- `duration` removed (target leakage). Random stratified split: {meta['split']['dev_rows']:,} development rows "
             f"(5-fold stratified CV for tuning / selection) and {meta['split']['test_rows']:,} test rows used once.")
    L.append(f"- Subscription rate by time period (file order): see `figures/eda_time_drift.png`. "
             f"Rate in the first 85% of rows vs last 15%: {meta['chronological']['detail']['train_positive_rate']:.1%} vs "
             f"{meta['chronological']['detail']['test_positive_rate']:.1%}.\n")
    L.append("## 2. Model comparison (5-fold stratified CV on the development data)")
    cols = ["Model", "CV PR-AUC", "CV PR-AUC std", "CV ROC-AUC", "PR-AUC diff vs best", "Paired p-value vs best", "Verdict vs best"]
    L.append(md_table(table[cols]))
    tied = [m for m, v in zip(table["Model"], table["Verdict vs best"]) if str(v).startswith("tied")]
    L.append(f"\nSelected (highest mean CV PR-AUC): **{meta['final_model']}**. Models statistically tied with it "
             f"(Nadeau-Bengio corrected paired t-test, 5 folds - low power): {', '.join(tied) if tied else 'none'}. "
             "Treat the ranking among tied models as a tie, not a win.\n")
    L.append("## 3. Final model on the held-out test set (95% bootstrap CIs)")
    m = meta["test_metrics_tuned_threshold"]
    ci = meta["test_metrics_ci"]
    rows = []
    for k in ["pr_auc", "roc_auc", "precision", "recall", "f1"] + (["brier"] if "brier" in ci else []):
        rows.append({"Metric (tuned threshold)": k, "Value": m[k], "95% CI": f"[{ci[k][0]:.4f}, {ci[k][1]:.4f}]"})
    L.append(md_table(pd.DataFrame(rows)))
    L.append(f"\nAt the default threshold ({meta['default_threshold']:g}) test recall is "
             f"{meta['test_metrics_default_threshold']['recall']:.3f} and precision "
             f"{meta['test_metrics_default_threshold']['precision']:.3f}; the F1-optimal threshold "
             f"({meta['tuned_threshold']:.3f}) gives recall {m['recall']:.3f}, precision {m['precision']:.3f}.\n")
    L.append("## 4. Choosing a threshold for the intended use (thresholds chosen on out-of-fold scores; metrics on the test set)")
    L.append(md_table(ops.drop(columns=["CV precision", "CV recall"], errors="ignore"), "{:.3f}"))
    L.append("\nGains: " + "; ".join(f"top {int(r.top_share * 100)}% of clients reach {r.capture:.0%} of subscribers"
                                     for r in gains.itertuples() if r.top_share in (0.1, 0.2, 0.3, 0.5)) + ".\n")
    L.append("## 5. Probability calibration (out-of-fold evidence on development data)")
    L.append(md_table(cal_tab))
    c = meta["calibration"]
    L.append(f"\nDecision: **{c['chosen_method']}** ({c['rule']}). Test-set Brier of the deployed model "
             f"{c['test_deployed']['brier']:.4f}, ECE {c['test_deployed']['ece']:.4f}; "
             f"Brier skill score vs. predicting the base rate: {c['test_deployed']['brier_skill_score']:.3f}.\n")
    L.append("## 6. Chronological validation (train on earlier rows, test on later rows)")
    L.append(md_table(comp[["Model", "Random-CV ROC-AUC", "TimeSeries-CV ROC-AUC", "Chrono-holdout ROC-AUC",
                            "Random-CV lift (PR-AUC / base rate)", "TimeSeries-CV lift", "Chrono-holdout lift"]], "{:.3f}"))
    cd = meta["chronological"]["detail"]
    L.append(f"\nFinal configuration trained on the first {cd['train_rows']:,} rows, tested on the last {cd['test_rows']:,}: "
             f"PR-AUC {cd['metrics_tuned_threshold']['pr_auc']:.3f} (lift {cd['lift_pr_auc_over_base_rate']:.2f}x), "
             f"ROC-AUC {cd['metrics_tuned_threshold']['roc_auc']:.3f}; at the threshold tuned on the earlier rows: "
             f"precision {cd['metrics_tuned_threshold']['precision']:.3f}, recall {cd['metrics_tuned_threshold']['recall']:.3f}. "
             "PR-AUC is not comparable across periods with different base rates, so lift and ROC-AUC are shown.")
    if "calibration_on_later_rows" in cd:
        q = cd["calibration_on_later_rows"]
        L.append(f" Mean predicted probability on the later rows: {q['mean_predicted']:.3f} vs observed rate {q['observed_rate']:.3f}.")
    L.append("\nTime-series CV folds for the final model:\n")
    L.append(md_table(fold_tab, "{:.3f}"))
    L.append("\n## 7. Feature importance (test set NOT used)")
    L.append("- Permutation importance (CV validation folds), top 10: " +
             ", ".join(f"{k} ({v:.4f})" for k, v in meta["importance"]["permutation_importance_cv_top"].items()))
    if "model_importance_grouped_top" in meta["importance"]:
        L.append("- Model-based importance summed per raw column, top 10: " +
                 ", ".join(f"{k} ({v:.3f})" for k, v in meta["importance"]["model_importance_grouped_top"].items()))
    L.append("- The two rankings can differ because correlated features share importance in the model-based measure "
             "while permutation importance measures the loss from breaking one column at a time.\n")
    L.append("## 8. Fairness check by age group (test set, tuned threshold; descriptive only)")
    L.append(md_table(fair, "{:.3f}"))
    L.append("")
    u = meta["unsupervised"]
    L.append("## 9. Unsupervised analysis - interpret cautiously")
    L.append(f"- PCA: {u['pca_components_for_95pct_variance']} of {u['n_encoded_features']} encoded features for 95% variance (no strong low-dimensional structure).")
    L.append(f"- K-Means: best silhouette {u['kmeans_best_silhouette']:.3f} at k={u['kmeans_best_k_by_silhouette']} (weak separation; "
             f"values below ~0.25 indicate little cluster structure). Seed-to-seed agreement (ARI): mean {u['kmeans_seed_stability_ari_mean']:.2f}, "
             f"min {u['kmeans_seed_stability_ari_min']:.2f}. Cluster subscription rates: {u['kmeans_cluster_subscription_rate']}.")
    L.append("- Cluster profile (raw-feature means) - check whether clusters simply reflect the economic period:\n")
    L.append(md_table(prof.reset_index(), "{:.3f}"))
    edge = "the optimum lies at the edge of the tested range, so no reliable number of components can be claimed" \
        if u["gmm_optimum_at_edge_of_range"] else "the optimum lies inside the tested range"
    L.append(f"\n- GMM (10 PCs, full covariance, tested {u['gmm_tested_range'][0]}-{u['gmm_tested_range'][1]} components): "
             f"BIC minimum at {u['gmm_best_components_by_bic']}, AIC minimum at {u['gmm_best_components_by_aic']}; {edge}.\n")
    L.append("## 10. Reproducibility")
    L.append(f"- Library versions: {meta['versions']}; random_state = {RANDOM_STATE}.")
    path.write_text("\n".join(L))


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bank-additional-full.csv")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--fast", action="store_true", help="subsample data + smaller grids (smoke test)")
    ap.add_argument("--value-ratio", type=float, default=5.0,
                    help="illustrative business assumption: one subscription is worth this many call costs")
    ap.add_argument("--calibration", default="auto", choices=["auto", "none", "sigmoid", "isotonic"],
                    help="auto = adopt calibration only if it lowers out-of-fold Brier score by >= 1%%")
    args = ap.parse_args()

    out = Path(args.outdir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    n_boot = 200 if args.fast else 1000

    # ---- 1. load (row order = contact date order is preserved; it is needed for the chronological check) ----
    df_raw = load_data(args.data)
    assert TARGET in df_raw.columns, "Target column 'y' not found - is this bank-additional-full.csv?"
    n_dupes = int(df_raw.duplicated().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)
    if args.fast:
        df = df.sample(n=min(6000, len(df)), random_state=RANDOM_STATE).sort_index().reset_index(drop=True)
    dataset_summary(df_raw, df, n_dupes, args.data, out)

    # ---- 2. EDA ----
    log("\n[EDA] saving figures ...")
    run_eda(df, fig_dir)

    # ---- 3. split ----
    X, y = split_xy(df)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.15, stratify=y,
                                                    random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    log(f"\nSplit: dev(train+CV)={len(X_dev)}  test={len(X_test)}  positive rate dev={y_dev.mean():.3f} test={y_test.mean():.3f}")

    # ---- 4. unsupervised ----
    log("\n[Unsupervised] PCA / K-Means / GMM ...")
    unsup = unsupervised_analysis(X_dev, y_dev, fig_dir, out, n_sample=2500 if args.fast else 6000)
    log(f"  PCA components for 95% variance: {unsup['pca_components_for_95pct_variance']} / {unsup['n_encoded_features']}")
    log(f"  K-Means best k (silhouette): {unsup['kmeans_best_k_by_silhouette']} "
        f"(silhouette {unsup['kmeans_best_silhouette']}, seed-stability ARI {unsup['kmeans_seed_stability_ari_mean']})")
    log(f"  GMM best components (BIC): {unsup['gmm_best_components_by_bic']}"
        f"{'  <-- edge of tested range' if unsup['gmm_optimum_at_edge_of_range'] else ''}")

    # ---- 5. models ----
    log("\n[Models] tuning with 5-fold stratified CV (primary metric = PR-AUC) ...")
    models = build_models(args.fast)
    table, fitted, fit_data, fold_df = fit_all(models, X_dev, y_dev, cv)
    table.to_csv(out / "model_comparison.csv", index=False)
    fold_df.to_csv(out / "cv_fold_scores_pr_auc.csv")
    plot_comparison(table, fig_dir / "model_comparison.png")
    log("\n" + table[["Model", "CV PR-AUC", "CV PR-AUC std", "CV ROC-AUC", "PR-AUC diff vs best",
                      "Paired p-value vs best", "Verdict vs best"]].round(4).to_string(index=False))

    # ---- 6. final model, calibration check, thresholds ----
    final_name = table.loc[0, "Model"]
    best = fitted[final_name]
    Xf, yf = fit_data[final_name]
    log(f"\n[Final model] {final_name}  (highest mean CV PR-AUC; see 'Verdict vs best' for ties)")
    method_raw = "predict_proba" if hasattr(best, "predict_proba") else "decision_function"
    is_proba = method_raw == "predict_proba"
    oof_raw = cross_val_predict(clone(best), Xf, yf, cv=cv, method=method_raw, n_jobs=-1)
    oof_raw = oof_raw[:, 1] if oof_raw.ndim == 2 else oof_raw

    log("  [Calibration] comparing none / sigmoid / isotonic on out-of-fold predictions ...")
    cal_tab, chosen, cands = calibration_study(best, Xf, yf, cv, oof_raw, is_proba, args.calibration)
    cal_tab.to_csv(out / "calibration_comparison.csv", index=False)
    log("\n" + cal_tab.round(4).to_string(index=False))
    if chosen == "none":
        deployed = best
        make_deployed = lambda: clone(best)  # noqa: E731
        oof = cands["none"]
    else:
        make_deployed = lambda: CalibratedClassifierCV(clone(best), method=chosen, cv=3)  # noqa: E731
        deployed = make_deployed().fit(Xf, yf)
        oof = cands[chosen]
    log(f"  -> deployed model: {final_name} with calibration = {chosen}")
    prob = hasattr(deployed, "predict_proba")
    default_thr = 0.5 if prob else 0.0
    prec, rec, thr = precision_recall_curve(yf, oof)
    threshold = float(thr[int(np.argmax(f1_from(prec[:-1], rec[:-1])))])
    log(f"  F1-optimal threshold from out-of-fold scores: {threshold:.3f} (default {default_thr})")

    # ---- 7. one-time test evaluation ----
    score = positive_score(deployed, X_test)
    pred_default = (score >= default_thr).astype(int)
    pred_tuned = (score >= threshold).astype(int)
    test_default = metrics_at(y_test, pred_default, score, prob)
    test_tuned = metrics_at(y_test, pred_tuned, score, prob)
    log("  TEST (default thr): " + ", ".join(f"{k}={v:.4f}" for k, v in test_default.items()))
    log("  TEST (tuned thr)  : " + ", ".join(f"{k}={v:.4f}" for k, v in test_tuned.items()))
    test_ci = bootstrap_ci(y_test, score, threshold, prob, n_boot)
    log("  95% bootstrap CI  : " + ", ".join(f"{k}=[{a:.3f},{b:.3f}]" for k, (a, b) in test_ci.items()))
    plot_confusions(y_test, pred_default, pred_tuned, threshold, fig_dir / "confusion_matrix.png")
    plot_curves(y_test, score, float(y_test.mean()), fig_dir / "roc_pr_curves.png")

    # calibration on the test set (reporting only; the choice above was made on out-of-fold data)
    raw_test = positive_score(best, X_test) if (is_proba and chosen != "none") else None
    plot_calibration(fig_dir / "calibration.png", yf, cands, chosen, y_test, score, raw_test)
    cal_meta = {"chosen_method": chosen,
                "rule": "adopt calibration only if out-of-fold Brier improves by >= 1%" if args.calibration == "auto"
                else f"forced by --calibration {args.calibration}",
                "out_of_fold": cal_tab.set_index("method").to_dict(orient="index"),
                "test_deployed": prob_quality(y_test, score) if prob else None}
    if raw_test is not None:
        cal_meta["test_uncalibrated"] = prob_quality(y_test, raw_test)
    log(f"  Calibration (test): Brier={cal_meta['test_deployed']['brier']:.4f}  ECE={cal_meta['test_deployed']['ece']:.4f}"
        f"  Brier skill={cal_meta['test_deployed']['brier_skill_score']:.3f}")

    # operating points, gains / lift
    ops = build_operating_points(yf.values, oof, y_test.values, score, threshold, default_thr, args.value_ratio)
    ops.to_csv(out / "operating_points.csv", index=False)
    gains = gains_table(y_test.values, score)
    gains.to_csv(out / "gains_table.csv", index=False)
    plot_gains_lift(y_test.values, score, gains, fig_dir / "gains_lift.png")
    plot_threshold_tradeoff(y_test.values, score, yf.values, oof, ops, fig_dir / "threshold_tradeoff.png")
    log("\n" + ops.round(3).to_string(index=False))

    def thr_of(prefix):
        r = ops[ops["Rule"].str.startswith(prefix)]
        return None if r.empty or pd.isna(r["Threshold"].iloc[0]) else float(r["Threshold"].iloc[0])

    operating = {"F1-optimal (balanced)": threshold}
    for label, prefix in [("High precision (precision >= 60%)", "Precision >= 60"),
                          ("High recall (recall >= 80%)", "Recall >= 80"),
                          ("Call the top 20% of clients", "Call top 20")]:
        t = thr_of(prefix)
        if t is not None:
            operating[label] = t

    # fairness by age group (descriptive)
    ag = pd.cut(X_test["age"].astype(float), bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    fair_rows = []
    for g in AGE_LABELS:
        m = (ag == g).values
        if m.sum() == 0:
            continue
        e = eval_rule(y_test.values[m], score[m], threshold)
        fair_rows.append({"age_group": g, "n": int(m.sum()), "actual_rate": float(y_test.values[m].mean()),
                          "flagged_rate": e["flagged_share"], "precision": e["precision"], "recall": e["recall"]})
    fair = pd.DataFrame(fair_rows)
    fair.to_csv(out / "fairness_age_group.csv", index=False)
    plot_fairness(fair, fig_dir / "fairness_age_group.png")

    # ---- 8. chronological validation ----
    log("\n[Chronological validation] train on earlier rows, test on later rows ...")
    comp, fold_tab, chrono_detail = chronological_analysis(models, fitted, table, final_name, make_deployed, X, y,
                                                           fig_dir, out, n_boot)
    log("\n" + comp[["Model", "Random-CV ROC-AUC", "TimeSeries-CV ROC-AUC", "Chrono-holdout ROC-AUC",
                     "Random-CV lift (PR-AUC / base rate)", "TimeSeries-CV lift", "Chrono-holdout lift"]]
        .round(3).to_string(index=False))
    log(f"  base rate: first 85% of rows = {chrono_detail['train_positive_rate']:.3f}, last 15% = "
        f"{chrono_detail['test_positive_rate']:.3f}")

    # ---- 9. importance (CV validation folds; test set untouched) ----
    log("\n[Importance] permutation importance on CV validation folds ...")
    perm_top, perm_mean = cv_permutation_importance(best, Xf, yf, cv, fig_dir, out)
    imp = model_importance(best, fig_dir, perm_mean)
    imp["permutation_importance_cv_top"] = perm_top
    imp["source"] = "permutation importance computed on cross-validation validation folds; test set not used"

    # ---- save artefacts ----
    joblib.dump(deployed, out / "best_model.joblib")
    ranks = table[["Model", "Verdict vs best"]].set_index("Model")["Verdict vs best"].to_dict()
    meta = {
        "final_model": final_name,
        "calibration_method": chosen,
        "best_params": table.loc[0, "Best hyperparameters"],
        "score_type": "probability" if prob else "decision_function",
        "default_threshold": default_thr,
        "tuned_threshold": threshold,
        "operating_thresholds": operating,
        "score_quantiles": [float(v) for v in np.quantile(oof, np.linspace(0, 1, 101))],
        "value_ratio_assumption": args.value_ratio,
        "test_metrics_default_threshold": test_default,
        "test_metrics_tuned_threshold": test_tuned,
        "test_metrics_ci": test_ci,
        "model_selection": {"verdicts_vs_best": ranks,
                            "note": "Nadeau-Bengio corrected paired t-test on 5 CV folds; low power, so 'tied' means "
                                    "'cannot be distinguished', not 'identical'."},
        "calibration": cal_meta,
        "gains": gains.to_dict(orient="records"),
        "fairness_age_group": fair.to_dict(orient="records"),
        "chronological": {"detail": chrono_detail, "final_model_folds": fold_tab.to_dict(orient="records")},
        "economic_presets": economic_presets(X, y, min_rows=20 if args.fast else 100),
        "dataset": {"file": Path(args.data).name, "rows_used": int(len(df)), "rows_raw": int(len(df_raw)),
                    "duplicates_removed": n_dupes, "n_input_features": int(X.shape[1]),
                    "positive_rate": float(y.mean()), "dropped_leaky_columns": LEAKY_COLUMNS,
                    "fast_mode": bool(args.fast)},
        "split": {"dev_rows": int(len(X_dev)), "test_rows": int(len(X_test)), "cv": "5-fold stratified"},
        "categories": {c: sorted(X[c].unique().tolist()) for c in CAT_RAW},
        "numeric_ranges": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                               "median": float(X[c].median())} for c in NUM_RAW},
        "unsupervised": unsup,
        "importance": imp,
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    prof = pd.read_csv(out / "kmeans_cluster_profile.csv", index_col=0)
    write_results_summary(out / "results_summary.md", meta, table, ops, cal_tab, comp, fold_tab, fair, gains, prof)
    log(f"\nDone in {time.time() - t_start:.0f}s. Outputs in: {out.resolve()}")


if __name__ == "__main__":
    main()