"""Shared helpers for the Bank Term-Deposit project (AIT511 Project-II, problem 3.2).

Used by BOTH ml_project.py (training) and app.py (Streamlit), so the app applies
exactly the same feature engineering and preprocessing that was used in training.

Dataset: UCI Bank Marketing, file bank-additional-full.csv (41,188 rows, 20 inputs + y).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "y"
LEAKY_COLUMNS = ["duration"]  # known only AFTER the call -> target leakage for pre-call prediction

# Raw input columns (after renaming dots to underscores). `duration` is deliberately absent.
CAT_RAW = ["job", "marital", "education", "default", "housing", "loan",
           "contact", "month", "day_of_week", "poutcome"]
NUM_RAW = ["age", "campaign", "pdays", "previous",
           "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
RAW_FEATURES = NUM_RAW + CAT_RAW

# Columns seen by the encoder AFTER feature engineering
NUM_FE = ["age", "campaign", "campaign_log", "pdays_clean", "previous", "prev_contacted",
          "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
CAT_FE = CAT_RAW + ["age_group"]


def load_data(path):
    """Read bank-additional-full.csv (semicolon separated) and tidy column names."""
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:  # file was re-saved with commas
        df = pd.read_csv(path, sep=",")
    df.columns = [c.strip().replace(".", "_") for c in df.columns]
    return df


def split_xy(df):
    """Return X (raw features, `duration` removed) and binary y (yes=1)."""
    y = (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=[TARGET] + [c for c in LEAKY_COLUMNS if c in df.columns])
    return X[RAW_FEATURES].copy(), y


def add_features(X):
    """Feature engineering. Stateless, so it is safe inside a Pipeline (no leakage).

    - prev_contacted : 1 if the client was contacted in a previous campaign (pdays != 999)
    - pdays_clean    : days since last contact, 0 when never contacted (replaces the 999 code)
    - campaign_log   : log(1 + number of contacts in this campaign), tames the long tail
    - age_group      : age bucket (<30, 30-39, 40-49, 50-59, 60+)
    """
    X = X.copy()
    pdays = X["pdays"].astype(float)
    X["prev_contacted"] = (pdays != 999).astype(int)
    X["pdays_clean"] = np.where(pdays == 999, 0.0, pdays)
    X["campaign_log"] = np.log1p(X["campaign"].astype(float))
    X["age_group"] = pd.cut(X["age"].astype(float), bins=[0, 29, 39, 49, 59, 200],
                            labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(str)
    return X.drop(columns=["pdays"])


def make_preprocessor():
    """Feature engineering + scaling + one-hot encoding. Fitted on training data only
    (because it is the first part of every model Pipeline)."""
    encode = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FE),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FE),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("encode", encode),
    ])


def positive_score(model, X):
    """Probability of 'yes' when available, otherwise the decision-function score (e.g. SVC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
