"""Supervised models, evaluation and projection — same logic and settings as the Colab notebook."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix,
                             mean_squared_error, precision_recall_fscore_support, r2_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

FEATURES = ["School Year", "Geolocation_Code", "Type of School", "Elementary", "Junior High School"]
TARGET = "Senior High School"
SEED = 42


def _encode(df):
    return pd.get_dummies(df[FEATURES].copy(), columns=["Type of School"], drop_first=True)


# ----------------------------------------------------------------------------- regression
@st.cache_data(show_spinner=False)
def fit_regressors(fdf):
    """Random Forest Regressor + Decision Tree Regressor (depth 5) on an 80/20 split."""
    X, y = _encode(fdf), fdf[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    rf = RandomForestRegressor(n_estimators=100, random_state=SEED).fit(X_train, y_train)
    dt = DecisionTreeRegressor(max_depth=5, random_state=SEED).fit(X_train, y_train)

    out = {"columns": list(X.columns), "X_train": X_train, "y_test": y_test.values,
           "n_train": len(X_train), "n_test": len(X_test), "rf": rf, "dt": dt}
    for key, model in (("rf", rf), ("dt", dt)):
        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        out[f"{key}_pred"] = pred
        out[f"{key}_metrics"] = {"MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_test, pred)}
    out["rf_importance"] = rf.feature_importances_
    return out


# --------------------------------------------------------------------------- classification
def _report_df(y_true, y_pred):
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0,
                                target_names=["Low Density", "High Density"])
    df = pd.DataFrame(rep).T
    df["support"] = df["support"].astype(int)
    return df.round(3)


@st.cache_data(show_spinner=False)
def fit_classifiers(fdf):
    """Logistic Regression, Decision Tree, Random Forest and Categorical Naive Bayes
    predicting Is_High_Density (Senior High count above the median)."""
    median_shs = fdf[TARGET].median()
    y = (fdf[TARGET] > median_shs).astype(int)

    X_enc = _encode(fdf)
    X_train, X_test, y_train, y_test = train_test_split(X_enc, y, test_size=0.2, random_state=SEED, stratify=y)
    scaler = StandardScaler()
    X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)

    # Categorical NB needs discrete features
    X_nb = fdf[FEATURES].copy()
    kbd = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile", random_state=SEED)
    X_nb[["Elementary", "Junior High School"]] = kbd.fit_transform(X_nb[["Elementary", "Junior High School"]])
    X_nb["Type of School"] = OrdinalEncoder().fit_transform(X_nb[["Type of School"]])
    X_nb = X_nb.astype(int)
    X_train_nb, X_test_nb, y_train_nb, y_test_nb = train_test_split(
        X_nb, y, test_size=0.2, random_state=SEED, stratify=y)

    lr = LogisticRegression(random_state=SEED).fit(X_train_s, y_train)
    dt = DecisionTreeClassifier(max_depth=5, random_state=SEED).fit(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(X_train, y_train)
    cnb = CategoricalNB(min_categories=(X_nb.max(axis=0).values + 1)).fit(X_train_nb, y_train_nb)

    runs = {  # name: (model, X_test, y_test)
        "Logistic Regression": (lr, X_test_s, y_test),
        "Decision Tree": (dt, X_test, y_test),
        "Random Forest": (rf, X_test, y_test),
        "Categorical Naive Bayes": (cnb, X_test_nb, y_test_nb),
    }
    results, roc, rows = {}, {}, []
    for name, (model, Xt, yt) in runs.items():
        pred = model.predict(Xt)
        fpr, tpr, _ = roc_curve(yt, model.predict_proba(Xt)[:, 1])
        p, r, f1, _ = precision_recall_fscore_support(yt, pred, average="weighted", zero_division=0)
        acc = accuracy_score(yt, pred)
        results[name] = {"accuracy": acc, "cm": confusion_matrix(yt, pred), "report": _report_df(yt, pred)}
        roc[name] = (fpr, tpr, auc(fpr, tpr))
        rows.append({"Model": name, "Accuracy": acc, "Precision": p, "Recall": r, "F1-Score": f1, "AUC": auc(fpr, tpr)})

    return {"median": float(median_shs), "positive_rate": float(y.mean()), "n_train": len(X_train), "n_test": len(X_test),
            "columns": list(X_enc.columns), "results": results, "roc": roc,
            "comparison": pd.DataFrame(rows), "lr_coef": lr.coef_[0], "rf_clf": rf}


# ------------------------------------------------------------------------------ projection
@st.cache_data(show_spinner=False)
def project_shs(fdf, horizon=5):
    """Train the Random Forest Regressor and forecast Senior High School counts for the next `horizon` years.
    Elementary / JHS values are held at the latest observed year (same assumption as the notebook)."""
    X_enc = _encode(fdf)
    X_train, _, y_train, _ = train_test_split(X_enc, fdf[TARGET], test_size=0.2, random_state=SEED)
    rf = RandomForestRegressor(n_estimators=100, random_state=SEED).fit(X_train, y_train)

    last_year = int(fdf["School Year"].max())
    base = fdf[fdf["School Year"] == last_year][FEATURES]
    frames = [base.assign(**{"School Year": last_year + i}) for i in range(1, horizon + 1)]
    future = pd.concat(frames, ignore_index=True)

    X_future = pd.get_dummies(future, columns=["Type of School"], drop_first=True)
    X_future = X_future.reindex(columns=X_enc.columns, fill_value=0)
    future["Predicted_SHS"] = rf.predict(X_future)

    hist = fdf.groupby("School Year")[TARGET].sum().reset_index()
    proj = future.groupby("School Year")["Predicted_SHS"].sum().reset_index().rename(columns={"Predicted_SHS": TARGET})
    return hist, proj, future, last_year


def predict_point(reg, clf, row):
    """Score a single what-if record with the Random Forest regressor and classifier."""
    X = pd.get_dummies(pd.DataFrame([row])[FEATURES], columns=["Type of School"], drop_first=True)
    X = X.reindex(columns=reg["columns"], fill_value=0)
    return float(reg["rf"].predict(X)[0]), float(clf["rf_clf"].predict_proba(X)[0, 1])
