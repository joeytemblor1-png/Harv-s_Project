"""
School Analytics Dashboard
Descriptive & predictive analysis of Public vs Private schools in the Philippines (2019-2024).
Run with:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import ml_utils as ml
from data_utils import (LEVELS, REQUIRED, info_table, missing_columns, normalise, prepare, read_any,
                        region_lookup, year_label)
from styles import callout, hero, inject_css, section, side_label, sidebar_brand, status

# --- edit these three lines for your submission ---------------------------------------------------
PROJECT_TITLE = "Public & Private Schools in the Philippines"
AUTHOR = "Your Name"
COURSE = "Midterm Project · Data Analytics"
# --------------------------------------------------------------------------------------------------

DEFAULT_DATA = Path(__file__).parent / "data" / "schools_raw.csv"
FILE_TYPES = ["csv", "xlsx", "xls", "json"]

st.set_page_config(page_title="School Analytics Dashboard", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()


# ======================================================================================= SIDEBAR
def load_upload(uploaded, label):
    """Read + validate an upload. Returns (DataFrame | None, error message | None)."""
    if uploaded is None:
        return None, None
    try:
        df = normalise(read_any(uploaded))
    except Exception as exc:  # noqa: BLE001 - show any parsing problem to the user
        return None, f"{label}: could not read file ({exc})"
    missing = missing_columns(df)
    if missing:
        return None, f"{label}: missing column(s) {', '.join(missing)}"
    return df, None


with st.sidebar:
    sidebar_brand("Dashboard", "School analytics · 2019–2024")

    side_label("Upload data")
    raw_file = st.file_uploader("Raw dataset", type=FILE_TYPES, key="raw",
                                help="Used for the descriptive analytics. CSV, Excel or JSON.")
    ml_file = st.file_uploader("Structured dataset (machine learning)", type=FILE_TYPES, key="ml",
                               help="Optional. Used to train the predictive and supervised models. "
                                    "If you skip it, the models are trained on the raw dataset.")

    raw_df, raw_err = load_upload(raw_file, "Raw dataset")
    ml_df, ml_err = load_upload(ml_file, "Structured dataset")

    if raw_df is None:
        raw_df = normalise(pd.read_csv(DEFAULT_DATA))
        raw_source = "Bundled sample dataset"
    else:
        raw_source = raw_file.name
    ml_source = ml_file.name if ml_df is not None else "Derived from the raw dataset"
    if ml_df is None:
        ml_df = raw_df

    status(f"<b>Raw:</b> {raw_source}", "ok" if raw_file and not raw_err else "warn")
    status(f"<b>ML:</b> {ml_source}", "ok" if ml_file and not ml_err else "warn")
    for err in (raw_err, ml_err):
        if err:
            st.error(err)
            st.caption("Using the fallback dataset instead.")

    side_label("Analysis options")
    exclude_national = st.toggle("Exclude national aggregate row", value=False,
                                 help="The dataset has a 'Philippines' row that already sums every region. "
                                      "The Colab notebook keeps it, so it is on by default to match your results. "
                                      "Turn this on to remove the double counting.")

    base_df = prepare(raw_df, exclude_national)
    ml_data = prepare(ml_df, exclude_national)

    side_label("Descriptive filters")
    years = sorted(base_df["School Year"].unique())
    types = sorted(base_df["Type of School"].unique())
    region_col = "Geolocation" if "Geolocation" in base_df.columns else "Geolocation_Code"
    regions = sorted(base_df[region_col].unique())
    with st.expander("Year, sector and region", expanded=False):
        sel_years = st.multiselect("School year", years, default=years, format_func=year_label)
        sel_types = st.multiselect("Type of school", types, default=types)
        sel_regions = st.multiselect("Region", regions, default=regions)
    st.caption("Filters apply to the descriptive tab only. Models always use the full dataset, as in the notebook.")

    st.markdown(f'<div class="status" style="margin-top:1.4rem"><b>{AUTHOR}</b><br>{COURSE}</div>', unsafe_allow_html=True)

desc_df = base_df[base_df["School Year"].isin(sel_years) & base_df["Type of School"].isin(sel_types)
                  & base_df[region_col].isin(sel_regions)]

# ========================================================================================= HEADER
hero(PROJECT_TITLE,
     "An end-to-end look at how many elementary, junior high and senior high schools exist across Philippine regions — "
     "what the data says (descriptive), where it is heading (predictive) and how well different supervised models learn from it.",
     [f"{len(base_df):,} records", f"{base_df['Geolocation_Code'].nunique()} regions",
      f"{base_df['School Year'].nunique()} school years", "Random Forest · Logistic Regression · Decision Tree · Naive Bayes"])

if desc_df.empty:
    st.warning("No records match the current filters. Widen the filters in the sidebar to continue.")
    st.stop()

pub_share = desc_df.loc[desc_df["Type of School"] == "Public", LEVELS].sum().sum() / max(desc_df[LEVELS].sum().sum(), 1)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Records analysed", f"{len(desc_df):,}")
k2.metric("Regions covered", desc_df["Geolocation_Code"].nunique())
k3.metric("School years", desc_df["School Year"].nunique())
k4.metric("Public share of schools", f"{pub_share:.1%}")

tab_desc, tab_pred, tab_sup = st.tabs(["Descriptive Analytics", "Predictive Analytics", "Supervised Models"])

# ============================================================================ DESCRIPTIVE ANALYTICS
with tab_desc:
    section("Dataset overview", "A first look at the records behind every chart: what each column holds, its type and how complete it is.")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Preview (first 10 rows)**")
        st.dataframe(desc_df.head(10), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Structure**")
        st.dataframe(info_table(desc_df), hide_index=True, width="stretch")
    with st.expander("Summary statistics"):
        st.dataframe(desc_df[LEVELS].describe().round(1).T, width="stretch")
    callout("<b>Data note.</b> Rows labelled <i>Total</i> are removed so schools are not counted twice (Private + Public = Total). "
            "The raw file also contains a national <i>Philippines</i> aggregate; use the sidebar switch to drop it if you want regional figures only.", "note")

    section("Relationship explorer", "Pick any two numeric columns to see how they relate. Each dot is one region, sector and school year.")
    numeric = desc_df.select_dtypes("number").columns.tolist()
    sc1, sc2, _ = st.columns([1, 1, 2])
    x_col = sc1.selectbox("X axis", numeric, index=numeric.index("Elementary") if "Elementary" in numeric else 0)
    y_col = sc2.selectbox("Y axis", numeric, index=numeric.index("Senior High School") if "Senior High School" in numeric else 1)
    st.plotly_chart(charts.scatter(desc_df, x_col, y_col), width="stretch")

    section("Private vs public schools", "Total school counts for each level, split by sector and summed over the selected years.")
    fig, melted = charts.level_bars(desc_df)
    st.plotly_chart(fig, width="stretch")
    lvl_tot = melted.groupby("Type of School")["Total Count"].sum()
    if {"Public", "Private"} <= set(lvl_tot.index):
        callout(f"<b>Reading the chart.</b> Public schools make up <b>{lvl_tot['Public'] / lvl_tot.sum():.1%}</b> of all schools in the selection, "
                f"with {lvl_tot['Public']:,.0f} public vs {lvl_tot['Private']:,.0f} private across the three levels.", "info")

    section("Distribution of school counts", "How many schools a typical region holds at each level. The line is a smoothed density estimate.")
    st.plotly_chart(charts.histogram(desc_df), width="stretch")
    st.markdown('<div class="caption">Counts are right-skewed: most records hold a few hundred schools while a handful of large regions (and the national aggregate, when included) reach into the thousands.</div>', unsafe_allow_html=True)

    section("Averages and overall share")
    a, b = st.columns(2)
    a.plotly_chart(charts.average_bar(desc_df), width="stretch")
    b.plotly_chart(charts.share_pie(desc_df), width="stretch")
    shares = desc_df[LEVELS].sum()
    callout(f"<b>Level mix.</b> Elementary schools account for <b>{shares.iloc[0] / shares.sum():.1%}</b> of the total, "
            f"junior high for <b>{shares.iloc[1] / shares.sum():.1%}</b> and senior high for <b>{shares.iloc[2] / shares.sum():.1%}</b>.")

    section("Trends and regional detail", "Additional views that put the notebook's totals in context over time and across regions.")
    st.plotly_chart(charts.yearly_trend(desc_df), width="stretch")
    if "Geolocation" in desc_df.columns:
        lvl = st.radio("Region chart level", LEVELS, index=2, horizontal=True)
        st.plotly_chart(charts.region_bars(desc_df, lvl), width="stretch")
    st.plotly_chart(charts.correlation(desc_df), width="stretch")

# ============================================================================ PREDICTIVE ANALYTICS
with tab_pred:
    section("Five-year Senior High School outlook",
            "A Random Forest Regressor, trained on every historical record, forecasts the number of Senior High Schools for the next five school years.")
    hist, proj, future, last_year = ml.project_shs(ml_data)
    start, end = hist["Senior High School"].iloc[-1], proj["Senior High School"].iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Actual · {year_label(last_year)}", f"{start:,.0f}")
    m2.metric(f"Projected · {year_label(last_year + 5)}", f"{end:,.0f}", f"{(end - start) / start:+.1%} vs latest actual", delta_color="off")
    m3.metric("Forecast horizon", "5 school years")
    m4.metric("Records scored", f"{len(future):,}")

    st.plotly_chart(charts.projection(hist, proj, last_year), width="stretch")

    table = pd.concat([hist.assign(Period="Historical"), proj.assign(Period="Projected")])
    table.insert(0, "School year", table["School Year"].map(year_label))
    table = table[["School year", "Period", "Senior High School"]].rename(columns={"Senior High School": "Total Senior High Schools"})
    table["Total Senior High Schools"] = table["Total Senior High Schools"].round(0).astype(int)
    t1, t2 = st.columns([2, 3])
    with t1:
        st.markdown("**Projection table**")
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download projection (CSV)", table.to_csv(index=False).encode(), "shs_projection.csv", "text/csv")
    with t2:
        st.markdown("**How the projection is built**")
        st.markdown(
            "1. Train the Random Forest on all historical records (80/20 split, 100 trees, seed 42).\n"
            f"2. Take every region and sector from the latest year ({year_label(last_year)}) and keep its Elementary and Junior High counts constant.\n"
            "3. Advance *School Year* by one to five years and let the model predict Senior High counts.\n"
            "4. Add the predictions up by year and join them to the historical line.")
    callout("<b>Interpretation limit.</b> Tree-based models cannot extrapolate beyond the years they were trained on, and Elementary/Junior High counts are held "
            "fixed, so the projection tends to level off instead of following a long-run trend. Treat it as a scenario <i>if recent conditions persist</i>, not a guarantee.", "note")

    section("What-if estimator", "Describe a hypothetical region and see what the trained Random Forest predicts for Senior High Schools.")
    reg = ml.fit_regressors(ml_data)
    clf = ml.fit_classifiers(ml_data)
    lookup = region_lookup(ml_data)
    name_to_code = {v: k for k, v in lookup.items()}
    w1, w2, w3 = st.columns(3)
    sel_region = w1.selectbox("Region", sorted(name_to_code))
    sel_type = w2.selectbox("Type of school", sorted(ml_data["Type of School"].unique()))
    sel_year = w3.selectbox("School year", list(range(1, int(ml_data["School Year"].max()) + 6)),
                            index=int(ml_data["School Year"].max()) - 1, format_func=year_label)
    w4, w5 = st.columns(2)
    elem = w4.number_input("Elementary schools", 0, 100000, int(ml_data["Elementary"].median()), step=50)
    jhs = w5.number_input("Junior High schools", 0, 100000, int(ml_data["Junior High School"].median()), step=25)
    pred_shs, p_high = ml.predict_point(reg, clf, {"School Year": sel_year, "Geolocation_Code": name_to_code[sel_region],
                                                   "Type of School": sel_type, "Elementary": elem, "Junior High School": jhs})
    r1, r2 = st.columns(2)
    r1.metric("Predicted Senior High Schools", f"{pred_shs:,.0f}")
    r2.metric("Probability of 'High Density'", f"{p_high:.0%}",
              help=f"High Density = more than the median of {clf['median']:.1f} Senior High Schools per record.")

# ================================================================================ SUPERVISED MODELS
with tab_sup:
    section("Supervised learning", "Two regressors predict the <i>number</i> of Senior High Schools. Four classifiers predict whether a record is "
            "<i>High Density</i> (Senior High count above the median). Every model uses the same features and an 80/20 train–test split.")
    reg = ml.fit_regressors(ml_data)
    clf = ml.fit_classifiers(ml_data)

    best_reg = "Random Forest" if reg["rf_metrics"]["R2"] >= reg["dt_metrics"]["R2"] else "Decision Tree"
    best_clf = clf["comparison"].sort_values("Accuracy", ascending=False).iloc[0]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Training / test records", f"{reg['n_train']} / {reg['n_test']}")
    s2.metric("Best regressor (R²)", best_reg, f"R² {max(reg['rf_metrics']['R2'], reg['dt_metrics']['R2']):.3f}", delta_color="off")
    s3.metric("Best classifier (accuracy)", best_clf["Model"], f"{best_clf['Accuracy']:.1%}", delta_color="off")
    s4.metric("High-density threshold", f"> {clf['median']:.1f}", "median Senior High count", delta_color="off")

    t_rf, t_lr, t_dt, t_nb, t_cmp = st.tabs(["Random Forest", "Logistic Regression", "Decision Tree",
                                             "Categorical Naive Bayes", "Model comparison"])

    def reg_metrics(m):
        a, b, c = st.columns(3)
        a.metric("MSE", f"{m['MSE']:,.2f}")
        b.metric("RMSE", f"{m['RMSE']:,.2f}")
        c.metric("R² score", f"{m['R2']:.4f}")

    def class_block(name, color, extra=None):
        r = clf["results"][name]
        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{r['accuracy']:.4f}")
        b.metric("AUC", f"{clf['roc'][name][2]:.3f}")
        c.metric("Test records", int(r["cm"].sum()))
        left, right = st.columns(2)
        left.plotly_chart(charts.confusion(r["cm"], color, f"Confusion matrix — {name}"), width="stretch")
        if extra is not None:
            right.plotly_chart(extra, width="stretch")
        else:
            right.markdown("**Classification report**")
            right.dataframe(r["report"], width="stretch")
        if extra is not None:
            st.markdown("**Classification report**")
            st.dataframe(r["report"], width="stretch")

    with t_rf:
        section("Random Forest Regressor", "An ensemble of 100 decision trees whose predictions are averaged. Predicts the number of Senior High Schools.")
        reg_metrics(reg["rf_metrics"])
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.importances(reg["columns"], reg["rf_importance"], charts.TEAL, "Feature importances in Random Forest"), width="stretch")
        c2.plotly_chart(charts.actual_vs_pred(reg["y_test"], reg["rf_pred"], "#F08A6C", "Actual vs predicted (Random Forest)"), width="stretch")
        top = reg["columns"][int(reg["rf_importance"].argmax())]
        callout(f"<b>Takeaway.</b> The model explains <b>{reg['rf_metrics']['R2']:.1%}</b> of the variation in Senior High School counts on unseen data. "
                f"<b>{top}</b> is the most influential feature.")
        with st.expander("Model setup"):
            st.markdown(f"- **Target:** Senior High School count\n- **Features:** {', '.join(reg['columns'])}\n"
                        "- **Encoding:** one-hot for Type of School (first level dropped)\n- **Settings:** 100 trees, random state 42, 80/20 split")

    with t_lr:
        section("Logistic Regression", "A linear classifier for the High Density label. Features are standardised so coefficients are comparable.")
        class_block("Logistic Regression", charts.BLUE, charts.coefficients(clf["columns"], clf["lr_coef"]))
        with st.expander("Model setup"):
            st.markdown(f"- **Target:** Is_High_Density (1 when Senior High count > {clf['median']:.1f})\n- **Features:** {', '.join(clf['columns'])}\n"
                        "- **Preprocessing:** one-hot encoding + StandardScaler\n- **Split:** 80/20, stratified, random state 42")

    with t_dt:
        section("Decision Tree Regressor", "A single tree limited to depth 5, which makes its splitting rules easy to read.")
        reg_metrics(reg["dt_metrics"])
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**Decision tree structure (top splits)**")
            st.pyplot(charts.decision_tree_figure(reg["dt"], reg["columns"]))
        with c2:
            st.plotly_chart(charts.actual_vs_pred(reg["y_test"], reg["dt_pred"], "#9D8BD4", "Actual vs predicted (Decision Tree)"), width="stretch")
        with st.expander("Model setup"):
            st.markdown("- **Target:** Senior High School count\n- **Settings:** max depth 5 to limit overfitting, random state 42\n"
                        "- **Reading the tree:** each box shows the split rule, the number of samples and the average predicted value.")

    with t_nb:
        section("Categorical Naive Bayes", "A probabilistic classifier that needs discrete inputs, so Elementary and Junior High counts are cut into five quantile bins.")
        class_block("Categorical Naive Bayes", charts.VIOLET)
        with st.expander("Model setup"):
            st.markdown("- **Target:** Is_High_Density\n- **Preprocessing:** KBinsDiscretizer (5 quantile bins) on Elementary and Junior High, OrdinalEncoder on Type of School\n"
                        "- **Split:** 80/20, stratified, random state 42")

    with t_cmp:
        section("Model comparison", "All four classifiers evaluated on the same held-out records.")
        comp = clf["comparison"]
        styled = comp.style.format({c: "{:.4f}" for c in comp.columns if c != "Model"}).highlight_max(
            subset=[c for c in comp.columns if c != "Model"], color="#D6EFE9")
        st.dataframe(styled, hide_index=True, width="stretch")
        st.download_button("Download comparison (CSV)", comp.round(4).to_csv(index=False).encode(), "model_comparison.csv", "text/csv")
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(charts.roc(clf["roc"]), width="stretch")
        c2.plotly_chart(charts.metric_compare(comp), width="stretch")
        st.markdown("**Regressors**")
        rc = pd.DataFrame({"Model": ["Random Forest Regressor", "Decision Tree Regressor"],
                           "MSE": [reg["rf_metrics"]["MSE"], reg["dt_metrics"]["MSE"]],
                           "RMSE": [reg["rf_metrics"]["RMSE"], reg["dt_metrics"]["RMSE"]],
                           "R²": [reg["rf_metrics"]["R2"], reg["dt_metrics"]["R2"]]})
        st.dataframe(rc.style.format({"MSE": "{:,.2f}", "RMSE": "{:,.2f}", "R²": "{:.4f}"}), hide_index=True, width="stretch")
        callout(f"<b>Conclusion.</b> <b>{best_clf['Model']}</b> leads the classifiers with {best_clf['Accuracy']:.1%} accuracy, "
                f"and the <b>{best_reg}</b> regressor gives the best R² for predicting counts. "
                + (" That is why the Random Forest Regressor drives the five-year projection." if best_reg == "Random Forest" else ""), "info")

st.markdown(f'<div class="footer">{PROJECT_TITLE} · {AUTHOR} · {COURSE}</div>', unsafe_allow_html=True)
