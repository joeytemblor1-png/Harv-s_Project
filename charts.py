"""All charts. Each one mirrors a visualization in the Colab notebook (re-built in Plotly so it is interactive)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from data_utils import LEVELS, year_label
from styles import AMBER, BLUE, CORAL, GOLD, INK, LINE, MUTED, TEAL, VIOLET

LEVEL_COLORS = {"Elementary": TEAL, "Junior High School": GOLD, "Senior High School": VIOLET}
TYPE_COLORS = {"Public": BLUE, "Private": AMBER}
MODEL_COLORS = {"Logistic Regression": BLUE, "Decision Tree": AMBER, "Random Forest": TEAL, "Categorical Naive Bayes": VIOLET}
FONT = "IBM Plex Sans, sans-serif"


def _style(fig, title=None, height=420, legend=True):
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16, color=INK, family="Newsreader, serif")) if title else None,
        font=dict(family=FONT, color=INK, size=13), height=height,
        paper_bgcolor="white", plot_bgcolor="white", showlegend=legend,
        margin=dict(l=20, r=20, t=60 if title else 20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    return fig


# ------------------------------------------------------------------- descriptive
def scatter(df, x, y, color_by="Type of School"):
    fig = px.scatter(df, x=x, y=y, color=color_by if color_by in df.columns else None,
                     color_discrete_map=TYPE_COLORS, opacity=0.75,
                     hover_data=[c for c in ["Geolocation", "School Year"] if c in df.columns])
    fig.update_traces(marker=dict(size=9, line=dict(width=0.6, color="white")))
    return _style(fig, f"{y} vs {x}", legend=color_by in df.columns)


def level_bars(fdf):
    totals = fdf.groupby("Type of School")[LEVELS].sum().reset_index()
    melted = totals.melt(id_vars="Type of School", var_name="School Level", value_name="Total Count")
    fig = px.bar(melted, x="School Level", y="Total Count", color="Type of School", barmode="group",
                 color_discrete_map=TYPE_COLORS, text_auto=",")
    fig.update_traces(textposition="outside", cliponaxis=False)
    return _style(fig, "Total number of private vs public schools by level", 430), melted


def histogram(fdf, bins=30):
    fig = go.Figure()
    for level in LEVELS:
        vals = fdf[level].dropna().values
        counts, edges = np.histogram(vals, bins=bins)
        width = edges[1] - edges[0]
        fig.add_trace(go.Histogram(x=vals, nbinsx=bins, name=level, opacity=0.5, marker_color=LEVEL_COLORS[level],
                                   legendgroup=level, hovertemplate="%{x}: %{y} regions<extra>" + level + "</extra>"))
        if len(np.unique(vals)) > 1:  # KDE curve scaled to counts, like seaborn's kde=True
            xs = np.linspace(vals.min(), vals.max(), 300)
            fig.add_trace(go.Scatter(x=xs, y=gaussian_kde(vals)(xs) * len(vals) * width, mode="lines",
                                     line=dict(color=LEVEL_COLORS[level], width=2.5), legendgroup=level, showlegend=False,
                                     hoverinfo="skip"))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Number of schools in a geolocation region")
    fig.update_yaxes(title="Frequency")
    return _style(fig, "Distribution of school counts across levels", 440)


def average_bar(fdf):
    avg = fdf[LEVELS].mean().reset_index()
    avg.columns = ["School Level", "Average Count"]
    fig = px.bar(avg, x="School Level", y="Average Count", color="School Level", color_discrete_map=LEVEL_COLORS,
                 text=avg["Average Count"].map("{:,.0f}".format))
    fig.update_traces(textposition="outside", cliponaxis=False)
    return _style(fig, "Average schools per regional record", 400, legend=False)


def share_pie(fdf):
    shares = fdf[LEVELS].sum()
    fig = go.Figure(go.Pie(labels=shares.index, values=shares.values, hole=0.45, pull=[0.04] * 3, sort=False,
                           marker=dict(colors=[LEVEL_COLORS[l] for l in shares.index], line=dict(color="white", width=2)),
                           textinfo="percent", textfont=dict(size=14), direction="clockwise", rotation=140))
    return _style(fig, "Overall share of school levels", 400)


def yearly_trend(fdf):
    t = fdf.groupby(["School Year", "Type of School"])[LEVELS].sum().reset_index()
    t = t.melt(id_vars=["School Year", "Type of School"], var_name="Level", value_name="Schools")
    t["Year"] = t["School Year"].map(year_label)
    fig = px.line(t, x="Year", y="Schools", color="Level", line_dash="Type of School", markers=True,
                  color_discrete_map=LEVEL_COLORS)
    fig.update_traces(line=dict(width=2.4))
    return _style(fig, "School counts over time, by level and sector", 430)


def region_bars(fdf, level="Senior High School", top=None):
    g = fdf.groupby(["Geolocation", "Type of School"])[level].sum().reset_index()
    order = g.groupby("Geolocation")[level].sum().sort_values().index
    if top:
        order = order[-top:]
    g = g[g["Geolocation"].isin(order)]
    fig = px.bar(g, y="Geolocation", x=level, color="Type of School", orientation="h", color_discrete_map=TYPE_COLORS,
                 category_orders={"Geolocation": list(order)})
    fig.update_yaxes(title=None)
    return _style(fig, f"{level} counts by region (summed over selected years)", max(420, 26 * len(order) + 120))


def correlation(fdf):
    cols = [c for c in ["School Year", "Geolocation_Code"] + LEVELS if c in fdf.columns]
    corr = fdf[cols].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale=[[0, "#F3D9D4"], [0.5, "#FFFFFF"], [1, BLUE]],
                    zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(coloraxis_showscale=False)
    return _style(fig, "Correlation between numeric variables", 420, legend=False)


# ------------------------------------------------------------------- supervised
def importances(names, values, color=TEAL, title="Feature importances"):
    order = np.argsort(values)
    fig = go.Figure(go.Bar(x=np.array(values)[order], y=np.array(names)[order], orientation="h", marker_color=color,
                           text=[f"{v:.3f}" for v in np.array(values)[order]], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Relative importance", range=[0, float(np.max(values)) * 1.2])
    return _style(fig, title, 400, legend=False)


def actual_vs_pred(y_true, y_pred, color, title, label="Senior High Schools"):
    lo, hi = float(min(np.min(y_true), np.min(y_pred))), float(max(np.max(y_true), np.max(y_pred)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="Test records",
                             marker=dict(color=color, size=10, opacity=0.8, line=dict(width=1, color=INK))))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                             line=dict(color=INK, dash="dash", width=2)))
    fig.update_xaxes(title=f"Actual {label}")
    fig.update_yaxes(title=f"Predicted {label}")
    return _style(fig, title, 420)


def confusion(cm, color, title):
    labels = ["Low Density", "High Density"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto="d", aspect="auto",
                    color_continuous_scale=[[0, "#FFFFFF"], [1, color]])
    fig.update_traces(textfont=dict(size=22))
    fig.update_xaxes(title="Predicted", side="bottom")
    fig.update_yaxes(title="Actual")
    fig.update_layout(coloraxis_showscale=False)
    return _style(fig, title, 400, legend=False)


def coefficients(names, coefs):
    order = np.argsort(coefs)
    colors = [TEAL if c >= 0 else CORAL for c in np.array(coefs)[order]]
    fig = go.Figure(go.Bar(x=np.array(coefs)[order], y=np.array(names)[order], orientation="h", marker_color=colors,
                           text=[f"{v:+.2f}" for v in np.array(coefs)[order]], textposition="outside", cliponaxis=False))
    fig.add_vline(x=0, line_dash="dash", line_color=INK)
    span = float(np.max(np.abs(coefs))) * 1.25
    fig.update_xaxes(title="Coefficient (log-odds impact, standardised features)", range=[-span, span])
    return _style(fig, "Feature coefficients — Logistic Regression", 400, legend=False)


def roc(roc_data):
    fig = go.Figure()
    for name, (fpr, tpr, a) in roc_data.items():
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {a:.2f})",
                                 line=dict(color=MODEL_COLORS[name], width=3, dash="dashdot" if "Naive" in name else "solid")))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess (AUC = 0.50)",
                             line=dict(color=MUTED, dash="dash", width=1.5)))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.05])
    fig.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.04, xanchor="right", x=0.98,
                                  bgcolor="rgba(255,255,255,.85)", bordercolor=LINE, borderwidth=1))
    return _style(fig, "Receiver operating characteristic (ROC) comparison", 500)


def metric_compare(comp):
    m = comp.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score")
    fig = px.bar(m, x="Metric", y="Score", color="Model", barmode="group", color_discrete_map=MODEL_COLORS)
    fig.update_yaxes(range=[0, 1.05])
    return _style(fig, "Classifier metrics side by side", 420)


def projection(hist, proj, last_year):
    h = hist.assign(Label=hist["School Year"].map(year_label))
    bridge = pd.concat([h.tail(1)[["School Year", "Senior High School"]], proj]).assign(
        Label=lambda d: d["School Year"].map(year_label))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["Label"], y=h["Senior High School"], mode="lines+markers", name="Historical actuals",
                             line=dict(color=BLUE, width=3), marker=dict(size=9)))
    fig.add_trace(go.Scatter(x=bridge["Label"], y=bridge["Senior High School"], mode="lines+markers",
                             name="Random Forest 5-year projection", line=dict(color=AMBER, width=3, dash="dash"),
                             marker=dict(size=9, symbol="square")))
    fig.add_vrect(x0=h["Label"].iloc[-1], x1=bridge["Label"].iloc[-1], fillcolor=AMBER, opacity=0.06, line_width=0)
    fig.update_xaxes(title="School year")
    fig.update_yaxes(title="Total Senior High School count")
    return _style(fig, "Historical and projected Senior High School counts (5-year outlook)", 460)


def decision_tree_figure(model, feature_names, max_depth=2):
    """Matplotlib tree plot (plotly can't draw sklearn trees) — styled to match the dashboard."""
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    fig, ax = plt.subplots(figsize=(13, 6.2))
    plot_tree(model, max_depth=max_depth, feature_names=list(feature_names), filled=True, rounded=True,
              ax=ax, fontsize=10, impurity=False, precision=1)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    return fig
