import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats
from io import BytesIO

from utils.study import get_study_model, numeric, dimension_scores, variable_scores
from utils.diagnostics import normality_table, mardia
from utils.ui_helpers import round_frame

st.set_page_config(page_title="Normality Test", page_icon="🔔", layout="wide")

st.title("🔔 Normality Test")
st.write(
    "Univariate normality (skewness, kurtosis, Shapiro–Wilk, D'Agostino–Pearson) "
    "and multivariate normality (Mardia's test) of items, dimensions and variables."
)

if "df" not in st.session_state:
    st.warning("⚠ Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state["df"]
model = get_study_model(st.session_state, df)
variables = model["variables"]

if not variables:
    st.warning(
        "⚠️ No variables are defined. Complete the Study Variable Setup on the "
        "Home page (or define constructs on the PLS-SEM Analysis page)."
    )
    st.stop()

st.info(
    "ℹ️ PLS-SEM is a non-parametric method and does **not** require normally "
    "distributed data (Hair et al., 2022). Normality is still reported to "
    "describe the data and to justify the use of PLS-SEM and bootstrapping."
)

level = st.radio("Level of analysis", ["Items", "Dimensions", "Variables"], horizontal=True)

if level == "Items":
    data = numeric(df, [i for info in variables.values() for i in info["items"]])
elif level == "Dimensions":
    data = dimension_scores(df, variables)
    if data.empty:
        st.info("No dimensions are defined; showing variables instead.")
        data = variable_scores(df, variables)
else:
    data = variable_scores(df, variables)

criterion = st.selectbox(
    "Acceptable range for skewness and kurtosis",
    [
        "±1 (Hair et al., 2022)",
        "±2 (George & Mallery, 2010)",
        "|skewness| < 3 and |kurtosis| < 10 (Kline, 2016)",
    ],
)
if criterion.startswith("±1"):
    skew_limit, kurt_limit = 1.0, 1.0
elif criterion.startswith("±2"):
    skew_limit, kurt_limit = 2.0, 2.0
else:
    skew_limit, kurt_limit = 3.0, 10.0

table = normality_table(data)
table = table.rename(columns={"Name": {"Items": "Item", "Dimensions": "Dimension", "Variables": "Variable"}[level]})


def judge(row):
    if pd.isna(row.get("Skewness")):
        return "Not available"
    ok = abs(row["Skewness"]) <= skew_limit and abs(row["Kurtosis (excess)"]) <= kurt_limit
    return "✅ Acceptable" if ok else "⚠️ Outside range"


table["Skewness/Kurtosis"] = table.apply(judge, axis=1)
if "Shapiro-Wilk p" in table:
    table["Shapiro-Wilk"] = table["Shapiro-Wilk p"].apply(
        lambda p: "" if pd.isna(p) else ("Normal (p ≥ .05)" if p >= 0.05 else "Non-normal (p < .05)")
    )

st.subheader(f"📊 Univariate normality — {level.lower()}")
st.dataframe(round_frame(table, 3), width="stretch", hide_index=True)

outside = int((table["Skewness/Kurtosis"] == "⚠️ Outside range").sum())
if outside:
    st.warning(f"⚠️ {outside} of {len(table)} {level.lower()} are outside the selected range.")
else:
    st.success(f"✅ All {level.lower()} are within the selected skewness/kurtosis range.")
if "Shapiro-Wilk p" in table:
    non_normal = int((table["Shapiro-Wilk p"] < 0.05).sum())
    st.caption(
        f"Shapiro–Wilk rejects normality for {non_normal} of {len(table)} {level.lower()}. "
        "With Likert data and samples above ~200 the test almost always rejects "
        "normality, so skewness and kurtosis are usually the main criterion."
    )

st.subheader("🧮 Multivariate normality — Mardia's test")
m = mardia(numeric(df, [i for info in variables.values() for i in info["items"]]))
if m:
    mardia_df = pd.DataFrame(
        [
            {"Statistic": "Multivariate skewness (b1p)", "Value": m["Mardia skewness (b1p)"],
             "Test statistic": f"χ² = {m['Skewness χ²']:.2f} (df = {m['Skewness df']:.0f})", "p": m["Skewness p"]},
            {"Statistic": "Multivariate kurtosis (b2p)", "Value": m["Mardia kurtosis (b2p)"],
             "Test statistic": f"z = {m['Kurtosis z']:.2f} (expected b2p = {m['Expected kurtosis p(p+2)']:.0f})",
             "p": m["Kurtosis p"]},
        ]
    )
    st.dataframe(round_frame(mardia_df, 4), width="stretch", hide_index=True)
    st.caption(f"All {m['p']} measurement items, N = {m['n']} complete responses.")
    if m["Skewness p"] < 0.05 or m["Kurtosis p"] < 0.05:
        st.warning(
            "⚠️ The data are not multivariate normal (p < .05). This supports the "
            "use of PLS-SEM with bootstrapping, which does not assume normality."
        )
    else:
        st.success("✅ Mardia's test does not reject multivariate normality.")
else:
    st.info("Mardia's test needs at least two items and more responses than items.")

st.subheader("📈 Distribution plots")
selected = st.selectbox("Select", list(data.columns))
values = pd.to_numeric(data[selected], errors="coerce").dropna().to_numpy(dtype=float)
col1, col2 = st.columns(2)
with col1:
    fig = go.Figure(go.Histogram(x=values, histnorm="probability density", name="Data", marker_color="#90cdf4"))
    if len(values) > 1 and values.std() > 0:
        grid = np.linspace(values.min(), values.max(), 200)
        fig.add_trace(go.Scatter(x=grid, y=stats.norm.pdf(grid, values.mean(), values.std(ddof=1)),
                                 name="Normal curve", line=dict(color="#c53030")))
    fig.update_layout(title=f"Histogram — {selected}", height=380, margin=dict(l=30, r=20, t=50, b=30))
    st.plotly_chart(fig, width="stretch")
with col2:
    if len(values) > 2:
        (theoretical, ordered), (slope, intercept, _) = stats.probplot(values, dist="norm")
        fig = go.Figure(go.Scatter(x=theoretical, y=ordered, mode="markers", name="Observed",
                                   marker=dict(color="#2b6cb0", size=5)))
        fig.add_trace(go.Scatter(x=theoretical, y=slope * theoretical + intercept, name="Normal line",
                                 line=dict(color="#c53030")))
        fig.update_layout(title=f"Normal Q–Q plot — {selected}", xaxis_title="Theoretical quantiles",
                          yaxis_title="Observed values", height=380, margin=dict(l=30, r=20, t=50, b=30))
        st.plotly_chart(fig, width="stretch")

output = BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    table.to_excel(writer, sheet_name=f"Normality {level}"[:31], index=False)
    if m:
        mardia_df.to_excel(writer, sheet_name="Mardia", index=False)
st.download_button(
    "📥 Download normality results (Excel)",
    data=output.getvalue(),
    file_name="Normality_Test.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
