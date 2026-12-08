import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO

from utils.study import get_study_model, guess_demographics

st.set_page_config(page_title="Demographic Profile", page_icon="👥", layout="wide")

st.title("👥 Demographic Profile")
st.write(
    "Frequency and percentage tables for the respondents' demographic "
    "characteristics, kept separate from the questionnaire items."
)

if "df" not in st.session_state:
    st.warning("⚠ Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state["df"]
model = get_study_model(st.session_state, df)

item_columns = {i for info in model["variables"].values() for i in info["items"]}
options = [c for c in df.columns if c not in item_columns]
default = model["demographics"] if model["source"] == "setup" else guess_demographics(df)
if model["source"] != "setup":
    st.info(
        "ℹ️ Demographic columns were detected automatically. Confirm them in "
        "Step 2 of the Study Variable Setup on the Home page and click **Save Study Setup**."
    )
else:
    st.caption("Questionnaire items assigned to variables in the Study Variable Setup are not listed here.")

demographics = st.multiselect(
    "Demographic variables",
    options,
    default=[c for c in default if c in options],
    key="demo_columns",
)

if not demographics:
    st.warning("⚠️ Select at least one demographic variable.")
    st.stop()

st.metric("Respondents", len(df))


def frequency_table(series: pd.Series) -> pd.DataFrame:
    counts = series.value_counts(dropna=False, sort=False)
    try:
        counts = counts.sort_index()
    except TypeError:
        pass
    total = len(series)
    valid_total = int(series.notna().sum())
    rows = []
    cumulative = 0.0
    for category, count in counts.items():
        is_missing = pd.isna(category)
        valid_pct = np.nan if is_missing else 100 * count / valid_total
        if not is_missing:
            cumulative += valid_pct
        rows.append(
            {
                "Category": "Missing" if is_missing else str(category),
                "Frequency": int(count),
                "Percent": round(100 * count / total, 1),
                "Valid Percent": None if is_missing else round(valid_pct, 1),
                "Cumulative Percent": None if is_missing else round(cumulative, 1),
            }
        )
    rows.append({"Category": "Total", "Frequency": total, "Percent": 100.0,
                 "Valid Percent": None, "Cumulative Percent": None})
    return pd.DataFrame(rows)


profile_rows = []
sheets = {}

for column in demographics:
    st.divider()
    st.subheader(f"📌 {column}")
    series = df[column]
    numeric_values = pd.to_numeric(series, errors="coerce")
    is_continuous = numeric_values.notna().sum() > 0 and numeric_values.nunique() > 10

    if is_continuous:
        valid = numeric_values.dropna()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("N", int(valid.count()))
        m2.metric("Mean", f"{valid.mean():.2f}")
        m3.metric("SD", f"{valid.std():.2f}")
        m4.metric("Min", f"{valid.min():g}")
        m5.metric("Max", f"{valid.max():g}")
        width = st.number_input(
            f"Group {column} into intervals of width",
            min_value=1.0,
            value=float(max(1, round((valid.max() - valid.min()) / 5))),
            step=1.0,
            key=f"bin_{column}",
        )
        start = np.floor(valid.min() / width) * width
        edges = np.arange(start, valid.max() + width, width)
        if len(edges) < 2:
            edges = np.array([valid.min(), valid.max() + 1])
        labels = [f"{edges[i]:g}–{edges[i + 1] - (1 if float(width).is_integer() else 0):g}" for i in range(len(edges) - 1)]
        grouped = pd.cut(numeric_values, bins=edges, right=False, labels=labels, include_lowest=True)
        table = frequency_table(grouped.astype(object).where(grouped.notna(), np.nan))
    else:
        table = frequency_table(series)

    left, right = st.columns([3, 2])
    with left:
        shown = table.astype(object).where(table.notna(), "").astype(str)
        st.dataframe(shown, width="stretch", hide_index=True)
    with right:
        chart_data = table[~table["Category"].isin(["Total", "Missing"])]
        fig = px.bar(chart_data, x="Category", y="Frequency", text="Percent")
        fig.update_traces(texttemplate="%{text}%", marker_color="#2b6cb0")
        fig.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=40))
        st.plotly_chart(fig, width="stretch")

    sheets[column] = table
    for _, row in table.iterrows():
        if row["Category"] == "Total":
            continue
        profile_rows.append(
            {
                "Characteristic": column,
                "Category": row["Category"],
                "Frequency": row["Frequency"],
                "Percent (%)": row["Percent"],
            }
        )

st.divider()
st.subheader("📋 Respondent Profile (summary table)")
profile = pd.DataFrame(profile_rows)
display = profile.copy()
display.loc[display["Characteristic"].duplicated(), "Characteristic"] = ""
st.dataframe(display, width="stretch", hide_index=True)
st.caption(f"N = {len(df)}. Percentages are based on all respondents (including missing).")

output = BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    profile.to_excel(writer, sheet_name="Respondent Profile", index=False)
    for column, table in sheets.items():
        name = "".join(ch for ch in str(column) if ch not in "[]:*?/\\")[:31] or "Variable"
        table.to_excel(writer, sheet_name=name, index=False)
st.download_button(
    "📥 Download demographic profile (Excel)",
    data=output.getvalue(),
    file_name="Demographic_Profile.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
