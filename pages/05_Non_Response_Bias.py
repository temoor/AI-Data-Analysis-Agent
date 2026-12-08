import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO

from utils.study import get_study_model, numeric, variable_scores
from utils.diagnostics import compare_groups, chi_square_groups
from utils.ui_helpers import round_frame

st.set_page_config(page_title="Non-Response Bias", page_icon="⏱️", layout="wide")

st.title("⏱️ Non-Response Bias Test")
st.write(
    "Compares **early** and **late** respondents (Armstrong & Overton, 1977). "
    "Late respondents are assumed to resemble non-respondents; no significant "
    "differences suggest that non-response bias is not a major concern."
)

if "df" not in st.session_state:
    st.warning("⚠ Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state["df"].reset_index(drop=True)
model = get_study_model(st.session_state, df)
variables = model["variables"]

if not variables:
    st.warning("⚠️ No variables are defined. Complete the Study Variable Setup on the Home page.")
    st.stop()

# ============================================================
# DEFINE EARLY AND LATE GROUPS
# ============================================================

st.subheader("1️⃣ Define early and late respondents")

method = st.radio(
    "How should respondents be grouped?",
    [
        "By response order (first vs last respondents)",
        "By an existing group column (e.g. wave, early/late)",
    ],
)

group_a = group_b = None
label_a, label_b = "Early", "Late"

if method.startswith("By response order"):
    order_options = ["Row order in the dataset"] + [c for c in df.columns if c not in sum((v["items"] for v in variables.values()), [])]
    order_by = st.selectbox(
        "Order of response",
        order_options,
        help="Choose a date/time column if available; otherwise the row order is assumed to be the order of receipt.",
    )
    share = st.slider("Percentage of respondents in each group", 10, 50, 50, 5,
                      help="50% compares the first half with the second half; 25% compares the first and last quartile.")
    if order_by == "Row order in the dataset":
        order = np.arange(len(df))
    else:
        key = pd.to_datetime(df[order_by], errors="coerce")
        if key.notna().sum() < len(df) * 0.8:
            key = pd.to_numeric(df[order_by], errors="coerce")
        order = key.rank(method="first", na_option="bottom").to_numpy() - 1
    n_group = int(len(df) * share / 100)
    group_a = pd.Series(order < n_group, index=df.index)
    group_b = pd.Series(order >= len(df) - n_group, index=df.index)
else:
    candidates = [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= 10]
    if not candidates:
        st.error("❌ No column with 2–10 categories was found.")
        st.stop()
    column = st.selectbox("Group column", candidates)
    categories = list(df[column].dropna().unique())
    c1, c2 = st.columns(2)
    with c1:
        early = st.selectbox("Early respondents", categories, index=0)
    with c2:
        late = st.selectbox("Late respondents", [c for c in categories if c != early], index=0)
    group_a = df[column] == early
    group_b = df[column] == late
    label_a, label_b = "Early", "Late"

c1, c2 = st.columns(2)
c1.metric("Early respondents", int(group_a.sum()))
c2.metric("Late respondents", int(group_b.sum()))
if group_a.sum() < 10 or group_b.sum() < 10:
    st.warning("⚠️ Each group should contain at least 10 respondents for meaningful tests.")

alpha = 0.05

# ============================================================
# VARIABLES / ITEMS
# ============================================================

st.subheader("2️⃣ Study variables")
level = st.radio("Compare", ["Variables", "Items"], horizontal=True)
data = variable_scores(df, variables) if level == "Variables" else numeric(
    df, [i for info in variables.values() for i in info["items"]]
)
results = compare_groups(data, group_a, group_b, label_a, label_b)
if "t-test p" in results:
    results["Decision"] = results["t-test p"].apply(
        lambda p: "" if pd.isna(p) else ("No significant difference" if p >= alpha else "⚠️ Significant difference")
    )
st.dataframe(round_frame(results, 3), width="stretch", hide_index=True)
st.caption(
    "Welch's t-test (unequal variances), Levene's test for equal variances, "
    "Mann–Whitney U as a non-parametric check and Cohen's d (|d| < 0.2 negligible, "
    "0.2 small, 0.5 medium, 0.8 large)."
)

# ============================================================
# DEMOGRAPHICS
# ============================================================

st.subheader("3️⃣ Demographic characteristics")
demographics = [c for c in model["demographics"] if c in df.columns]
demo_rows = []
for column in demographics:
    values = df[column]
    numeric_values = pd.to_numeric(values, errors="coerce")
    if numeric_values.notna().mean() > 0.8 and numeric_values.nunique() > 10:
        comparison = compare_groups(pd.DataFrame({column: numeric_values}), group_a, group_b)
        row = comparison.iloc[0]
        demo_rows.append({"Characteristic": column, "Test": "Welch t-test",
                          "Statistic": row.get("Welch t", np.nan), "df": np.nan, "p": row.get("t-test p", np.nan)})
    else:
        test = chi_square_groups(values, group_a, group_b)
        demo_rows.append({"Characteristic": column, "Test": test["Test"],
                          "Statistic": test["χ²"], "df": test["df"], "p": test["p"]})
demo_results = pd.DataFrame(demo_rows)
if demo_results.empty:
    st.info("No demographic variables selected in the Study Variable Setup.")
else:
    demo_results["Decision"] = demo_results["p"].apply(
        lambda p: "" if pd.isna(p) else ("No significant difference" if p >= alpha else "⚠️ Significant difference")
    )
    st.dataframe(round_frame(demo_results, 3), width="stretch", hide_index=True)

# ============================================================
# CONCLUSION
# ============================================================

st.subheader("4️⃣ Conclusion")
significant = int((results.get("t-test p", pd.Series(dtype=float)) < alpha).sum())
demo_significant = int((demo_results["p"] < alpha).sum()) if not demo_results.empty else 0
tested = len(results) + len(demo_results)
if significant + demo_significant == 0:
    st.success(
        f"✅ None of the {tested} comparisons differ significantly between early and "
        "late respondents (p ≥ .05). Non-response bias is unlikely to be a concern."
    )
else:
    st.warning(
        f"⚠️ {significant + demo_significant} of {tested} comparisons differ significantly "
        "(p < .05). With many comparisons a few significant results can occur by chance "
        f"(about {tested * alpha:.1f} expected); inspect the effect sizes (Cohen's d) and "
        "discuss possible non-response bias."
    )

output = BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    results.to_excel(writer, sheet_name=f"{level}", index=False)
    if not demo_results.empty:
        demo_results.to_excel(writer, sheet_name="Demographics", index=False)
st.download_button(
    "📥 Download non-response bias results (Excel)",
    data=output.getvalue(),
    file_name="Non_Response_Bias.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
