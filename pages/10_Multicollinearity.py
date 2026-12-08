import streamlit as st
import pandas as pd
from io import BytesIO

from utils.study import get_study_model, numeric, draft_paths_from_roles, role_short
from utils.diagnostics import vif_table, vif_label, pls_variable_scores
from utils.ui_helpers import round_frame

st.set_page_config(page_title="Multicollinearity", page_icon="🧮", layout="wide")

st.title("🧮 Multicollinearity Assessment")
st.write(
    "Checks whether variables or items overlap too strongly: correlations "
    "between variables, **inner VIF** among the predictors of each dependent "
    "variable, and **outer VIF** among the items of each variable."
)

if "df" not in st.session_state:
    st.warning("⚠ Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state["df"]
model = get_study_model(st.session_state, df)
variables = model["variables"]

if len(variables) < 2:
    st.warning("⚠️ Define at least two variables in the Study Variable Setup on the Home page.")
    st.stop()

THRESHOLDS = {
    "VIF < 3 ideal, < 5 acceptable (Hair et al., 2022)": (3.0, 5.0),
    "VIF < 5 (Hair et al., 2019)": (5.0, 5.0),
    "VIF < 10 (traditional rule)": (10.0, 10.0),
}
threshold = st.selectbox("VIF threshold", list(THRESHOLDS))
ideal, critical = THRESHOLDS[threshold]

try:
    scores = pls_variable_scores(df, variables)
except ValueError as error:
    st.error(f"❌ Construct scores could not be computed: {error}")
    st.stop()

st.caption(
    "Variable scores are PLS construct scores (all items of a variable as one "
    "block; mean replacement of missing values), as used by SmartPLS for VIF."
)

exports = {}

# ============================================================
# 1. CORRELATIONS
# ============================================================

st.subheader("1️⃣ Correlations between variables")
corr = scores.corr()
st.dataframe(corr.round(3), width="stretch")
high = [
    (a, b, corr.loc[a, b])
    for i, a in enumerate(corr.columns)
    for b in corr.columns[i + 1:]
    if abs(corr.loc[a, b]) >= 0.85
]
if high:
    st.warning(
        "⚠️ Very high correlations (|r| ≥ 0.85): "
        + "; ".join(f"{a} – {b} (r = {r:.2f})" for a, b, r in high)
    )
else:
    st.success("✅ No pair of variables correlates at |r| ≥ 0.85.")
exports["Correlations"] = corr.round(4).reset_index()

# ============================================================
# 2. INNER VIF
# ============================================================

st.subheader("2️⃣ Inner VIF (structural model)")

sources = {}
role_pairs = draft_paths_from_roles(variables)
if role_pairs:
    sources["Variable roles (IV/Mediator/Control → DV)"] = role_pairs
saved = st.session_state.get("pls_structural_paths") or []
saved_pairs = [(p["Predictor"], p["Outcome"]) for p in saved
               if p["Predictor"] in scores and p["Outcome"] in scores]
if saved_pairs:
    sources["Saved structural model"] = saved_pairs
hoc = st.session_state.get("pls_higher_order_structural_model")
if isinstance(hoc, dict):
    hoc_pairs = [(p["predictor"], p["outcome"]) for p in hoc.get("paths", [])
                 if p["predictor"] in scores and p["outcome"] in scores]
    if hoc_pairs:
        sources["Saved higher-order structural model"] = hoc_pairs
sources["All variables together"] = None

source = st.selectbox("Predictor sets from", list(sources))
pairs = sources[source]

inner_rows = []
if pairs is None:
    table = vif_table(scores)
    for _, row in table.iterrows():
        inner_rows.append({"Dependent": "(all variables)", "Predictor": row["Name"],
                           "VIF": row["VIF"], "Tolerance": row["Tolerance"]})
else:
    for outcome in dict.fromkeys(b for _, b in pairs):
        predictors = [a for a, b in pairs if b == outcome]
        if len(predictors) == 1:
            inner_rows.append({"Dependent": outcome, "Predictor": predictors[0], "VIF": 1.0, "Tolerance": 1.0})
            continue
        table = vif_table(scores[predictors])
        for _, row in table.iterrows():
            inner_rows.append({"Dependent": outcome, "Predictor": row["Name"],
                               "VIF": row["VIF"], "Tolerance": row["Tolerance"]})
inner = pd.DataFrame(inner_rows)
inner["Assessment"] = inner["VIF"].apply(lambda v: vif_label(v, ideal, critical))
inner.insert(2, "Role", [role_short(variables.get(p, {}).get("role", "")) for p in inner["Predictor"]])
st.dataframe(round_frame(inner, 3), width="stretch", hide_index=True)
if (inner["VIF"] >= critical).any():
    st.error("🔴 Critical collinearity among predictors. Consider merging constructs or a higher-order construct.")
elif (inner["VIF"] >= ideal).any():
    st.warning("🟡 Some predictors show possible collinearity.")
else:
    st.success("✅ No collinearity problem among the predictors.")
exports["Inner VIF"] = inner

# ============================================================
# 3. OUTER VIF
# ============================================================

st.subheader("3️⃣ Outer VIF (items of each variable / dimension)")
outer_rows = []
for name, info in variables.items():
    groups = info["dimensions"] if info["dimensions"] else {name: info["items"]}
    for group, items in groups.items():
        if len(items) < 2:
            continue
        table = vif_table(numeric(df, items))
        for _, row in table.iterrows():
            measurement = info.get("dimension_types", {}).get(group, "Reflective") if info["dimensions"] else info["type"]
            outer_rows.append({"Variable": name, "Dimension": group if info["dimensions"] else "",
                               "Measurement": measurement, "Item": row["Name"],
                               "VIF": row["VIF"], "Tolerance": row["Tolerance"]})
outer = pd.DataFrame(outer_rows)
if not outer.empty:
    outer["Assessment"] = outer["VIF"].apply(lambda v: vif_label(v, ideal, critical))
    if not (outer["Dimension"] != "").any():
        outer = outer.drop(columns="Dimension")
    st.dataframe(round_frame(outer, 3), width="stretch", hide_index=True)
    st.caption(
        "Outer VIF is essential for **formative** variables (items must not be "
        "redundant). For reflective variables high item VIFs are expected and "
        "only extreme values (> 10) suggest redundant wording."
    )
    formative_issue = outer[(outer["Measurement"] == "Formative") & (outer["VIF"] >= critical)]
    if not formative_issue.empty:
        st.error("🔴 Formative items with critical VIF: " + ", ".join(formative_issue["Item"]))
    exports["Outer VIF"] = outer

output = BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    for sheet, table in exports.items():
        table.to_excel(writer, sheet_name=sheet, index=False)
st.download_button(
    "📥 Download multicollinearity results (Excel)",
    data=output.getvalue(),
    file_name="Multicollinearity.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

