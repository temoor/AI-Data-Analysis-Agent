import streamlit as st
import pandas as pd

from utils.study import get_study_model, push_setup_to_pls_model, role_short, item_code
from utils.terms import glossary

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(page_title="PLS-SEM Analysis", page_icon="📊", layout="wide")

st.title("📊 PLS-SEM Analysis — Model Overview")
glossary()
st.write(
    "The PLS-SEM pages use exactly the variables, dimensions and items you "
    "defined in the **Study Variable Setup** on the Home page. Demographic "
    "columns are never part of the measurement model."
)

if "df" not in st.session_state:
    st.warning("⚠️ Please upload your questionnaire dataset on the Home page first.")
    st.stop()

df = st.session_state["df"]
model = get_study_model(st.session_state, df)
variables = model["variables"]

if not variables:
    st.warning(
        "⚠️ No variables are defined yet. Go to the **Home page → Study Variable "
        "Setup**, assign the items to variables (and dimensions) and click "
        "**Save Study Setup**."
    )
    st.stop()

if model["source"] != "setup":
    st.info(
        "ℹ️ This model comes from an older saved PLS-SEM model or Excel structure "
        "sheet. Save the **Study Variable Setup** on the Home page to manage "
        "variables, dimensions and items in one place."
    )

# ============================================================
# 1. VARIABLES AND DIMENSIONS
# ============================================================

c1, c2, c3, c4 = st.columns(4)
c1.metric("Variables", len(variables))
c2.metric("Higher-order variables", sum(1 for v in variables.values() if v["dimensions"]))
c3.metric("Dimensions", sum(len(v["dimensions"]) for v in variables.values()))
c4.metric("Items", sum(len(v["items"]) for v in variables.values()))

st.subheader("1️⃣ Variables, dimensions and items")
rows = []
for name, info in variables.items():
    groups = info["dimensions"] or {"—": info["items"]}
    for dim, items in groups.items():
        rows.append(
            {
                "Variable": name,
                "Role": role_short(info.get("role", "")),
                "Structure": "Higher-order" if info["dimensions"] else "Single",
                "Variable measurement": info["type"],
                "Dimension": dim,
                "Dimension measurement": info.get("dimension_types", {}).get(dim, "—") if info["dimensions"] else "—",
                "Items": len(items),
                "Item codes": ", ".join(item_code(i) for i in items),
            }
        )
overview = pd.DataFrame(rows)
shown = overview.copy()
shown.loc[shown["Variable"].duplicated(), ["Variable", "Role", "Structure", "Variable measurement"]] = ""
st.dataframe(shown, width="stretch", hide_index=True)

if demographics := model["demographics"]:
    st.caption("Demographic columns (excluded from the model): " + ", ".join(map(str, demographics)))

# ============================================================
# 2. HOW THE MODEL IS ESTIMATED
# ============================================================

st.subheader("2️⃣ How the PLS-SEM pages estimate this model")
singles = [n for n, v in variables.items() if not v["dimensions"]]
hocs = [n for n, v in variables.items() if v["dimensions"]]
lines = []
if singles:
    lines.append(
        "**Single variables** (" + ", ".join(singles) + ") are measured directly by their items "
        "on the *Measurement Model*, *Structural Model* and *PLS-SEM Results* pages."
    )
if hocs:
    lines.append(
        "**Higher-order variables** (" + ", ".join(hocs) + ") use the disjoint two-stage approach: "
        "stage 1 evaluates each **dimension** with its items (*Measurement Model* and *Higher-Order "
        "Measurement Model* pages); stage 2 uses the dimension scores as the items of the "
        "higher-order variable (*Higher-Order Structural Model* and *Higher-Order PLS-SEM Results*)."
    )
for line in lines:
    st.markdown("- " + line)

# ============================================================
# 3. SYNC CHECK
# ============================================================

expected = {}
for name, info in variables.items():
    if info["dimensions"]:
        for dim, items in info["dimensions"].items():
            expected[dim] = (sorted(items), info.get("dimension_types", {}).get(dim, "Reflective"))
    else:
        expected[name] = (sorted(info["items"]), info["type"])
saved = {
    name: (sorted(info.get("items", [])), info.get("type", "Reflective"))
    for name, info in (st.session_state.get("pls_constructs") or {}).items()
    if isinstance(info, dict)
}

st.subheader("3️⃣ Measurement blocks used by the PLS-SEM pages")
if model["source"] == "setup" and saved != expected:
    st.warning(
        "⚠️ The PLS-SEM measurement model differs from your Study Variable Setup "
        "(for example after editing the setup without updating the model)."
    )
    if st.button("🔄 Update the PLS-SEM model from the Study Variable Setup", type="primary",
                 key="sync_pls_from_setup"):
        push_setup_to_pls_model(st.session_state, variables, keep_paths=True)
        st.success("✅ The PLS-SEM model now matches the Study Variable Setup.")
        st.rerun()
elif model["source"] == "setup":
    st.success("✅ The PLS-SEM measurement model matches the Study Variable Setup.")

block_rows = []
for name, (items, mode) in expected.items():
    parent = next((v for v, info in variables.items() if name in info["dimensions"]), None)
    block_rows.append(
        {
            "Block": name,
            "Level": f"Dimension of {parent}" if parent else "Variable",
            "Measurement": mode,
            "Items": len(items),
            "Status": "✅ 3 or more items" if len(items) >= 3 else (
                "⚠️ 2 items – check the specification" if len(items) == 2 else "⚠️ single item"),
        }
    )
st.dataframe(pd.DataFrame(block_rows), width="stretch", hide_index=True)

# ============================================================
# 4. ITEM INFORMATION
# ============================================================

st.subheader("4️⃣ Item information")
item_rows = []
for name, info in variables.items():
    dim_of = {i: d for d, its in info["dimensions"].items() for i in its}
    for item in info["items"]:
        series = pd.to_numeric(df[item], errors="coerce")
        item_rows.append(
            {
                "Code": item_code(item),
                "Variable": name,
                "Dimension": dim_of.get(item, "—"),
                "Valid": int(series.notna().sum()),
                "Missing": int(series.isna().sum()),
                "Mean": round(series.mean(), 3),
                "SD": round(series.std(), 3),
                "Min": series.min(),
                "Max": series.max(),
                "Item": item,
            }
        )
st.dataframe(pd.DataFrame(item_rows), width="stretch", hide_index=True)

st.info(
    "ℹ️ To add, remove or rename variables, dimensions or items, or to change "
    "reflective/formative settings, edit the **Study Variable Setup** on the Home page "
    "and click **Save Study Setup**."
)
