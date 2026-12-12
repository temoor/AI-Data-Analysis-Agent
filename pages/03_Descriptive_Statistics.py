import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from io import BytesIO

from utils.study import (
    questionnaire_items,
    get_study_model,
    describe_frame,
    dimension_scores,
    variable_scores,
    numeric,
    scale_range,
    mean_level,
    role_short,
)
from utils.ui_helpers import round_frame

st.set_page_config(page_title="Descriptive Statistics", page_icon="📈", layout="wide")

st.title("📈 Descriptive Statistics")
st.write(
    "Descriptive statistics at three levels: individual **items** "
    "(questions), **dimensions**, and **variables** (constructs)."
)

if "df" not in st.session_state:
    st.warning("⚠ Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state["df"]
model = get_study_model(st.session_state, df)
variables = model["variables"]

if model["source"] == "none":
    st.warning(
        "⚠️ No variables are defined yet. Complete the **Study Variable "
        "Setup** on the Home page to get dimension- and variable-level "
        "statistics. Item-level statistics for all numeric columns are "
        "shown below."
    )
elif model["source"] == "pls_model":
    st.info(
        "ℹ️ Variables are taken from the saved PLS-SEM model. Use the Study "
        "Variable Setup on the Home page to set variable roles and demographics."
    )

items = [i for info in variables.values() for i in info["items"]]
low, high = scale_range(st.session_state, df, items)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Respondents", len(df))
c2.metric("Items", len(items))
c3.metric("Dimensions", sum(len(v["dimensions"]) for v in variables.values()))
c4.metric("Variables", len(variables))

st.caption(
    f"Mean level bands on the {low:g}–{high:g} scale: low < {low + (high - low) / 3:.2f} ≤ "
    f"moderate < {low + 2 * (high - low) / 3:.2f} ≤ high. Skewness and (excess) "
    "kurtosis are sample-adjusted."
)


def finish(table: pd.DataFrame, add_level=True) -> pd.DataFrame:
    table = table.copy()
    if add_level:
        table["Level"] = table["Mean"].apply(lambda v: mean_level(v, low, high))
    return round_frame(table, 3)


def means_chart(table: pd.DataFrame, label: str):
    fig = go.Figure(
        go.Bar(
            x=table["Name"],
            y=table["Mean"],
            error_y=dict(type="data", array=table["SD"], visible=True),
            marker_color="#2b6cb0",
        )
    )
    fig.update_layout(
        title=f"Mean (± SD) by {label}",
        yaxis=dict(range=[min(0, low - 0.5), high + 0.5], title="Mean"),
        height=420,
        margin=dict(l=40, r=20, t=50, b=80),
    )
    return fig


tab_items, tab_dims, tab_vars, tab_all = st.tabs(
    ["📝 Item level", "🧩 Dimension level", "🏷️ Variable level", "📋 Other columns"]
)

exports = {}

with tab_items:
    if variables:
        item_rows = []
        for var, info in variables.items():
            dim_of = {i: d for d, its in info["dimensions"].items() for i in its}
            table = describe_frame(numeric(df, info["items"]))
            table.insert(0, "Variable", var)
            table.insert(1, "Dimension", [dim_of.get(i, "") for i in table["Name"]])
            item_rows.append(table)
        item_table = finish(pd.concat(item_rows, ignore_index=True))
        item_table = item_table.rename(columns={"Name": "Item"})
        if not (item_table["Dimension"] != "").any():
            item_table = item_table.drop(columns="Dimension")
    else:
        numeric_cols = questionnaire_items(st.session_state, df)
        item_table = finish(describe_frame(numeric(df, numeric_cols))).rename(columns={"Name": "Item"})
    st.dataframe(item_table, width="stretch", hide_index=True)
    exports["Item level"] = item_table

with tab_dims:
    dims = dimension_scores(df, variables)
    if dims.empty:
        st.info(
            "No dimensions defined. Dimensions apply to multidimensional "
            "(higher-order) variables; set them in Step 3 of the Study "
            "Variable Setup on the Home page."
        )
    else:
        owner = {}
        for var, info in variables.items():
            for d in info["dimensions"]:
                owner[d] = var
                owner[f"{var}: {d}"] = var
        dim_table = describe_frame(dims)
        dim_table.insert(0, "Variable", [owner.get(n, "") for n in dim_table["Name"]])
        dim_table.insert(
            2, "Items",
            [", ".join(next((its for var, info in variables.items()
                             for d, its in info["dimensions"].items()
                             if n in (d, f"{var}: {d}")), [])) for n in dim_table["Name"]],
        )
        dim_table = finish(dim_table).rename(columns={"Name": "Dimension"})
        st.caption("Dimension score = mean of its items.")
        st.dataframe(dim_table, width="stretch", hide_index=True)
        st.plotly_chart(means_chart(dim_table.rename(columns={"Dimension": "Name"}), "dimension"), width="stretch")
        exports["Dimension level"] = dim_table

with tab_vars:
    if not variables:
        st.info("Define variables in the Study Variable Setup on the Home page.")
    else:
        scores = variable_scores(df, variables)
        var_table = describe_frame(scores)
        var_table.insert(1, "Role", [role_short(variables[n]["role"]) for n in var_table["Name"]])
        var_table.insert(2, "Dimensions", [len(variables[n]["dimensions"]) for n in var_table["Name"]])
        var_table.insert(3, "Items", [len(variables[n]["items"]) for n in var_table["Name"]])
        var_table = finish(var_table).rename(columns={"Name": "Variable"})
        st.caption(
            "Variable score = mean of its items; for multidimensional variables "
            "the mean of its dimension scores."
        )
        st.dataframe(var_table, width="stretch", hide_index=True)
        st.plotly_chart(means_chart(var_table.rename(columns={"Variable": "Name"}), "variable"), width="stretch")
        exports["Variable level"] = var_table

        st.subheader("🔗 Correlations between variables")
        st.dataframe(scores.corr().round(3), width="stretch")
        exports["Variable correlations"] = scores.corr().round(3).reset_index()

with tab_all:
    demographics = model["demographics"]
    other = [c for c in df.columns if c not in demographics and c not in items]
    st.caption(
        "Columns that are neither questionnaire items of your variables nor "
        "demographics (e.g. IDs, dates, unassigned questions). Demographics are "
        "summarised on the Demographic Profile page."
    )
    if other:
        st.dataframe(df[other].describe(include="all").T, width="stretch")
    else:
        st.success("✅ Every column is either a study item or a demographic.")

if exports:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet, table in exports.items():
            table.to_excel(writer, sheet_name=sheet[:31], index=False)
    st.download_button(
        "📥 Download descriptive statistics (Excel)",
        data=output.getvalue(),
        file_name="Descriptive_Statistics.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
