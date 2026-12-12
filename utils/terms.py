"""
One vocabulary for the whole app.

    Variable            = construct (latent variable) in PLS-SEM
    Dimension           = lower-order construct (LOC) of a higher-order variable
    Higher-order variable = higher-order construct (HOC)
    Item                = indicator (questionnaire question)

Internally the PLS-SEM engine and saved models keep their technical
names ("Construct", "Indicator"); tables are translated to the study
vocabulary just before they are shown.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

GLOSSARY = (
    "**Terms used in this app:** **Variable** = construct (latent variable) · "
    "**Dimension** = lower-order construct of a higher-order variable · "
    "**Higher-order variable** = higher-order construct (HOC) · "
    "**Item** = indicator (questionnaire question). "
    "Variables, dimensions and items come from the **Study Variable Setup** on the Home page."
)

COLUMN_NAMES = {
    "Higher-Order Construct": "Higher-Order Variable",
    "Higher_Order_Construct": "Higher-Order Variable",
    "HOC": "Higher-Order Variable",
    "Lower-Order Construct": "Dimension",
    "LOC": "Dimension",
    "Indicator": "Item",
    "Indicators": "Items",
    "Indicator List": "Item List",
    "Number of Indicators": "Number of Items",
    "Questionnaire Item": "Item",
    "Questionnaire Indicator": "Item",
    "Measurement_Type": "Measurement Type",
    "Model_Type": "Structure",
    "Model Type": "Structure",
}


def dimension_parents(session_state=None) -> dict:
    """{dimension name: higher-order variable name} from the saved setup or model."""
    state = session_state if session_state is not None else st.session_state
    parents = {}
    setup = state.get("study_setup")
    if isinstance(setup, dict) and isinstance(setup.get("item_map"), pd.DataFrame):
        item_map = setup["item_map"]
        included = item_map[item_map["Include"].astype(bool) & (item_map["Dimension"].astype(str) != "")]
        for variable, rows in included.groupby("Variable"):
            dims = rows["Dimension"].astype(str).unique()
            if len(dims) > 1:
                parents.update({d: variable for d in dims})
    for key, model in (state.get("pls_higher_order_models") or {}).items():
        if isinstance(model, dict):
            for dim in (model.get("dimensions") or {}):
                parents.setdefault(dim, model.get("name", key))
    return parents


def _rename(name: str) -> str:
    if not isinstance(name, str):
        return name
    if name in COLUMN_NAMES:
        return COLUMN_NAMES[name]
    return (
        name.replace("Higher-Order Construct", "Higher-Order Variable")
        .replace("Indicators", "Items")
        .replace("Indicator", "Item")
        .replace("Constructs", "Variables")
        .replace("Construct", "Variable")
    )


def display_terms(data, session_state=None):
    """Return a copy of a table with columns in the study vocabulary."""
    if not isinstance(data, pd.DataFrame) or isinstance(data.columns, pd.MultiIndex):
        return data
    frame = data.copy()
    if "Construct" in frame.columns and "Variable" not in frame.columns:
        parents = dimension_parents(session_state)
        values = frame["Construct"].astype(str)
        if parents and values.isin(list(parents)).any():
            position = list(frame.columns).index("Construct")
            frame.insert(position, "Variable", [parents.get(v, v) for v in values])
            frame["Construct"] = [v if v in parents else "—" for v in values]
            frame = frame.rename(columns={"Construct": "Dimension"})
        else:
            frame = frame.rename(columns={"Construct": "Variable"})
    renames = {}
    for column in frame.columns:
        new = _rename(column)
        if new != column and new not in frame.columns and new not in renames.values():
            renames[column] = new
    frame = frame.rename(columns=renames)
    if isinstance(frame.index.name, str):
        frame.index.name = _rename(frame.index.name)
    return frame


def show_table(data, *args, **kwargs):
    """st.dataframe with the study vocabulary."""
    return st.dataframe(display_terms(data), *args, **kwargs)


def glossary():
    st.caption(GLOSSARY)


def stop_if_higher_order(page_kind: str):
    """
    Single-level structural pages cannot use dimensions as variables.
    When the study has higher-order variables, point to the Higher-Order pages.
    """
    from utils.study import get_study_model  # local import avoids a cycle

    df = st.session_state.get("df")
    if df is None:
        return
    model = get_study_model(st.session_state, df)
    hocs = [n for n, v in model["variables"].items() if v["dimensions"]]
    if not hocs:
        return
    st.info(
        f"ℹ️ Your study has higher-order variable(s): **{', '.join(hocs)}**. "
        f"Their dimensions are not separate variables, so the {page_kind} for this "
        "model is on the **Higher Order Structural Model** and **Higher Order PLS SEM "
        "Results** pages (two-stage approach), which include your single variables too. "
        "The **Measurement Model** page remains the first stage: it evaluates each "
        "dimension and each single variable with its items."
    )
    st.stop()
