"""
Study variable setup: which columns are questionnaire items, how they
group into dimensions and variables, each variable's role
(independent, dependent, mediator ...) and which columns are
demographics.

The setup is defined on the Home page and stored in
st.session_state["study_setup"]. When no setup exists, the saved
PLS-SEM measurement model is used as a fallback so every page works.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

ROLE_OPTIONS = [
    "Independent Variable (IV)",
    "Dependent Variable (DV)",
    "Mediator",
    "Moderator",
    "Control Variable",
    "Other",
    "Not assigned",
]
MEASUREMENT_OPTIONS = ["Reflective", "Formative"]

DEMOGRAPHIC_WORDS = {
    "gender", "sex", "age", "education", "qualification", "income", "salary",
    "marital", "status", "experience", "occupation", "profession", "job",
    "position", "designation", "department", "sector", "industry", "region",
    "city", "country", "province", "location", "religion", "ethnicity",
    "tenure", "years", "level", "employment", "nationality", "household",
    "children", "family", "organization", "organisation", "firm", "size",
}
ID_WORDS = {"id", "respondent", "respondentid", "serial", "sno", "sr", "timestamp", "email", "name"}


def _tokens(column) -> set:
    name = re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower())
    return {t for t in name.split("_") if t}


def is_id_column(df: pd.DataFrame, column) -> bool:
    tokens = _tokens(column)
    if tokens & ID_WORDS:
        return True
    values = df[column].dropna()
    return len(values) > 20 and values.nunique() == len(values) and pd.api.types.is_integer_dtype(values)


def guess_demographics(df: pd.DataFrame) -> list:
    result = []
    for column in df.columns:
        if is_id_column(df, column):
            continue
        tokens = _tokens(column)
        numeric = pd.api.types.is_numeric_dtype(df[column])
        if tokens & DEMOGRAPHIC_WORDS or (not numeric and df[column].nunique(dropna=True) <= 30):
            result.append(column)
    return result


def guess_items(df: pd.DataFrame, demographics: list) -> list:
    items = []
    for column in df.columns:
        if column in demographics or is_id_column(df, column):
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty or values.nunique() > 15:
            continue
        if not np.allclose(values, np.round(values)):
            continue
        items.append(column)
    return items


def item_prefix(column) -> str:
    """TAN1 → TAN ; Trust_3 → Trust ; Q12 → Q."""
    text = str(column).strip()
    stripped = re.sub(r"[\s_.\-]*\(?[0-9]+\)?[a-zA-Z]?$", "", text)
    return stripped or text


# ============================================================
# BUILDING DEFAULT TABLES
# ============================================================

def default_item_map(df: pd.DataFrame, session_state, items: list) -> pd.DataFrame:
    """Pre-fill Item → Variable / Dimension from saved models or item names."""
    variable_of, dimension_of = {}, {}

    structure = session_state.get("pls_structure")
    if isinstance(structure, pd.DataFrame) and {"Higher_Order_Construct", "Dimension", "Indicator"} <= set(structure.columns):
        for _, row in structure.dropna(subset=["Indicator"]).iterrows():
            item = str(row["Indicator"]).strip()
            variable_of[item] = str(row["Higher_Order_Construct"]).strip()
            dimension_of[item] = str(row["Dimension"]).strip()

    for hoc, model in (session_state.get("pls_higher_order_models") or {}).items():
        if isinstance(model, dict):
            for dim, info in (model.get("dimensions") or {}).items():
                for item in (info or {}).get("items", []):
                    variable_of.setdefault(item, model.get("name", hoc))
                    dimension_of.setdefault(item, dim)

    for name, info in (session_state.get("pls_constructs") or {}).items():
        if isinstance(info, dict):
            for item in info.get("items", []):
                variable_of.setdefault(item, name)

    rows = []
    for item in items:
        rows.append(
            {
                "Item": item,
                "Variable": variable_of.get(item, item_prefix(item)),
                "Dimension": dimension_of.get(item, ""),
                "Include": True,
            }
        )
    return pd.DataFrame(rows, columns=["Item", "Variable", "Dimension", "Include"])


def default_variable_table(item_map: pd.DataFrame, previous: pd.DataFrame | None = None) -> pd.DataFrame:
    names = [v for v in dict.fromkeys(item_map.loc[item_map["Include"], "Variable"].astype(str).str.strip()) if v]
    prev = {}
    if isinstance(previous, pd.DataFrame) and not previous.empty:
        prev = previous.set_index("Variable").to_dict("index")
    rows = []
    for name in names:
        old = prev.get(name, {})
        rows.append(
            {
                "Variable": name,
                "Role": old.get("Role", "Not assigned"),
                "Measurement": old.get("Measurement", "Reflective"),
            }
        )
    return pd.DataFrame(rows, columns=["Variable", "Role", "Measurement"])


# ============================================================
# NORMALISED STUDY MODEL
# ============================================================

def build_variables(item_map: pd.DataFrame, variable_table: pd.DataFrame, columns) -> dict:
    roles = {}
    if isinstance(variable_table, pd.DataFrame) and not variable_table.empty:
        roles = variable_table.set_index("Variable").to_dict("index")
    variables: dict = {}
    for _, row in item_map.iterrows():
        if not bool(row.get("Include", True)):
            continue
        item = row["Item"]
        variable = str(row.get("Variable") or "").strip()
        dimension = str(row.get("Dimension") or "").strip()
        if not variable or item not in columns:
            continue
        info = variables.setdefault(
            variable,
            {
                "role": roles.get(variable, {}).get("Role", "Not assigned"),
                "type": roles.get(variable, {}).get("Measurement", "Reflective"),
                "items": [],
                "dimensions": {},
            },
        )
        info["items"].append(item)
        if dimension:
            info["dimensions"].setdefault(dimension, []).append(item)
    # A variable with a single named dimension is unidimensional.
    for info in variables.values():
        if len(info["dimensions"]) == 1:
            info["dimensions"] = {}
        elif info["dimensions"]:
            assigned = {i for items in info["dimensions"].values() for i in items}
            loose = [i for i in info["items"] if i not in assigned]
            if loose:
                info["dimensions"]["(no dimension)"] = loose
    return variables


def get_study_model(session_state, df: pd.DataFrame) -> dict:
    """
    Returns {"source", "demographics", "variables", "expected_items"} where
    variables = {name: {"role", "type", "items", "dimensions"}}.
    """
    setup = session_state.get("study_setup")
    if isinstance(setup, dict) and isinstance(setup.get("item_map"), pd.DataFrame):
        return {
            "source": "setup",
            "demographics": [c for c in setup.get("demographics", []) if c in df.columns],
            "variables": build_variables(setup["item_map"], setup.get("variables"), df.columns),
            "expected_items": setup.get("expected_items"),
        }

    variables: dict = {}
    hoc_dims = set()
    for hoc, model in (session_state.get("pls_higher_order_models") or {}).items():
        if not isinstance(model, dict):
            continue
        dims = {
            d: [i for i in (info or {}).get("items", []) if i in df.columns]
            for d, info in (model.get("dimensions") or {}).items()
        }
        dims = {d: items for d, items in dims.items() if items}
        if dims:
            hoc_dims |= set(dims)
            variables[model.get("name", hoc)] = {
                "role": "Not assigned", "type": model.get("type", "Reflective"),
                "items": [i for items in dims.values() for i in items], "dimensions": dims,
            }
    for name, info in (session_state.get("pls_constructs") or {}).items():
        if not isinstance(info, dict) or name in variables or name in hoc_dims:
            continue
        items = [i for i in info.get("items", []) if i in df.columns]
        if items:
            variables[name] = {"role": "Not assigned", "type": info.get("type", "Reflective"),
                               "items": items, "dimensions": {}}
    demographics = guess_demographics(df)
    return {
        "source": "pls_model" if variables else "none",
        "demographics": demographics,
        "variables": variables,
        "expected_items": None,
    }


# ============================================================
# SCORES
# ============================================================

def numeric(df: pd.DataFrame, columns) -> pd.DataFrame:
    return df[list(columns)].apply(pd.to_numeric, errors="coerce")


def dimension_scores(df: pd.DataFrame, variables: dict) -> pd.DataFrame:
    """Mean of the items of every dimension (original response scale)."""
    scores = {}
    for var, info in variables.items():
        for dim, items in info["dimensions"].items():
            label = dim if dim not in scores else f"{var}: {dim}"
            scores[label] = numeric(df, items).mean(axis=1)
    return pd.DataFrame(scores, index=df.index)


def variable_scores(df: pd.DataFrame, variables: dict) -> pd.DataFrame:
    """
    Variable score on the response scale: mean of its items, or for a
    multidimensional variable the mean of its dimension means.
    """
    scores = {}
    for var, info in variables.items():
        if info["dimensions"]:
            dims = pd.DataFrame({d: numeric(df, items).mean(axis=1) for d, items in info["dimensions"].items()})
            scores[var] = dims.mean(axis=1)
        else:
            scores[var] = numeric(df, info["items"]).mean(axis=1)
    return pd.DataFrame(scores, index=df.index)


def all_items(variables: dict) -> list:
    return list(dict.fromkeys(i for info in variables.values() for i in info["items"]))


def role_short(role: str) -> str:
    return {
        "Independent Variable (IV)": "IV",
        "Dependent Variable (DV)": "DV",
        "Mediator": "Mediator",
        "Moderator": "Moderator",
        "Control Variable": "Control",
    }.get(role, role or "Not assigned")


def draft_paths_from_roles(variables: dict) -> list:
    """
    IV → Mediator, Mediator → DV, IV → DV, Control → DV.
    Moderators are not added (interaction terms are not estimated).
    """
    by_role: dict = {}
    for name, info in variables.items():
        by_role.setdefault(info["role"], []).append(name)
    ivs = by_role.get("Independent Variable (IV)", [])
    dvs = by_role.get("Dependent Variable (DV)", [])
    meds = by_role.get("Mediator", [])
    controls = by_role.get("Control Variable", [])
    pairs = []
    for iv in ivs:
        for m in meds:
            pairs.append((iv, m))
        for dv in dvs:
            pairs.append((iv, dv))
    for m in meds:
        for dv in dvs:
            pairs.append((m, dv))
    for c in controls:
        for dv in dvs:
            pairs.append((c, dv))
    return list(dict.fromkeys(pairs))


# ============================================================
# DESCRIPTIVE HELPERS
# ============================================================

def describe_frame(data: pd.DataFrame) -> pd.DataFrame:
    """N, missing, mean, SD, median, min, max, skewness, excess kurtosis."""
    from scipy import stats as _stats

    rows = []
    for column in data.columns:
        values = pd.to_numeric(data[column], errors="coerce")
        valid = values.dropna()
        rows.append(
            {
                "Name": column,
                "N": int(valid.count()),
                "Missing": int(values.isna().sum()),
                "Mean": valid.mean(),
                "SD": valid.std(ddof=1),
                "Median": valid.median(),
                "Min": valid.min(),
                "Max": valid.max(),
                "Skewness": _stats.skew(valid, bias=False) if len(valid) > 2 else np.nan,
                "Kurtosis": _stats.kurtosis(valid, bias=False) if len(valid) > 3 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def scale_range(session_state, df: pd.DataFrame, items: list) -> tuple:
    scale = session_state.get("reverse_scale")
    if scale:
        return float(scale[0]), float(scale[1])
    if items:
        values = numeric(df, items)
        if values.notna().any().any():
            return float(np.nanmin(values.to_numpy())), float(np.nanmax(values.to_numpy()))
    return 1.0, 5.0


def mean_level(value, low: float, high: float) -> str:
    """Three equal-width bands of the response scale (low / moderate / high)."""
    if pd.isna(value):
        return ""
    width = (high - low) / 3
    if value < low + width:
        return "Low"
    if value < low + 2 * width:
        return "Moderate"
    return "High"
