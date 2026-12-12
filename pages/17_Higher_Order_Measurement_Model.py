import streamlit as st
from utils.terms import show_table, glossary
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from itertools import combinations

from utils.pls_core import run_pls, two_stage_hoc, suggest_reverse_items

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Higher-Order Measurement Model",
    page_icon="📐",
    layout="wide"
)

st.title("📐 Higher-Order Measurement Model")
glossary()

st.write(
    "Evaluate the measurement quality of a Higher-Order Construct "
    "through its dimensions and questionnaire indicators."
)

st.info(
    "This page uses the Higher-Order Construct model saved on the "
    "previous page. The researcher remains responsible for the "
    "theoretical specification of reflective and formative constructs."
)

# ============================================================
# CHECK DATASET
# ============================================================

if "df" not in st.session_state:
    st.warning(
        "⚠️ Please upload your questionnaire dataset on the Home page first."
    )
    st.stop()

df = st.session_state["df"].copy()

# ============================================================
# CHECK HIGHER-ORDER MODEL(S)
# ============================================================

# Prefer the current multi-HOC model collection. Retain compatibility
# with projects created before multiple HOCs were supported.
higher_order_models = st.session_state.get(
    "pls_higher_order_models", {}
)

# Accept both dictionary and list storage formats used by the
# higher-order structural/results pages.
valid_higher_order_models = {}
if isinstance(higher_order_models, dict):
    model_items = higher_order_models.items()
elif isinstance(higher_order_models, list):
    model_items = [
        (f"Higher-Order Construct {index}", model)
        for index, model in enumerate(higher_order_models, start=1)
    ]
else:
    model_items = []

# Keep only valid models with at least one dimension.
for model_key, model_value in model_items:
    if not isinstance(model_value, dict):
        continue
    model_dimensions = model_value.get("dimensions", {})
    if isinstance(model_dimensions, dict) and model_dimensions:
        model_name = model_value.get("name", model_key)
        valid_higher_order_models[model_name] = model_value

# Backward compatibility with a project containing only the old key.
legacy_model = st.session_state.get("pls_higher_order_model")
if isinstance(legacy_model, dict):
    legacy_name = legacy_model.get("name", "Higher-Order Construct")
    legacy_dimensions = legacy_model.get("dimensions", {})
    if (
        isinstance(legacy_dimensions, dict)
        and legacy_dimensions
        and legacy_name not in valid_higher_order_models
    ):
        valid_higher_order_models[legacy_name] = legacy_model

if not valid_higher_order_models:
    st.warning("⚠️ No Higher-Order Construct model has been saved yet.")
    st.info(
        "Please define and save your Higher-Order Construct model(s) "
        "on **Higher Order Construct** first."
    )
    st.stop()

if len(valid_higher_order_models) > 1:
    st.subheader("Select Higher-Order Construct")
    selected_hoc_name = st.selectbox(
        "Choose the main variable to evaluate",
        list(valid_higher_order_models.keys()),
        key="higher_order_measurement_model_selection"
    )
else:
    selected_hoc_name = next(iter(valid_higher_order_models))

higher_order_model = valid_higher_order_models[selected_hoc_name]

hoc_name = higher_order_model.get("name", selected_hoc_name)
hoc_type = higher_order_model.get("type", "Reflective")
dimensions = higher_order_model.get("dimensions", {})

if not isinstance(dimensions, dict) or not dimensions:
    st.error("❌ The selected Higher-Order Construct contains no dimensions.")
    st.stop()

st.success(
    f"Evaluating **{hoc_name}**: "
    f"{len(dimensions)} dimension(s) and "
    f"{sum(len(info.get('items', [])) for info in dimensions.values() if isinstance(info, dict))} indicator(s)."
)

# ============================================================
# STAGE-1 PLS MODEL (shared with the Higher-Order Results page)
# ============================================================

STAGE1_RESULT = None
STAGE1_BLOCKS = {}
_hoc_structure = st.session_state.get("pls_higher_order_structural_model")
_hoc_pairs = []
if isinstance(_hoc_structure, dict):
    _hoc_pairs = [
        (path.get("predictor"), path.get("outcome"))
        for path in _hoc_structure.get("paths", [])
        if isinstance(path, dict)
    ]

try:
    if _hoc_pairs and any(hoc_name in pair for pair in _hoc_pairs):
        _, STAGE1_RESULT, _ = two_stage_hoc(
            df,
            valid_higher_order_models,
            st.session_state.get("pls_constructs", {}) or {},
            _hoc_pairs,
        )
    else:
        _blocks = {
            name: [i for i in info.get("items", []) if i in df.columns]
            for name, info in dimensions.items()
            if isinstance(info, dict)
        }
        _blocks = {k: v for k, v in _blocks.items() if v}
        _modes = {name: dimensions[name].get("type", "Reflective") for name in _blocks}
        STAGE1_RESULT = run_pls(df, _blocks, [], _modes)
except ValueError as _error:
    st.warning(f"⚠️ The PLS algorithm could not be run on all dimensions: {_error}")
    STAGE1_RESULT = None

if STAGE1_RESULT is not None:
    STAGE1_BLOCKS = {
        name: items for name, items in STAGE1_RESULT.blocks.items()
        if name in dimensions
    }
    st.caption(
        "Dimension loadings and scores come from the PLS-SEM algorithm "
        + ("(stage 1 of the disjoint two-stage approach with the saved structural model)"
           if STAGE1_RESULT.paths else "(dimensions estimated without a structural model)")
        + f", N = {STAGE1_RESULT.n}; missing values replaced by the mean."
    )
    _reverse = []
    for _name, _items in STAGE1_BLOCKS.items():
        _reverse += [
            f"{item} ({_name})"
            for item in _items
            if STAGE1_RESULT.loadings[_name][item] < 0
        ]
        _reverse += [
            f"{item} ({_name})" for item in suggest_reverse_items(df[_items])
            if f"{item} ({_name})" not in _reverse
        ]
    if _reverse:
        st.error(
            "🔴 Possible reverse-worded item(s): " + ", ".join(_reverse)
            + ". Recode them in the 'Reverse-Coded Items' section of the Home page."
        )

# ============================================================
# BASIC DATA INFORMATION
# ============================================================

numeric_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

st.divider()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Respondents",
        df.shape[0]
    )

with col2:
    st.metric(
        "Data columns",
        df.shape[1]
    )

with col3:
    st.metric(
        "Dimensions",
        len(dimensions)
    )

with col4:
    total_indicators = sum(
        len(info.get("items", []))
        for info in dimensions.values()
    )

    st.metric(
        "Indicators",
        total_indicators
    )

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def numeric_series(data, column):
    return pd.to_numeric(
        data[column],
        errors="coerce"
    )


def cronbach_alpha(data):
    """
    Cronbach's alpha.
    """

    data = data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    data = data.dropna(
        axis=0,
        how="any"
    )

    k = data.shape[1]

    if k < 2:
        return np.nan

    item_variances = data.var(
        axis=0,
        ddof=1
    )

    total_score = data.sum(
        axis=1
    )

    total_variance = total_score.var(
        ddof=1
    )

    if total_variance == 0:
        return np.nan

    alpha = (
        k / (k - 1)
    ) * (
        1 -
        item_variances.sum() /
        total_variance
    )

    return alpha


def _stage1_lookup(data):
    """Find the dimension whose indicators are exactly `data.columns`."""
    columns = tuple(data.columns)
    for name, items in STAGE1_BLOCKS.items():
        if tuple(items) == columns:
            return name
    return None


def iterative_mode_a_loadings(data):
    """
    Outer loadings of a dimension from the PLS-SEM algorithm.

    Uses the stage-1 model of the disjoint two-stage approach (identical
    to the Higher-Order Results page) when available; otherwise the
    dimension is estimated on its own. Loadings keep their sign so that
    reverse-worded items are visible.
    """
    name = _stage1_lookup(data)
    if name is not None:
        return STAGE1_RESULT.loadings[name]
    try:
        result = run_pls(data, {"dimension": list(data.columns)}, [])
        return result.loadings["dimension"]
    except ValueError:
        return pd.Series(np.nan, index=data.columns)


def composite_reliability(loadings):
    """
    Composite Reliability using standardized loadings.
    """

    loadings = pd.Series(
        loadings
    ).dropna()

    if len(loadings) == 0:
        return np.nan

    numerator = (
        loadings.sum()
    ) ** 2

    denominator = (
        numerator +
        np.sum(
            1 -
            loadings ** 2
        )
    )

    if denominator == 0:
        return np.nan

    return numerator / denominator


def average_variance_extracted(loadings):
    """
    AVE = mean squared standardized loadings.
    """

    loadings = pd.Series(
        loadings
    ).dropna()

    if len(loadings) == 0:
        return np.nan

    return np.mean(
        loadings ** 2
    )


def calculate_vif(data):
    """
    VIF calculated from regressions among indicators.
    """

    data = data.apply(
        pd.to_numeric,
        errors="coerce"
    ).dropna()

    if data.shape[1] < 2:
        return pd.Series(
            1.0,
            index=data.columns
        )

    results = {}

    for target in data.columns:

        predictors = [
            col
            for col in data.columns
            if col != target
        ]

        if not predictors:
            results[target] = 1.0
            continue

        y = data[target].values
        X = data[predictors].values

        X = np.column_stack(
            [
                np.ones(
                    len(X)
                ),
                X
            ]
        )

        try:

            beta = np.linalg.lstsq(
                X,
                y,
                rcond=None
            )[0]

            predicted = X @ beta

            ss_res = np.sum(
                (y - predicted) ** 2
            )

            ss_tot = np.sum(
                (y - np.mean(y)) ** 2
            )

            if ss_tot == 0:
                r_squared = 0

            else:
                r_squared = (
                    1 -
                    ss_res /
                    ss_tot
                )

            if r_squared >= 0.999999:
                vif = np.inf

            else:
                vif = (
                    1 /
                    (1 - r_squared)
                )

        except Exception:
            vif = np.nan

        results[target] = vif

    return pd.Series(results)


def construct_score(data):
    """PLS construct score (standardised weighted composite)."""
    name = _stage1_lookup(data)
    if name is not None:
        return STAGE1_RESULT.scores[name].reindex(data.index)
    try:
        result = run_pls(data, {"dimension": list(data.columns)}, [])
        return result.scores["dimension"].reindex(data.index)
    except ValueError:
        numeric = data.apply(pd.to_numeric, errors="coerce")
        return ((numeric - numeric.mean()) / numeric.std()).mean(axis=1)


def correlation_matrix(data):
    return data.corr()


def calculate_htmt(scores_dict):
    """
    HTMT-style diagnostic between dimensions.

    Uses indicator correlations between dimensions
    relative to within-dimension correlations.
    """

    results = {}

    names = list(
        scores_dict.keys()
    )

    for first, second in combinations(
        names,
        2
    ):

        first_data = scores_dict[first]
        second_data = scores_dict[second]

        first_items = list(
            first_data.columns
        )

        second_items = list(
            second_data.columns
        )

        heterotrait = []

        for item_a in first_items:

            for item_b in second_items:

                corr = first_data[
                    item_a
                ].corr(
                    second_data[
                        item_b
                    ]
                )

                if pd.notna(corr):
                    heterotrait.append(
                        abs(corr)
                    )

        monotrait_first = []

        for a, b in combinations(
            first_items,
            2
        ):

            corr = first_data[
                a
            ].corr(
                first_data[
                    b
                ]
            )

            if pd.notna(corr):
                monotrait_first.append(
                    abs(corr)
                )

        monotrait_second = []

        for a, b in combinations(
            second_items,
            2
        ):

            corr = second_data[
                a
            ].corr(
                second_data[
                    b
                ]
            )

            if pd.notna(corr):
                monotrait_second.append(
                    abs(corr)
                )

        if (
            not heterotrait
            or not monotrait_first
            or not monotrait_second
        ):

            value = np.nan

        else:

            numerator = np.mean(
                heterotrait
            )

            denominator = np.sqrt(
                np.mean(
                    monotrait_first
                )
                *
                np.mean(
                    monotrait_second
                )
            )

            if denominator == 0:
                value = np.nan
            else:
                value = (
                    numerator /
                    denominator
                )

        results[
            f"{first} ↔ {second}"
        ] = value

    return pd.Series(results)


# ============================================================
# MODEL OVERVIEW
# ============================================================

st.divider()

st.subheader(
    "🏗️ Higher-Order Model Overview"
)

overview_rows = []

for dimension_name, information in dimensions.items():

    items = information.get(
        "items",
        []
    )

    overview_rows.append(
        {
            "Higher-Order Construct":
                hoc_name,
            "HOC Type":
                hoc_type,
            "Dimension":
                dimension_name,
            "Dimension Type":
                information.get(
                    "type",
                    "Reflective"
                ),
            "Indicators":
                len(items),
            "Indicator List":
                ", ".join(items)
        }
    )

overview_df = pd.DataFrame(
    overview_rows
)

show_table(
    overview_df,
    width="stretch",
    hide_index=True
)

# ============================================================
# INDICATOR VALIDATION
# ============================================================

st.divider()

st.subheader(
    "🔎 Indicator Validation"
)

missing_items = []

for dimension_name, information in dimensions.items():

    for item in information.get(
        "items",
        []
    ):

        if item not in df.columns:
            missing_items.append(
                (
                    dimension_name,
                    item
                )
            )

if missing_items:

    st.error(
        "❌ Some indicators in the Higher-Order model "
        "are not present in the uploaded dataset."
    )

    missing_table = pd.DataFrame(
        [
            {
                "Dimension": dimension,
                "Missing Indicator": item
            }
            for dimension, item in missing_items
        ]
    )

    show_table(
        missing_table,
        width="stretch",
        hide_index=True
    )

    st.stop()

else:

    st.success(
        "✅ All Higher-Order model indicators "
        "are present in the dataset."
    )

# ============================================================
# INDICATOR DESCRIPTIVE STATISTICS
# ============================================================

st.divider()

st.subheader(
    "📊 Indicator Descriptive Statistics"
)

indicator_rows = []

for dimension_name, information in dimensions.items():

    for item in information.get(
        "items",
        []
    ):

        series = numeric_series(
            df,
            item
        )

        indicator_rows.append(
            {
                "Dimension":
                    dimension_name,
                "Indicator":
                    item,
                "Valid":
                    int(
                        series.notna().sum()
                    ),
                "Missing":
                    int(
                        series.isna().sum()
                    ),
                "Mean":
                    round(
                        series.mean(),
                        3
                    ),
                "Std. Deviation":
                    round(
                        series.std(),
                        3
                    ),
                "Minimum":
                    round(
                        series.min(),
                        3
                    ),
                "Maximum":
                    round(
                        series.max(),
                        3
                    )
            }
        )

indicator_stats = pd.DataFrame(
    indicator_rows
)

show_table(
    indicator_stats,
    width="stretch",
    hide_index=True
)

# ============================================================
# DIMENSION MEASUREMENT RESULTS
# ============================================================

st.divider()

st.header(
    "📐 Dimension-Level Measurement Model"
)

st.write(
    "The following diagnostics evaluate each dimension "
    "using its assigned questionnaire indicators."
)

measurement_results = []

dimension_loadings = {}

dimension_scores = {}

dimension_raw_data = {}

for dimension_name, information in dimensions.items():

    items = information.get(
        "items",
        []
    )

    measurement_type = information.get(
        "type",
        "Reflective"
    )

    data = df[
        items
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    dimension_raw_data[
        dimension_name
    ] = data

    # --------------------------------------------------------
    # REFLECTIVE
    # --------------------------------------------------------

    if measurement_type == "Reflective":

        loadings = iterative_mode_a_loadings(
            data
        )

        dimension_loadings[
            dimension_name
        ] = loadings

        alpha = cronbach_alpha(
            data
        )

        cr = composite_reliability(
            loadings
        )

        ave = average_variance_extracted(
            loadings
        )

        score = construct_score(
            data
        )

        dimension_scores[
            dimension_name
        ] = score

        min_loading = (
            loadings.min()
            if len(loadings)
            else np.nan
        )

        max_loading = (
            loadings.max()
            if len(loadings)
            else np.nan
        )

        measurement_results.append(
            {
                "Dimension":
                    dimension_name,
                "Type":
                    "Reflective",
                "Indicators":
                    len(items),
                "Min Loading":
                    round(
                        min_loading,
                        3
                    ),
                "Max Loading":
                    round(
                        max_loading,
                        3
                    ),
                "Cronbach Alpha":
                    round(
                        alpha,
                        3
                    )
                    if pd.notna(alpha)
                    else np.nan,
                "Composite Reliability":
                    round(
                        cr,
                        3
                    )
                    if pd.notna(cr)
                    else np.nan,
                "AVE":
                    round(
                        ave,
                        3
                    )
                    if pd.notna(ave)
                    else np.nan
            }
        )

    # --------------------------------------------------------
    # FORMATIVE
    # --------------------------------------------------------

    else:

        vif = calculate_vif(
            data
        )

        score = construct_score(
            data
        )

        dimension_scores[
            dimension_name
        ] = score

        min_vif = (
            vif.min()
            if len(vif)
            else np.nan
        )

        max_vif = (
            vif.max()
            if len(vif)
            else np.nan
        )

        measurement_results.append(
            {
                "Dimension":
                    dimension_name,
                "Type":
                    "Formative",
                "Indicators":
                    len(items),
                "Min Loading":
                    np.nan,
                "Max Loading":
                    np.nan,
                "Cronbach Alpha":
                    np.nan,
                "Composite Reliability":
                    np.nan,
                "AVE":
                    np.nan,
                "Min VIF":
                    round(
                        min_vif,
                        3
                    )
                    if pd.notna(min_vif)
                    else np.nan,
                "Max VIF":
                    round(
                        max_vif,
                        3
                    )
                    if pd.notna(max_vif)
                    else np.nan
            }
        )

measurement_df = pd.DataFrame(
    measurement_results
)

show_table(
    measurement_df,
    width="stretch",
    hide_index=True
)

# ============================================================
# LOADING DETAILS
# ============================================================

st.divider()

st.subheader(
    "📌 Indicator Loading Details"
)

loading_rows = []

for dimension_name, loadings in dimension_loadings.items():

    for indicator, loading in loadings.items():

        if pd.isna(loading):
            status = "Not available"
        elif loading < 0:
            status = "Negative – check reverse coding"
        elif loading >= 0.708:
            status = "Good"

        elif loading >= 0.40:
            status = "Review"

        else:
            status = "Low"

        loading_rows.append(
            {
                "Dimension":
                    dimension_name,
                "Indicator":
                    indicator,
                "Loading":
                    round(
                        loading,
                        3
                    ),
                "Status":
                    status
            }
        )

if loading_rows:

    loading_df = pd.DataFrame(
        loading_rows
    )

    show_table(
        loading_df,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Loading values around 0.708 or above are commonly "
        "associated with approximately 50% explained indicator variance. "
        "Lower values should be evaluated in the context of theory, "
        "content validity, reliability, and the overall measurement model."
    )

# ============================================================
# FORMATIVE VIF
# ============================================================

formative_dimensions = [
    name
    for name, information in dimensions.items()
    if information.get(
        "type",
        "Reflective"
    ) == "Formative"
]

if formative_dimensions:

    st.divider()

    st.subheader(
        "📊 Formative Indicator Collinearity"
    )

    formative_vif_rows = []

    for dimension_name in formative_dimensions:

        data = dimension_raw_data[
            dimension_name
        ]

        vif = calculate_vif(
            data
        )

        for indicator, value in vif.items():

            if pd.isna(value):
                status = "Not available"

            elif value < 3:
                status = "Good"

            elif value < 5:
                status = "Review"

            else:
                status = "High"

            formative_vif_rows.append(
                {
                    "Dimension":
                        dimension_name,
                    "Indicator":
                        indicator,
                    "VIF":
                        round(
                            value,
                            3
                        )
                        if np.isfinite(value)
                        else np.inf,
                    "Status":
                        status
                }
            )

    show_table(
        pd.DataFrame(
            formative_vif_rows
        ),
        width="stretch",
        hide_index=True
    )

# ============================================================
# HTMT BETWEEN DIMENSIONS
# ============================================================

st.divider()

st.subheader(
    "🔗 HTMT Between Dimensions"
)

reflective_dimensions = [
    name
    for name, information in dimensions.items()
    if information.get(
        "type",
        "Reflective"
    ) == "Reflective"
]

if len(reflective_dimensions) >= 2:

    reflective_scores_data = {
        name:
        dimension_raw_data[name]
        for name in reflective_dimensions
    }

    htmt = calculate_htmt(
        reflective_scores_data
    )

    if not htmt.empty:

        htmt_rows = []

        for pair, value in htmt.items():

            if pd.isna(value):
                status = "Not available"

            elif value < 0.85:
                status = "Good"

            elif value < 0.90:
                status = "Review"

            else:
                status = "Potential discriminant validity concern"

            htmt_rows.append(
                {
                    "Dimension Pair":
                        pair,
                    "HTMT":
                        round(
                            value,
                            3
                        )
                        if pd.notna(value)
                        else np.nan,
                    "Status":
                        status
                }
            )

        show_table(
            pd.DataFrame(
                htmt_rows
            ),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "HTMT is a discriminant-validity diagnostic. "
            "Thresholds should be interpreted according to the "
            "research context and methodological literature."
        )

else:

    st.info(
        "HTMT requires at least two reflective dimensions."
    )

# ============================================================
# FORNELL-LARCKER
# ============================================================

st.divider()

st.subheader(
    "📋 Fornell–Larcker Criterion"
)

if len(reflective_dimensions) >= 2:

    reflective_score_table = pd.DataFrame(
        {
            name:
            dimension_scores[name]
            for name in reflective_dimensions
        }
    )

    correlations = reflective_score_table.corr()

    ave_values = {}

    for dimension_name in reflective_dimensions:

        loadings = dimension_loadings.get(
            dimension_name
        )

        if loadings is not None:

            ave_values[
                dimension_name
            ] = average_variance_extracted(
                loadings
            )

    fornell_larcker = correlations.copy()

    for dimension_name in reflective_dimensions:

        ave = ave_values.get(
            dimension_name,
            np.nan
        )

        if pd.notna(ave):

            fornell_larcker.loc[
                dimension_name,
                dimension_name
            ] = np.sqrt(
                ave
            )

    show_table(
        fornell_larcker.round(3),
        width="stretch"
    )

    st.caption(
        "Diagonal values represent the square root of AVE; "
        "off-diagonal values represent correlations among dimensions."
    )

else:

    st.info(
        "Fornell–Larcker evaluation requires at least "
        "two reflective dimensions."
    )

# ============================================================
# HIGHER-ORDER COMPOSITE SCORE
# ============================================================

st.divider()

st.header(
    "🏗️ Higher-Order Construct Score"
)

st.write(
    "Stage 2 of the disjoint two-stage approach: the dimension scores "
    "are the indicators of the Higher-Order Construct "
    f"({'Mode B – formative' if str(hoc_type).lower() == 'formative' else 'Mode A – reflective'})."
)

dimension_score_table = pd.DataFrame(
    dimension_scores
)

if dimension_score_table.shape[1] >= 1 and not dimension_score_table.empty:
    try:
        stage2 = run_pls(
            dimension_score_table,
            {hoc_name: list(dimension_score_table.columns)},
            [],
            {hoc_name: hoc_type},
        )
        hoc_score = stage2.scores[hoc_name]
        st.session_state["pls_higher_order_score"] = hoc_score

        stage2_table = pd.DataFrame(
            {
                "Dimension": list(dimension_score_table.columns),
                "Loading on HOC": stage2.loadings[hoc_name].values,
                "Weight": stage2.weights[hoc_name].values,
            }
        )
        show_table(stage2_table.round(3), width="stretch", hide_index=True)

        if str(hoc_type).lower() != "formative":
            hoc_cr = composite_reliability(stage2.loadings[hoc_name])
            hoc_ave = average_variance_extracted(stage2.loadings[hoc_name])
            m1, m2 = st.columns(2)
            with m1:
                st.metric("HOC Composite Reliability (ρc)", f"{hoc_cr:.3f}" if pd.notna(hoc_cr) else "N/A")
            with m2:
                st.metric("HOC AVE", f"{hoc_ave:.3f}" if pd.notna(hoc_ave) else "N/A")
        else:
            hoc_vif = calculate_vif(dimension_score_table)
            st.write("**Collinearity of the dimensions (VIF)**")
            show_table(
                pd.DataFrame({"Dimension": hoc_vif.index, "VIF": np.round(hoc_vif.values, 3)}),
                width="stretch",
                hide_index=True,
            )
            st.caption("Check the significance of the HOC weights with bootstrapping on the Higher-Order Results page.")
    except ValueError as error:
        st.warning(f"⚠️ The Higher-Order score could not be estimated: {error}")

# ============================================================
# GRAPHICAL MEASUREMENT MODEL
# ============================================================

st.divider()

st.header(
    "📊 Graphical Measurement Model"
)

st.info(
    "This visualization is a SmartPLS-inspired research figure. "
    "It represents the measurement hierarchy and is not claimed "
    "to be an exact SmartPLS graphical reproduction."
)

# ------------------------------------------------------------
# Build graphical coordinates
# ------------------------------------------------------------

dimension_names = list(
    dimensions.keys()
)

fig = go.Figure()

hoc_x = 0.5
hoc_y = 1.0

dimension_y = 0.60
indicator_y = 0.20

if len(dimension_names) == 1:

    dimension_x = [0.5]

else:

    dimension_x = [
        0.12 +
        (
            0.76 *
            i /
            (len(dimension_names) - 1)
        )
        for i in range(
            len(dimension_names)
        )
    ]

indicator_positions = {}

for i, dimension_name in enumerate(
    dimension_names
):

    items = dimensions[
        dimension_name
    ].get(
        "items",
        []
    )

    dx = dimension_x[i]

    if len(items) == 1:

        positions = [dx]

    else:

        spread = min(
            0.22,
            0.06 * len(items)
        )

        start = dx - spread / 2
        end = dx + spread / 2

        positions = [
            start +
            (
                (end - start) *
                j /
                (len(items) - 1)
            )
            for j in range(
                len(items)
            )
        ]

    for item, position in zip(
        items,
        positions
    ):

        indicator_positions[
            item
        ] = position

# ------------------------------------------------------------
# HOC -> Dimension arrows
# ------------------------------------------------------------

for i, dimension_name in enumerate(
    dimension_names
):

    fig.add_annotation(
        x=dimension_x[i],
        y=dimension_y + 0.05,
        ax=hoc_x,
        ay=hoc_y - 0.05,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=1.5,
        text=""
    )

# ------------------------------------------------------------
# Dimension -> Indicator arrows
# ------------------------------------------------------------

for i, dimension_name in enumerate(
    dimension_names
):

    dx = dimension_x[i]

    for item in dimensions[
        dimension_name
    ].get(
        "items",
        []
    ):

        fig.add_annotation(
            x=indicator_positions[item],
            y=indicator_y + 0.04,
            ax=dx,
            ay=dimension_y - 0.05,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1.2,
            text=""
        )

# ------------------------------------------------------------
# HOC
# ------------------------------------------------------------

fig.add_trace(
    go.Scatter(
        x=[hoc_x],
        y=[hoc_y],
        mode="markers+text",
        marker=dict(
            size=75,
            symbol="circle",
            line=dict(
                width=2
            )
        ),
        text=[
            f"<b>{hoc_name}</b><br>{hoc_type}"
        ],
        textposition="middle center",
        showlegend=False,
        hoverinfo="text"
    )
)

# ------------------------------------------------------------
# Dimensions
# ------------------------------------------------------------

fig.add_trace(
    go.Scatter(
        x=dimension_x,
        y=[
            dimension_y
            for _ in dimension_names
        ],
        mode="markers+text",
        marker=dict(
            size=60,
            symbol="square",
            line=dict(
                width=2
            )
        ),
        text=[
            f"<b>{name}</b>"
            for name in dimension_names
        ],
        textposition="middle center",
        showlegend=False,
        hoverinfo="text"
    )
)

# ------------------------------------------------------------
# Indicators
# ------------------------------------------------------------

all_items = []
all_x = []

for dimension_name in dimension_names:

    for item in dimensions[
        dimension_name
    ].get(
        "items",
        []
    ):

        all_items.append(
            item
        )

        all_x.append(
            indicator_positions[item]
        )

fig.add_trace(
    go.Scatter(
        x=all_x,
        y=[
            indicator_y
            for _ in all_items
        ],
        mode="markers+text",
        marker=dict(
            size=38,
            symbol="circle",
            line=dict(
                width=1.5
            )
        ),
        text=[
            f"<b>{item}</b>"
            for item in all_items
        ],
        textposition="bottom center",
        showlegend=False,
        hoverinfo="text"
    )
)

fig.update_layout(
    height=max(
        600,
        500 +
        len(all_items) * 8
    ),
    margin=dict(
        l=40,
        r=40,
        t=70,
        b=50
    ),
    title={
        "text":
            "Higher-Order Measurement Model",
        "x": 0.5
    },
    xaxis=dict(
        visible=False,
        range=[0, 1]
    ),
    yaxis=dict(
        visible=False,
        range=[0, 1.12]
    ),
    plot_bgcolor="white",
    paper_bgcolor="white"
)

st.plotly_chart(
    fig,
    width="stretch"
)

# ============================================================
# MEASUREMENT MODEL STATUS
# ============================================================

st.divider()

st.header(
    "🔎 Measurement Model Status"
)

status_messages = []

for _, row in measurement_df.iterrows():

    dimension_name = row[
        "Dimension"
    ]

    measurement_type = row[
        "Type"
    ]

    if measurement_type == "Reflective":

        alpha = row[
            "Cronbach Alpha"
        ]

        cr = row[
            "Composite Reliability"
        ]

        ave = row[
            "AVE"
        ]

        if (
            pd.notna(alpha)
            and pd.notna(cr)
            and pd.notna(ave)
        ):

            if (
                alpha >= 0.70
                and cr >= 0.70
                and ave >= 0.50
            ):

                status_messages.append(
                    (
                        dimension_name,
                        "Pass",
                        "Reliability and convergent validity indicators "
                        "are within commonly used guideline ranges."
                    )
                )

            else:

                status_messages.append(
                    (
                        dimension_name,
                        "Review",
                        "One or more reliability/convergent validity "
                        "statistics require researcher review."
                    )
                )

    else:

        status_messages.append(
            (
                dimension_name,
                "Review",
                "Formative dimension should be evaluated primarily "
                "using collinearity and substantive/theoretical relevance."
            )
        )

for dimension_name, status, message in status_messages:

    if status == "Pass":

        st.success(
            f"✅ **{dimension_name}** — {message}"
        )

    else:

        st.warning(
            f"⚠️ **{dimension_name}** — {message}"
        )

# ============================================================
# RESEARCHER DECISION
# ============================================================

st.divider()

st.header(
    "🧑‍🔬 Researcher Measurement Decision"
)

st.write(
    "Statistical indicators support researcher judgment; "
    "they do not automatically determine whether an indicator "
    "should be retained or removed."
)

decision_options = [
    "Pending Review",
    "Accept Measurement Model",
    "Review Indicators",
    "Revise Measurement Model"
]

current_decision = st.session_state.get(
    "higher_order_measurement_decision",
    "Pending Review"
)

decision = st.selectbox(
    "Researcher Decision",
    decision_options,
    index=decision_options.index(
        current_decision
    )
)

researcher_notes = st.text_area(
    "Researcher Notes",
    value=st.session_state.get(
        "higher_order_measurement_notes",
        ""
    ),
    placeholder=(
        "Enter methodological notes, theoretical justification, "
        "indicator decisions, or reasons for retaining/reviewing items."
    )
)

if st.button(
    "💾 Save Measurement Model Decision",
    type="primary"
):

    st.session_state[
        "higher_order_measurement_decision"
    ] = decision

    st.session_state[
        "higher_order_measurement_notes"
    ] = researcher_notes

    st.success(
        "✅ Measurement model decision saved."
    )

# ============================================================
# FINAL SUMMARY
# ============================================================

st.divider()

st.header(
    "📋 Higher-Order Measurement Model Summary"
)

summary_col1, summary_col2 = st.columns(2)

with summary_col1:

    st.write(
        f"**Higher-Order Construct:** {hoc_name}"
    )

    st.write(
        f"**HOC Measurement Type:** {hoc_type}"
    )

    st.write(
        f"**Number of Dimensions:** {len(dimensions)}"
    )

    st.write(
        f"**Total Indicators:** {total_indicators}"
    )

with summary_col2:

    st.write(
        f"**Researcher Decision:** "
        f"{st.session_state.get(
            'higher_order_measurement_decision',
            'Pending Review'
        )}"
    )

    st.write(
        "**Next Step:** Higher-Order Structural Model"
    )

# ============================================================
# METHODOLOGICAL NOTE
# ============================================================

st.divider()

st.info(
    "📌 Methodological note: This page provides a "
    "research-support PLS-SEM-style measurement assessment. "
    "The calculations are designed to support academic analysis "
    "but should not be described as an exact reproduction of "
    "SmartPLS. Measurement specification and final indicator "
    "decisions remain the responsibility of the researcher."
)
