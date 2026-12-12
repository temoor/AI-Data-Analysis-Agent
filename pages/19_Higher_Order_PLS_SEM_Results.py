import streamlit as st
from utils.terms import show_table, glossary
import pandas as pd
import numpy as np
import io

from utils.pls_core import (
    two_stage_hoc,
    bootstrap_pls,
    f_squared,
    q2_cross_validated,
    find_cycle,
    composite_reliability,
    average_variance_extracted,
)
from utils.ui_helpers import (
    model_signature,
    r2_label,
    f2_label,
    q2_label,
    decision,
    round_frame,
    structural_figure,
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Higher-Order PLS-SEM Results",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Higher-Order PLS-SEM Results")
glossary()

st.write(
    "Estimate the Higher-Order PLS-SEM model with the disjoint "
    "two-stage approach and examine path coefficients, R², f², "
    "bootstrapping, Q², and hypothesis testing."
)

# ============================================================
# CHECK DATASET
# ============================================================

if "df" not in st.session_state:
    st.warning("⚠️ Please upload your dataset on the Home page first.")
    st.stop()

df = st.session_state["df"].copy()

# ============================================================
# MULTIPLE HIGHER-ORDER CONSTRUCT SUPPORT
# ============================================================


def is_valid_hoc_model(model):
    return (
        isinstance(model, dict)
        and isinstance(model.get("dimensions", {}), dict)
        and len(model.get("dimensions", {})) > 0
    )


def collect_all_hoc_models():
    models = {}
    saved_models = st.session_state.get("pls_higher_order_models")
    if isinstance(saved_models, dict):
        for key, value in saved_models.items():
            if is_valid_hoc_model(value):
                models[value.get("name", str(key))] = value
    elif isinstance(saved_models, list):
        for value in saved_models:
            if is_valid_hoc_model(value):
                models[value.get("name", f"Higher-Order Construct {len(models) + 1}")] = value

    single_model = st.session_state.get("pls_higher_order_model")
    if is_valid_hoc_model(single_model):
        models.setdefault(single_model.get("name", "Higher-Order Construct"), single_model)
    return models


all_hoc_models = collect_all_hoc_models()

if not all_hoc_models:
    st.warning("⚠️ No Higher-Order Construct models were found.")
    st.info("Please complete the Higher-Order Construct page first.")
    st.stop()

# ============================================================
# STRUCTURAL MODEL
# ============================================================

if "pls_higher_order_structural_model" not in st.session_state:
    st.warning("⚠️ No Higher-Order Structural Model was found.")
    st.info("Please complete the Higher-Order Structural Model page first.")
    st.stop()

structural_model = st.session_state["pls_higher_order_structural_model"]
paths = structural_model.get("paths", [])

if not paths:
    st.error("❌ No structural paths have been defined.")
    st.stop()

pairs = [(p["predictor"], p["outcome"]) for p in paths]
hypothesis_of = {(p["predictor"], p["outcome"]): p.get("hypothesis", "") for p in paths}

cycle = find_cycle(pairs)
if cycle:
    st.error(
        "❌ The structural model contains a feedback loop: "
        + " → ".join(cycle)
        + ". PLS-SEM requires a recursive model."
    )
    st.stop()

simple_constructs = st.session_state.get("pls_constructs", {}) or {}

# ============================================================
# BASIC INFORMATION
# ============================================================

st.divider()

info_col1, info_col2, info_col3, info_col4 = st.columns(4)
with info_col1:
    st.metric("Respondents", df.shape[0])
with info_col2:
    st.metric("Higher-Order Constructs", len(all_hoc_models))
with info_col3:
    st.metric("Structural Paths", len(paths))
with info_col4:
    st.metric("Variables in model", len(set(c for pair in pairs for c in pair)))

if st.session_state.get("reverse_coded_items"):
    st.info(
        "🔁 Reverse-coded items applied: "
        + ", ".join(st.session_state["reverse_coded_items"])
    )

# ============================================================
# HOC OVERVIEW
# ============================================================

st.divider()
st.header("🏗️ Higher-Order Construct Overview")

hoc_overview_rows = []
for name, model in all_hoc_models.items():
    dims = model.get("dimensions", {})
    hoc_overview_rows.append(
        {
            "Higher-Order Construct": name,
            "Measurement Type": model.get("type", "Reflective"),
            "Dimensions": len(dims),
            "Indicators": sum(len(d.get("items", [])) for d in dims.values() if isinstance(d, dict)),
            "Used in Structural Model": "Yes" if any(name in pair for pair in pairs) else "No",
        }
    )

show_table(pd.DataFrame(hoc_overview_rows), width="stretch", hide_index=True)

# ============================================================
# ESTIMATION
# ============================================================

st.divider()
st.header("⚙️ Estimation")

missing_choice = st.selectbox(
    "Missing value treatment",
    ["Mean replacement (SmartPLS default)", "Casewise deletion"],
    key="pls91_missing",
)
missing_mode = "casewise" if missing_choice.startswith("Casewise") else "mean"

st.caption(
    "Disjoint two-stage approach (Sarstedt et al., 2019): Stage 1 estimates "
    "every lower-order dimension as its own construct, with each HOC replaced "
    "by its dimensions. Stage 2 uses the dimension scores as indicators of the "
    "HOC (Mode A for reflective, Mode B for formative HOCs)."
)

try:
    result, stage1, stage2_data = two_stage_hoc(
        df, all_hoc_models, simple_constructs, pairs, missing=missing_mode
    )
except ValueError as error:
    st.error(f"❌ The model could not be estimated: {error}")
    st.info(
        "Make sure every construct used in the structural model is either "
        "a saved Higher-Order Construct or a simple construct with indicators."
    )
    st.stop()

for note in result.warnings:
    st.info(f"ℹ️ {note}")

st.success(
    f"✅ Model estimated on N = {result.n} responses "
    f"(stage 1: {stage1.iterations} iterations, stage 2: {result.iterations} iterations)."
)

signature = model_signature(
    df, all_hoc_models, simple_constructs, pairs, missing_mode,
    st.session_state.get("reverse_coded_items", []),
)

construct_scores = result.scores
hoc_in_model = [h for h in all_hoc_models if h in result.constructs]

# ============================================================
# MEASUREMENT OF THE HOCs (STAGE 2)
# ============================================================

st.divider()
st.header("📐 Higher-Order Measurement (Stage 2)")

hoc_rows = []
for hoc in hoc_in_model:
    loadings = result.loadings[hoc]
    weights = result.weights[hoc]
    for indicator in result.blocks[hoc]:
        hoc_rows.append(
            {
                "Higher-Order Construct": hoc,
                "Dimension": indicator.replace(" (LOC score)", ""),
                "Loading": loadings[indicator],
                "Weight": weights[indicator],
            }
        )

if hoc_rows:
    show_table(round_frame(pd.DataFrame(hoc_rows), 3), width="stretch", hide_index=True)
    summary = []
    for hoc in hoc_in_model:
        if result.modes[hoc] == "A":
            summary.append(
                {
                    "Higher-Order Construct": hoc,
                    "Composite Reliability (ρc)": composite_reliability(result.loadings[hoc]),
                    "AVE": average_variance_extracted(result.loadings[hoc]),
                }
            )
    if summary:
        show_table(round_frame(pd.DataFrame(summary), 3), width="stretch", hide_index=True)
        st.caption("Reflective HOC: dimension loadings ≥ 0.708, ρc ≥ 0.70 and AVE ≥ 0.50 are desirable.")

with st.expander("Stage 1 — lower-order outer loadings"):
    stage1_table = stage1.loading_table()
    show_table(round_frame(stage1_table, 3), width="stretch", hide_index=True)
    negative = stage1_table[(stage1_table["Mode"] == "A") & (stage1_table["Outer Loading"] < 0)]
    if not negative.empty:
        st.error(
            "🔴 Negative outer loadings: " + ", ".join(negative["Indicator"])
            + ". These items are probably reverse-worded; recode them on the Home page."
        )

# ============================================================
# PATH COEFFICIENTS
# ============================================================

st.divider()
st.header("🔗 Path Coefficients")

path_results_df = result.path_table()
path_results_df.insert(
    0, "Hypothesis",
    [hypothesis_of.get(k, "") for k in zip(path_results_df["Predictor"], path_results_df["Outcome"])],
)
path_results_df["Strength"] = path_results_df["Path Coefficient (β)"].apply(
    lambda b: "Not available" if pd.isna(b) else "Moderate/Strong" if abs(b) >= 0.30
    else "Small/Moderate" if abs(b) >= 0.10 else "Weak"
)
path_results_df["N"] = result.n
show_table(round_frame(path_results_df), width="stretch", hide_index=True)
st.caption("Standardised path coefficients. Significance is assessed with bootstrapping below.")

# ============================================================
# R-SQUARED
# ============================================================

st.divider()
st.header("📐 R²")

r_squared_results = dict(result.r2)
r2_df = pd.DataFrame(
    [{"Endogenous Construct": k, "R²": v, "R² Adjusted": result.r2_adjusted[k], "Interpretation": r2_label(v)}
     for k, v in r_squared_results.items()]
)
show_table(round_frame(r2_df), width="stretch", hide_index=True)

# ============================================================
# F-SQUARED
# ============================================================

st.divider()
st.header("📏 f² Effect Size")

f2_rows = []
for outcome in result.r2:
    predictors = [a for a, b in pairs if b == outcome]
    for predictor in predictors:
        value = f_squared(construct_scores, outcome, predictors, predictor)
        f2_rows.append(
            {
                "Hypothesis": hypothesis_of.get((predictor, outcome), ""),
                "Predictor": predictor,
                "Outcome": outcome,
                "f²": value,
                "Interpretation": f2_label(value),
            }
        )
f2_df = pd.DataFrame(f2_rows)
show_table(round_frame(f2_df), width="stretch", hide_index=True)

# ============================================================
# BOOTSTRAPPING
# ============================================================

st.divider()
st.header("🔄 Bootstrapping")

st.write(
    "The stage-2 model is re-estimated on every bootstrap sample. "
    "These bootstrap p-values are used for the hypothesis decisions."
)

boot_col1, boot_col2 = st.columns(2)
with boot_col1:
    bootstrap_iterations = st.number_input(
        "Bootstrap samples", min_value=100, max_value=10000, value=5000, step=500,
        key="hoc_bootstrap_iterations",
    )
with boot_col2:
    confidence_level = st.selectbox("Confidence level", ["90%", "95%", "99%"], index=1, key="hoc_conf")
confidence = {"90%": 0.90, "95%": 0.95, "99%": 0.99}[confidence_level]

stored = st.session_state.get("higher_order_bootstrap_results")
if not isinstance(stored, dict) or stored.get("signature") != signature:
    if stored is not None:
        st.info("ℹ️ The data or model changed since the last bootstrap. Please run it again.")
    st.session_state.pop("higher_order_bootstrap_results", None)
    stored = None

if st.button("▶️ Run Bootstrapping", type="primary", key="run_hoc_bootstrap"):
    progress_bar = st.progress(0.0)
    boot = bootstrap_pls(
        result, n_boot=int(bootstrap_iterations), seed=42, confidence=confidence,
        progress=lambda value: progress_bar.progress(min(value, 1.0)),
    )
    progress_bar.empty()
    stored = {"signature": signature, "confidence_level": confidence_level, **boot}
    st.session_state["higher_order_bootstrap_results"] = stored
    st.success("✅ Bootstrapping completed.")

bootstrap_df = pd.DataFrame()
p_value_map = {}
alpha = 0.05
if stored is not None:
    alpha = 1 - stored["confidence"]
    bootstrap_df = stored["paths"].copy()
    bootstrap_df.insert(
        0, "Hypothesis",
        [hypothesis_of.get(k, "") for k in zip(bootstrap_df["Predictor"], bootstrap_df["Outcome"])],
    )
    p_value_map = {
        (a, b): p for a, b, p in zip(bootstrap_df["Predictor"], bootstrap_df["Outcome"], bootstrap_df["P Values"])
    }
    st.subheader("📊 Bootstrap Results")
    st.caption(f"{stored['n_boot']:,} samples, {stored['confidence_level']} percentile CI, two-tailed.")
    show_table(round_frame(bootstrap_df), width="stretch", hide_index=True)

    if not stored["indirect"].empty:
        st.subheader("🔀 Specific Indirect Effects")
        show_table(round_frame(stored["indirect"]), width="stretch", hide_index=True)
    with st.expander("Total effects and HOC weights/loadings significance"):
        show_table(round_frame(stored["total"]), width="stretch", hide_index=True)
        hoc_boot = stored["loadings"][stored["loadings"]["Construct"].isin(hoc_in_model)]
        st.markdown("**HOC loadings**")
        show_table(round_frame(hoc_boot), width="stretch", hide_index=True)
        st.markdown("**HOC weights**")
        show_table(
            round_frame(stored["weights"][stored["weights"]["Construct"].isin(hoc_in_model)]),
            width="stretch", hide_index=True,
        )

# ============================================================
# Q²
# ============================================================

st.divider()
st.header("🔮 Q² Predictive Relevance")

q2_rows = []
for outcome in result.r2:
    predictors = [a for a, b in pairs if b == outcome]
    value = q2_cross_validated(construct_scores, outcome, predictors)
    q2_rows.append({"Endogenous Construct": outcome, "Q²": value, "Interpretation": q2_label(value)})
q2_df = pd.DataFrame(q2_rows)
show_table(round_frame(q2_df), width="stretch", hide_index=True)
st.caption(
    "Q² is a 10-fold cross-validated predictive-relevance measure on the construct "
    "scores; it is not numerically identical with SmartPLS blindfolding."
)

# ============================================================
# HYPOTHESIS TESTING
# ============================================================

st.divider()
st.header("🧪 Hypothesis Testing")

hypothesis_rows = []
for _, row in path_results_df.iterrows():
    key = (row["Predictor"], row["Outcome"])
    p_value = p_value_map.get(key, np.nan)
    hypothesis_rows.append(
        {
            "Hypothesis": row["Hypothesis"],
            "Relationship": f"{row['Predictor']} → {row['Outcome']}",
            "β": row["Path Coefficient (β)"],
            "p-value (bootstrap)": p_value,
            "Decision": decision(p_value, alpha) if stored is not None else "Run bootstrapping",
        }
    )
hypothesis_df = pd.DataFrame(hypothesis_rows)
show_table(round_frame(hypothesis_df), width="stretch", hide_index=True)
if stored is None:
    st.info("ℹ️ Run bootstrapping above to obtain p-values and decisions.")

# ============================================================
# GRAPHICAL STRUCTURAL RESULTS
# ============================================================

st.divider()
st.header("📊 Graphical Structural Results")

betas = {(a, b): result.path_coefficients.loc[a, b] for a, b in pairs}
st.plotly_chart(
    structural_figure(
        pairs, betas, r_squared_results, p_value_map if stored is not None else None,
        hoc_names=set(all_hoc_models), title="Higher-Order PLS-SEM Structural Results",
    ),
    width="stretch",
)

# ============================================================
# RESULTS DASHBOARD
# ============================================================

st.divider()
st.header("📌 Results Dashboard")

d1, d2, d3, d4 = st.columns(4)
with d1:
    st.metric(
        "Supported Hypotheses",
        int((hypothesis_df["Decision"] == "Supported").sum()) if stored is not None else "—",
    )
with d2:
    st.metric("Structural Paths", len(paths))
with d3:
    st.metric("Mean |β|", round(float(path_results_df["Path Coefficient (β)"].abs().mean()), 3))
with d4:
    st.metric("Endogenous Constructs", len(r_squared_results))

# ============================================================
# EXCEL EXPORT
# ============================================================

st.divider()
st.header("📥 Export Results")

output = io.BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    pd.DataFrame(
        [["Higher-Order Constructs", len(all_hoc_models)], ["Respondents (N used)", result.n],
         ["Structural Paths", len(paths)], ["Approach", "Disjoint two-stage"],
         ["Missing values", missing_choice]],
        columns=["Item", "Value"],
    ).to_excel(writer, sheet_name="Summary", index=False)
    pd.DataFrame(hoc_overview_rows).to_excel(writer, sheet_name="Higher-Order Constructs", index=False)
    dimension_rows = [
        {"Higher-Order Construct": h, "Dimension": d, "Measurement Type": info.get("type", "Reflective"),
         "Indicators": ", ".join(info.get("items", []))}
        for h, m in all_hoc_models.items() for d, info in m.get("dimensions", {}).items()
        if isinstance(info, dict)
    ]
    pd.DataFrame(dimension_rows).to_excel(writer, sheet_name="HOC Dimensions", index=False)
    stage1.loading_table().to_excel(writer, sheet_name="Stage1 Outer Model", index=False)
    result.loading_table().to_excel(writer, sheet_name="Stage2 Outer Model", index=False)
    path_results_df.to_excel(writer, sheet_name="Path Results", index=False)
    r2_df.to_excel(writer, sheet_name="R2", index=False)
    f2_df.to_excel(writer, sheet_name="F2", index=False)
    q2_df.to_excel(writer, sheet_name="Q2", index=False)
    hypothesis_df.to_excel(writer, sheet_name="Hypotheses", index=False)
    if stored is not None:
        bootstrap_df.to_excel(writer, sheet_name="Bootstrapping", index=False)
        stored["indirect"].to_excel(writer, sheet_name="Specific Indirect", index=False)
        stored["total"].to_excel(writer, sheet_name="Total Effects", index=False)
    construct_scores.to_excel(writer, sheet_name="Construct Scores")
output.seek(0)

st.download_button(
    "📥 Download Higher-Order Results (Excel)",
    data=output,
    file_name="Higher_Order_PLS_SEM_Results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    key="download_hoc_results",
)

# ============================================================
# FINAL METHODOLOGICAL NOTE
# ============================================================

st.divider()
st.info(
    "Estimation uses the standard PLS-SEM algorithm (path weighting scheme) "
    "with the disjoint two-stage approach for higher-order constructs, as "
    "recommended by Sarstedt et al. (2019) and Hair et al. (2022). Results "
    "should agree closely with SmartPLS when the same approach, data and "
    "settings are used; bootstrap values differ slightly between programs "
    "because the random samples differ."
)
