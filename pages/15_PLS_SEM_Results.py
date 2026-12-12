import streamlit as st
from utils.terms import show_table, glossary, stop_if_higher_order
import pandas as pd
from io import BytesIO

from utils.pls_core import (
    run_pls,
    bootstrap_pls,
    f_squared,
    q2_cross_validated,
    find_cycle,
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
    page_title="PLS-SEM Results",
    page_icon="📈",
    layout="wide"
)

st.title("📈 PLS-SEM Results")
glossary()
stop_if_higher_order("PLS-SEM results")

st.write(
    "Estimate the structural model with the PLS-SEM algorithm "
    "(path weighting scheme) and examine path coefficients, R², f², "
    "bootstrap significance, confidence intervals, indirect effects "
    "and predictive relevance."
)

# ============================================================
# CHECK DATASET AND MODEL
# ============================================================

if "df" not in st.session_state:
    st.warning(
        "⚠️ Please upload your questionnaire dataset "
        "on the Home page first."
    )
    st.stop()

df = st.session_state["df"].copy()

if "pls_constructs" not in st.session_state:
    st.warning(
        "⚠️ Please define and save the measurement model "
        "on the PLS-SEM Analysis page first."
    )
    st.stop()

constructs = st.session_state["pls_constructs"]

if "pls_structural_paths" not in st.session_state:
    st.warning(
        "⚠️ Please define and save the structural model "
        "on the Structural Model page first."
    )
    st.stop()

structural_paths = st.session_state["pls_structural_paths"]

if not structural_paths:
    st.warning("⚠️ No structural relationships have been saved.")
    st.stop()

pairs = [(p["Predictor"], p["Outcome"]) for p in structural_paths]
hypothesis_of = {
    (p["Predictor"], p["Outcome"]): p.get("Hypothesis", "")
    for p in structural_paths
}

cycle = find_cycle(pairs)
if cycle:
    st.error(
        "❌ The structural model contains a feedback loop: "
        + " → ".join(cycle)
        + ". PLS-SEM requires a recursive model. Please remove one "
        "of these paths on the Structural Model page."
    )
    st.stop()

used_constructs = list(dict.fromkeys(c for pair in pairs for c in pair))

missing_constructs = [c for c in used_constructs if c not in constructs]
if missing_constructs:
    st.error(
        "❌ These constructs are used in the structural model but are "
        "not defined in the measurement model: "
        + ", ".join(missing_constructs)
    )
    st.stop()

blocks = {}
modes = {}
for name in used_constructs:
    items = [i for i in constructs[name]["items"] if i in df.columns]
    absent = [i for i in constructs[name]["items"] if i not in df.columns]
    if absent:
        st.warning(
            f"⚠️ {name}: indicators not found in the dataset and "
            f"ignored: {', '.join(absent)}"
        )
    if not items:
        st.error(f"❌ {name} has no valid indicators.")
        st.stop()
    blocks[name] = items
    modes[name] = constructs[name].get("type", "Reflective")

# ============================================================
# INFORMATION
# ============================================================

st.success("✅ Dataset, measurement model, and structural model loaded.")

st.subheader("📋 Analysis Information")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Respondents", df.shape[0])
with col2:
    st.metric("Data columns", df.shape[1])
with col3:
    st.metric("Variables in model", len(blocks))
with col4:
    st.metric("Structural Paths", len(pairs))

st.divider()
st.subheader("🏗️ Structural Model")

paths_df = pd.DataFrame(structural_paths)
show_table(paths_df, width="stretch", hide_index=True)

if st.session_state.get("reverse_coded_items"):
    st.info(
        "🔁 Reverse-coded items applied: "
        + ", ".join(st.session_state["reverse_coded_items"])
    )

# ============================================================
# SETTINGS
# ============================================================

st.divider()
st.subheader("⚙️ Estimation Settings")

setting_col1, setting_col2 = st.columns(2)

with setting_col1:
    missing_choice = st.selectbox(
        "Missing value treatment",
        ["Mean replacement (SmartPLS default)", "Casewise deletion"],
        index=0,
        key="pls9_missing",
    )

missing_mode = "casewise" if missing_choice.startswith("Casewise") else "mean"

with setting_col2:
    st.caption(
        "Algorithm: PLS-SEM, path weighting scheme, Mode A for reflective "
        "and Mode B for formative constructs, stop criterion 10⁻⁷, "
        "max. 300 iterations, standardised indicators."
    )

# ============================================================
# ESTIMATE MODEL
# ============================================================

try:
    result = run_pls(df, blocks, pairs, modes, missing=missing_mode)
except ValueError as error:
    st.error(f"❌ The model could not be estimated: {error}")
    st.stop()

for note in result.warnings:
    st.info(f"ℹ️ {note}")

st.caption(
    f"Estimated on N = {result.n} responses; converged after "
    f"{result.iterations} iteration(s)."
)

signature = model_signature(
    df, blocks, modes, pairs, missing_mode,
    st.session_state.get("reverse_coded_items", []),
)

# ============================================================
# CONSTRUCT SCORES
# ============================================================

st.divider()
st.subheader("📊 Construct Scores")

st.write(
    "Construct scores are weighted composites of the indicators using "
    "the PLS outer weights, standardised to mean 0 and SD 1."
)

construct_scores = result.scores

score_preview = construct_scores.describe().T[["count", "mean", "std", "min", "max"]]
score_preview.columns = ["Valid Responses", "Mean", "Standard Deviation", "Minimum", "Maximum"]
show_table(score_preview.round(3), width="stretch")

with st.expander("Outer loadings and outer weights"):
    loading_table = result.loading_table()
    loading_table["Mode"] = loading_table["Mode"].map({"A": "Reflective (A)", "B": "Formative (B)"})
    negative = loading_table[
        (loading_table["Mode"] == "Reflective (A)") & (loading_table["Outer Loading"] < 0)
    ]
    if not negative.empty:
        st.error(
            "🔴 Negative outer loadings found: "
            + ", ".join(negative["Indicator"])
            + ". These items are probably reverse-worded. Recode them "
            "on the Home page before interpreting the results."
        )
    show_table(round_frame(loading_table, 3), width="stretch", hide_index=True)

# ============================================================
# PATH COEFFICIENTS AND R²
# ============================================================

st.divider()
st.subheader("🔗 Path Coefficients")

path_results_df = result.path_table()
path_results_df.insert(
    0, "Hypothesis",
    [hypothesis_of.get((a, b), "") for a, b in zip(path_results_df["Predictor"], path_results_df["Outcome"])],
)
path_results_df["R² of Outcome"] = path_results_df["Outcome"].map(result.r2)

show_table(round_frame(path_results_df), width="stretch", hide_index=True)
st.caption(
    "Path coefficients are standardised. Their significance is "
    "assessed with bootstrapping below."
)

st.subheader("📐 R² — Coefficient of Determination")

r2_df = pd.DataFrame(
    [
        {
            "Construct": name,
            "R²": result.r2[name],
            "R² Adjusted": result.r2_adjusted[name],
        }
        for name in result.r2
    ]
)
if not r2_df.empty:
    r2_df["Interpretation"] = r2_df["R²"].apply(r2_label)
    show_table(round_frame(r2_df), width="stretch", hide_index=True)
    st.caption("Thresholds: 0.25 weak, 0.50 moderate, 0.75 substantial (Hair et al., 2022).")

# ============================================================
# EFFECT SIZE f²
# ============================================================

st.divider()
st.subheader("📏 Effect Size f²")

st.write(
    "f² evaluates how much an individual predictor contributes "
    "to the R² of an endogenous construct."
)

f2_rows = []
for outcome in result.r2:
    predictors = [a for a, b in pairs if b == outcome]
    for predictor in predictors:
        f2_rows.append(
            {
                "Hypothesis": hypothesis_of.get((predictor, outcome), ""),
                "Predictor": predictor,
                "Outcome": outcome,
                "f²": f_squared(construct_scores, outcome, predictors, predictor),
            }
        )

f2_df = pd.DataFrame(f2_rows)
if not f2_df.empty:
    f2_df["Interpretation"] = f2_df["f²"].apply(f2_label)
    show_table(round_frame(f2_df), width="stretch", hide_index=True)
    st.caption("Thresholds: 0.02 small, 0.15 medium, 0.35 large (Cohen, 1988).")

# ============================================================
# BOOTSTRAPPING
# ============================================================

st.divider()
st.subheader("🔄 Bootstrapping")

st.write(
    "The complete PLS model is re-estimated on every bootstrap sample "
    "to obtain standard errors, t-values, p-values and percentile "
    "confidence intervals."
)

bootstrap_col1, bootstrap_col2 = st.columns(2)

with bootstrap_col1:
    bootstrap_iterations = st.number_input(
        "Number of Bootstrap Samples",
        min_value=100,
        max_value=10000,
        value=5000,
        step=500,
        help="SmartPLS recommends 10,000 for final results; 5,000 is a common default.",
    )

with bootstrap_col2:
    confidence_level = st.selectbox(
        "Confidence Level",
        ["90%", "95%", "99%"],
        index=1,
    )

confidence = {"90%": 0.90, "95%": 0.95, "99%": 0.99}[confidence_level]
alpha = 1 - confidence

stored = st.session_state.get("pls_bootstrap_results")
if isinstance(stored, dict) and stored.get("signature") != signature:
    st.session_state.pop("pls_bootstrap_results", None)
    stored = None
    st.info("ℹ️ The data or model changed since the last bootstrap. Please run it again.")
elif stored is not None and not isinstance(stored, dict):
    st.session_state.pop("pls_bootstrap_results", None)
    stored = None

if st.button("▶️ Run Bootstrapping", type="primary"):
    progress_bar = st.progress(0.0)
    boot = bootstrap_pls(
        result,
        n_boot=int(bootstrap_iterations),
        seed=42,
        confidence=confidence,
        progress=lambda value: progress_bar.progress(min(value, 1.0)),
    )
    progress_bar.empty()
    stored = {"signature": signature, "confidence_level": confidence_level, **boot}
    st.session_state["pls_bootstrap_results"] = stored
    if boot["failures"]:
        st.warning(
            f"⚠️ {boot['failures']} bootstrap sample(s) could not be "
            "estimated and were skipped."
        )
    st.success("✅ Bootstrap analysis completed successfully.")

bootstrap_results_df = None
if stored is not None:
    alpha = 1 - stored["confidence"]

    bootstrap_results_df = stored["paths"].copy()
    bootstrap_results_df.insert(
        0, "Hypothesis",
        [hypothesis_of.get((a, b), "") for a, b in zip(bootstrap_results_df["Predictor"], bootstrap_results_df["Outcome"])],
    )
    bootstrap_results_df["Decision"] = bootstrap_results_df["P Values"].apply(
        lambda p: decision(p, alpha)
    )

    st.divider()
    st.subheader("📊 Bootstrap Path Results")
    st.caption(
        f"{stored['n_boot']:,} bootstrap samples, "
        f"{stored['confidence_level']} percentile confidence intervals, two-tailed test."
    )
    show_table(round_frame(bootstrap_results_df), width="stretch", hide_index=True)

    if not stored["indirect"].empty:
        st.subheader("🔀 Specific Indirect Effects")
        show_table(round_frame(stored["indirect"]), width="stretch", hide_index=True)

    if not stored["total"].empty:
        with st.expander("Total effects"):
            show_table(round_frame(stored["total"]), width="stretch", hide_index=True)

    with st.expander("Outer loadings and outer weights — bootstrap significance"):
        st.markdown("**Outer loadings**")
        show_table(round_frame(stored["loadings"]), width="stretch", hide_index=True)
        st.markdown("**Outer weights**")
        show_table(round_frame(stored["weights"]), width="stretch", hide_index=True)

# ============================================================
# Q² PREDICTIVE RELEVANCE
# ============================================================

st.divider()
st.subheader("🔮 Predictive Relevance")

st.write(
    "Q² is computed by 10-fold cross-validation on the construct "
    "scores (each observation is predicted once from a model "
    "estimated without it). It is comparable in purpose to, but not "
    "numerically identical with, SmartPLS blindfolding or PLSpredict."
)

q2_rows = []
for outcome in result.r2:
    predictors = [a for a, b in pairs if b == outcome]
    value = q2_cross_validated(construct_scores, outcome, predictors)
    q2_rows.append(
        {
            "Endogenous Construct": outcome,
            "Q²": value,
            "Interpretation": q2_label(value),
        }
    )

q2_df = pd.DataFrame(q2_rows)
if not q2_df.empty:
    show_table(round_frame(q2_df), width="stretch", hide_index=True)

# ============================================================
# HYPOTHESIS SUMMARY
# ============================================================

if bootstrap_results_df is not None:
    st.divider()
    st.subheader("🧪 Hypothesis Testing Summary")
    summary_columns = [
        "Hypothesis", "Predictor", "Outcome", "Original Sample (O)",
        "T Statistics (|O/STDEV|)", "P Values",
        bootstrap_results_df.columns[-3], bootstrap_results_df.columns[-2],
        "Decision",
    ]
    show_table(
        round_frame(bootstrap_results_df[summary_columns]),
        width="stretch",
        hide_index=True,
    )
else:
    st.info("ℹ️ Run bootstrapping to obtain p-values and hypothesis decisions.")

# ============================================================
# PATH DIAGRAM
# ============================================================

st.divider()
st.subheader("🗺️ Path Diagram")

diagram_p_values = None
if bootstrap_results_df is not None:
    diagram_p_values = {
        (a, b): p
        for a, b, p in zip(
            bootstrap_results_df["Predictor"],
            bootstrap_results_df["Outcome"],
            bootstrap_results_df["P Values"],
        )
    }
st.plotly_chart(
    structural_figure(
        pairs,
        {(a, b): result.path_coefficients.loc[a, b] for a, b in pairs},
        result.r2,
        diagram_p_values,
        title="PLS-SEM Structural Results",
    ),
    width="stretch",
)

# ============================================================
# DOWNLOAD RESULTS
# ============================================================

st.divider()
st.subheader("📥 Download Results")

output = BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    path_results_df.to_excel(writer, sheet_name="Path_Coefficients", index=False)
    r2_df.to_excel(writer, sheet_name="R_Squared", index=False)
    f2_df.to_excel(writer, sheet_name="Effect_Size_f2", index=False)
    result.loading_table().to_excel(writer, sheet_name="Outer_Model", index=False)
    if stored is not None:
        bootstrap_results_df.to_excel(writer, sheet_name="Bootstrap_Paths", index=False)
        stored["indirect"].to_excel(writer, sheet_name="Specific_Indirect", index=False)
        stored["total"].to_excel(writer, sheet_name="Total_Effects", index=False)
        stored["loadings"].to_excel(writer, sheet_name="Bootstrap_Loadings", index=False)
        stored["weights"].to_excel(writer, sheet_name="Bootstrap_Weights", index=False)
    q2_df.to_excel(writer, sheet_name="Predictive_Relevance", index=False)
    paths_df.to_excel(writer, sheet_name="Structural_Model", index=False)
    construct_scores.to_excel(writer, sheet_name="Construct_Scores")
output.seek(0)

st.download_button(
    label="📥 Download PLS-SEM Results Excel",
    data=output,
    file_name="PLS_SEM_Results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

# ============================================================
# METHODOLOGICAL NOTE
# ============================================================

st.divider()
st.subheader("📚 Methodological Note")

st.info(
    "Estimation follows the standard PLS-SEM algorithm (Lohmöller, 1989) "
    "with the path weighting scheme, as used by SmartPLS. Results should "
    "agree closely with SmartPLS for the same data, model, missing-value "
    "treatment and settings; bootstrap results vary slightly between "
    "programs because random samples differ. Q² is a cross-validated "
    "approximation, not SmartPLS blindfolding."
)

st.warning(
    "⚠️ Statistical significance does not by itself establish "
    "causality or theoretical support. The researcher must "
    "interpret the results in relation to the hypotheses and "
    "theory of the study."
)
