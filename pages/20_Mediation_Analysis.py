import streamlit as st
from utils.terms import show_table, glossary
import pandas as pd
import numpy as np
from io import BytesIO

from utils.pls_core import run_pls, two_stage_hoc, bootstrap_pls, find_cycle
from utils.ui_helpers import model_signature, mediation_type, round_frame

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Mediation Analysis",
    page_icon="🔄",
    layout="wide"
)

st.title("🔄 Mediation Analysis")
glossary()

st.write(
    "Assess whether mediators explain the relationship between an "
    "independent variable (X) and a dependent variable (Y), using "
    "bootstrapped specific indirect effects from the PLS-SEM model."
)

# ==========================================
# CHECK DATASET
# ==========================================

if "df" not in st.session_state:
    st.warning("⚠️ Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state["df"].copy()

col1, col2 = st.columns(2)
with col1:
    st.metric("Respondents", len(df))
with col2:
    st.metric("Data columns", len(df.columns))

# ==========================================
# AVAILABLE CONSTRUCTS AND MODELS
# ==========================================

simple_constructs = st.session_state.get("pls_constructs") or {}
simple_constructs = {
    name: info for name, info in simple_constructs.items()
    if isinstance(info, dict) and info.get("items")
}

hoc_models = st.session_state.get("pls_higher_order_models") or {}
if not isinstance(hoc_models, dict):
    hoc_models = {}
legacy = st.session_state.get("pls_higher_order_model")
if isinstance(legacy, dict) and legacy.get("dimensions"):
    hoc_models = dict(hoc_models)
    hoc_models.setdefault(legacy.get("name", "Higher-Order Construct"), legacy)
hoc_models = {
    name: model for name, model in hoc_models.items()
    if isinstance(model, dict) and model.get("dimensions")
}

saved_models = {}
simple_paths = st.session_state.get("pls_structural_paths") or []
if simple_paths:
    saved_models["Structural model (PLS-SEM page)"] = [
        (p["Predictor"], p["Outcome"]) for p in simple_paths
    ]
hoc_structure = st.session_state.get("pls_higher_order_structural_model")
if isinstance(hoc_structure, dict) and hoc_structure.get("paths"):
    saved_models["Higher-order structural model"] = [
        (p["predictor"], p["outcome"]) for p in hoc_structure["paths"]
    ]

construct_names = list(dict.fromkeys(list(hoc_models) + list(simple_constructs)))

if len(construct_names) < 3:
    st.error("❌ At least three constructs are required for mediation analysis.")
    st.info(
        "Please define constructs on the PLS-SEM Analysis page or "
        "higher-order constructs on the Higher-Order Construct page first."
    )
    st.stop()


def estimate(pairs, missing):
    """Estimate a PLS model; uses the two-stage approach if a HOC is involved."""
    used = {c for pair in pairs for c in pair}
    if used & set(hoc_models):
        result, _, _ = two_stage_hoc(df, hoc_models, simple_constructs, pairs, missing=missing)
        return result
    blocks = {
        c: [i for i in simple_constructs[c]["items"] if i in df.columns]
        for c in dict.fromkeys(x for pair in pairs for x in pair)
    }
    modes = {c: simple_constructs[c].get("type", "Reflective") for c in blocks}
    return run_pls(df, blocks, pairs, modes, missing=missing)


# ==========================================
# DEFINE MEDIATION MODEL
# ==========================================

st.subheader("1️⃣ Define Mediation Model")

mode_options = []
if saved_models:
    mode_options.append("Full structural model (SmartPLS-style specific indirect effects)")
mode_options.append("Single mediator model (X → M → Y)")

analysis_mode = st.radio("Analysis type", mode_options, key="mediation_mode")

if analysis_mode.startswith("Full"):
    model_name = st.selectbox("Saved structural model", list(saved_models), key="mediation_model_choice")
    pairs = saved_models[model_name]
    st.caption(
        "All indirect effects are estimated simultaneously in the complete "
        "model, controlling for every other path — as in SmartPLS."
    )
else:
    c1, c2, c3 = st.columns(3)
    with c1:
        x_var = st.selectbox("Independent Variable (X)", construct_names, index=0, key="mediation_x")
    with c2:
        m_options = [c for c in construct_names if c != x_var]
        m_var = st.selectbox("Mediator (M)", m_options, index=0, key="mediation_m")
    with c3:
        y_options = [c for c in construct_names if c not in (x_var, m_var)]
        y_var = st.selectbox("Dependent Variable (Y)", y_options, index=0, key="mediation_y")
    pairs = [(x_var, m_var), (m_var, y_var), (x_var, y_var)]
    st.write(f"**{x_var} (X) → {m_var} (M) → {y_var} (Y)**, with the direct path **{x_var} → {y_var}**.")
    st.caption(
        "This is a separate three-construct model. If the constructs are part "
        "of a larger model, prefer the full structural model option."
    )

cycle = find_cycle(pairs)
if cycle:
    st.error("❌ The model contains a feedback loop: " + " → ".join(cycle))
    st.stop()

# ==========================================
# SETTINGS
# ==========================================

st.subheader("⚙️ Bootstrap Settings")

s1, s2, s3 = st.columns(3)
with s1:
    n_bootstrap = st.selectbox("Number of Bootstrap Samples", [1000, 2000, 5000, 10000], index=2)
with s2:
    confidence_level_percent = st.selectbox("Confidence Level", [90, 95, 99], index=1)
with s3:
    missing_choice = st.selectbox(
        "Missing values", ["Mean replacement (SmartPLS default)", "Casewise deletion"],
        key="mediation_missing",
    )
missing_mode = "casewise" if missing_choice.startswith("Casewise") else "mean"
confidence = confidence_level_percent / 100
alpha = 1 - confidence

signature = model_signature(
    df, pairs, simple_constructs, hoc_models, n_bootstrap, confidence, missing_mode,
    st.session_state.get("reverse_coded_items", []),
)

# ==========================================
# RUN ANALYSIS
# ==========================================

if st.button("▶️ Run Mediation Analysis", type="primary", width="stretch"):
    try:
        result = estimate(pairs, missing_mode)
    except (ValueError, KeyError) as error:
        st.error(f"❌ Mediation analysis could not be completed: {error}")
        st.stop()
    progress_bar = st.progress(0.0)
    boot = bootstrap_pls(
        result, n_boot=int(n_bootstrap), seed=42, confidence=confidence,
        progress=lambda value: progress_bar.progress(min(value, 1.0)),
    )
    progress_bar.empty()
    st.session_state["mediation_results"] = {
        "signature": signature,
        "pairs": pairs,
        "n": result.n,
        "warnings": result.warnings,
        "boot": boot,
        "confidence_level_percent": confidence_level_percent,
        "n_bootstrap": int(n_bootstrap),
    }

stored = st.session_state.get("mediation_results")
if not isinstance(stored, dict) or stored.get("signature") != signature:
    st.info("ℹ️ Choose the model and click **Run Mediation Analysis**.")
    st.stop()

boot = stored["boot"]
for note in stored["warnings"]:
    st.info(f"ℹ️ {note}")

lower_col = [c for c in boot["paths"].columns if c.endswith("% CI")][0]
upper_col = [c for c in boot["paths"].columns if c.endswith("% CI")][1]

path_lookup = {
    (row["Predictor"], row["Outcome"]): row
    for _, row in boot["paths"].iterrows()
}
total_lookup = {
    (row["Predictor"], row["Outcome"]): row
    for _, row in boot["total"].iterrows()
}

# ==========================================
# RESULTS
# ==========================================

st.subheader("2️⃣ Path Coefficients")
st.caption(f"N = {stored['n']}, {stored['n_bootstrap']:,} bootstrap samples, {stored['confidence_level_percent']}% percentile CI.")
show_table(round_frame(boot["paths"]), width="stretch", hide_index=True)

st.subheader("3️⃣ Specific Indirect Effects and Mediation Decision")

indirect = boot["indirect"]
if indirect.empty:
    st.warning("⚠️ The model contains no indirect (mediated) paths.")
    st.stop()

decision_rows = []
for _, row in indirect.iterrows():
    x, y = row["From"], row["To"]
    direct = path_lookup.get((x, y))
    total = total_lookup.get((x, y))
    indirect_sig = not (row[lower_col] <= 0 <= row[upper_col])
    direct_p = direct["P Values"] if direct is not None else np.nan
    direct_value = direct["Original Sample (O)"] if direct is not None else np.nan
    if direct is None:
        typ = "Indirect effect significant (no direct path in model)" if indirect_sig else "No mediation"
    else:
        typ = mediation_type(
            0.0 if indirect_sig else 1.0, direct_p,
            row["Original Sample (O)"], direct_value, alpha,
        )
    decision_rows.append(
        {
            "Indirect Path": row["Path"],
            "Specific Indirect Effect": row["Original Sample (O)"],
            "STDEV": row["Standard Deviation (STDEV)"],
            "T Statistics": row["T Statistics (|O/STDEV|)"],
            "P Values": row["P Values"],
            lower_col: row[lower_col],
            upper_col: row[upper_col],
            "Direct Effect (X → Y)": direct_value,
            "Direct p": direct_p,
            "Total Effect (X → Y)": total["Original Sample (O)"] if total is not None else np.nan,
            "Mediation Type": typ,
        }
    )

decision_df = pd.DataFrame(decision_rows)
show_table(round_frame(decision_df), width="stretch", hide_index=True)

st.caption(
    "Decision rule (Zhao et al., 2010; Hair et al., 2022): mediation requires "
    "a bootstrap confidence interval of the indirect effect that excludes zero. "
    "Complementary = indirect and direct effects significant with the same sign; "
    "competitive = opposite signs; indirect-only = only the indirect effect is "
    "significant (full mediation); direct-only = no mediation."
)

with st.expander("Total effects"):
    show_table(round_frame(boot["total"]), width="stretch", hide_index=True)

# ==========================================
# EXPORT
# ==========================================

st.subheader("📥 Export Mediation Results")

output = BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    decision_df.to_excel(writer, sheet_name="Mediation Decisions", index=False)
    boot["indirect"].to_excel(writer, sheet_name="Specific Indirect", index=False)
    boot["paths"].to_excel(writer, sheet_name="Path Coefficients", index=False)
    boot["total"].to_excel(writer, sheet_name="Total Effects", index=False)
    pd.DataFrame(
        {
            "Item": ["Paths", "Sample Size", "Bootstrap Samples", "Confidence Level", "Missing values"],
            "Value": [
                "; ".join(f"{a} → {b}" for a, b in stored["pairs"]),
                stored["n"], stored["n_bootstrap"],
                f"{stored['confidence_level_percent']}%", missing_choice,
            ],
        }
    ).to_excel(writer, sheet_name="Model Information", index=False)
output.seek(0)

st.download_button(
    label="⬇️ Download Mediation Results (Excel)",
    data=output.getvalue(),
    file_name="Mediation_Analysis_Results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    width="stretch",
)

with st.expander("ℹ️ Methodological Note"):
    st.write(
        "Indirect effects are products of the standardised path coefficients "
        "of the PLS-SEM model. Their significance is assessed with percentile "
        "bootstrap confidence intervals obtained by re-estimating the complete "
        "model on every bootstrap sample (Preacher & Hayes, 2008; Hair et al., "
        "2022). Higher-order constructs are estimated with the disjoint "
        "two-stage approach."
    )
