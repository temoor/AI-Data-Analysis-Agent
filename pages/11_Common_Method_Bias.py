import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from io import BytesIO

from utils.study import get_study_model, numeric
from utils.diagnostics import (
    harman_single_factor,
    full_collinearity_vif,
    pls_variable_scores,
    marker_adjusted,
)
from utils.ui_helpers import round_frame

st.set_page_config(page_title="Common Method Bias", page_icon="🧪", layout="wide")

st.title("🧪 Common Method Bias (CMB)")
st.write(
    "When all variables come from the same questionnaire and respondents, "
    "shared method variance can inflate relationships (Podsakoff et al., 2003). "
    "Three standard statistical checks are provided."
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

items = [i for info in variables.values() for i in info["items"]]
exports = {}
verdicts = []

# ============================================================
# 1. HARMAN
# ============================================================

st.subheader("1️⃣ Harman's single-factor test")
harman = harman_single_factor(numeric(df, items))
if not harman:
    st.info("Harman's test needs at least three items and more responses than items.")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Variance explained by one factor (PAF)", f"{harman['Single factor PAF (%)']:.1f}%")
    c2.metric("First unrotated component (PCA)", f"{harman['PCA first component (%)']:.1f}%")
    c3.metric("Factors with eigenvalue > 1", harman["Factors with eigenvalue > 1"])
    share = max(harman["Single factor PAF (%)"], harman["PCA first component (%)"])
    if share < 50:
        st.success(
            f"✅ A single factor explains {share:.1f}% (< 50%) of the variance of the "
            f"{harman['items']} items: no single factor dominates, so CMB is not indicated."
        )
        verdicts.append(True)
    else:
        st.error(
            f"🔴 A single factor explains {share:.1f}% (≥ 50%) of the variance: "
            "common method bias may be present."
        )
        verdicts.append(False)
    eig = harman["eigenvalues"][: min(15, len(harman["eigenvalues"]))]
    fig = go.Figure(go.Scatter(x=list(range(1, len(eig) + 1)), y=eig, mode="lines+markers"))
    fig.add_hline(y=1, line_dash="dash", line_color="#c53030")
    fig.update_layout(title="Scree plot (unrotated)", xaxis_title="Factor", yaxis_title="Eigenvalue",
                      height=330, margin=dict(l=30, r=20, t=50, b=30))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Unrotated, single factor extracted from all measurement items; threshold 50% "
        "(Podsakoff et al., 2003). Harman's test is a weak test on its own; report it "
        "together with the full collinearity test."
    )
    exports["Harman"] = pd.DataFrame(
        [
            {"Statistic": "Items", "Value": harman["items"]},
            {"Statistic": "N (complete responses)", "Value": harman["n"]},
            {"Statistic": "Single factor PAF (%)", "Value": harman["Single factor PAF (%)"]},
            {"Statistic": "PCA first component (%)", "Value": harman["PCA first component (%)"]},
            {"Statistic": "Factors with eigenvalue > 1", "Value": harman["Factors with eigenvalue > 1"]},
        ]
    )

# ============================================================
# 2. FULL COLLINEARITY
# ============================================================

st.subheader("2️⃣ Full collinearity assessment (Kock, 2015)")
try:
    scores = pls_variable_scores(df, variables)
    fc = full_collinearity_vif(scores)
    fc["Assessment"] = fc["VIF"].apply(
        lambda v: "✅ ≤ 3.3 (no CMB)" if v <= 3.3 else "⚠️ > 3.3 (possible CMB / collinearity)"
    )
    fc = fc.rename(columns={"Name": "Variable"})
    st.dataframe(round_frame(fc, 3), width="stretch", hide_index=True)
    if (fc["VIF"] <= 3.3).all():
        st.success("✅ All full-collinearity VIFs are ≤ 3.3: the model is free of common method bias (Kock, 2015).")
        verdicts.append(True)
    else:
        st.warning("⚠️ At least one VIF exceeds 3.3, which may indicate common method bias.")
        verdicts.append(False)
    st.caption("Each variable's PLS score is regressed on all other variables' scores.")
    exports["Full collinearity VIF"] = fc
except ValueError as error:
    st.error(f"❌ Full collinearity test could not be computed: {error}")
    scores = None

# ============================================================
# 3. MARKER VARIABLE
# ============================================================

st.subheader("3️⃣ Marker variable technique (optional)")
st.write(
    "If your questionnaire contains a **marker variable** – an item that is "
    "theoretically unrelated to the study variables – its correlation with the "
    "variables estimates the method variance (Lindell & Whitney, 2001)."
)
candidates = [c for c in df.columns if c not in items and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.8]
marker = st.selectbox("Marker variable", ["(none)"] + candidates)
if marker != "(none)" and scores is not None:
    marker_values = pd.to_numeric(df[marker], errors="coerce").loc[scores.index]
    with_marker = scores.corrwith(marker_values)
    r_m = float(with_marker.abs().min())
    st.write(
        f"Correlation of **{marker}** with the variables: "
        + ", ".join(f"{k} r = {v:.3f}" for k, v in with_marker.items())
        + f". Smallest absolute correlation r_M = **{r_m:.3f}** is used as the CMV estimate."
    )
    corr = scores.corr()
    pairs = pd.Series(
        {f"{a} – {b}": corr.loc[a, b] for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]}
    )
    adjusted = marker_adjusted(pairs, r_m, int(scores.notna().all(axis=1).sum()))
    st.dataframe(round_frame(adjusted, 3), width="stretch", hide_index=True)
    lost = adjusted[(adjusted["p (adjusted)"] >= 0.05) & (adjusted["Original r"].abs() > 0.15)]
    if lost.empty:
        st.success("✅ Correlations remain significant after removing the marker-based method variance.")
        verdicts.append(True)
    else:
        st.warning("⚠️ Some correlations become non-significant after the CMV adjustment: " + ", ".join(lost["Pair"]))
        verdicts.append(False)
    exports["Marker variable"] = adjusted

# ============================================================
# SUMMARY
# ============================================================

st.subheader("📌 Summary")
if verdicts and all(verdicts):
    st.success(
        "✅ None of the procedures indicates common method bias. Suggested report text: "
        "*“Common method bias was assessed with Harman's single-factor test and the full "
        "collinearity approach. A single factor explained less than 50% of the variance "
        "and all full-collinearity VIFs were below 3.3, indicating that common method bias "
        "is not a concern (Podsakoff et al., 2003; Kock, 2015).”*"
    )
elif verdicts:
    st.warning("⚠️ At least one procedure indicates possible common method bias. Discuss it as a limitation.")

st.info(
    "💡 Procedural remedies (anonymity, separating predictor and outcome items, "
    "varied scale formats) should also be described in the methodology chapter."
)

if exports:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet, table in exports.items():
            table.to_excel(writer, sheet_name=sheet[:31], index=False)
    st.download_button(
        "📥 Download common method bias results (Excel)",
        data=output.getvalue(),
        file_name="Common_Method_Bias.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

