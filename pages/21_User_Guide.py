import streamlit as st
import pandas as pd

st.set_page_config(page_title="User Guide", page_icon="📘", layout="wide")

st.title("📘 User Guide")
st.write(
    "How to use the AI Data Analysis Agent for a questionnaire study analysed "
    "with PLS-SEM, page by page, in the order of the sidebar."
)

# ============================================================
# 1. TERMS
# ============================================================

st.header("1. Terms used everywhere in the app")
st.write(
    "The app uses one vocabulary on every page. PLS-SEM textbooks and SmartPLS "
    "use the technical names in the right-hand column; they mean the same thing."
)
st.table(
    pd.DataFrame(
        [
            ["Item", "Indicator", "One questionnaire question, e.g. A1Q1."],
            ["Dimension", "Lower-order construct (LOC)",
             "A sub-scale of a variable, measured by its own items (e.g. Policy Enforcement)."],
            ["Variable", "Construct / latent variable",
             "A concept in your research model (e.g. Environmental Regulation)."],
            ["Higher-order variable", "Higher-order construct (HOC)",
             "A variable measured through two or more dimensions instead of directly by items."],
            ["Single variable", "Lower-order / first-order construct",
             "A variable measured directly by its items (no dimensions)."],
            ["Demographic", "—",
             "Respondent characteristics (gender, age group, job title …). Never part of the PLS-SEM model."],
        ],
        columns=["Term in this app", "PLS-SEM / SmartPLS term", "Meaning"],
    )
)
st.markdown(
    """
    **Example**

    | Item | Variable | Dimension |
    |---|---|---|
    | A1Q1 – A1Q5 | Environmental Regulation | Policy Enforcement |
    | A2Q1 – A2Q4 | Environmental Regulation | Waste Management |
    | B1Q1 – B1Q4 | Green Performance | — (single variable) |

    *Environmental Regulation* is a **higher-order variable** with two
    **dimensions**; *Green Performance* is a **single variable**.
    """
)

# ============================================================
# 2. WORKFLOW
# ============================================================

st.header("2. Workflow: which page, in which order")
st.table(
    pd.DataFrame(
        [
            ["Home", "Upload data, recode reverse-worded items, **Study Variable Setup**", "Always"],
            ["Project Manager", "Save / reopen your project", "Any time"],
            ["Data Quality", "Missing values, duplicates, out-of-range answers, column types", "Always"],
            ["Demographic Profile", "Frequency tables of the respondents (demographics only)", "Always"],
            ["Descriptive Statistics", "Mean, SD, skewness, kurtosis at item, dimension and variable level", "Always"],
            ["Data Visualization", "Charts of single items", "Optional"],
            ["Non Response Bias", "Early vs late respondents on the study variables", "Recommended"],
            ["Normality Test", "Skewness/kurtosis, Shapiro–Wilk, Mardia", "Recommended"],
            ["Reliability Analysis", "Cronbach's alpha per single variable and per dimension", "Always"],
            ["Exploratory Data Analysis", "Correlations and patterns among items", "Optional"],
            ["Content Validity Review", "Expert ratings of item wording (I-CVI, S-CVI)", "Optional"],
            ["Multicollinearity", "Correlations, inner VIF and outer VIF", "Recommended"],
            ["Common Method Bias", "Harman, full-collinearity VIF, marker variable", "Recommended"],
            ["PLS SEM Analysis", "Overview of the model taken from the Study Variable Setup", "Always"],
            ["Measurement Model", "Loadings, CR, rho_A, AVE, HTMT of every single variable and every dimension", "Always"],
            ["Structural Model → PLS SEM Results", "Paths, bootstrapping, R², f², Q² — **only when there is no higher-order variable**", "Single-variable models"],
            ["Higher Order Construct → … → Higher Order PLS SEM Results", "Two-stage analysis — **when at least one variable has dimensions**", "Higher-order models"],
            ["Mediation Analysis", "Indirect effects with bootstrap confidence intervals", "If you have mediators"],
        ],
        columns=["Page", "What it does", "When"],
    )
)

# ============================================================
# 3. HOME PAGE
# ============================================================

st.header("3. Home page")

st.subheader("3.1 Upload the dataset")
st.markdown(
    """
    Upload an Excel (`.xlsx`) or CSV file: **one row per respondent, one column
    per question or demographic**. Column names can be codes (`A1Q1`) or the
    full question text starting with a code (`A1Q1. The government has …`).
    An optional Excel sheet with the columns *Higher_Order_Construct, Dimension,
    Measurement_Type, Indicator* pre-fills the setup.
    """
)

st.subheader("3.2 Reverse-coded items")
st.markdown(
    """
    Negatively worded items must be recoded **before** any analysis. The app
    flags items that correlate negatively with the other items of their
    variable or dimension. Select them, enter the scale minimum and maximum,
    and apply (new value = min + max − old value).
    """
)

st.subheader("3.3 Study Variable Setup (the most important step)")
st.markdown(
    """
    Every analysis page uses this setup, so variables, dimensions and items are
    the same everywhere.

    1. **Number of items** – how many questions your questionnaire has. The app
       warns you if a different number is assigned.
    2. **Demographic columns** – gender, age group, job title, department,
       experience … These are kept out of all item analyses and are shown only
       on the Demographic Profile page.
    3. **Assign items to variables and dimensions**
       - ① *Fill automatically from the item codes*: `A1Q1` → variable **A**,
         dimension **A1** (or choose "Variable + Question" if `A1` is itself a
         variable). A variable whose items share only one dimension code is
         treated as a single variable.
       - ② *Give the variables and dimensions their real names*: type
         *Environmental Regulation* next to **A**, *Policy Enforcement* next to
         **A1**, and click **Apply names**.
       - ③ *Assign several items at once*: select items, type the variable (and
         dimension) name, click **Assign**.
       - ④ *Check each item* in the table (untick **Include** for columns that
         are not questionnaire items).
    4. **Classify the variables** – role (Independent, Dependent, Mediator,
       Moderator, Control) and **measurement**: reflective or formative. For a
       higher-order variable this is the higher-order (HOC) level.
    5. **Dimensions** – shown only for higher-order variables: number of items
       per dimension and whether each **dimension** is reflective or formative.
       The summary shows the type, e.g. *Reflective–Formative (Type II)*.

    Click **💾 Save Study Setup**. With the default tick, the PLS-SEM
    measurement model is created from the setup at the same time. Optionally,
    draft structural paths from the roles (IV → Mediator → DV, IV → DV,
    Control → DV) in the expander below the button.
    """
)
st.info(
    "💡 Changed the setup later? Save it again. The PLS SEM Analysis page shows "
    "whether the PLS-SEM model still matches the setup and can update it with one click."
)

# ============================================================
# 4. DATA PREPARATION AND PRE-ANALYSIS TESTS
# ============================================================

st.header("4. Data preparation and pre-analysis tests")

st.subheader("Data Quality")
st.markdown(
    """
    Missing values, duplicate rows, empty and constant columns, and answers
    outside the Likert range. The **Column type** column shows whether each
    column is an *Item of <variable → dimension>*, a *Demographic* or *Other*.
    """
)

st.subheader("Demographic Profile")
st.markdown(
    """
    Frequency, percent, valid percent and cumulative percent for every
    demographic column, plus a combined respondent-profile table for your
    thesis. Numeric ages can be grouped into ranges. Questionnaire items never
    appear here.
    """
)

st.subheader("Descriptive Statistics")
st.markdown(
    """
    Three levels: **items**, **dimensions** (mean of their items) and
    **variables** (mean of their items, or of their dimension scores for a
    higher-order variable). Mean, SD, median, skewness, kurtosis and a
    low/moderate/high level. The *Other columns* tab lists columns that are
    neither items nor demographics.
    """
)

st.subheader("Non Response Bias")
st.markdown(
    """
    Compares **early and late respondents** on the study variables (or items)
    with Welch's t-test, Mann–Whitney U, Levene's test and Cohen's d
    (Armstrong & Overton, 1977). Groups come from the response order, a
    date column, or a wave column. **Demographics are not compared** – they
    describe the sample and are reported on the Demographic Profile page.
    No significant differences → non-response bias is unlikely.
    """
)

st.subheader("Normality Test")
st.markdown(
    """
    Skewness and kurtosis (|value| ≤ 1 Hair et al.; ≤ 2; or Kline's ≤ 3 / ≤ 10),
    Shapiro–Wilk, D'Agostino and Mardia's multivariate test. PLS-SEM does not
    require normality; report this to justify using PLS-SEM.
    """
)

st.subheader("Reliability Analysis")
st.markdown(
    """
    Cronbach's alpha for every single variable and every dimension of a
    higher-order variable (reflective blocks only). Alpha ≥ 0.70 is acceptable;
    alpha is not meaningful for formative blocks.
    """
)

st.subheader("Multicollinearity")
st.markdown(
    """
    Correlations between variables, **inner VIF** among the predictors of each
    dependent variable and **outer VIF** among the items of each variable or
    dimension. VIF < 3 ideal, < 5 acceptable (Hair et al., 2022). Outer VIF is
    essential for formative blocks.
    """
)

st.subheader("Common Method Bias")
st.markdown(
    """
    Harman's single-factor test (< 50 %), Kock's full-collinearity VIF (≤ 3.3)
    and, optionally, a marker variable (Lindell & Whitney, 2001). Report the
    suggested text and describe procedural remedies.
    """
)

# ============================================================
# 5. PLS-SEM
# ============================================================

st.header("5. PLS-SEM analysis")

st.subheader("5.1 Which track do I use?")
st.table(
    pd.DataFrame(
        [
            ["Only single variables", "Measurement Model → Structural Model → PLS SEM Results"],
            ["At least one higher-order variable",
             "Measurement Model (stage 1) → Higher Order Construct → Higher Order Measurement Model → "
             "Higher Order Structural Model → Higher Order PLS SEM Results"],
        ],
        columns=["Your model has …", "Use these pages"],
    )
)
st.markdown(
    """
    In a higher-order model the dimensions are **not separate variables**, so
    the single-level Structural Model and PLS SEM Results pages redirect you to
    the Higher-Order pages. The Higher-Order pages include your single
    variables as well.
    """
)

st.subheader("5.2 PLS SEM Analysis (model overview)")
st.markdown(
    """
    Shows every variable, its role, structure, dimensions, reflective/formative
    settings and items, exactly as in the Study Variable Setup, and checks that
    the PLS-SEM model matches the setup. To change anything, edit the setup on
    the Home page.
    """
)

st.subheader("5.3 Measurement Model (stage 1)")
st.markdown(
    """
    Evaluates every **single variable** and every **dimension** with its items.
    Tables show a *Variable* column and, for dimensions, a *Dimension* column.

    | Criterion | Threshold |
    |---|---|
    | Outer loading | ≥ 0.708 (0.40–0.708: consider removal only if it improves CR/AVE) |
    | Cronbach's alpha, rho_A, composite reliability | 0.70 – 0.95 |
    | AVE (convergent validity) | ≥ 0.50 |
    | HTMT (discriminant validity) | < 0.85 (similar concepts < 0.90) |
    | Formative blocks | outer VIF < 3–5, significant outer weights |
    """
)

st.subheader("5.4 Higher-order variables (two-stage approach)")
st.markdown(
    """
    *Stage 1*: each dimension's score is estimated from its items.
    *Stage 2*: the dimension scores become the items of the higher-order
    variable, which is then related to the other variables.

    - **Higher Order Construct** – shows the higher-order variables and their
      dimensions from the setup and lets you confirm the HOC type.
    - **Higher Order Measurement Model** – reliability and validity of the
      dimensions and of the higher-order variable.
    - **Higher Order Structural Model** – hypotheses (paths) between variables.
    - **Higher Order PLS SEM Results** – path coefficients with bootstrapping.
    """
)

st.subheader("5.5 Structural model and results")
st.markdown(
    """
    | Result | Rule |
    |---|---|
    | Path coefficient (β) | significant if p < 0.05 (bootstrap, ≥ 5,000 samples for the final report) |
    | R² | 0.75 substantial, 0.50 moderate, 0.25 weak |
    | f² | 0.02 small, 0.15 medium, 0.35 large |
    | Q² | > 0 predictive relevance (0.02 / 0.15 / 0.35). Computed by cross-validation, not identical to SmartPLS blindfolding |
    | Inner VIF | < 3–5 |
    """
)

st.subheader("5.6 Mediation Analysis")
st.markdown(
    """
    Indirect effects (X → M → Y) with bootstrap confidence intervals, either
    from the full saved structural model or for one mediator. A confidence
    interval that excludes zero indicates mediation; with a significant direct
    effect it is **partial** (complementary or competitive), otherwise **full**
    (indirect-only) mediation (Zhao et al., 2010; Hair et al., 2022).
    Moderation (interaction) effects are not estimated in this version.
    """
)

# ============================================================
# 6. PROJECTS AND EXPORTS
# ============================================================

st.header("6. Saving projects and exporting results")
st.markdown(
    """
    - **Project Manager** saves the dataset, Study Variable Setup, PLS-SEM
      model, decisions and results in one project file and reopens it later.
    - Most pages have an **📥 Download (Excel)** button for thesis tables.
    - Keep a copy of your original data file.
    """
)
st.warning(
    "🔐 Project files are saved as JSON and Parquet tables, which cannot run code "
    "when opened. Projects from older versions used a Python format that can; open "
    "them only if you trust the file, then save them again to convert them."
)

# ============================================================
# 7. FAQ
# ============================================================

st.header("7. Frequently asked questions")
faq = {
    "Why does a demographic column appear among my items?":
        "It was not marked as demographic in Step 2 of the Study Variable Setup (or Include "
        "is ticked for it in Step 3). Fix it there and click Save Study Setup.",
    "Why does the Measurement Model list dimensions?":
        "In PLS-SEM, stage 1 of a higher-order model evaluates each dimension with its items. "
        "The Variable column shows the higher-order variable each dimension belongs to.",
    "Why do the Structural Model and PLS SEM Results pages send me elsewhere?":
        "Your model has a higher-order variable. Its structural model is estimated on the "
        "Higher Order Structural Model and Higher Order PLS SEM Results pages.",
    "I changed variable names after building the model.":
        "Save the Study Variable Setup again, or use the update button on the PLS SEM "
        "Analysis page. Re-run the bootstrap afterwards.",
    "Are my results identical to SmartPLS?":
        "The PLS algorithm (path weighting scheme), bootstrapping and the quality criteria "
        "follow Hair et al. (2022). Bootstrap p-values vary slightly between runs and "
        "programs, and Q² is computed by cross-validation.",
}
for question, answer in faq.items():
    with st.expander(question):
        st.write(answer)

st.success(
    "📌 The app supports your analysis; you remain responsible for the theory: "
    "which variables and dimensions exist, reflective vs formative measurement, "
    "and the hypotheses."
)
