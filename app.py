import streamlit as st
import pandas as pd
import hashlib
from io import BytesIO

from utils.pls_core import (
    apply_reverse_coding,
    detect_likert_columns,
    suggest_reverse_items,
)


# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AI Data Analysis Agent",
    page_icon="🏠",
    layout="wide"
)


# ==========================================
# TITLE
# ==========================================
st.title("🤖 AI Data Analysis Agent")

st.markdown("""
Welcome to the **AI Data Analysis Agent**.

Upload an Excel (.xlsx) or CSV (.csv) file to analyse your data.
""")



# ==========================================
# REVERSE-CODED ITEMS
# ==========================================
def model_item_groups():
    """Indicator groups from saved constructs and HOC dimensions."""
    groups = {}
    constructs = st.session_state.get("pls_constructs") or {}
    for name, info in constructs.items():
        if isinstance(info, dict) and info.get("items"):
            groups[name] = list(info["items"])
    hoc_models = st.session_state.get("pls_higher_order_models") or {}
    if isinstance(hoc_models, dict):
        for model in hoc_models.values():
            if not isinstance(model, dict):
                continue
            for dim, info in (model.get("dimensions") or {}).items():
                if isinstance(info, dict) and info.get("items"):
                    groups.setdefault(dim, list(info["items"]))
    structure = st.session_state.get("pls_structure")
    if isinstance(structure, pd.DataFrame) and {"Dimension", "Indicator"} <= set(structure.columns):
        for dim, rows in structure.dropna(subset=["Dimension", "Indicator"]).groupby("Dimension"):
            groups.setdefault(str(dim), [str(i).strip() for i in rows["Indicator"]])
    return groups


def reverse_coding_section():
    raw = st.session_state.get("df_raw")
    if raw is None:
        raw = st.session_state["df"]
        st.session_state["df_raw"] = raw.copy()

    st.header("🔁 Reverse-Coded Items")
    st.write(
        "Negatively worded questionnaire items must be recoded before "
        "reliability and PLS-SEM analysis (e.g. on a 1–5 scale: 1↔5, 2↔4). "
        "The recoded data are used by every analysis page; the original "
        "upload is kept unchanged."
    )

    likert_columns = detect_likert_columns(raw)
    suggestions = []
    for group, items in model_item_groups().items():
        valid = [i for i in items if i in raw.columns]
        for item in suggest_reverse_items(raw[valid]) if len(valid) >= 3 else []:
            suggestions.append(f"{item} ({group})")
    if suggestions:
        st.warning(
            "⚠️ These items correlate negatively with the other items of "
            "their construct and are probably reverse-worded: "
            + ", ".join(suggestions)
        )

    numeric_values = raw[likert_columns].apply(pd.to_numeric, errors="coerce") if likert_columns else None
    default_min = int(numeric_values.min().min()) if numeric_values is not None and numeric_values.notna().any().any() else 1
    default_max = int(numeric_values.max().max()) if numeric_values is not None and numeric_values.notna().any().any() else 5

    current = [i for i in st.session_state.get("reverse_coded_items", []) if i in raw.columns]
    current_scale = st.session_state.get("reverse_scale", (default_min, default_max))

    with st.form("reverse_coding_form"):
        selected = st.multiselect(
            "Items to reverse-code",
            options=likert_columns,
            default=[i for i in current if i in likert_columns],
        )
        scale_col1, scale_col2 = st.columns(2)
        with scale_col1:
            scale_min = st.number_input("Scale minimum", value=int(current_scale[0]), step=1)
        with scale_col2:
            scale_max = st.number_input("Scale maximum", value=int(current_scale[1]), step=1)
        submitted = st.form_submit_button("Apply reverse coding")

    if submitted:
        if scale_max <= scale_min:
            st.error("❌ The scale maximum must be greater than the minimum.")
        else:
            st.session_state["df"] = apply_reverse_coding(raw, selected, scale_min, scale_max)
            st.session_state["reverse_coded_items"] = list(selected)
            st.session_state["reverse_scale"] = (int(scale_min), int(scale_max))
            for key in ("pls_bootstrap_results", "higher_order_bootstrap_results", "mediation_results"):
                st.session_state.pop(key, None)
            st.rerun()

    if current:
        st.success(
            f"✅ Reverse-coded ({current_scale[0]}–{current_scale[1]} scale): "
            + ", ".join(current)
        )
    else:
        st.caption("No items are reverse-coded at present.")


# ==========================================
# FILE UPLOAD
# ==========================================
uploaded_file = st.file_uploader(
    "📂 Upload Excel or CSV",
    type=["csv", "xlsx"],
    key="main_dataset_uploader"
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_signature = hashlib.sha256(file_bytes).hexdigest()
    previous_signature = st.session_state.get("dataset_signature")

    # Only parse/reset when a genuinely different file is uploaded.
    # This prevents ordinary reruns from repeatedly clearing the
    # detected workbook structure.
    if file_signature != previous_signature:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                df = pd.read_csv(BytesIO(file_bytes))
                sheet_names = []
                questionnaire_sheet = None
                structure_sheet = None
                st.session_state.pop("pls_structure", None)
                st.session_state["excel_sheet_names"] = []
                st.session_state["excel_structure_detected"] = False
            else:
                excel_file = pd.ExcelFile(BytesIO(file_bytes))
                sheet_names = excel_file.sheet_names

                preferred_questionnaire_names = [
                    "Questionnaire_Data", "Questionnaire Data",
                    "Data", "Dataset", "Survey_Data", "Survey Data"
                ]
                questionnaire_sheet = next(
                    (name for name in preferred_questionnaire_names
                     if name in sheet_names),
                    sheet_names[0] if sheet_names else None
                )
                if questionnaire_sheet is None:
                    st.error("The uploaded Excel workbook contains no worksheets.")
                    st.stop()

                df = pd.read_excel(
                    BytesIO(file_bytes),
                    sheet_name=questionnaire_sheet
                )

                preferred_structure_names = [
                    "PLS_SEM_Structure", "PLS-SEM_Structure",
                    "PLS SEM Structure", "PLS-SEM Structure",
                    "SEM_Structure", "SEM Structure",
                    "Model_Structure", "Model Structure"
                ]
                structure_sheet = next(
                    (name for name in preferred_structure_names
                     if name in sheet_names),
                    None
                )

                if structure_sheet is not None:
                    structure_df = pd.read_excel(
                        BytesIO(file_bytes),
                        sheet_name=structure_sheet
                    ).dropna(how="all").dropna(axis=1, how="all")

                    # Standardise common spreadsheet header variants so
                    # all analysis pages receive the same schema.
                    structure_aliases = {
                        "higherorderconstruct": "Higher_Order_Construct",
                        "higherorderconstructname": "Higher_Order_Construct",
                        "higherorder": "Higher_Order_Construct",
                        "hoc": "Higher_Order_Construct",
                        "construct": "Higher_Order_Construct",
                        "dimension": "Dimension",
                        "dimensionname": "Dimension",
                        "measurementtype": "Measurement_Type",
                        "measurement": "Measurement_Type",
                        "type": "Measurement_Type",
                        "indicator": "Indicator",
                        "item": "Indicator",
                        "questionnaireitem": "Indicator",
                    }
                    structure_rename = {}
                    for column in structure_df.columns:
                        normalised = "".join(
                            char.lower() for char in str(column).strip()
                            if char.isalnum()
                        )
                        if normalised in structure_aliases:
                            structure_rename[column] = structure_aliases[normalised]
                    structure_df = structure_df.rename(columns=structure_rename)

                    st.session_state["pls_structure"] = structure_df
                    st.session_state["excel_structure_detected"] = True
                else:
                    st.session_state.pop("pls_structure", None)
                    st.session_state["excel_structure_detected"] = False

                st.session_state["excel_sheet_names"] = sheet_names

            # A different dataset invalidates models/results linked to
            # the previous dataset. Clear them to avoid analysing stale items.
            dataset_dependent_keys = [
                "pls_constructs", "pls_structural_paths",
                "pls_higher_order_model", "pls_higher_order_models",
                "pls_higher_order_structural_model",
                "pls_higher_order_structural_paths",
                "measurement_model_decisions",
                "higher_order_measurement_decisions",
                "content_validity_results", "content_validity_decisions",
                "data_quality_results", "reliability_results",
                "eda_results", "mediation_results",
                "pls_bootstrap_results", "higher_order_bootstrap_results",
                "structural_paths", "hypothesis_counter",
                "higher_order_measurement_decision",
                "higher_order_measurement_notes",
                "pls_higher_order_score",
                "reverse_coded_items", "reverse_scale",
            ]
            for key in dataset_dependent_keys:
                st.session_state.pop(key, None)

            st.session_state["df"] = df
            st.session_state["df_raw"] = df.copy()
            st.session_state["dataset_signature"] = file_signature
            st.session_state["dataset_file_name"] = uploaded_file.name
            st.session_state["dataset_questionnaire_sheet"] = questionnaire_sheet
            st.session_state["dataset_structure_sheet"] = structure_sheet

        except Exception as exc:
            st.error(f"Could not read the uploaded dataset: {exc}")
            st.stop()

    # Always read the active dataset from session state.
    df = st.session_state["df"]
    st.success(
        f"✅ Dataset active: **{st.session_state.get('dataset_file_name', uploaded_file.name)}**. "
        "You can move between analysis pages without uploading it again."
    )

    if uploaded_file.name.lower().endswith(".xlsx"):
        st.header("📚 Excel Workbook Information")
        st.write("**Available Sheets:**")
        st.write(st.session_state.get("excel_sheet_names", []))
        st.write(
            "**Questionnaire Data Sheet:** "
            f"{st.session_state.get('dataset_questionnaire_sheet')}"
        )
        structure_sheet = st.session_state.get("dataset_structure_sheet")
        if structure_sheet:
            st.success(f"✅ PLS-SEM Structure Sheet: {structure_sheet}")
        else:
            st.info(
                "No dedicated PLS-SEM structure sheet was found. "
                "You can define and save your model in the PLS-SEM pages."
            )

    if "pls_structure" in st.session_state:
        st.header("🏗️ Detected PLS-SEM Structure")
        st.dataframe(
            st.session_state["pls_structure"],
            width="stretch",
            hide_index=True
        )

    st.header("👀 Dataset Preview")
    st.dataframe(df, width="stretch")

    st.header("📊 Dataset Information")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])

    st.write("### Column Names")
    st.write(list(df.columns))

    reverse_coding_section()

elif "df" in st.session_state:
    # Keep the already loaded dataset visible after navigation/reruns.
    df = st.session_state["df"]
    st.success(
        f"✅ Existing dataset is still active: "
        f"**{st.session_state.get('dataset_file_name', 'Uploaded dataset')}** "
        f"({df.shape[0]} respondents, {df.shape[1]} variables)."
    )
    st.info(
        "You do not need to upload the same file again when moving between "
        "analysis pages. Upload a different file only to start a new analysis."
    )
    with st.expander("👀 View active dataset"):
        st.dataframe(df.head(20), width="stretch")
    reverse_coding_section()
else:
    st.info(
        "Upload your Excel or CSV dataset once. The dataset will remain "
        "available to the other analysis pages during this active app session."
    )
