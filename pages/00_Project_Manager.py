import streamlit as st
import pandas as pd
import json
import pickle
import zipfile
import io
from datetime import datetime

import numpy as np


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Project Manager",
    page_icon="📁",
    layout="wide"
)

st.title("📁 Project Manager")
st.write("Your dataset and analysis settings remain available while this browser session is active. Saving a project file is an optional backup for a later session or another device.")


# ---------------------------------------------------------
# SESSION STATE KEYS TO SAVE
# ---------------------------------------------------------
SESSION_KEYS = [
    "pls_constructs",
    "dataset_file_name",
    "dataset_questionnaire_sheet",
    "dataset_structure_sheet",
    "dataset_signature",
    "excel_sheet_names",
    "pls_structural_paths",
    "pls_higher_order_model",
    "pls_higher_order_models",
    "pls_higher_order_structural_model",
    "pls_higher_order_structural_paths",
    "measurement_model_decisions",
    "higher_order_measurement_decisions",
    "content_validity_results",
    "content_validity_decisions",
    "data_quality_results",
    "reliability_results",
    "eda_results",
    "mediation_results",
    "structural_paths",
    "hypothesis_counter",
    "higher_order_measurement_decision",
    "higher_order_measurement_notes",
    "expert_reviews",
    "expert_reports",
    "reverse_coded_items",
    "reverse_scale",
    "study_setup",
]

# Results that are recalculated quickly and are not stored in projects.
NOT_SAVED_KEYS = {
    "mediation_results",
}


# ---------------------------------------------------------
# CREATE PROJECT PACKAGE
# ---------------------------------------------------------
FORMAT_VERSION = 2


def _to_jsonable(value, tables, prefix):
    """Convert session values into JSON + Parquet tables (no code execution on load)."""
    if isinstance(value, pd.DataFrame):
        name = f"tables/{prefix}_{len(tables)}.parquet"
        frame = value.copy()
        frame.columns = [str(c) for c in frame.columns]
        tables[name] = frame
        return {"__dataframe__": name}
    if isinstance(value, pd.Series):
        name = f"tables/{prefix}_{len(tables)}.parquet"
        tables[name] = value.to_frame(name=str(value.name) if value.name is not None else "value")
        return {"__series__": name}
    if isinstance(value, dict):
        return {
            "__dict__": [
                [_to_jsonable(k, tables, prefix), _to_jsonable(v, tables, prefix)]
                for k, v in value.items()
            ]
        }
    if isinstance(value, tuple):
        return {"__tuple__": [_to_jsonable(v, tables, prefix) for v in value]}
    if isinstance(value, (list, set)):
        return [_to_jsonable(v, tables, prefix) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(type(value).__name__)


def _from_jsonable(value, archive):
    if isinstance(value, list):
        return [_from_jsonable(v, archive) for v in value]
    if isinstance(value, dict):
        if "__dataframe__" in value:
            return pd.read_parquet(io.BytesIO(archive.read(value["__dataframe__"])))
        if "__series__" in value:
            frame = pd.read_parquet(io.BytesIO(archive.read(value["__series__"])))
            return frame.iloc[:, 0]
        if "__tuple__" in value:
            return tuple(_from_jsonable(v, archive) for v in value["__tuple__"])
        if "__dict__" in value:
            result = {}
            for k, v in value["__dict__"]:
                key = _from_jsonable(k, archive)
                if isinstance(key, list):
                    key = tuple(key)
                result[key] = _from_jsonable(v, archive)
            return result
        return {k: _from_jsonable(v, archive) for k, v in value.items()}
    return value


def create_project_package(project_name):
    """Create a downloadable .aida project package (JSON + Parquet)."""

    keys = ["df", "df_raw", "pls_structure", "excel_structure_detected"]
    keys += [k for k in SESSION_KEYS if k not in NOT_SAVED_KEYS]
    keys = list(dict.fromkeys(keys))

    tables = {}
    project_data = {}
    skipped = []
    for index, key in enumerate(keys):
        if key not in st.session_state:
            continue
        try:
            project_data[key] = _to_jsonable(st.session_state[key], tables, f"k{index}")
        except (TypeError, ValueError):
            skipped.append(key)

    metadata = {
        "project_name": project_name,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "application": "AI Data Analysis Agent",
        "project_format": "AIDA Project",
        "format_version": FORMAT_VERSION,
        "skipped_keys": skipped,
    }

    package_buffer = io.BytesIO()
    with zipfile.ZipFile(package_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as project_zip:
        project_zip.writestr(
            "project.json",
            json.dumps({"metadata": metadata, "project_data": project_data}, ensure_ascii=False),
        )
        for name, frame in tables.items():
            buffer = io.BytesIO()
            frame.to_parquet(buffer, index=True)
            project_zip.writestr(name, buffer.getvalue())
        project_zip.writestr(
            "project_info.txt",
            (
                f"Project Name: {project_name}\n"
                f"Created: {metadata['created_at']}\n"
                f"Application: AI Data Analysis Agent\n"
                f"Format: AIDA Project v{FORMAT_VERSION} (JSON + Parquet)\n"
            ),
        )

    package_buffer.seek(0)
    return package_buffer.getvalue()


# ---------------------------------------------------------
# OPEN PROJECT PACKAGE
# ---------------------------------------------------------

def open_project_package(uploaded_file, allow_legacy=False):
    """Open and restore an AIDA project."""

    uploaded_bytes = uploaded_file.getvalue()

    with zipfile.ZipFile(io.BytesIO(uploaded_bytes), "r") as project_zip:
        names = project_zip.namelist()
        if "project.json" in names:
            project = json.loads(project_zip.read("project.json").decode("utf-8"))
            metadata = project.get("metadata", {})
            project_data = {
                key: _from_jsonable(value, project_zip)
                for key, value in project.get("project_data", {}).items()
            }
        elif "project.pkl" in names:
            if not allow_legacy:
                raise PermissionError(
                    "This project was saved by an older version in a format that "
                    "can execute code when opened. Tick 'I created this project file "
                    "myself and trust it' to open it, then save it again to convert "
                    "it to the new safe format."
                )
            project = pickle.loads(project_zip.read("project.pkl"))
            metadata = project.get("metadata", {})
            project_data = project.get("project_data", {})
        else:
            raise ValueError("This file is not a valid AIDA project.")

    keys_to_clear = ["df", "df_raw", "pls_structure", "excel_structure_detected"] + SESSION_KEYS
    keys_to_clear += ["pls_bootstrap_results", "higher_order_bootstrap_results"]
    keys_to_clear += ["_setup_base", "_setup_base_signature", "_setup_roles", "_setup_demo_default", "_setup_dims"]
    for key in keys_to_clear:
        st.session_state.pop(key, None)

    for key, value in project_data.items():
        st.session_state[key] = value

    if "df" in st.session_state and "df_raw" not in st.session_state:
        st.session_state["df_raw"] = st.session_state["df"].copy()

    return metadata


# ---------------------------------------------------------
# CURRENT PROJECT STATUS
# ---------------------------------------------------------
st.header("📊 Current Project")

if "df" in st.session_state:

    df = st.session_state["df"]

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
        if "pls_constructs" in st.session_state:
            st.metric(
                "Simple Constructs",
                len(st.session_state["pls_constructs"])
            )
        else:
            st.metric(
                "Simple Constructs",
                0
            )

    with col4:
        if "pls_higher_order_models" in st.session_state:
            st.metric(
                "Higher-Order Constructs",
                len(st.session_state["pls_higher_order_models"])
            )
        elif "pls_higher_order_model" in st.session_state:
            st.metric(
                "Higher-Order Constructs",
                1
            )
        else:
            st.metric(
                "Higher-Order Constructs",
                0
            )

else:

    st.info(
        "No dataset is currently loaded. "
        "Please upload your dataset from the Home page first."
    )


# ---------------------------------------------------------
# SAVE PROJECT
# ---------------------------------------------------------
st.divider()

st.header("💾 Optional Project Backup")
st.caption("You do NOT need to download a project file to move between analysis pages. Use this only if you want a backup that can be reopened in a future session.")

project_name = st.text_input(
    "Project Name",
    value="My_AI_Data_Analysis_Project",
    help="Enter a name for your research project."
)

if st.button(
    "💾 Create Optional Project Backup",
    type="primary",
    width="stretch"
):

    if "df" not in st.session_state:

        st.warning(
            "Please upload a dataset before saving the project."
        )

    else:

        try:

            project_bytes = create_project_package(
                project_name
            )

            safe_name = (
                project_name
                .strip()
                .replace(" ", "_")
                .replace("/", "_")
                .replace("\\", "_")
            )

            if not safe_name:
                safe_name = "AI_Data_Analysis_Project"

            file_name = safe_name + ".aida"

            st.success(
                "Project package created successfully."
            )

            st.download_button(
                label="⬇️ Download Project File",
                data=project_bytes,
                file_name=file_name,
                mime="application/octet-stream",
                width="stretch"
            )

        except Exception as e:

            st.error(
                f"Could not create the project file: {e}"
            )


# ---------------------------------------------------------
# OPEN PROJECT
# ---------------------------------------------------------
st.divider()

st.header("📂 Open Project")

st.write(
    "Only use this uploader when you want to restore a project backup created earlier. It is not required when your dataset is already active in this session."
)

uploaded_project = st.file_uploader(
    "Choose AIDA Project File",
    type=["aida"],
    key="aida_project_uploader"
)

if uploaded_project is not None:

    allow_legacy = st.checkbox(
        "I created this project file myself and trust it "
        "(only needed for projects saved by older versions of this app)",
        key="allow_legacy_project",
    )

    if st.button(
        "📂 Open Project",
        type="primary",
        width="stretch"
    ):

        try:

            metadata = open_project_package(
                uploaded_project,
                allow_legacy=allow_legacy,
            )

            st.success(
                "Project opened successfully!"
            )

            project_name_loaded = metadata.get(
                "project_name",
                "Unknown Project"
            )

            created_at = metadata.get(
                "created_at",
                "Unknown"
            )

            st.info(
                f"**Project:** {project_name_loaded}\n\n"
                f"**Created:** {created_at}"
            )

            st.rerun()

        except Exception as e:

            st.error(
                f"Could not open this project file: {e}"
            )


# ---------------------------------------------------------
# SAVED PROJECT INFORMATION
# ---------------------------------------------------------
st.divider()

st.header("📋 Project Information")

if "df" in st.session_state:

    df = st.session_state["df"]

    information = {
        "Dataset Loaded": "Yes",
        "Respondents": df.shape[0],
        "Variables": df.shape[1],
        "Simple PLS-SEM Model": (
            "Yes"
            if "pls_constructs" in st.session_state
            else "No"
        ),
        "Simple Structural Model": (
            "Yes"
            if "pls_structural_paths" in st.session_state
            else "No"
        ),
        "Higher-Order Model": (
            "Yes"
            if (
                "pls_higher_order_models" in st.session_state
                or "pls_higher_order_model" in st.session_state
            )
            else "No"
        ),
        "Higher-Order Structural Model": (
            "Yes"
            if "pls_higher_order_structural_paths"
            in st.session_state
            else "No"
        ),
        "Mediation Analysis": (
            "Yes"
            if "mediation_results" in st.session_state
            else "No"
        ),
    }

    info_df = pd.DataFrame(
        list(information.items()),
        columns=["Project Component", "Status"]
    )

    st.dataframe(
        info_df,
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "Project information will appear here after a dataset is loaded."
    )


# ---------------------------------------------------------
# PRIVACY / SECURITY NOTE
# ---------------------------------------------------------
st.divider()

st.caption(
    "🔐 Project files are created locally in your browser through "
    "the Streamlit download process. Only open AIDA project files "
    "that you trust."
)
