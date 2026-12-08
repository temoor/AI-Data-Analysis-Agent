import streamlit as st
import pandas as pd
import hashlib
from io import BytesIO

from utils.pls_core import (
    apply_reverse_coding,
    detect_likert_columns,
    suggest_reverse_items,
    find_cycle,
)
from utils.study import (
    ROLE_OPTIONS,
    MEASUREMENT_OPTIONS,
    guess_demographics,
    guess_items,
    default_item_map,
    default_variable_table,
    default_dimension_table,
    hoc_type_label,
    build_variables,
    draft_paths_from_roles,
    role_short,
    CODE_PATTERNS,
    item_code,
    split_code,
    drop_single_dimensions,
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
# STUDY VARIABLE SETUP
# ==========================================
def refresh_saved_hoc_structural_model(hoc_models):
    """Keep saved higher-order paths but update their measurement part."""
    saved = st.session_state.get("pls_higher_order_structural_model")
    if isinstance(saved, dict) and hoc_models:
        saved = dict(saved)
        saved["higher_order_models"] = hoc_models
        st.session_state["pls_higher_order_structural_model"] = saved


def push_setup_to_pls_model(variables, add_paths, keep_paths=False):
    """Write the study setup into the PLS-SEM model keys used by the analysis pages."""
    constructs, hoc_models, structure_rows = {}, {}, []
    for name, info in variables.items():
        if info["dimensions"]:
            dims = {}
            for dim, items in info["dimensions"].items():
                dim_type = info.get("dimension_types", {}).get(dim, "Reflective")
                dims[dim] = {"items": list(items), "type": dim_type}
                constructs[dim] = {"type": dim_type, "items": list(items)}
                for item in items:
                    structure_rows.append([name, dim, dim_type, item])
            hoc_models[name] = {"name": name, "type": info["type"], "dimensions": dims}
        else:
            constructs[name] = {"type": info["type"], "items": list(info["items"])}

    st.session_state["pls_constructs"] = constructs
    if hoc_models:
        st.session_state["pls_higher_order_models"] = hoc_models
        st.session_state["pls_higher_order_model"] = next(iter(hoc_models.values()))
        st.session_state["pls_structure"] = pd.DataFrame(
            structure_rows,
            columns=["Higher_Order_Construct", "Dimension", "Measurement_Type", "Indicator"],
        )
    else:
        for key in ("pls_higher_order_models", "pls_higher_order_model"):
            st.session_state.pop(key, None)

    for key in ("pls_bootstrap_results", "higher_order_bootstrap_results", "mediation_results"):
        st.session_state.pop(key, None)
    if keep_paths:
        refresh_saved_hoc_structural_model(hoc_models)
        return []
    for key in ("structural_paths", "hypothesis_counter"):
        st.session_state.pop(key, None)

    if not add_paths:
        return []
    pairs = draft_paths_from_roles(variables)
    if hoc_models:
        paths = [
            {"hypothesis": f"H{i}", "predictor": a, "outcome": b}
            for i, (a, b) in enumerate(pairs, start=1)
        ]
        st.session_state["pls_higher_order_structural_paths"] = paths
        st.session_state["pls_higher_order_structural_model"] = {
            "higher_order_models": hoc_models,
            "paths": paths,
            "constructs": list(variables),
            "confirmed": True,
        }
    else:
        st.session_state["pls_structural_paths"] = [
            {"Hypothesis": f"H{i}", "Predictor": a, "Outcome": b}
            for i, (a, b) in enumerate(pairs, start=1)
        ]
    return pairs


def current_item_map(base: pd.DataFrame, editor_key: str) -> pd.DataFrame:
    """The item table including cell edits the user has typed but not saved."""
    current = base.copy()
    state = st.session_state.get(editor_key) or {}
    for row, changes in (state.get("edited_rows") or {}).items():
        for column, value in changes.items():
            if column in current.columns and int(row) < len(current):
                current.loc[int(row), column] = value
    current["Variable"] = current["Variable"].fillna("").astype(str).str.strip()
    current["Dimension"] = current["Dimension"].fillna("").astype(str).str.strip()
    current["Include"] = current["Include"].fillna(False).astype(bool)
    return current


def study_setup_section():
    df_current = st.session_state["df"]
    saved = st.session_state.get("study_setup") or {}

    st.header("🧭 Study Variable Setup")
    st.write(
        "Tell the app how your questionnaire is organised: which columns "
        "are **demographics**, which questions belong to which **variable** "
        "(and dimension), and the **role** of each variable. Every analysis "
        "page (descriptives, normality, non-response bias, multicollinearity, "
        "common method bias …) uses this setup."
    )

    signature = st.session_state.get("dataset_signature", "")
    if st.session_state.get("_setup_base_signature") != signature or "_setup_base" not in st.session_state:
        default_demo = guess_demographics(df_current)
        candidates = guess_items(df_current, [])
        if isinstance(saved.get("item_map"), pd.DataFrame):
            base = saved["item_map"].copy()
        else:
            base = default_item_map(df_current, st.session_state, candidates)
            base["Include"] = ~base["Item"].isin(default_demo)
        st.session_state["_setup_base"] = base.reset_index(drop=True)
        st.session_state["_setup_base_signature"] = signature
        st.session_state["_setup_editor_version"] = st.session_state.get("_setup_editor_version", 0) + 1
        st.session_state["_setup_roles"] = saved.get("variables")
        st.session_state["_setup_dims"] = saved.get("dimensions")
        st.session_state["_setup_demo_default"] = saved.get("demographics", default_demo)

    # ---- Step 1: number of questions -------------------------------
    st.subheader("Step 1 — Number of questionnaire items")
    base = st.session_state["_setup_base"]
    expected = st.number_input(
        "How many questionnaire items (questions) does your survey have?",
        min_value=0,
        value=int(saved.get("expected_items") or int(base["Include"].sum())),
        step=1,
        key="setup_expected_items",
    )

    # ---- Step 2: demographics --------------------------------------
    st.subheader("Step 2 — Demographic variables")
    demographics = st.multiselect(
        "Columns that contain demographic information (gender, age, education …)",
        options=list(df_current.columns),
        default=[c for c in st.session_state["_setup_demo_default"] if c in df_current.columns],
        key="setup_demographics",
    )

    # ---- Step 3: items → variables / dimensions ---------------------
    st.subheader("Step 3 — Assign items to variables and dimensions")
    st.markdown(
        "Every questionnaire item belongs to a **variable** (e.g. *Environmental "
        "Regulation*). If a variable is measured through several **dimensions** "
        "(sub-scales, e.g. *Policy Enforcement* and *Waste Management*), each item "
        "also gets a dimension. Leave **Dimension** empty for variables without "
        "sub-scales."
    )
    st.table(
        pd.DataFrame(
            {
                "Item": ["A1Q1", "A1Q2", "A2Q1", "A2Q2", "B1Q1", "B1Q2"],
                "Variable": ["Environmental Regulation"] * 4 + ["Green Performance"] * 2,
                "Dimension": ["Policy Enforcement"] * 2 + ["Waste Management"] * 2 + ["", ""],
            }
        )
    )
    st.caption("Example: a variable with two dimensions (A1, A2) and a variable without dimensions (B).")

    editor_key = f"setup_item_editor_{st.session_state.get('_setup_editor_version', 0)}"
    current = current_item_map(base, editor_key)

    def replace_item_map(new_map: pd.DataFrame):
        st.session_state["_setup_base"] = new_map.reset_index(drop=True)
        st.session_state["_setup_editor_version"] = st.session_state.get("_setup_editor_version", 0) + 1
        st.rerun()

    # ① auto-fill from item codes
    with st.expander("① Fill variables and dimensions automatically from the item codes", expanded=True):
        pattern = st.radio(
            "How are your item codes built?",
            list(CODE_PATTERNS),
            format_func=CODE_PATTERNS.get,
            key="setup_code_pattern",
        )
        preview = current[current["Include"]].copy()
        parsed = preview["Item"].apply(lambda c: split_code(c, pattern))
        preview["Variable"] = parsed.str[0]
        preview["Dimension"] = parsed.str[1]
        preview = drop_single_dimensions(preview)
        groups = (
            preview.assign(Code=preview["Item"].apply(item_code))
            .groupby(["Variable", "Dimension"], sort=False)["Code"]
            .agg(lambda codes: f"{len(codes)} items ({codes.iloc[0]} … {codes.iloc[-1]})")
            .reset_index()
            .rename(columns={"Code": "Items"})
        )
        st.dataframe(groups, hide_index=True, width="stretch")
        if st.button("Apply these codes", key="setup_apply_codes"):
            updated = current.copy()
            mask = updated["Include"]
            parsed_all = updated.loc[mask, "Item"].apply(lambda c: split_code(c, pattern))
            updated.loc[mask, "Variable"] = parsed_all.str[0]
            updated.loc[mask, "Dimension"] = parsed_all.str[1]
            updated.loc[mask] = drop_single_dimensions(updated.loc[mask])
            replace_item_map(updated)

    # ② rename codes to real names
    with st.expander("② Give the variables and dimensions their real names", expanded=True):
        st.caption("Type the full name next to each code, then click **Apply names**.")
        included = current[current["Include"]]
        version = st.session_state.get("_setup_editor_version", 0)
        variable_names = [v for v in dict.fromkeys(included["Variable"]) if v]
        if not variable_names:
            st.info("No variables yet: use ① or ③ first.")
        else:
            with st.form(f"setup_rename_form_{version}"):
                renames = {"Variable": {}, "Dimension": {}}
                for variable in variable_names:
                    rows = included[included["Variable"] == variable]
                    renames["Variable"][variable] = st.text_input(
                        f"Variable **{variable}** ({len(rows)} items)",
                        value=variable,
                        key=f"setup_rename_var_{version}_{variable}",
                    )
                    dims = [d for d in dict.fromkeys(rows["Dimension"]) if d]
                    if dims:
                        cols = st.columns(min(len(dims), 4))
                        for k, dim in enumerate(dims):
                            renames["Dimension"][dim] = cols[k % len(cols)].text_input(
                                f"↳ Dimension **{dim}** ({int((rows['Dimension'] == dim).sum())} items)",
                                value=dim,
                                key=f"setup_rename_dim_{version}_{variable}_{dim}",
                            )
                if st.form_submit_button("Apply names"):
                    updated = current.copy()
                    for column, mapping in renames.items():
                        mapping = {old: str(new).strip() for old, new in mapping.items()
                                   if str(new).strip() and str(new).strip() != old}
                        if mapping:
                            updated[column] = updated[column].replace(mapping)
                    replace_item_map(updated)

    # ③ assign a group of items in one step
    with st.expander("③ Assign several items at once"):
        codes = {item: item_code(item) for item in current["Item"]}
        chosen = st.multiselect(
            "Items",
            list(current["Item"]),
            format_func=lambda item: f"{codes[item]} – {str(item)[:70]}",
            key="setup_bulk_items",
        )
        b1, b2 = st.columns(2)
        bulk_variable = b1.text_input("Variable name", key="setup_bulk_variable")
        bulk_dimension = b2.text_input("Dimension name (leave empty if none)", key="setup_bulk_dimension")
        if st.button("Assign", key="setup_bulk_apply", disabled=not chosen or not bulk_variable.strip()):
            updated = current.copy()
            mask = updated["Item"].isin(chosen)
            updated.loc[mask, "Variable"] = bulk_variable.strip()
            updated.loc[mask, "Dimension"] = bulk_dimension.strip()
            updated.loc[mask, "Include"] = True
            replace_item_map(updated)

    # ④ item-by-item table
    st.markdown(
        "**④ Check each item.** You can also type directly in the **Variable** and "
        "**Dimension** cells. Untick **Include** for columns that are not "
        "questionnaire items."
    )
    display = base.copy()
    display.insert(0, "Code", display["Item"].apply(item_code))
    edited = st.data_editor(
        display,
        key=editor_key,
        hide_index=True,
        width="stretch",
        num_rows="fixed",
        column_order=["Code", "Variable", "Dimension", "Include", "Item"],
        column_config={
            "Code": st.column_config.TextColumn("Code", disabled=True, width="small"),
            "Variable": st.column_config.TextColumn("Variable (type a name)", width="medium"),
            "Dimension": st.column_config.TextColumn("Dimension (optional)", width="medium"),
            "Include": st.column_config.CheckboxColumn("Include", width="small"),
            "Item": st.column_config.TextColumn("Full question", disabled=True, width="large"),
        },
    )
    item_map = edited.drop(columns="Code").copy()
    item_map["Variable"] = item_map["Variable"].fillna("").astype(str).str.strip()
    item_map["Dimension"] = item_map["Dimension"].fillna("").astype(str).str.strip()
    item_map.loc[item_map["Item"].isin(demographics), "Include"] = False

    # ---- Step 4: variable roles ------------------------------------
    st.subheader("Step 4 — Classify the variables")
    st.caption(
        "Choose each variable's role in your model and whether it is measured "
        "**reflectively** or **formatively**. For a variable with dimensions this "
        "is the **higher-order (HOC)** level: how the dimensions form the variable."
    )
    roles_base = default_variable_table(item_map, st.session_state.get("_setup_roles"))
    multi = {v for v, d in item_map[item_map["Include"] & (item_map["Dimension"] != "")]
             .groupby("Variable")["Dimension"].nunique().items() if d > 1}
    roles_base.insert(1, "Structure", ["Higher-order (has dimensions)" if v in multi else "Single (items only)"
                                       for v in roles_base["Variable"]])
    roles_key = "setup_roles_editor_" + str(abs(hash(tuple(roles_base["Variable"]))))
    roles = st.data_editor(
        roles_base,
        key=roles_key,
        hide_index=True,
        width="stretch",
        num_rows="fixed",
        column_config={
            "Variable": st.column_config.TextColumn("Variable", disabled=True),
            "Structure": st.column_config.TextColumn("Structure", disabled=True),
            "Role": st.column_config.SelectboxColumn("Variable type / role", options=ROLE_OPTIONS, required=True),
            "Measurement": st.column_config.SelectboxColumn(
                "Measurement (variable / HOC level)", options=MEASUREMENT_OPTIONS, required=True
            ),
        },
    ).drop(columns="Structure")
    st.session_state["_setup_roles"] = roles

    # ---- Step 5: dimensions ----------------------------------------
    dims_base = default_dimension_table(item_map, st.session_state.get("_setup_dims"))
    if not dims_base.empty:
        st.subheader("Step 5 — Dimensions of the higher-order variables")
        st.caption(
            "Each row is one dimension (lower-order construct). Check that the "
            "items per dimension are right and choose whether the **dimension** "
            "is measured reflectively or formatively by its items."
        )
        dims_key = "setup_dims_editor_" + str(abs(hash(tuple(dims_base["Variable"] + "|" + dims_base["Dimension"]))))
        dims = st.data_editor(
            dims_base,
            key=dims_key,
            hide_index=True,
            width="stretch",
            num_rows="fixed",
            column_config={
                "Variable": st.column_config.TextColumn("Variable (HOC)", disabled=True),
                "Dimension": st.column_config.TextColumn("Dimension (LOC)", disabled=True),
                "Items": st.column_config.NumberColumn("Number of items", disabled=True),
                "Measurement": st.column_config.SelectboxColumn(
                    "Measurement (dimension level)", options=MEASUREMENT_OPTIONS, required=True
                ),
            },
        )
    else:
        dims = dims_base
    st.session_state["_setup_dims"] = dims

    variables = build_variables(item_map, roles, df_current.columns, dims)
    assigned = sum(len(v["items"]) for v in variables.values())

    # ---- Summary ----------------------------------------------------
    st.subheader("Summary of your model")
    summary_rows = []
    for name, info in variables.items():
        if info["dimensions"]:
            for dim, items in info["dimensions"].items():
                summary_rows.append({
                    "Variable": name,
                    "Role": role_short(info["role"]),
                    "Variable measurement": hoc_type_label(info["type"], info["dimension_types"].values()),
                    "Dimension": dim,
                    "Dimension measurement": info["dimension_types"].get(dim, "Reflective"),
                    "Items": len(items),
                    "Item codes": ", ".join(item_code(i) for i in items),
                })
        else:
            summary_rows.append({
                "Variable": name,
                "Role": role_short(info["role"]),
                "Variable measurement": info["type"],
                "Dimension": "—",
                "Dimension measurement": "—",
                "Items": len(info["items"]),
                "Item codes": ", ".join(item_code(i) for i in info["items"]),
            })
    summary = pd.DataFrame(summary_rows)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Items expected", int(expected))
    m2.metric("Items assigned", assigned)
    m3.metric("Variables", len(variables))
    m4.metric("Dimensions", sum(len(v["dimensions"]) for v in variables.values()))
    m5.metric("Demographic columns", len(demographics))
    if expected and assigned != expected:
        st.warning(
            f"⚠️ You said the questionnaire has {int(expected)} items, but "
            f"{assigned} items are assigned to variables. Check Step 3."
        )
    unassigned_roles = [n for n, v in variables.items() if v["role"] == "Not assigned"]
    if unassigned_roles:
        st.info("ℹ️ Role not yet selected for: " + ", ".join(unassigned_roles))
    if not summary.empty:
        shown = summary.copy()
        shown.loc[shown["Variable"].duplicated(), ["Variable", "Role", "Variable measurement"]] = ""
        st.dataframe(shown, width="stretch", hide_index=True)

    sync = st.checkbox(
        "Also use this setup as the PLS-SEM measurement model (constructs, dimensions, "
        "higher-order constructs and reflective/formative settings)",
        value=True,
        key="setup_sync_pls",
        help="The Reliability, Measurement Model, Higher-Order and Results pages then use "
             "exactly these variables and dimensions. Structural paths are kept.",
    )
    if st.button("💾 Save Study Setup", type="primary", key="save_study_setup"):
        if not variables:
            st.error("❌ Assign at least one item to a variable.")
        else:
            st.session_state["study_setup"] = {
                "expected_items": int(expected),
                "demographics": list(demographics),
                "item_map": item_map.reset_index(drop=True),
                "variables": roles.reset_index(drop=True),
                "dimensions": dims.reset_index(drop=True),
            }
            st.session_state["_setup_base"] = item_map.reset_index(drop=True)
            if sync:
                push_setup_to_pls_model(variables, add_paths=False, keep_paths=True)
            st.success(
                "✅ Study setup saved. All analysis pages now use it"
                + (", including the PLS-SEM measurement model." if sync else ".")
            )

    if st.session_state.get("study_setup"):
        with st.expander("⚙️ Use this setup as the PLS-SEM model (optional)"):
            st.write(
                "Creates the constructs (and higher-order constructs for "
                "variables with dimensions) on the PLS-SEM pages from this "
                "setup. Optionally drafts structural paths from the roles: "
                "IV → Mediator, Mediator → DV, IV → DV and Control → DV. "
                "Moderators are not added. Review the model on the "
                "Structural Model pages afterwards."
            )
            draft = draft_paths_from_roles(variables)
            add_paths = st.checkbox(
                f"Also draft {len(draft)} structural path(s) from the roles",
                value=bool(draft),
                key="setup_add_paths",
            )
            if add_paths and draft:
                st.write("; ".join(f"{a} → {b}" for a, b in draft))
            confirm = st.checkbox(
                "I understand this replaces the current PLS-SEM measurement model "
                "(and structural paths, if ticked above).",
                key="setup_confirm_push",
            )
            if st.button("Create PLS-SEM model from setup", disabled=not confirm, key="setup_push"):
                if add_paths and find_cycle(draft):
                    st.error("❌ The drafted paths contain a feedback loop.")
                else:
                    pairs = push_setup_to_pls_model(variables, add_paths)
                    st.success(
                        f"✅ Created {len(variables)} variable(s)"
                        + (f" and {len(pairs)} path(s)." if add_paths else ".")
                    )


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
                "study_setup", "_setup_base", "_setup_base_signature", "_setup_editor_version", "_setup_dims",
                "_setup_roles", "_setup_demo_default",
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
    study_setup_section()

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
    study_setup_section()
else:
    st.info(
        "Upload your Excel or CSV dataset once. The dataset will remain "
        "available to the other analysis pages during this active app session."
    )
