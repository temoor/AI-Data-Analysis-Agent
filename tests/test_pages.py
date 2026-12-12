"""
Headless smoke tests: every Streamlit page runs with dummy data
without exceptions, and the key result pages produce correct output.

Run:  python -m unittest discover -s tests
"""

import copy
import glob
import io
import logging
import os
import sys
import unittest
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from dummy_data import ITEMS, make_survey, structure_sheet  # noqa: E402
from utils.pls_core import apply_reverse_coding  # noqa: E402

RAW = make_survey()
DF = apply_reverse_coding(RAW, ["TR4"], 1, 5)

SIMPLE = {c: {"type": "Reflective", "items": ITEMS[c]} for c in ITEMS}
PATHS = [
    {"Hypothesis": "H1", "Predictor": "Reliability", "Outcome": "Trust"},
    {"Hypothesis": "H2", "Predictor": "Reliability", "Outcome": "Satisfaction"},
    {"Hypothesis": "H3", "Predictor": "Trust", "Outcome": "Satisfaction"},
    {"Hypothesis": "H4", "Predictor": "Satisfaction", "Outcome": "Loyalty"},
    {"Hypothesis": "H5", "Predictor": "Trust", "Outcome": "Loyalty"},
]
HOC = {
    "name": "Service_Quality",
    "type": "Reflective",
    "dimensions": {d: {"items": ITEMS[d], "type": "Reflective"} for d in ["Tangibility", "Reliability", "Responsiveness"]},
}
HOC_SIMPLE = {c: SIMPLE[c] for c in ["Trust", "Satisfaction", "Loyalty"]}
HOC_PATHS = [
    {"hypothesis": "H1", "predictor": "Service_Quality", "outcome": "Trust"},
    {"hypothesis": "H2", "predictor": "Service_Quality", "outcome": "Satisfaction"},
    {"hypothesis": "H3", "predictor": "Trust", "outcome": "Satisfaction"},
    {"hypothesis": "H4", "predictor": "Satisfaction", "outcome": "Loyalty"},
    {"hypothesis": "H5", "predictor": "Trust", "outcome": "Loyalty"},
]

HOC_PAGES = ("Higher_Order", "Mediation")


def study_setup():
    rows = []
    for dim in ["Tangibility", "Reliability", "Responsiveness"]:
        for item in ITEMS[dim]:
            rows.append({"Item": item, "Variable": "Service_Quality", "Dimension": dim, "Include": True})
    for var in ["Trust", "Satisfaction", "Loyalty"]:
        for item in ITEMS[var]:
            rows.append({"Item": item, "Variable": var, "Dimension": "", "Include": True})
    roles = pd.DataFrame(
        [
            {"Variable": "Service_Quality", "Role": "Independent Variable (IV)", "Measurement": "Reflective"},
            {"Variable": "Trust", "Role": "Mediator", "Measurement": "Reflective"},
            {"Variable": "Satisfaction", "Role": "Mediator", "Measurement": "Reflective"},
            {"Variable": "Loyalty", "Role": "Dependent Variable (DV)", "Measurement": "Reflective"},
        ]
    )
    return {
        "expected_items": 19,
        "demographics": ["Gender", "Age"],
        "item_map": pd.DataFrame(rows),
        "variables": roles,
    }


def flat_study_setup():
    """All six item groups as single variables (no higher-order variable)."""
    rows = [{"Item": item, "Variable": var, "Dimension": "", "Include": True}
            for var, items in ITEMS.items() for item in items]
    roles = pd.DataFrame([{"Variable": v, "Role": "Not assigned", "Measurement": "Reflective"} for v in ITEMS])
    return {"expected_items": 19, "demographics": ["Gender", "Age"],
            "item_map": pd.DataFrame(rows), "variables": roles}


SINGLE_LEVEL_PAGES = ("14_Structural_Model", "15_PLS_SEM_Results")


def session_for(page, df=DF):
    state = {
        "df": df.copy(),
        "df_raw": RAW.copy(),
        "pls_structure": structure_sheet(),
        "excel_structure_detected": True,
        "dataset_file_name": "dummy_survey.xlsx",
        "study_setup": flat_study_setup() if any(t in page for t in SINGLE_LEVEL_PAGES) else study_setup(),
    }
    if df is DF:
        state.update(reverse_coded_items=["TR4"], reverse_scale=(1, 5))
    if any(tag in page for tag in HOC_PAGES):
        state.update(
            pls_constructs=HOC_SIMPLE,
            pls_higher_order_models={"Service_Quality": HOC},
            pls_higher_order_model=HOC,
            pls_higher_order_structural_paths=HOC_PATHS,
            pls_higher_order_structural_model={
                "higher_order_models": {"Service_Quality": HOC},
                "paths": HOC_PATHS,
                "constructs": ["Service_Quality", "Trust", "Satisfaction", "Loyalty"],
                "confirmed": True,
            },
        )
    else:
        state.update(pls_constructs=SIMPLE, pls_structural_paths=PATHS)
    return state


def open_page(page, df=DF, extra=None):
    at = AppTest.from_file(os.path.join(ROOT, page), default_timeout=600)
    # Deep copies: pages edit session lists in place (e.g. "remove path").
    for key, value in session_for(page, df).items():
        at.session_state[key] = copy.deepcopy(value)
    for key, value in (extra or {}).items():
        at.session_state[key] = copy.deepcopy(value)
    at.run()
    return at


def frame_with(at, column):
    for element in at.dataframe:
        if column in element.value.columns:
            return element.value
    raise AssertionError(f"No table with column {column!r}")


def set_bootstrap_samples(at, value=300):
    for widget in at.number_input:
        if "ootstrap" in widget.label:
            widget.set_value(value)


class TestAllPagesRun(unittest.TestCase):

    def test_every_page_runs_and_buttons_work(self):
        pages = ["app.py"] + sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "pages", "*.py")))
        for page in pages:
            with self.subTest(page=page):
                at = open_page(page)
                self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
                set_bootstrap_samples(at, 200)
                for selector in at.selectbox:
                    if selector.label == "Number of Bootstrap Samples" and 1000 in selector.options:
                        selector.set_value(1000)
                clicked = set()
                for _ in range(10):
                    buttons = [b for b in at.button if b.key not in clicked and not b.disabled]
                    if not buttons:
                        break
                    button = buttons[0]
                    clicked.add(button.key)
                    button.click()
                    at.run()
                    self.assertEqual(
                        len(at.exception), 0,
                        f"{page} after clicking {button.label!r}: {[e.message for e in at.exception]}",
                    )


class TestResults(unittest.TestCase):

    def test_hoc_hypotheses_use_bootstrap_p_values(self):
        at = open_page("pages/19_Higher_Order_PLS_SEM_Results.py")
        set_bootstrap_samples(at, 300)
        at.button(key="run_hoc_bootstrap").click()
        at.run()
        self.assertEqual(len(at.exception), 0)
        hyp = frame_with(at, "p-value (bootstrap)").set_index("Hypothesis")
        self.assertEqual(hyp.loc["H4", "Decision"], "Supported")
        self.assertEqual(hyp.loc["H5", "Decision"], "Not supported")  # true null effect
        boot = frame_with(at, "P Values").set_index("Hypothesis")
        self.assertAlmostEqual(hyp.loc["H5", "p-value (bootstrap)"], boot.loc["H5", "P Values"], places=4)

    def test_simple_results_standardised_and_stale_bootstrap_cleared(self):
        at = open_page("pages/15_PLS_SEM_Results.py")
        paths = frame_with(at, "R² of Outcome").set_index("Hypothesis")
        self.assertTrue((paths["Path Coefficient (β)"].abs() <= 1).all())
        set_bootstrap_samples(at, 200)
        at.button[0].click()
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("pls_bootstrap_results", at.session_state)
        # Changing the data must invalidate the stored bootstrap.
        at.session_state["df"] = RAW.copy()
        at.run()
        self.assertNotIn("pls_bootstrap_results", at.session_state)

    def test_measurement_flags_reverse_item_when_not_recoded(self):
        at = open_page("pages/13_Measurement_Model.py", df=RAW)
        messages = " ".join(str(e.value) for e in at.error)
        self.assertIn("TR4", messages)
        at = open_page("pages/13_Measurement_Model.py")
        messages = " ".join(str(e.value) for e in at.error)
        self.assertNotIn("TR4", messages)

    def test_cycle_is_rejected(self):
        cyclic = PATHS + [{"Hypothesis": "H6", "Predictor": "Loyalty", "Outcome": "Reliability"}]
        at = open_page("pages/15_PLS_SEM_Results.py", extra={"pls_structural_paths": cyclic})
        self.assertTrue(any("feedback loop" in str(e.value) for e in at.error))


class TestNewPages(unittest.TestCase):

    def test_descriptive_levels(self):
        at = open_page("pages/03_Descriptive_Statistics.py")
        variables = frame_with(at, "Role").set_index("Variable")
        self.assertEqual(variables.loc["Service_Quality", "Dimensions"], 3)
        self.assertEqual(variables.loc["Loyalty", "Role"], "DV")
        dims = frame_with(at, "Dimension")
        self.assertIn("Tangibility", set(dims["Dimension"]))
        items = frame_with(at, "Item")
        self.assertNotIn("Gender", set(items["Item"]))
        self.assertNotIn("Age", set(items["Item"]))

    def test_home_page_setup_autodetects_and_saves(self):
        at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=600)
        at.session_state["df"] = DF.copy()
        at.session_state["df_raw"] = RAW.copy()
        at.session_state["dataset_signature"] = "x"
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.number_input(key="setup_expected_items").value, 19)
        self.assertEqual(set(at.multiselect(key="setup_demographics").value), {"Gender", "Age"})
        at.button(key="save_study_setup").click()
        at.run()
        self.assertEqual(len(at.exception), 0)
        setup = at.session_state["study_setup"]
        variables = set(setup["item_map"]["Variable"])
        self.assertEqual(variables, {"TAN", "REL", "RES", "TR", "SAT", "LOY"})

    def test_coded_question_columns_auto_fill_and_rename(self):
        rng = np.random.default_rng(5)
        n = 120
        texts = {"A1": "The government enforces environmental policy item", "A2": "Our company manages waste item",
                 "B1": "Our green performance improved item"}
        data = {"Job Title/Designation:": rng.choice(["Manager", "Engineer"], n),
                "Years of Work Experience in the Cement Industry:": rng.choice(["1-5", "6-10", "11+"], n)}
        for code, text in texts.items():
            for q in range(1, 4):
                data[f"{code}Q{q}. {text} {q}."] = rng.integers(1, 6, n)
        coded = pd.DataFrame(data)
        at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=600)
        at.session_state["df"] = coded.copy()
        at.session_state["df_raw"] = coded.copy()
        at.session_state["dataset_signature"] = "coded"
        at.run()
        self.assertEqual(len(at.exception), 0)
        items = frame_with(at, "Code")
        row = items.set_index("Code").loc["A2Q1"]
        self.assertEqual((row["Variable"], row["Dimension"]), ("A", "A2"))
        # rename codes to real names
        rename = {t.key: t for t in at.text_input if t.key and t.key.startswith("setup_rename_")}
        self.assertEqual(len(rename), 4)  # A, B, A1, A2
        next(t for k, t in rename.items() if "_var_" in k and k.endswith("_A")).input("Environmental Regulation")
        next(t for k, t in rename.items() if k.endswith("_A_A1")).input("Policy Enforcement")
        next(b for b in at.button if b.label == "Apply names").click()
        at.run()
        self.assertEqual(len(at.exception), 0)
        # bulk assign
        at.multiselect(key="setup_bulk_items").set_value([c for c in coded.columns if c.startswith("B1")]).run()
        at.text_input(key="setup_bulk_variable").input("Green Performance").run()
        at.button(key="setup_bulk_apply").click().run()
        self.assertEqual(len(at.exception), 0)
        at.button(key="save_study_setup").click().run()
        setup = at.session_state["study_setup"]["item_map"].set_index("Item")
        b_item = [c for c in coded.columns if c.startswith("B1Q2")][0]
        self.assertEqual(setup.loc[b_item, "Variable"], "Green Performance")
        self.assertEqual(setup.loc[b_item, "Dimension"], "")
        a_item = [c for c in coded.columns if c.startswith("A1Q1")][0]
        self.assertEqual((setup.loc[a_item, "Variable"], setup.loc[a_item, "Dimension"]),
                         ("Environmental Regulation", "Policy Enforcement"))
        self.assertNotIn("Job Title/Designation:", setup.index)
        # dimensions are listed with their item counts and synced to the PLS-SEM model
        dims = at.session_state["study_setup"]["dimensions"]
        self.assertEqual(list(dims["Dimension"]), ["Policy Enforcement", "A2"])
        self.assertEqual(list(dims["Items"]), [3, 3])
        self.assertIn("Environmental Regulation", at.session_state["pls_higher_order_models"])
        self.assertIn("Green Performance", at.session_state["pls_constructs"])
        demo = AppTest.from_file(os.path.join(ROOT, "pages/02_Demographic_Profile.py"), default_timeout=600)
        for key in ("df", "study_setup"):
            demo.session_state[key] = at.session_state[key]
        demo.run()
        self.assertEqual(len(demo.exception), 0)
        options = demo.multiselect(key="demo_columns").options
        self.assertFalse(any(str(o).startswith(("A1Q", "B1Q")) for o in options))

    def test_single_level_pages_redirect_for_higher_order_setup(self):
        at = AppTest.from_file(os.path.join(ROOT, "pages/14_Structural_Model.py"), default_timeout=600)
        at.session_state["df"] = DF.copy()
        at.session_state["study_setup"] = study_setup()
        at.session_state["pls_constructs"] = SIMPLE
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(any("Higher Order Structural Model" in str(i.value) for i in at.info))
        self.assertEqual(len(at.selectbox), 0)

    def test_non_response_bias_has_no_demographics(self):
        at = open_page("pages/05_Non_Response_Bias.py")
        self.assertFalse(any("Characteristic" in d.value.columns for d in at.dataframe))
        self.assertTrue(any("Demographic Profile" in str(i.value) for i in at.info))

    def test_terms_and_pls_overview(self):
        from utils.terms import display_terms
        state = session_for("pages/13_Measurement_Model.py")
        frame = pd.DataFrame({"Construct": ["Tangibility", "Trust"], "Indicator": ["TAN1", "TR1"]})
        shown = display_terms(frame, state)
        self.assertEqual(list(shown.columns), ["Variable", "Dimension", "Item"])
        self.assertEqual(list(shown["Variable"]), ["Service_Quality", "Trust"])
        at = open_page("pages/12_PLS_SEM_Analysis.py")
        overview = frame_with(at, "Dimension measurement")
        self.assertIn("Tangibility", set(overview["Dimension"]))
        self.assertNotIn("Gender", " ".join(map(str, frame_with(at, "Code")["Item"])))

    def test_demographic_profile(self):
        at = open_page("pages/02_Demographic_Profile.py")
        profile = frame_with(at, "Characteristic")
        self.assertIn("Gender", set(profile["Characteristic"]))
        self.assertTrue(any("–" in str(c) for c in profile["Category"]))  # age grouped

    def test_common_method_bias_not_indicated(self):
        at = open_page("pages/11_Common_Method_Bias.py")
        fc = frame_with(at, "Assessment")
        self.assertTrue((fc["VIF"] <= 3.3).all())
        self.assertTrue(any("not a concern" in str(e.value) for e in at.success))

    def test_non_response_bias_and_normality_run(self):
        at = open_page("pages/05_Non_Response_Bias.py")
        self.assertTrue(any("Welch t" in d.value.columns for d in at.dataframe))
        at = open_page("pages/06_Normality_Test.py")
        self.assertTrue(any("Shapiro-Wilk p" in d.value.columns for d in at.dataframe))

    def test_inner_vif_from_roles(self):
        at = open_page("pages/10_Multicollinearity.py")
        inner = frame_with(at, "Dependent")
        self.assertIn("Loyalty", set(inner["Dependent"]))
        self.assertTrue((inner["VIF"] < 5).all())


class TestProjectFiles(unittest.TestCase):

    def test_round_trip_without_pickle(self):
        import types
        import zipfile

        with open(os.path.join(ROOT, "pages", "00_Project_Manager.py"), encoding="utf-8") as handle:
            source = handle.read()
        cut = source.index("# ---------------------------------------------------------\n# CURRENT PROJECT STATUS")
        header_end = source.index("# ---------------------------------------------------------\n# SESSION STATE KEYS")
        module_source = "import streamlit as st\nimport pandas as pd\nimport json, pickle, zipfile, io\n" \
            "from datetime import datetime\nimport numpy as np\n" + source[header_end:cut]

        class FakeState(dict):
            pass

        state = FakeState(session_for("pages/15_PLS_SEM_Results.py"))
        fake_st = types.SimpleNamespace(session_state=state)
        namespace = {}
        exec(compile(module_source, "project_manager", "exec"), namespace)
        namespace["st"] = fake_st
        package = namespace["create_project_package"]("Test")
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            self.assertIn("project.json", archive.namelist())
            self.assertNotIn("project.pkl", archive.namelist())

        state.clear()
        uploaded = types.SimpleNamespace(getvalue=lambda: package)
        namespace["open_project_package"](uploaded)
        self.assertTrue(state["df"].equals(DF) or state["df"].shape == DF.shape)
        self.assertEqual(state["pls_structural_paths"], PATHS)
        self.assertEqual(state["pls_constructs"], SIMPLE)
        self.assertEqual(state["reverse_scale"], (1, 5))


if __name__ == "__main__":
    unittest.main()
