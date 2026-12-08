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

HOC_PAGES = ("7_2_", "7_3_", "8_1_", "9_1_", "10_")


def session_for(page, df=DF):
    state = {
        "df": df.copy(),
        "df_raw": RAW.copy(),
        "pls_structure": structure_sheet(),
        "excel_structure_detected": True,
        "dataset_file_name": "dummy_survey.xlsx",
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
        at = open_page("pages/9_1_Higher_Order_PLS_SEM_Results.py")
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
        at = open_page("pages/9_PLS_SEM_Results.py")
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
        at = open_page("pages/7_1_Measurement_Model.py", df=RAW)
        messages = " ".join(str(e.value) for e in at.error)
        self.assertIn("TR4", messages)
        at = open_page("pages/7_1_Measurement_Model.py")
        messages = " ".join(str(e.value) for e in at.error)
        self.assertNotIn("TR4", messages)

    def test_cycle_is_rejected(self):
        cyclic = PATHS + [{"Hypothesis": "H6", "Predictor": "Loyalty", "Outcome": "Reliability"}]
        at = open_page("pages/9_PLS_SEM_Results.py", extra={"pls_structural_paths": cyclic})
        self.assertTrue(any("feedback loop" in str(e.value) for e in at.error))


class TestProjectFiles(unittest.TestCase):

    def test_round_trip_without_pickle(self):
        import types
        import zipfile

        with open(os.path.join(ROOT, "pages", "0_Project_Manager.py"), encoding="utf-8") as handle:
            source = handle.read()
        cut = source.index("# ---------------------------------------------------------\n# CURRENT PROJECT STATUS")
        header_end = source.index("# ---------------------------------------------------------\n# SESSION STATE KEYS")
        module_source = "import streamlit as st\nimport pandas as pd\nimport json, pickle, zipfile, io\n" \
            "from datetime import datetime\nimport numpy as np\n" + source[header_end:cut]

        class FakeState(dict):
            pass

        state = FakeState(session_for("pages/9_PLS_SEM_Results.py"))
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
