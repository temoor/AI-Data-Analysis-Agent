"""Unit tests for the shared PLS-SEM engine."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.pls_core import (  # noqa: E402
    apply_reverse_coding,
    bootstrap_pls,
    find_cycle,
    ols_standardized,
    q2_cross_validated,
    rho_a,
    run_pls,
    standardize_array,
    suggest_reverse_items,
    two_stage_hoc,
)
from dummy_data import ITEMS, make_survey  # noqa: E402

PATHS = [("SQ", "TR"), ("SQ", "SAT"), ("TR", "SAT"), ("SAT", "LOY"), ("TR", "LOY")]


def continuous_population(n=20000, seed=3):
    rng = np.random.default_rng(seed)
    sq = rng.normal(size=n)
    tr = .5 * sq + np.sqrt(.75) * rng.normal(size=n)
    sat = .4 * sq + .3 * tr
    sat += np.sqrt(1 - sat.var()) * rng.normal(size=n)
    loy = .6 * sat
    loy += np.sqrt(1 - loy.var()) * rng.normal(size=n)
    data = {}
    for name, latent in [("SQ", sq), ("TR", tr), ("SAT", sat), ("LOY", loy)]:
        for j in range(1, 5):
            data[f"{name}{j}"] = .85 * latent + np.sqrt(1 - .85 ** 2) * rng.normal(size=n)
    blocks = {c: [f"{c}{j}" for j in range(1, 5)] for c in ["SQ", "TR", "SAT", "LOY"]}
    return pd.DataFrame(data), blocks


class TestAlgorithm(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df, cls.blocks = continuous_population()
        cls.result = run_pls(cls.df, cls.blocks, PATHS)

    def test_converges(self):
        self.assertTrue(self.result.converged)

    def test_fixed_point(self):
        """Final weights satisfy the PLS stationary equations (path weighting, Mode A)."""
        r = self.result
        X = standardize_array(r.indicator_data.to_numpy())
        Y = r.scores.to_numpy()
        cs = r.constructs
        n = len(X)
        for j, c in enumerate(cs):
            inner = np.zeros(n)
            preds = [a for a, b in PATHS if b == c]
            if preds:
                P = Y[:, [cs.index(p) for p in preds]]
                inner += P @ np.linalg.lstsq(P, Y[:, j], rcond=None)[0]
            for s in [b for a, b in PATHS if a == c]:
                k = cs.index(s)
                inner += np.corrcoef(Y[:, j], Y[:, k])[0, 1] * Y[:, k]
            z = (inner - inner.mean()) / inner.std(ddof=1)
            idx = [list(r.indicator_data.columns).index(i) for i in self.blocks[c]]
            w = X[:, idx].T @ z / (n - 1)
            w /= (X[:, idx] @ w).std(ddof=1)
            np.testing.assert_allclose(w, r.weights[c].to_numpy(), atol=1e-6)

    def test_recovers_population_paths(self):
        B = self.result.path_coefficients
        # composites attenuate betas by roughly the reliability (~0.91)
        self.assertAlmostEqual(B.loc["SQ", "TR"], .5 * .91, delta=.03)
        self.assertAlmostEqual(B.loc["SAT", "LOY"], .6 * .91, delta=.04)
        self.assertLess(abs(B.loc["TR", "LOY"]), .06)  # true null effect

    def test_paths_are_standardised_betas(self):
        r = self.result
        ols = ols_standardized(r.scores["SAT"], r.scores[["SQ", "TR"]])
        self.assertAlmostEqual(ols["betas"]["SQ"], r.path_coefficients.loc["SQ", "SAT"], places=6)
        self.assertAlmostEqual(ols["r2"], r.r2["SAT"], places=6)

    def test_rho_a_matches_population_reliability(self):
        true_reliability = (4 * .85) ** 2 / ((4 * .85) ** 2 + 4 * (1 - .85 ** 2))
        self.assertAlmostEqual(rho_a(self.result, "SQ"), true_reliability, delta=.01)

    def test_formative_mode_b(self):
        r = run_pls(self.df.iloc[:2000], self.blocks, PATHS, modes={"SQ": "Formative"})
        self.assertTrue(r.converged)
        self.assertEqual(r.modes["SQ"], "B")


class TestStructureChecks(unittest.TestCase):

    def test_cycle(self):
        self.assertEqual(find_cycle([("A", "B"), ("B", "C"), ("C", "A")]), ["A", "B", "C", "A"])
        self.assertIsNone(find_cycle(PATHS))

    def test_run_pls_rejects_cycle(self):
        df, blocks = continuous_population(n=200)
        with self.assertRaises(ValueError):
            run_pls(df, blocks, PATHS + [("LOY", "SQ")])


class TestSurveyData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw = make_survey()

    def test_reverse_item_detected_and_fixed(self):
        self.assertIn("TR4", suggest_reverse_items(self.raw[ITEMS["Trust"]]))
        recoded = apply_reverse_coding(self.raw, ["TR4"], 1, 5)
        self.assertEqual(suggest_reverse_items(recoded[ITEMS["Trust"]]), [])
        blocks = {"Trust": ITEMS["Trust"], "Loyalty": ITEMS["Loyalty"]}
        before = run_pls(self.raw, blocks, [("Trust", "Loyalty")])
        after = run_pls(recoded, blocks, [("Trust", "Loyalty")])
        self.assertLess(before.loadings["Trust"]["TR4"], 0)
        self.assertGreater(after.loadings["Trust"]["TR4"], .6)

    def test_two_stage_hoc_and_bootstrap(self):
        df = apply_reverse_coding(self.raw, ["TR4"], 1, 5)
        hoc = {"Service_Quality": {"type": "Reflective", "dimensions": {
            d: {"items": ITEMS[d], "type": "Reflective"} for d in ["Tangibility", "Reliability", "Responsiveness"]}}}
        simple = {c: {"items": ITEMS[c], "type": "Reflective"} for c in ["Trust", "Satisfaction", "Loyalty"]}
        pairs = [("Service_Quality", "Trust"), ("Service_Quality", "Satisfaction"),
                 ("Trust", "Satisfaction"), ("Satisfaction", "Loyalty"), ("Trust", "Loyalty")]
        result, stage1, _ = two_stage_hoc(df, hoc, simple, pairs)
        self.assertEqual(set(result.blocks["Service_Quality"]),
                         {"Tangibility (LOC score)", "Reliability (LOC score)", "Responsiveness (LOC score)"})
        self.assertGreater(result.path_coefficients.loc["Service_Quality", "Trust"], .3)
        boot = bootstrap_pls(result, n_boot=200, seed=1)
        p = boot["paths"].set_index(["Predictor", "Outcome"])["P Values"]
        self.assertLess(p[("Satisfaction", "Loyalty")], .001)
        self.assertGreater(p[("Trust", "Loyalty")], .01)  # true null effect
        self.assertFalse(boot["indirect"].empty)
        q2 = q2_cross_validated(result.scores, "Loyalty", ["Trust", "Satisfaction"])
        self.assertGreater(q2, 0)


class TestDiagnostics(unittest.TestCase):

    def test_mardia_calibration_and_power(self):
        from utils.diagnostics import mardia
        rng = np.random.default_rng(0)
        self.assertGreater(mardia(pd.DataFrame(rng.normal(size=(500, 4))))["Skewness p"], 0.01)
        self.assertLess(mardia(pd.DataFrame(rng.exponential(size=(500, 4))))["Skewness p"], 0.001)

    def test_harman_detects_single_factor(self):
        from utils.diagnostics import harman_single_factor
        rng = np.random.default_rng(1)
        f = rng.normal(size=500)
        one = pd.DataFrame({f"x{i}": .9 * f + .44 * rng.normal(size=500) for i in range(10)})
        self.assertGreater(harman_single_factor(one)["PCA first component (%)"], 50)
        survey = apply_reverse_coding(make_survey(), ["TR4"], 1, 5)
        items = [i for v in ITEMS.values() for i in v]
        self.assertLess(harman_single_factor(survey[items])["Single factor PAF (%)"], 50)

    def test_vif_matches_regression(self):
        from utils.diagnostics import vif_table
        rng = np.random.default_rng(2)
        a = rng.normal(size=400)
        data = pd.DataFrame({"a": a, "b": a + .5 * rng.normal(size=400), "c": rng.normal(size=400)})
        vif = vif_table(data).set_index("Name")["VIF"]
        r2 = ols_standardized(data["b"], data[["a", "c"]])["r2"]
        self.assertAlmostEqual(vif["b"], 1 / (1 - r2), places=6)

    def test_study_model_from_setup(self):
        from utils.study import build_variables, draft_paths_from_roles, item_prefix
        self.assertEqual(item_prefix("TAN1"), "TAN")
        self.assertEqual(item_prefix("Trust_3"), "Trust")
        item_map = pd.DataFrame([
            {"Item": "TAN1", "Variable": "SQ", "Dimension": "Tan", "Include": True},
            {"Item": "REL1", "Variable": "SQ", "Dimension": "Rel", "Include": True},
            {"Item": "LOY1", "Variable": "LOY", "Dimension": "", "Include": True},
            {"Item": "AGE", "Variable": "x", "Dimension": "", "Include": False},
        ])
        roles = pd.DataFrame([
            {"Variable": "SQ", "Role": "Independent Variable (IV)", "Measurement": "Reflective"},
            {"Variable": "LOY", "Role": "Dependent Variable (DV)", "Measurement": "Reflective"},
        ])
        variables = build_variables(item_map, roles, ["TAN1", "REL1", "LOY1", "AGE"])
        self.assertEqual(set(variables), {"SQ", "LOY"})
        self.assertEqual(set(variables["SQ"]["dimensions"]), {"Tan", "Rel"})
        self.assertEqual(draft_paths_from_roles(variables), [("SQ", "LOY")])

    def test_dimension_measurement_and_hoc_type(self):
        from utils.study import build_variables, default_dimension_table, hoc_type_label, guess_demographics
        item_map = pd.DataFrame([
            {"Item": i, "Variable": "ER", "Dimension": d, "Include": True}
            for d, i in [("Policy", "A1Q1"), ("Policy", "A1Q2"), ("Waste", "A2Q1"), ("Waste", "A2Q2")]
        ])
        dims = default_dimension_table(item_map)
        self.assertEqual(list(dims["Items"]), [2, 2])
        dims.loc[dims["Dimension"] == "Waste", "Measurement"] = "Formative"
        roles = pd.DataFrame([{"Variable": "ER", "Role": "Independent Variable (IV)", "Measurement": "Formative"}])
        variables = build_variables(item_map, roles, list(item_map["Item"]), dims)
        self.assertEqual(variables["ER"]["dimension_types"], {"Policy": "Reflective", "Waste": "Formative"})
        self.assertEqual(hoc_type_label("Formative", ["Reflective", "Reflective"]), "Reflective–Formative (Type II)")
        questions = pd.DataFrame({
            "A1Q5. Updates are communicated to staff in our organization and industry.": [1, 2, 3, 4, 5],
            "Department:": ["x", "y", "x", "y", "x"],
        })
        self.assertEqual(guess_demographics(questions), ["Department:"])


if __name__ == "__main__":
    unittest.main()
