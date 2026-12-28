import _path  # noqa: F401
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from helpers import days, make_detections
from terra import compare
from terra.compare import _table, dumps_strict, fisher_log10_p_two_sided, type2_overlap
from terra.config import PersistenceParams
from terra.ingest import clean_firms
from terra.persistence import find_persistent


class CompareTests(unittest.TestCase):
    def setUp(self):
        rows = (
            days(20.005, 80.005, 10, type=2)            # persistent, type 2
            + days(22.005, 82.005, 10, type=0)          # persistent, no type 2
            + [{"lat": 24.005, "lon": 84.005, "date": "2026-01-01", "frp": 1.0 + i, "type": 0}
               for i in range(12)]                        # matched exposure (12 obs, 1 day), no type 2
            + days(26.005, 86.005, 3, type=2)           # sparse cell with type 2
        )
        df, _ = clean_firms(make_detections(rows))
        self.res = find_persistent(df, PersistenceParams(min_active_days=10))
        self.out = type2_overlap(self.res.cell_stats, self.res.clusters, 10)

    def test_counts(self):
        t = self.out["persistent_vs_all_other_cells"]
        self.assertEqual((t["group_a_with_type2"], t["group_a_without_type2"]), (1, 1))
        self.assertEqual((t["group_b_with_type2"], t["group_b_without_type2"]), (1, 1))
        m = self.out["persistent_vs_exposure_matched_cells"]
        self.assertEqual(m["n_matched_non_persistent_cells"], 1)
        self.assertEqual(self.out["cluster_level"]["majority_type2_detections"], 1)
        self.assertEqual(self.out["cluster_level"]["no_type2_detections"], 1)
        self.assertEqual(self.out["type2_cell_coverage"]["cells_with_type2"], 2)
        self.assertEqual(self.out["type2_cell_coverage"]["of_which_persistent"], 1)

    def test_limitations_always_reported(self):
        self.assertGreaterEqual(len(self.out["limitations"]), 4)
        joined = " ".join(self.out["limitations"]).lower()
        self.assertIn("not confirmed industrial", joined)
        self.assertIn("circular", joined)

    def test_no_accuracy_style_keys(self):
        for bad in ("precision", "recall", "accuracy", "f1"):
            self.assertNotIn(bad, str(self.out.keys()).lower())


class FisherReportingTests(unittest.TestCase):
    """Stage A: p-values are reported without floating-point underflow; the test is unchanged."""

    def test_log_space_matches_scipy_on_random_tables(self):
        rng = np.random.default_rng(42)
        checked = 0
        for _ in range(400):
            a, b, c, d = (int(x) for x in rng.integers(0, 80, 4))
            if min(a + b, c + d, a + c, b + d) == 0:
                continue
            p = fisher_exact([[a, b], [c, d]])[1]
            if p < 1e-250:
                continue
            self.assertAlmostEqual(fisher_log10_p_two_sided(a, b, c, d), np.log10(p), places=9)
            checked += 1
        self.assertGreater(checked, 300)

    def test_extreme_table_is_never_reported_as_zero(self):
        # Same shape as the real persistent-vs-other-cells comparison (SciPy returns p == 0.0).
        a = pd.Series([True] * 716 + [False] * 143196)
        b = pd.Series([True] * 581 + [False] * 135 + [True] * 339 + [False] * 142857)
        self.assertEqual(fisher_exact([[581, 135], [339, 142857]])[1], 0.0)  # the underflow itself
        t = _table(a, b)
        self.assertIsNone(t["fisher_p_value"])
        self.assertNotEqual(t["fisher_p_value"], 0)
        self.assertTrue(np.isfinite(t["fisher_log10_p_value"]))
        self.assertLess(t["fisher_log10_p_value"], -1000)
        self.assertGreater(t["fisher_log10_p_value"], -1500)
        self.assertTrue(t["fisher_p_value_report"].startswith("< 1e-300"))
        self.assertAlmostEqual(t["fisher_odds_ratio"], 1813.61, places=1)  # method unchanged

    def test_ordinary_table_reports_the_plain_float(self):
        a = pd.Series([True] * 6 + [False] * 6)
        b = pd.Series([True, True, True, True, False, False, True, False, False, False, False, False])
        t = _table(a, b)
        odds, p = fisher_exact([[4, 2], [1, 5]])
        self.assertAlmostEqual(t["fisher_p_value"], p, places=12)
        self.assertAlmostEqual(t["fisher_odds_ratio"], odds, places=12)
        self.assertTrue(t["fisher_p_value_report"].startswith("= "))

    def test_no_reported_p_value_is_exactly_zero(self):
        rng = np.random.default_rng(7)
        for _ in range(60):
            n = int(rng.integers(5, 400))
            a = pd.Series(rng.random(n) < 0.3)
            b = pd.Series(rng.random(n) < 0.3) | a  # force strong association
            t = _table(a, b)
            self.assertNotEqual(t["fisher_p_value"], 0.0)

    def test_empty_group_gives_null_values_and_valid_json(self):
        t = _table(pd.Series([True, True]), pd.Series([True, False]))  # group b is empty
        self.assertIsNone(t["fisher_odds_ratio"])
        self.assertIsNone(t["fisher_p_value"])
        self.assertIsNone(t["fisher_log10_p_value"])
        self.assertIn("undefined", t["fisher_p_value_report"])
        json.dumps(t, allow_nan=False)

    def test_zero_cell_gives_null_odds_ratio_with_note(self):
        t = _table(pd.Series([True, True, False]), pd.Series([True, False, False]))
        self.assertEqual(t["group_b_with_type2"], 0)
        self.assertIsNone(t["fisher_odds_ratio"])  # SciPy returns inf; inf is not valid JSON
        self.assertIn("fisher_odds_ratio_note", t)
        json.dumps(t, allow_nan=False)

    def test_zero_margin_gives_p_of_one(self):
        self.assertEqual(fisher_log10_p_two_sided(5, 0, 5, 0), 0.0)

    def test_full_output_is_strict_json(self):
        rows = days(20.005, 80.005, 10, type=2) + days(22.005, 82.005, 10, type=0)
        df, _ = clean_firms(make_detections(rows))
        res = find_persistent(df, PersistenceParams(min_active_days=10))
        out = type2_overlap(res.cell_stats, res.clusters, 10)
        json.loads(dumps_strict(out))  # raises on NaN / Infinity

    def test_strict_json_writer_refuses_nan_and_infinity(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                dumps_strict({"value": bad})
        self.assertEqual(json.loads(dumps_strict({"value": None, "n": np.int64(3)})), {"value": None, "n": 3})

    def test_limitations_do_not_claim_matching(self):
        joined = " ".join(compare.LIMITATIONS).lower()
        self.assertNotIn("reduces but does not remove", joined)
        self.assertIn("does not match", joined)
        self.assertIn("independent", joined)

    def test_comparator_is_described_honestly(self):
        rows = days(20.005, 80.005, 10, type=2) + days(22.005, 82.005, 3, type=0)
        df, _ = clean_firms(make_detections(rows))
        res = find_persistent(df, PersistenceParams(min_active_days=10))
        out = type2_overlap(res.cell_stats, res.clusters, 10)
        self.assertIn("not matched", out["persistent_vs_exposure_matched_cells"]["comparator_definition"])


class RegenerationCommandTests(unittest.TestCase):
    def test_main_rewrites_report_as_strict_json_with_lf_endings(self):
        rows = days(20.005, 80.005, 10, type=2) + days(22.005, 82.005, 10, type=0)
        df, _ = clean_firms(make_detections(rows))
        res = find_persistent(df, PersistenceParams(min_active_days=10))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "processed").mkdir(parents=True)
            res.cell_stats.to_csv(root / "data" / "processed" / "cell_statistics.csv.gz", index=False)
            res.clusters.to_csv(root / "data" / "processed" / "persistent_clusters.csv", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(["--root", str(root)]), 0)
            raw = (root / "reports" / "type2_overlap.json").read_bytes()
            self.assertNotIn(b"\r\n", raw)
            data = json.loads(raw)
            self.assertEqual(data["min_active_days"], 10)
            self.assertEqual(data["persistent_vs_all_other_cells"]["group_a_with_type2"], 1)

    def test_main_fails_cleanly_when_inputs_are_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(compare.main(["--root", tmp]), 1)


if __name__ == "__main__":
    unittest.main()
