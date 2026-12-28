import _path  # noqa: F401
import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from synthetic_context import make_clusters, make_osm, set_unknown
from terra import cluster_profile
from terra.analysis import join_clusters_and_osm
from terra.cluster_profile import (CLASS_ORDER, DISTANCE_BASIS, build_profile, context_flag, minmax,
                                   persistence_class, summarise_profile)
from terra.compare import dumps_strict

BANNED = re.compile(r"score|rank|priorit|likel|probab", re.IGNORECASE)


class MinMaxTests(unittest.TestCase):
    def test_audit_case_missing_value_is_not_turned_into_a_score(self):
        out = minmax(pd.Series([1, np.nan, 1]))
        self.assertTrue(out.isna().all())  # previously [0.0, 0.0, 0.0]

    def test_regular_scaling_is_unchanged(self):
        self.assertEqual(list(minmax(pd.Series([10, 20, 30]))), [0.0, 0.5, 1.0])

    def test_missing_values_stay_missing_and_do_not_affect_the_scale(self):
        out = minmax(pd.Series([np.nan, 10, 20]))
        self.assertTrue(np.isnan(out[0]))
        self.assertEqual(list(out[1:]), [0.0, 1.0])

    def test_all_missing_gives_all_missing(self):
        self.assertTrue(minmax(pd.Series([np.nan, np.nan])).isna().all())

    def test_single_value_has_no_defined_scale(self):
        self.assertTrue(minmax(pd.Series([5.0])).isna().all())

    def test_constant_series_has_no_defined_scale(self):
        self.assertTrue(minmax(pd.Series([7, 7, 7])).isna().all())

    def test_two_values_scale_to_zero_and_one(self):
        self.assertEqual(list(minmax(pd.Series([3, 9]))), [0.0, 1.0])

    def test_infinite_values_are_treated_as_missing(self):
        out = minmax(pd.Series([1.0, np.inf, 3.0, -np.inf]))
        self.assertEqual(out[0], 0.0)
        self.assertEqual(out[2], 1.0)
        self.assertTrue(np.isnan(out[1]) and np.isnan(out[3]))

    def test_non_numeric_strings_become_missing_and_index_is_kept(self):
        out = minmax(pd.Series(["1", "x", "3"], index=[10, 11, 12]))
        self.assertEqual(list(out.index), [10, 11, 12])
        self.assertEqual(out[10], 0.0)
        self.assertTrue(np.isnan(out[11]))
        self.assertEqual(out[12], 1.0)


class DescriptorTests(unittest.TestCase):
    def test_persistence_class_boundaries(self):
        d = pd.Series([9, 10, 29, 30, 59, 60, 90])
        self.assertEqual(list(persistence_class(d)),
                         ["below_threshold", "10-29", "10-29", "30-59", "30-59", "60+", "60+"])

    def test_persistence_class_refuses_missing_active_days(self):
        with self.assertRaises(ValueError):
            persistence_class(pd.Series([12, np.nan]))

    def test_context_flag_is_tri_state(self):
        count = pd.Series([3, 0, np.nan, 0, 2])
        avail = pd.Series([True, True, False, False, True])
        self.assertEqual(list(context_flag(count, avail)),
                         ["present", "none_found", "unknown", "unknown", "present"])

    def test_unknown_context_is_never_reported_as_none_found(self):
        flag = context_flag(pd.Series([0, 0]), pd.Series([False, False]))
        self.assertNotIn("none_found", set(flag))


def _features(n=3, unknown=None, allow=False, active_days=None):
    clusters = make_clusters(n, active_days=active_days)
    osm = make_osm(clusters)
    for cid in unknown or []:
        osm = set_unknown(osm, cid, "failed")
    feats, report = join_clusters_and_osm(clusters, osm, allow_incomplete=allow)
    return feats, report


class ProfileTests(unittest.TestCase):
    def test_no_row_is_dropped_and_raw_values_are_untouched(self):
        feats, _ = _features()
        prof = build_profile(feats)
        self.assertEqual(len(prof), len(feats))
        merged = prof.set_index("cluster_id")
        for _, row in feats.iterrows():
            for col in ("n_industrial_tagged_features", "n_road_features", "nearest_road_m",
                        "nearest_industrial_tagged_m", "active_days"):
                a, b = row[col], merged.loc[row["cluster_id"], col]
                self.assertTrue((pd.isna(a) and pd.isna(b)) or a == b, col)

    def test_no_score_or_rank_columns_exist(self):
        feats, _ = _features()
        prof = build_profile(feats)
        self.assertEqual([c for c in prof.columns if BANNED.search(c)], [])

    def test_flags_and_classes_for_known_clusters(self):
        feats, _ = _features(active_days=[90, 45, 12])
        prof = build_profile(feats).set_index("cluster_id")
        self.assertEqual(prof.loc["TC-00001", "persistence_class"], "60+")
        self.assertEqual(prof.loc["TC-00002", "persistence_class"], "30-59")
        self.assertEqual(prof.loc["TC-00003", "persistence_class"], "10-29")
        self.assertEqual(list(prof["industrial_tagged_in_radius"]), ["none_found", "present", "present"])
        self.assertEqual(list(prof["road_in_radius"]), ["present", "present", "none_found"])
        self.assertTrue((prof["osm_distance_basis"] == DISTANCE_BASIS).all())

    def test_order_is_by_persistence_and_independent_of_input_order(self):
        feats, _ = _features(active_days=[30, 80, 55])
        a = build_profile(feats)
        b = build_profile(feats.iloc[[2, 0, 1]].reset_index(drop=True))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(list(a["active_days"]), [80, 55, 30])

    def test_ties_are_broken_by_observation_count_then_cluster_id(self):
        feats, _ = _features(active_days=[50, 50, 50])  # observation counts are 100, 110, 120
        prof = build_profile(feats.iloc[[2, 1, 0]].reset_index(drop=True))
        self.assertEqual(list(prof["cluster_id"]), ["TC-00003", "TC-00002", "TC-00001"])
        feats["observation_count"] = 100  # now only cluster_id can break the tie
        prof = build_profile(feats.iloc[[2, 1, 0]].reset_index(drop=True))
        self.assertEqual(list(prof["cluster_id"]), ["TC-00001", "TC-00002", "TC-00003"])

    def test_failed_context_cluster_is_kept_with_unknown_flags(self):
        """Audit regression: strongest-persistence cluster with a failed query must not vanish."""
        feats, _ = _features(unknown=["TC-00001"], allow=True)  # TC-00001 has 90 active days
        prof = build_profile(feats)
        self.assertEqual(len(prof), 3)
        first = prof.iloc[0]
        self.assertEqual(first["cluster_id"], "TC-00001")
        self.assertEqual(first["active_days"], 90)
        self.assertEqual(first["osm_status"], "failed")
        self.assertEqual(first["industrial_tagged_in_radius"], "unknown")
        self.assertEqual(first["road_in_radius"], "unknown")
        self.assertTrue(np.isnan(first["n_industrial_tagged_features"]))

    def test_missing_required_column_is_refused(self):
        feats, _ = _features()
        with self.assertRaises(ValueError):
            build_profile(feats.drop(columns=["osm_context_available"]))


class SummaryTests(unittest.TestCase):
    def test_counts_add_up_and_unknown_is_reported_separately(self):
        feats, report = _features(unknown=["TC-00002"], allow=True)
        prof = build_profile(feats)
        s = summarise_profile(prof, report)
        self.assertEqual(s["n_clusters"], 3)
        self.assertEqual(sum(s["persistence_classes"].values()), 3)
        self.assertEqual(sum(s["industrial_tagged_in_radius"].values()), 3)
        self.assertEqual(s["industrial_tagged_in_radius"]["unknown"], 1)
        self.assertEqual(s["osm_context_unknown"], 1)
        self.assertEqual(s["osm_status_counts"], {"ok_features": 2, "failed": 1})
        cross = s["persistence_class_by_industrial_tagged"]
        self.assertEqual(sum(sum(v.values()) for v in cross.values()), 3)
        self.assertEqual(list(cross), CLASS_ORDER)

    def test_summary_has_no_score_keys_and_is_strict_json(self):
        feats, report = _features()
        s = summarise_profile(build_profile(feats), report)
        self.assertEqual([k for k in s if BANNED.search(k)], [])
        json.loads(dumps_strict(s))

    def test_summary_states_method_and_limitations(self):
        feats, report = _features()
        s = summarise_profile(build_profile(feats), report)
        self.assertIn("No weights", s["method"])
        text = " ".join(s["limitations"]).lower()
        for phrase in ("centre point", "'unknown'", "completeness", "what causes"):
            self.assertIn(phrase, text)

    def test_summary_never_claims_industrial_sources(self):
        feats, report = _features()
        text = json.dumps(summarise_profile(build_profile(feats), report)).lower()
        for claim in ("confirmed industrial", "is an industrial", "industrial source detected"):
            self.assertNotIn(claim, text)


class CommandLineTests(unittest.TestCase):
    def _write(self, root, clusters, osm):
        proc = Path(root) / "data" / "processed"
        proc.mkdir(parents=True)
        clusters.to_csv(proc / "persistent_clusters.csv", index=False)
        osm.to_csv(proc / "osm_context.csv", index=False)

    def test_main_writes_profile_and_summary_with_lf_endings(self):
        clusters = make_clusters(3)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, make_osm(clusters))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cluster_profile.main(["--root", tmp, "--skip-verify"]), 0)
            csv_path = Path(tmp) / "data" / "processed" / "cluster_profile.csv"
            json_path = Path(tmp) / "reports" / "cluster_profile_summary.json"
            self.assertNotIn(b"\r\n", csv_path.read_bytes())
            self.assertNotIn(b"\r\n", json_path.read_bytes())
            self.assertEqual(len(pd.read_csv(csv_path)), 3)
            self.assertEqual(json.loads(json_path.read_text())["n_clusters"], 3)

    def test_main_refuses_incomplete_context_unless_allowed(self):
        clusters = make_clusters(3)
        osm = set_unknown(make_osm(clusters), "TC-00001", "failed")
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, osm)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cluster_profile.main(["--root", tmp, "--skip-verify"]), 1)
            self.assertFalse((Path(tmp) / "data" / "processed" / "cluster_profile.csv").exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cluster_profile.main(["--root", tmp, "--skip-verify",
                                                       "--allow-incomplete"]), 0)
            prof = pd.read_csv(Path(tmp) / "data" / "processed" / "cluster_profile.csv")
            self.assertEqual(len(prof), 3)
            self.assertEqual(prof.loc[prof["cluster_id"] == "TC-00001", "industrial_tagged_in_radius"].iloc[0],
                             "unknown")

    def test_main_refuses_stale_osm_file(self):
        clusters = make_clusters(3)
        stale = make_osm(clusters)
        stale.loc[1, "latitude"] += 0.25
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, stale)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cluster_profile.main(["--root", tmp, "--skip-verify"]), 1)


if __name__ == "__main__":
    unittest.main()
