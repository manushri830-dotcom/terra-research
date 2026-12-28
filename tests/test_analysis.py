import _path  # noqa: F401
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from synthetic_context import make_clusters, make_osm, set_unknown
from terra import analysis
from terra.analysis import (IncompleteContextError, JoinIntegrityError, MISSING_RECORD,
                            check_context_semantics, geometry_fingerprint, join_clusters_and_osm,
                            validate_cluster_osm_alignment)


class AlignmentValidationTests(unittest.TestCase):
    def setUp(self):
        self.clusters = make_clusters(3)
        self.osm = make_osm(self.clusters)

    def test_consistent_inputs_pass_and_report_counts(self):
        rep = validate_cluster_osm_alignment(self.clusters, self.osm)
        self.assertEqual(rep["n_matched"], 3)
        self.assertEqual(rep["orphan_osm_ids"], [])
        self.assertEqual(rep["missing_osm_ids"], [])
        self.assertEqual(rep["query_hash_checked"], 3)
        self.assertEqual(rep["query_hash_mismatches"], 0)
        self.assertEqual(rep["radius_m_values"], [1000])

    def test_orphan_osm_record_is_refused_not_silently_dropped(self):
        extra = self.osm.iloc[[0]].copy()
        extra["cluster_id"] = "TC-99999"
        with self.assertRaises(JoinIntegrityError) as cm:
            validate_cluster_osm_alignment(self.clusters, pd.concat([self.osm, extra]))
        self.assertIn("TC-99999", str(cm.exception))

    def test_missing_osm_record_is_reported_not_raised_by_validator(self):
        rep = validate_cluster_osm_alignment(self.clusters, self.osm.iloc[:2])
        self.assertEqual(rep["missing_osm_ids"], ["TC-00003"])

    def test_duplicate_ids_are_refused_in_either_table(self):
        with self.assertRaises(JoinIntegrityError):
            validate_cluster_osm_alignment(pd.concat([self.clusters, self.clusters.iloc[[0]]]), self.osm)
        with self.assertRaises(JoinIntegrityError):
            validate_cluster_osm_alignment(self.clusters, pd.concat([self.osm, self.osm.iloc[[0]]]))

    def test_null_or_padded_ids_are_refused(self):
        bad = self.clusters.copy()
        bad.loc[0, "cluster_id"] = None
        with self.assertRaises(JoinIntegrityError):
            validate_cluster_osm_alignment(bad, self.osm)
        padded = self.osm.copy()
        padded.loc[0, "cluster_id"] = " TC-00001"
        with self.assertRaises(JoinIntegrityError):
            validate_cluster_osm_alignment(self.clusters, padded)

    def test_missing_required_column_is_refused(self):
        with self.assertRaises(JoinIntegrityError):
            validate_cluster_osm_alignment(self.clusters.drop(columns=["latitude"]), self.osm)
        with self.assertRaises(JoinIntegrityError):
            validate_cluster_osm_alignment(self.clusters, self.osm.drop(columns=["query_hash"]))

    def test_same_id_different_place_is_refused(self):
        stale = self.osm.copy()
        stale.loc[0, "latitude"] += 0.5
        with self.assertRaises(JoinIntegrityError) as cm:
            validate_cluster_osm_alignment(self.clusters, stale)
        self.assertIn("TC-00001", str(cm.exception))
        self.assertIn("coordinates", str(cm.exception))

    def test_id_drift_after_rerunning_with_other_parameters_is_caught(self):
        """Cluster ids are rank labels: a re-run can give TC-00001 to a different place."""
        osm_from_old_run = make_osm(self.clusters)
        rerun = self.clusters.copy()
        rerun.loc[0, ["latitude", "longitude", "n_cells"]] = [25.5, 75.5, 7]  # new TC-00001
        with self.assertRaises(JoinIntegrityError) as cm:
            validate_cluster_osm_alignment(rerun, osm_from_old_run)
        self.assertIn("TC-00001", str(cm.exception))

    def test_n_cells_mismatch_is_refused(self):
        bad = self.osm.copy()
        bad.loc[1, "n_cells"] = 99
        with self.assertRaises(JoinIntegrityError) as cm:
            validate_cluster_osm_alignment(self.clusters, bad)
        self.assertIn("n_cells", str(cm.exception))

    def test_query_hash_mismatch_is_refused(self):
        bad = self.osm.copy()
        bad.loc[2, "query_hash"] = "0" * 64
        with self.assertRaises(JoinIntegrityError) as cm:
            validate_cluster_osm_alignment(self.clusters, bad)
        self.assertIn("query_hash", str(cm.exception))

    def test_row_order_does_not_matter(self):
        shuffled = self.osm.iloc[[2, 0, 1]].reset_index(drop=True)
        feats_a, _ = join_clusters_and_osm(self.clusters, self.osm)
        feats_b, _ = join_clusters_and_osm(self.clusters, shuffled)
        pd.testing.assert_frame_equal(feats_a, feats_b)

    def test_mixed_radius_and_duplicate_coordinates_raise_warnings(self):
        osm = self.osm.copy()
        osm.loc[1, "radius_m"] = 500
        osm.loc[1, "query_hash"] = make_osm(self.clusters, radius_m=500).loc[1, "query_hash"]
        rep = validate_cluster_osm_alignment(self.clusters, osm)
        self.assertTrue(any("radius" in w for w in rep["warnings"]))
        dup = self.clusters.copy()
        dup.loc[1, ["latitude", "longitude"]] = dup.loc[0, ["latitude", "longitude"]].values
        osm_dup = make_osm(dup)
        rep = validate_cluster_osm_alignment(dup, osm_dup)
        self.assertTrue(any("identical coordinates" in w for w in rep["warnings"]))

    def test_inputs_are_not_modified(self):
        c0, o0 = self.clusters.copy(), self.osm.copy()
        join_clusters_and_osm(self.clusters, self.osm)
        pd.testing.assert_frame_equal(self.clusters, c0)
        pd.testing.assert_frame_equal(self.osm, o0)


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.clusters = make_clusters(3)
        self.osm = make_osm(self.clusters)

    def test_happy_path_one_row_per_cluster_and_clean_schema(self):
        feats, rep = join_clusters_and_osm(self.clusters, self.osm)
        self.assertEqual(list(feats["cluster_id"]), list(self.clusters["cluster_id"]))
        for gone in ("_merge", "cluster_label", "latitude_osm", "latitude_cluster", "n_cells_osm"):
            self.assertNotIn(gone, feats.columns)
        for kept in ("osm_status", "osm_query_hash", "osm_radius_m", "osm_queried_utc",
                     "osm_context_available", "geometry_fingerprint"):
            self.assertIn(kept, feats.columns)
        self.assertTrue(feats["osm_context_available"].all())
        self.assertEqual(rep["osm_status_counts"], {"ok_features": 3})

    def test_context_values_pass_through_unchanged(self):
        feats, _ = join_clusters_and_osm(self.clusters, self.osm)
        self.assertEqual(list(feats["n_industrial_tagged_features"]), [0, 3, 1])
        self.assertTrue(np.isnan(feats.loc[0, "nearest_industrial_tagged_m"]))
        self.assertEqual(feats.loc[1, "nearest_industrial_tagged_m"], 120.0)

    def test_failed_query_is_refused_by_default(self):
        osm = set_unknown(self.osm, "TC-00001", "failed")
        with self.assertRaises(IncompleteContextError) as cm:
            join_clusters_and_osm(self.clusters, osm)
        self.assertIn("TC-00001", str(cm.exception))
        self.assertIn("not 'none found'", str(cm.exception))

    def test_failed_query_kept_and_flagged_when_incomplete_allowed(self):
        """Audit regression: the cluster with the strongest persistence must not vanish."""
        osm = set_unknown(self.osm, "TC-00001", "failed")
        feats, rep = join_clusters_and_osm(self.clusters, osm, allow_incomplete=True)
        row = feats[feats["cluster_id"] == "TC-00001"].iloc[0]
        self.assertEqual(len(feats), 3)
        self.assertEqual(row["active_days"], 90)
        self.assertEqual(row["osm_status"], "failed")
        self.assertFalse(row["osm_context_available"])
        self.assertTrue(np.isnan(row["n_industrial_tagged_features"]))  # NaN, not 0
        self.assertTrue(np.isnan(row["n_road_features"]))
        self.assertEqual(rep["n_context_unknown"], 1)

    def test_not_attempted_row_is_unknown_and_hash_check_is_skipped(self):
        osm = set_unknown(self.osm, "TC-00002", "not_attempted")
        feats, rep = join_clusters_and_osm(self.clusters, osm, allow_incomplete=True)
        self.assertEqual(feats.loc[1, "osm_status"], "not_attempted")
        self.assertEqual(rep["query_hash_checked"], 2)

    def test_missing_osm_record_is_flagged_never_dropped(self):
        with self.assertRaises(IncompleteContextError):
            join_clusters_and_osm(self.clusters, self.osm.iloc[:2])
        feats, rep = join_clusters_and_osm(self.clusters, self.osm.iloc[:2], allow_incomplete=True)
        self.assertEqual(len(feats), 3)
        self.assertEqual(feats.loc[2, "osm_status"], MISSING_RECORD)
        self.assertFalse(feats.loc[2, "osm_context_available"])
        self.assertTrue(np.isnan(feats.loc[2, "n_industrial_tagged_features"]))
        self.assertEqual(rep["osm_status_counts"], {"ok_features": 2, MISSING_RECORD: 1})

    def test_invalid_status_value_is_refused(self):
        osm = self.osm.copy()
        osm.loc[0, "status"] = "ok"
        with self.assertRaises(JoinIntegrityError):
            join_clusters_and_osm(self.clusters, osm)

    def test_ok_no_features_with_zero_counts_is_available_context(self):
        osm = self.osm.copy()
        osm.loc[0, ["status", "n_elements", "n_industrial_tagged_features", "n_road_features"]] = \
            ["ok_no_features", 0, 0, 0]
        osm.loc[0, ["nearest_industrial_tagged_m", "nearest_road_m"]] = np.nan
        feats, _ = join_clusters_and_osm(self.clusters, osm)
        self.assertTrue(feats.loc[0, "osm_context_available"])
        self.assertEqual(feats.loc[0, "n_road_features"], 0)

    def test_geometry_fingerprint_ignores_cluster_id(self):
        a = geometry_fingerprint(20.123456, 80.654321, 2)
        self.assertEqual(a, geometry_fingerprint(20.123456, 80.654321, 2))
        self.assertNotEqual(a, geometry_fingerprint(20.123456, 80.654321, 3))
        self.assertNotEqual(a, geometry_fingerprint(20.123457, 80.654321, 2))
        self.assertEqual(len(a), 12)
        feats, _ = join_clusters_and_osm(self.clusters, self.osm)
        self.assertEqual(feats.loc[0, "geometry_fingerprint"], a)


class ContextSemanticsTests(unittest.TestCase):
    def _features(self):
        feats, _ = join_clusters_and_osm(make_clusters(3), make_osm(make_clusters(3)))
        return feats

    def test_consistent_features_pass(self):
        check_context_semantics(self._features())

    def test_zero_count_with_a_distance_is_refused(self):
        f = self._features()
        f.loc[0, "nearest_industrial_tagged_m"] = 50.0  # count is 0
        with self.assertRaises(JoinIntegrityError):
            check_context_semantics(f)

    def test_positive_count_without_a_distance_is_refused(self):
        f = self._features()
        f.loc[1, "nearest_industrial_tagged_m"] = np.nan  # count is 3
        with self.assertRaises(JoinIntegrityError):
            check_context_semantics(f)

    def test_unknown_row_carrying_a_zero_is_refused(self):
        clusters = make_clusters(3)
        osm = set_unknown(make_osm(clusters), "TC-00001", "failed")
        osm.loc[0, "n_road_features"] = 0  # 'unknown' must never be stored as 'none found'
        with self.assertRaises(JoinIntegrityError):
            join_clusters_and_osm(clusters, osm, allow_incomplete=True)


class CommandLineTests(unittest.TestCase):
    def _write(self, root, clusters, osm):
        proc = Path(root) / "data" / "processed"
        proc.mkdir(parents=True)
        clusters.to_csv(proc / "persistent_clusters.csv", index=False)
        osm.to_csv(proc / "osm_context.csv", index=False)

    def test_main_writes_feature_table_with_lf_endings(self):
        clusters = make_clusters(3)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, make_osm(clusters))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analysis.main(["--root", tmp, "--skip-verify"]), 0)
            raw = (Path(tmp) / "data" / "processed" / "cluster_features.csv").read_bytes()
            self.assertNotIn(b"\r\n", raw)
            self.assertEqual(len(pd.read_csv(Path(tmp) / "data" / "processed" / "cluster_features.csv")), 3)

    def test_main_returns_error_for_stale_osm_file(self):
        clusters = make_clusters(3)
        stale = make_osm(clusters)
        stale.loc[0, "longitude"] += 1.0
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, stale)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(analysis.main(["--root", tmp, "--skip-verify"]), 1)
            self.assertIn("TC-00001", err.getvalue())
            self.assertFalse((Path(tmp) / "data" / "processed" / "cluster_features.csv").exists())

    def test_main_returns_error_when_context_incomplete_unless_allowed(self):
        clusters = make_clusters(3)
        osm = set_unknown(make_osm(clusters), "TC-00003", "failed")
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, osm)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(analysis.main(["--root", tmp, "--skip-verify"]), 1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analysis.main(["--root", tmp, "--skip-verify", "--allow-incomplete"]), 0)

    def test_main_returns_error_when_files_are_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(analysis.main(["--root", tmp, "--skip-verify"]), 1)


if __name__ == "__main__":
    unittest.main()
