import _path  # noqa: F401
import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from synthetic_context import make_clusters, make_osm
from terra import labelling
from terra.analysis import join_clusters_and_osm
from terra.cluster_profile import build_profile
from terra.labelling import (CATEGORIES, LabelSheetError, SHEET_COLUMNS, build_sheet, draw_sample,
                             evaluate_labels, parse_labels, read_sheet, wilson_interval)

BANNED = re.compile(r"score|rank|priorit|likel|probab", re.IGNORECASE)


def _profile(n=45):
    """n clusters, one third in each persistence class."""
    days = ([75, 40, 15] * n)[:n]
    clusters = make_clusters(n, active_days=days)
    osm = make_osm(clusters)
    feats, _ = join_clusters_and_osm(clusters, osm)
    return build_profile(feats), clusters, osm


def _filled(sheet: pd.DataFrame, cats=None, conf="2") -> pd.DataFrame:
    s = sheet.copy()
    cats = cats or ["industrial_looking", "farmland_vegetation", "built_up_residential"]
    for i in range(len(s)):
        s.loc[i, "visible_category"] = cats[i % len(cats)]
        s.loc[i, "confidence_1_to_3"] = conf
    return s


class WilsonTests(unittest.TestCase):
    def test_known_values(self):
        lo, hi = wilson_interval(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)
        lo, hi = wilson_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=3)
        lo, hi = wilson_interval(10, 10)
        self.assertAlmostEqual(lo, 0.7225, places=3)
        self.assertEqual(hi, 1.0)

    def test_no_observations_gives_none(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_interval_contains_the_estimate_and_stays_in_unit_range(self):
        for n in range(1, 40):
            for x in range(0, n + 1):
                lo, hi = wilson_interval(x, n)
                self.assertTrue(0.0 <= lo <= x / n <= hi <= 1.0)


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.profile, _, _ = _profile(45)

    def test_stratified_equal_allocation(self):
        sample, warnings = draw_sample(self.profile, per_class=5)
        self.assertEqual(warnings, [])
        self.assertEqual(sample["persistence_class"].value_counts().to_dict(),
                         {"60+": 5, "30-59": 5, "10-29": 5})
        self.assertTrue(sample["cluster_id"].is_unique)

    def test_draw_is_deterministic_and_independent_of_row_order(self):
        a, _ = draw_sample(self.profile, 5, seed=7)
        b, _ = draw_sample(self.profile.sample(frac=1, random_state=3).reset_index(drop=True), 5, seed=7)
        self.assertEqual(list(a["cluster_id"]), list(b["cluster_id"]))

    def test_different_seed_gives_different_sample(self):
        a, _ = draw_sample(self.profile, 5, seed=1)
        b, _ = draw_sample(self.profile, 5, seed=2)
        self.assertNotEqual(set(a["cluster_id"]), set(b["cluster_id"]))

    def test_draw_depends_on_geometry_not_on_cluster_id(self):
        a, _ = draw_sample(self.profile, 5, seed=11)
        relabelled = self.profile.copy()
        relabelled["cluster_id"] = ["ZZ-" + c[3:] [::-1] for c in relabelled["cluster_id"]]  # new labels
        b, _ = draw_sample(relabelled, 5, seed=11)
        self.assertEqual(set(a["geometry_fingerprint"]), set(b["geometry_fingerprint"]))

    def test_small_stratum_takes_everything_and_warns(self):
        small = self.profile[~((self.profile["persistence_class"] == "60+") &
                               (self.profile.index % 3 != 0))]
        sample, warnings = draw_sample(small, per_class=12)
        self.assertTrue(any("60+" in w for w in warnings))
        self.assertLessEqual(int((sample["persistence_class"] == "60+").sum()), 12)

    def test_rows_are_mixed_across_classes(self):
        sample, _ = draw_sample(self.profile, 5, seed=3)
        order = list(sample["persistence_class"])
        self.assertNotEqual(order, sorted(order))
        self.assertNotEqual(order, sorted(order, reverse=True))

    def test_missing_columns_or_bad_size_are_refused(self):
        with self.assertRaises(ValueError):
            draw_sample(self.profile.drop(columns=["geometry_fingerprint"]), 5)
        with self.assertRaises(ValueError):
            draw_sample(self.profile, 0)

    def test_label_ids_are_sequential(self):
        sample, _ = draw_sample(self.profile, 5)
        self.assertEqual(list(sample["label_id"]), [f"L{i:02d}" for i in range(1, 16)])


class BlindSheetTests(unittest.TestCase):
    def test_sheet_has_only_the_allowed_columns_and_blank_answers(self):
        profile, _, _ = _profile(45)
        sample, _ = draw_sample(profile, 5)
        sheet = build_sheet(sample)
        self.assertEqual(list(sheet.columns), SHEET_COLUMNS)
        for col in ("visible_category", "confidence_1_to_3", "imagery_date_seen", "notes"):
            self.assertTrue((sheet[col] == "").all())

    def test_nothing_that_could_unblind_the_labeller_is_in_the_sheet(self):
        profile, _, _ = _profile(45)
        sample, _ = draw_sample(profile, 5)
        text = build_sheet(sample).to_csv(index=False).lower()
        for hidden in ("present", "none_found", "unknown", "60+", "30-59", "10-29", "type2",
                       "night", "frp", "active", "persistence", "industrial"):
            self.assertNotIn(hidden, text)

    def test_links_are_built_from_coordinates(self):
        profile, _, _ = _profile(45)
        sheet = build_sheet(draw_sample(profile, 2)[0])
        row = sheet.iloc[0]
        self.assertIn(f"center={row['latitude']:.6f},{row['longitude']:.6f}", row["satellite_url"])
        self.assertIn("basemap=satellite", row["satellite_url"])
        self.assertIn(f"17/{row['latitude']:.6f}/{row['longitude']:.6f}", row["osm_url"])


class ParseTests(unittest.TestCase):
    def setUp(self):
        profile, _, _ = _profile(45)
        self.sheet = build_sheet(draw_sample(profile, 4)[0])

    def test_blank_rows_are_unlabelled_not_errors(self):
        parsed = parse_labels(self.sheet)
        self.assertFalse(parsed["labelled"].any())

    def test_messy_spellings_are_normalised(self):
        s = self.sheet.copy()
        s.loc[0, ["visible_category", "confidence_1_to_3"]] = ["Industrial looking", "3"]
        s.loc[1, ["visible_category", "confidence_1_to_3"]] = [" waste-landfill ", "2.0"]
        parsed = parse_labels(s)
        self.assertEqual(list(parsed.loc[:1, "category"]), ["industrial_looking", "waste_landfill"])
        self.assertEqual(list(parsed.loc[:1, "confidence"]), [3, 2])

    def test_unknown_category_is_refused_with_the_row_named(self):
        s = self.sheet.copy()
        s.loc[2, ["visible_category", "confidence_1_to_3"]] = ["factory", "2"]
        with self.assertRaises(LabelSheetError) as cm:
            parse_labels(s)
        self.assertIn(s.loc[2, "label_id"], str(cm.exception))
        self.assertIn("factory", str(cm.exception))

    def test_missing_or_invalid_confidence_is_refused(self):
        for bad in ("", "0", "4", "high", "1.5"):
            s = self.sheet.copy()
            s.loc[0, ["visible_category", "confidence_1_to_3"]] = ["water_other", bad]
            with self.assertRaises(LabelSheetError, msg=bad):
                parse_labels(s)

    def test_read_sheet_handles_bom_whitespace_crlf_and_case_of_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.csv"
            text = self.sheet.to_csv(index=False, lineterminator="\r\n").replace("label_id", " Label_ID ", 1)
            p.write_text(text, encoding="utf-8-sig")
            out = read_sheet(p)
            self.assertEqual(list(out["label_id"])[0], "L1" if len(self.sheet) < 10 else "L01")

    def test_read_sheet_refuses_missing_columns_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.csv"
            self.sheet.drop(columns=["notes"]).to_csv(p, index=False)
            with self.assertRaises(LabelSheetError):
                read_sheet(p)
            dup = pd.concat([self.sheet, self.sheet.iloc[[0]]])
            dup.to_csv(p, index=False)
            with self.assertRaises(LabelSheetError):
                read_sheet(p)
            with self.assertRaises(LabelSheetError):
                read_sheet(Path(tmp) / "nope.csv")


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.profile, _, _ = _profile(45)
        self.sample, _ = draw_sample(self.profile, 6, seed=5)
        self.sheet = build_sheet(self.sample).astype(str)  # sheets read from CSV are all text
        self.meta = {"seed": 5, "per_class": 6}

    def test_counts_and_crosstab_are_correct_on_a_known_sheet(self):
        s = _filled(self.sheet)
        res = evaluate_labels(s, self.profile, self.meta)
        self.assertEqual(res["n_labelled"], 18)
        self.assertEqual(sum(res["category_counts"].values()), 18)
        self.assertEqual(res["category_counts"]["industrial_looking"], 6)
        cross = res["category_by_industrial_type_osm_flag"]
        self.assertEqual(sum(sum(v.values()) for v in cross.values()), 18)
        # recompute the industrial-looking x present cell independently
        flags = self.profile.set_index("cluster_id")["industrial_tagged_in_radius"]
        expected = sum(1 for i, cid in enumerate(s["cluster_id"])
                       if s.loc[i, "visible_category"] == "industrial_looking" and flags[cid] == "present")
        self.assertEqual(cross["industrial_looking"]["present"], expected)
        cmp_ = res["comparison"]
        self.assertEqual(cmp_["industrial_looking"]["n"], 6)
        self.assertEqual(cmp_["all_labelled_clusters_base_rate"]["n"], 18)

    def test_partially_filled_sheet_reports_unlabelled(self):
        s = _filled(self.sheet)
        s.loc[:4, ["visible_category", "confidence_1_to_3"]] = ""
        res = evaluate_labels(s, self.profile, self.meta)
        self.assertEqual((res["n_labelled"], res["n_unlabelled"]), (13, 5))

    def test_rows_noted_seen_before_are_counted(self):
        s = _filled(self.sheet)
        s.loc[0, "notes"] = "Seen before on the map"
        s.loc[1, "notes"] = "chimney visible"
        s.loc[2, "notes"] = "SEEN BEFORE"
        s.loc[3, ["visible_category", "confidence_1_to_3", "notes"]] = ["", "", "seen before"]  # unlabelled
        res = evaluate_labels(s, self.profile, self.meta)
        self.assertEqual(res["n_rows_noted_seen_before"], 2)

    def test_result_is_strict_json_and_states_its_limits(self):
        res = evaluate_labels(_filled(self.sheet), self.profile, self.meta)
        json.loads(labelling.dumps_strict(res))
        self.assertEqual([k for k in res if BANNED.search(k)], [])
        text = " ".join(res["limitations"]).lower()
        for phrase in ("single labeller", "not ground truth", "equal allocation", "does not identify"):
            self.assertIn(phrase, text)

    def test_stale_cluster_ids_are_refused(self):
        s = _filled(self.sheet)
        s.loc[0, "cluster_id"] = "TC-99999"
        with self.assertRaises(LabelSheetError) as cm:
            evaluate_labels(s, self.profile, self.meta)
        self.assertIn("TC-99999", str(cm.exception))

    def test_ids_that_moved_to_a_different_place_are_refused(self):
        s = _filled(self.sheet)
        s.loc[0, "latitude"] = str(float(s.loc[0, "latitude"]) + 0.5)
        with self.assertRaises(LabelSheetError) as cm:
            evaluate_labels(s, self.profile, self.meta)
        self.assertIn("no longer match", str(cm.exception))

    def test_small_coordinate_rounding_from_a_spreadsheet_is_tolerated(self):
        s = _filled(self.sheet)
        s["latitude"] = s["latitude"].astype(float).round(5).astype(str)
        evaluate_labels(s, self.profile, self.meta)

    def test_sheet_that_is_not_the_recorded_sample_is_refused(self):
        s = _filled(self.sheet)
        other = [c for c in self.profile["cluster_id"] if c not in set(s["cluster_id"])][0]
        row = self.profile.set_index("cluster_id").loc[other]
        s.loc[0, ["cluster_id", "latitude", "longitude"]] = [other, str(row["latitude"]), str(row["longitude"])]
        with self.assertRaises(LabelSheetError) as cm:
            evaluate_labels(s, self.profile, self.meta)
        self.assertIn("not the sample", str(cm.exception))

    def test_unknown_context_clusters_are_excluded_from_rates_and_counted(self):
        s = _filled(self.sheet)
        prof = self.profile.copy()
        prof.loc[prof["cluster_id"] == s.loc[0, "cluster_id"], "industrial_tagged_in_radius"] = "unknown"
        res = evaluate_labels(s, prof, self.meta)
        self.assertEqual(res["comparison"]["clusters_with_unknown_osm_context_excluded"], 1)
        self.assertEqual(res["comparison"]["all_labelled_clusters_base_rate"]["n"], 17)

    def test_empty_comparison_groups_give_null_not_errors(self):
        s = _filled(self.sheet, cats=["farmland_vegetation"])
        res = evaluate_labels(s, self.profile, self.meta)
        self.assertEqual(res["comparison"]["industrial_looking"]["n"], 0)
        self.assertIsNone(res["comparison"]["industrial_looking"]["proportion"])
        self.assertIsNone(res["comparison"]["industrial_looking"]["wilson95"])


class CommandLineTests(unittest.TestCase):
    def _root(self, tmp, n=45):
        clusters = make_clusters(n, active_days=([75, 40, 15] * n)[:n])
        proc = Path(tmp) / "data" / "processed"
        proc.mkdir(parents=True)
        clusters.to_csv(proc / "persistent_clusters.csv", index=False)
        make_osm(clusters).to_csv(proc / "osm_context.csv", index=False)
        return tmp

    def _run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = labelling.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_draw_writes_sheet_protocol_and_metadata_with_lf_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            code, _, _ = self._run("draw", "--root", root, "--skip-verify", "--per-class", "5")
            self.assertEqual(code, 0)
            d = Path(root) / "labelling"
            self.assertEqual(len(read_sheet(d / "labelling_sheet.csv")), 15)
            self.assertNotIn(b"\r\n", (d / "labelling_sheet.csv").read_bytes())
            self.assertIn("Stay blind", (d / "PROTOCOL.md").read_text(encoding="utf-8"))
            meta = json.loads((d / "sample_metadata.json").read_text())
            self.assertEqual((meta["seed"], meta["per_class"], meta["n_sampled"]), (2026, 5, 15))

    def test_draw_never_overwrites_work_unless_forced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            self._run("draw", "--root", root, "--skip-verify", "--per-class", "5")
            sheet = Path(root) / "labelling" / "labelling_sheet.csv"
            s = read_sheet(sheet)
            s.loc[0, ["visible_category", "confidence_1_to_3"]] = ["water_other", "3"]
            s.to_csv(sheet, index=False, encoding="utf-8-sig")
            code, _, err = self._run("draw", "--root", root, "--skip-verify", "--per-class", "5")
            self.assertEqual(code, 1)
            self.assertIn("Not overwriting", err)
            self.assertEqual(read_sheet(sheet).loc[0, "visible_category"], "water_other")  # intact
            self.assertEqual(self._run("draw", "--root", root, "--skip-verify", "--per-class", "5", "--force")[0], 0)
            self.assertEqual(read_sheet(sheet).loc[0, "visible_category"], "")  # forced reset

    def test_evaluate_end_to_end_and_writes_strict_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            self._run("draw", "--root", root, "--skip-verify", "--per-class", "5")
            sheet = Path(root) / "labelling" / "labelling_sheet.csv"
            _filled(read_sheet(sheet)).to_csv(sheet, index=False, encoding="utf-8-sig", lineterminator="\r\n")
            code, out, _ = self._run("evaluate", "--root", root, "--skip-verify")
            self.assertEqual(code, 0)
            self.assertIn("base rate", out)
            summary = json.loads((Path(root) / "reports" / "labelling_summary.json").read_text())
            self.assertEqual(summary["n_labelled"], 15)
            self.assertIn("matches a fresh draw", summary["sample_check"])

    def test_evaluate_refuses_a_bad_sheet_and_a_missing_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            self.assertEqual(self._run("evaluate", "--root", root, "--skip-verify")[0], 1)  # no sheet yet
            self._run("draw", "--root", root, "--skip-verify", "--per-class", "5")
            sheet = Path(root) / "labelling" / "labelling_sheet.csv"
            s = read_sheet(sheet)
            s.loc[0, ["visible_category", "confidence_1_to_3"]] = ["spaceship", "2"]
            s.to_csv(sheet, index=False, encoding="utf-8-sig")
            code, _, err = self._run("evaluate", "--root", root, "--skip-verify")
            self.assertEqual(code, 1)
            self.assertIn("spaceship", err)
            self.assertFalse((Path(root) / "reports" / "labelling_summary.json").exists())

    def test_categories_in_protocol_match_the_code(self):
        for cat in CATEGORIES:
            self.assertIn(f"`{cat}`", labelling.PROTOCOL)


if __name__ == "__main__":
    unittest.main()
