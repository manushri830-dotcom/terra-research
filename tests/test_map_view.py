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
from terra import map_view
from terra.analysis import join_clusters_and_osm
from terra.cluster_profile import build_profile
from terra.map_view import build_meta, build_records, load_leaflet, render_html

BANNED_KEY = re.compile(r"score|rank|priorit|likel|probab|dist|_m$", re.IGNORECASE)
DATA_BLOCK = re.compile(r'<script type="application/json" id="terra-data">(.*?)</script>', re.S)


def _profile(n=3, unknown=None, tags=True):
    clusters = make_clusters(n)
    osm = make_osm(clusters)
    if tags:
        osm["industrial_tag_counts_json"] = '{"man_made=chimney": 2, "landuse=industrial": 5}'
        osm["landuse_counts_json"] = '{"residential": 4, "quarry": 2}'
    for cid in unknown or []:
        osm = set_unknown(osm, cid, "failed")
    feats, report = join_clusters_and_osm(clusters, osm, allow_incomplete=bool(unknown))
    return build_profile(feats), report


def _payload(html: str) -> dict:
    return json.loads(DATA_BLOCK.search(html).group(1))


def _render(records, meta):
    return render_html(records, meta, "/*js*/", "/*css*/")


class RecordTests(unittest.TestCase):
    def test_one_record_per_cluster_and_values_pass_through(self):
        prof, _ = _profile()
        recs = build_records(prof)
        self.assertEqual(len(recs), len(prof))
        by_id = {r["id"]: r for r in recs}
        self.assertEqual(by_id["TC-00001"]["days"], 90)
        self.assertEqual(by_id["TC-00001"]["cls"], "60+")
        self.assertEqual(by_id["TC-00002"]["ind"], "present")
        self.assertEqual(by_id["TC-00001"]["ind"], "none_found")
        self.assertEqual(by_id["TC-00003"]["road"], "none_found")
        self.assertAlmostEqual(by_id["TC-00001"]["lat"], 20.123456, places=6)

    def test_records_carry_no_scores_ranks_or_distances(self):
        prof, _ = _profile()
        for rec in build_records(prof):
            self.assertEqual([k for k in rec if BANNED_KEY.search(k)], [])

    def test_unknown_context_is_flagged_and_values_are_null(self):
        prof, _ = _profile(unknown=["TC-00002"])
        rec = {r["id"]: r for r in build_records(prof)}["TC-00002"]
        self.assertFalse(rec["avail"])
        self.assertEqual(rec["osm"], "failed")
        self.assertEqual((rec["ind"], rec["road"]), ("unknown", "unknown"))
        self.assertIsNone(rec["n_ind"])
        self.assertIsNone(rec["n_road"])
        self.assertIsNone(rec["ind_tags"])

    def test_records_are_strict_json(self):
        prof, _ = _profile(unknown=["TC-00003"])
        prof.loc[0, "mean_frp"] = np.nan
        recs = build_records(prof)
        json.dumps(recs, allow_nan=False)
        self.assertIsNone({r["id"]: r for r in recs}["TC-00001"]["frp"])

    def test_tag_counts_are_sorted_and_truncated(self):
        prof, _ = _profile()
        prof["industrial_tag_counts_json"] = json.dumps({f"t{i}": i for i in range(1, 15)})
        rec = build_records(prof)[0]
        self.assertEqual(len(rec["ind_tags"]), map_view.TOP_TAGS)
        self.assertEqual(rec["ind_tags"][0], ["t14", 14])
        counts = [c for _, c in rec["ind_tags"]]
        self.assertEqual(counts, sorted(counts, reverse=True))

    def test_malformed_tag_json_becomes_null(self):
        prof, _ = _profile()
        prof["industrial_tag_counts_json"] = "{not json"
        self.assertIsNone(build_records(prof)[0]["ind_tags"])


class MetaTests(unittest.TestCase):
    def test_window_dates_come_from_the_data_not_constants(self):
        prof, report = _profile()
        prof["first_detection"] = ["2026-02-03", "2026-01-15", "2026-02-20"]
        prof["last_detection"] = ["2026-03-01", "2026-03-20", "2026-02-28"]
        meta = build_meta(prof, report, 10)
        self.assertEqual((meta["first_detection"], meta["last_detection"]), ("2026-01-15", "2026-03-20"))
        self.assertEqual(meta["min_active_days"], 10)

    def test_counts_and_radius(self):
        prof, report = _profile(unknown=["TC-00001"])
        meta = build_meta(prof, report)
        self.assertEqual(meta["n_clusters"], 3)
        self.assertEqual(meta["n_context_unknown"], 1)
        self.assertEqual(meta["osm_radius_m"], 1000)
        self.assertEqual(meta["osm_queried_utc"], "2026-10-25")


class RenderTests(unittest.TestCase):
    def setUp(self):
        prof, report = _profile()
        self.records = build_records(prof)
        self.meta = build_meta(prof, report, 10)
        self.html = _render(self.records, self.meta)

    def test_embedded_data_round_trips(self):
        payload = _payload(self.html)
        self.assertEqual(payload["clusters"], self.records)
        self.assertEqual(payload["meta"]["n_clusters"], 3)

    def test_no_placeholder_is_left_behind(self):
        for token in ("__LEAFLET_CSS__", "__LEAFLET_JS__", "__TERRA_DATA__"):
            self.assertNotIn(token, self.html)

    def test_page_states_what_it_does_not_claim(self):
        for phrase in ("does not identify or confirm what causes any detection",
                       "No score or ranking is computed",
                       "never the same as",
                       "not independently validated"):
            self.assertIn(phrase, self.html)

    def test_page_makes_no_attribution_or_priority_claims(self):
        low = self.html.lower()
        for bad in ("priority", "most likely", "probable source", "confirmed source",
                    "identified industrial", "industrial source"):
            self.assertNotIn(bad, low)

    def test_data_cannot_break_out_of_the_script_element(self):
        evil = "</script><script>window.__pwned=1</script><img src=x onerror=alert(1)>"
        recs = [dict(self.records[0], id=evil, ind_tags=[[evil, 3]])]
        html = _render(recs, dict(self.meta, osm_queried_utc=evil))
        self.assertEqual(html.lower().count("</script"), 3)  # leaflet, data, app: nothing extra
        self.assertNotIn("<img src=x", html)
        self.assertEqual(_payload(html)["clusters"][0]["id"], evil)  # still intact as data

    def test_popup_links_are_built_from_numeric_coordinates_and_open_safely(self):
        self.assertIn("api=1&map_action=map&center=", self.html)
        self.assertIn("basemap=satellite", self.html)
        self.assertIn("openstreetmap.org/#map=17/", self.html)
        self.assertIn("noopener noreferrer", self.html)
        self.assertIn("c.lat.toFixed(6)", self.html)  # numbers only; ids and tags never enter a URL

    def test_popup_is_built_with_text_nodes_not_html_strings(self):
        self.assertIn("textContent", self.html)
        self.assertNotIn("innerHTML", self.html)
        self.assertNotIn("document.write", self.html)

    def test_nan_or_infinity_in_the_data_is_refused_not_written(self):
        for bad in (float("nan"), float("inf")):
            recs = [dict(self.records[0], frp=bad)]
            with self.assertRaises(ValueError):
                _render(recs, self.meta)

    def test_rendering_is_deterministic(self):
        self.assertEqual(self.html, _render(self.records, self.meta))

    def test_empty_cluster_list_renders(self):
        meta = dict(self.meta, n_clusters=0, first_detection=None, last_detection=None)
        html = _render([], meta)
        self.assertEqual(_payload(html)["clusters"], [])

    def test_leaflet_script_with_closing_tag_is_refused(self):
        with self.assertRaises(ValueError):
            render_html(self.records, self.meta, "x</script>y", "")


class BundledLeafletTests(unittest.TestCase):
    def test_bundled_files_are_the_expected_version_and_licensed(self):
        js, css = load_leaflet()
        self.assertIn("Leaflet 1.9.4", js[:300])
        self.assertIn("circleMarker", js)
        self.assertIn(".leaflet-container", css)
        self.assertNotIn("</script", js.lower())
        self.assertTrue((map_view.ASSET_DIR / "LICENSE.txt").exists())
        self.assertIn("BSD 2-Clause", (map_view.ASSET_DIR / "LICENSE.txt").read_text())
        self.assertIn("integrity", (map_view.ASSET_DIR / "SOURCE.txt").read_text())


class CommandLineTests(unittest.TestCase):
    def _write(self, root, clusters, osm):
        proc = Path(root) / "data" / "processed"
        proc.mkdir(parents=True)
        clusters.to_csv(proc / "persistent_clusters.csv", index=False)
        osm.to_csv(proc / "osm_context.csv", index=False)

    def test_main_writes_a_single_lf_html_file_with_every_cluster(self):
        clusters = make_clusters(3)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, make_osm(clusters))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(map_view.main(["--root", tmp, "--skip-verify"]), 0)
            raw = (Path(tmp) / "reports" / "terra_map.html").read_bytes()
            self.assertNotIn(b"\r\n", raw)
            ids = [c["id"] for c in _payload(raw.decode("utf-8"))["clusters"]]
            self.assertEqual(sorted(ids), ["TC-00001", "TC-00002", "TC-00003"])

    def test_main_reads_threshold_from_the_run_manifest(self):
        clusters = make_clusters(3)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, make_osm(clusters))
            (Path(tmp) / "reports").mkdir()
            (Path(tmp) / "reports" / "run_manifest.json").write_text(
                json.dumps({"params": {"min_active_days": 12}}))
            with contextlib.redirect_stdout(io.StringIO()):
                map_view.main(["--root", tmp, "--skip-verify"])
            html = (Path(tmp) / "reports" / "terra_map.html").read_text(encoding="utf-8")
            self.assertEqual(_payload(html)["meta"]["min_active_days"], 12)

    def test_main_refuses_stale_osm_file_and_writes_nothing(self):
        clusters = make_clusters(3)
        stale = make_osm(clusters)
        stale.loc[0, "latitude"] += 0.3
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, stale)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(map_view.main(["--root", tmp, "--skip-verify"]), 1)
            self.assertFalse((Path(tmp) / "reports" / "terra_map.html").exists())

    def test_main_refuses_unknown_context_unless_allowed_then_marks_it(self):
        clusters = make_clusters(3)
        osm = set_unknown(make_osm(clusters), "TC-00002", "failed")
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, clusters, osm)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(map_view.main(["--root", tmp, "--skip-verify"]), 1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(map_view.main(["--root", tmp, "--skip-verify", "--allow-incomplete"]), 0)
            html = (Path(tmp) / "reports" / "terra_map.html").read_text(encoding="utf-8")
            recs = {c["id"]: c for c in _payload(html)["clusters"]}
            self.assertEqual(len(recs), 3)
            self.assertFalse(recs["TC-00002"]["avail"])
            self.assertEqual(_payload(html)["meta"]["n_context_unknown"], 1)

    def test_main_reports_missing_inputs_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(map_view.main(["--root", tmp, "--skip-verify"]), 1)


if __name__ == "__main__":
    unittest.main()
