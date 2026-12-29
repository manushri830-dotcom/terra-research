"""Stage B: interactive map of persistent thermal clusters (one self-contained HTML file).

What the map shows
------------------
* Each persistent cluster (a place with FIRMS / NOAA-20 VIIRS detections on many different dates).
* Two SEPARATE descriptive dimensions, exactly as in ``cluster_profile``: persistence (marker
  colour) and what OpenStreetMap shows nearby (popup).
* Clusters whose OSM context is unknown get a dashed outline. Unknown is not "none found".

What the map deliberately does NOT show
---------------------------------------
* No score, ranking or "priority": persistence and OSM context are unrelated quantities.
* No distances to OSM features: they are measured to an element's centre point, not its geometry
  (a known limitation), so they must not be presented as results.
* No claim about what causes any detection. OSM presence flags describe mapping, not sources.

The data comes from the same validated join as Stage A (``analysis.load_and_join``), so the map
can never be built from mismatched or zero-filled context. Leaflet (BSD-2-Clause) is bundled in
``assets/leaflet`` so the file does not depend on a CDN; only the background tiles need internet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .analysis import (IncompleteContextError, JoinIntegrityError, load_and_join,
                       verify_osm_outputs)
from .cluster_profile import build_profile
from .config import PROJECT_ROOT

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "leaflet"
TOP_TAGS = 8


# ------------------------------------------------------------------ data preparation
def _clean(value):
    """NaN/NA -> None, numpy scalars -> Python scalars (so the output is strict JSON)."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _tag_counts(raw) -> list | None:
    """Parse a '{"tag": count}' JSON string into [[tag, count], ...] (largest first, top N)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)) or pd.isna(raw):
        return None
    try:
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (ValueError, TypeError):
        return None
    pairs = sorted(((str(k), int(v)) for k, v in data.items()), key=lambda kv: (-kv[1], kv[0]))
    return [[k, v] for k, v in pairs[:TOP_TAGS]]


def build_records(profile: pd.DataFrame) -> list[dict]:
    """One compact record per cluster. Only descriptive fields; no scores, ranks or distances."""
    records = []
    for r in profile.to_dict("records"):
        avail = bool(r["osm_context_available"])  # never show context for an unknown cluster
        records.append({
            "id": str(r["cluster_id"]),
            "fp": _clean(r.get("geometry_fingerprint")),
            "lat": round(float(r["latitude"]), 6),
            "lon": round(float(r["longitude"]), 6),
            "cells": _clean(r.get("n_cells")),
            "days": _clean(r["active_days"]),
            "cls": str(r["persistence_class"]),
            "obs": _clean(r.get("observation_count")),
            "first": _clean(r.get("first_detection")),
            "last": _clean(r.get("last_detection")),
            "night": _clean(r.get("night_ratio")),
            "frp": _clean(r.get("mean_frp")),
            "t2": _clean(r.get("type2_fraction")),
            "osm": str(r["osm_status"]),
            "avail": avail,
            "ind": str(r["industrial_tagged_in_radius"]),
            "n_ind": _clean(r.get("n_industrial_tagged_features")),
            "ind_tags": _tag_counts(r.get("industrial_tag_counts_json")) if avail else None,
            "road": str(r["road_in_radius"]),
            "n_road": _clean(r.get("n_road_features")),
            "landuse": _tag_counts(r.get("landuse_counts_json")) if avail else None,
        })
    return records


def build_meta(profile: pd.DataFrame, join_report: dict | None = None,
               min_active_days: int | None = None) -> dict:
    join_report = join_report or {}
    radius = sorted({int(x) for x in pd.to_numeric(profile.get("osm_radius_m", pd.Series(dtype=float)),
                                                   errors="coerce").dropna()})
    queried = profile.get("osm_queried_utc", pd.Series(dtype=object)).dropna().astype(str)
    files = join_report.get("input_files") or {}
    return {
        "n_clusters": int(len(profile)),
        "first_detection": str(profile["first_detection"].min()) if len(profile) else None,
        "last_detection": str(profile["last_detection"].max()) if len(profile) else None,
        "min_active_days": min_active_days,
        "osm_radius_m": radius[0] if len(radius) == 1 else (radius or None),
        "osm_queried_utc": (queried.min()[:10] if len(queried) else None),
        "n_context_unknown": int((~profile["osm_context_available"].astype(bool)).sum()),
        "terra_version": __version__,
        "inputs_sha256": {k: v[:12] for k, v in files.items()},
    }


def _json_for_html(obj) -> str:
    """Strict JSON that is safe inside a <script> element (no '<', '>' or '&' can occur)."""
    text = json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=True)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def load_leaflet() -> tuple[str, str]:
    js_path, css_path = ASSET_DIR / "leaflet.js", ASSET_DIR / "leaflet.css"
    for p in (js_path, css_path):
        if not p.exists():
            raise FileNotFoundError(f"Bundled Leaflet file missing: {p}")
    return js_path.read_text(encoding="utf-8"), css_path.read_text(encoding="utf-8")


def render_html(records: list[dict], meta: dict, leaflet_js: str, leaflet_css: str) -> str:
    if "</script" in leaflet_js.lower():
        raise ValueError("leaflet_js must not contain a closing script tag")
    payload = _json_for_html({"meta": meta, "clusters": records})
    return (_TEMPLATE
            .replace("__LEAFLET_CSS__", leaflet_css)
            .replace("__LEAFLET_JS__", leaflet_js)
            .replace("__TERRA_DATA__", payload))


# ------------------------------------------------------------------ command line
def _read_min_active_days(root: Path) -> int | None:
    manifest = root / "reports" / "run_manifest.json"
    if manifest.exists():
        try:
            return int(json.loads(manifest.read_text(encoding="utf-8"))["params"]["min_active_days"])
        except (KeyError, ValueError, TypeError):
            return None
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the interactive cluster map (single HTML file)")
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--out", type=Path, default=None, help="default: reports/terra_map.html")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="show clusters whose OSM context is unknown (dashed outline)")
    ap.add_argument("--skip-verify", action="store_true", help="skip the osm_verify gate")
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        if not args.skip_verify:
            verify_osm_outputs(root)
        features, report = load_and_join(root, allow_incomplete=args.allow_incomplete)
        leaflet_js, leaflet_css = load_leaflet()
    except (JoinIntegrityError, IncompleteContextError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    profile = build_profile(features)
    records = build_records(profile)
    meta = build_meta(profile, report, _read_min_active_days(root))
    html = render_html(records, meta, leaflet_js, leaflet_css)

    out = Path(args.out) if args.out else root / "reports" / "terra_map.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    print(f"Clusters on map: {len(records)}   OSM context unknown: {meta['n_context_unknown']}")
    print(f"Saved: {out}  ({out.stat().st_size / 1024:.0f} KB; open it in a web browser)")
    return 0


# ------------------------------------------------------------------ page template
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TERRA: persistent thermal detections and nearby mapped features (India)</title>
<style>__LEAFLET_CSS__</style>
<style>
  :root { color-scheme: light; --ink:#1f2933; --muted:#52606d; --line:#cbd2d9; --bg:#f5f7fa; }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body { font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink);
         background: var(--bg); display: flex; flex-direction: column; }
  header { padding: 10px 16px; background: #fff; border-bottom: 1px solid var(--line); }
  header h1 { font-size: 17px; margin: 0 0 4px; }
  .notice { margin: 0; color: var(--muted); font-size: 13px; }
  #layout { flex: 1; display: flex; min-height: 0; }
  #panel { width: 320px; padding: 12px 14px; overflow-y: auto; background: #fff;
           border-right: 1px solid var(--line); }
  #map { flex: 1; min-width: 0; background: #dde3ea; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted);
       margin: 16px 0 6px; }
  h2:first-child { margin-top: 0; }
  label { display: block; margin: 3px 0; cursor: pointer; }
  select, input[type=search] { width: 100%; padding: 5px; border: 1px solid var(--line); border-radius: 4px; font: inherit; }
  input[type=range] { width: 100%; }
  button { font: inherit; padding: 5px 10px; border: 1px solid var(--line); border-radius: 4px;
           background: #fff; cursor: pointer; }
  button:hover { background: var(--bg); }
  .swatch { display: inline-block; width: 12px; height: 12px; border-radius: 50%; border: 1px solid #222;
            vertical-align: -1px; margin-right: 6px; }
  .swatch.unknown { border: 2px dashed #000; background: #fff; }
  .count { font-weight: 600; margin: 8px 0; }
  .small { font-size: 12px; color: var(--muted); margin: 4px 0; }
  .banner { display: none; margin: 8px 0; padding: 6px 8px; background: #fff4d6; border: 1px solid #e6c875;
            border-radius: 4px; font-size: 12px; }
  .pop { max-width: 300px; font-size: 12.5px; }
  .pop h3 { margin: 0 0 4px; font-size: 14px; }
  .pop h4 { margin: 8px 0 2px; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
  .pop table { border-collapse: collapse; width: 100%; }
  .pop td { padding: 1px 4px 1px 0; vertical-align: top; }
  .pop td:first-child { color: var(--muted); width: 48%; }
  .pop .note { margin-top: 6px; color: var(--muted); font-size: 11.5px; }
  @media (max-width: 800px) { #layout { flex-direction: column-reverse; } #panel { width: 100%; max-height: 42%; border-right: 0; border-top: 1px solid var(--line); } }
</style>
</head>
<body>
<header>
  <h1>TERRA: persistent thermal detections and nearby mapped features (India)</h1>
  <p class="notice" id="notice"></p>
</header>
<div id="layout">
  <aside id="panel">
    <h2>Filter</h2>
    <div id="class-filters"></div>
    <label for="ind-filter" class="small">OpenStreetMap element with an industrial-type tag within the search radius</label>
    <select id="ind-filter">
      <option value="all">All clusters</option>
      <option value="present">Present</option>
      <option value="none_found">None found in OpenStreetMap</option>
      <option value="unknown">Unknown (lookup failed or missing)</option>
    </select>
    <label for="min-days" class="small" style="margin-top:8px">Minimum days with a detection: <b id="min-days-val"></b></label>
    <input type="range" id="min-days" min="1" max="90" step="1" value="1">
    <label for="find" class="small" style="margin-top:8px">Find a cluster (e.g. TC-00001)</label>
    <input type="search" id="find" placeholder="TC-00001" list="ids">
    <datalist id="ids"></datalist>
    <p class="count" id="count"></p>
    <button id="reset" type="button">Reset view and filters</button>
    <div class="banner" id="tile-banner">Background map tiles could not be loaded (offline?). The markers are still shown.</div>

    <h2>Legend</h2>
    <div id="legend"></div>
    <p class="small">Marker position = mean location of the cluster's detections. Marker size = number of
      ~1 km grid cells in the cluster.</p>

    <h2>How to read this map</h2>
    <p class="small">A cluster is a place where the satellite recorded a thermal detection on many different
      dates. This is a statement about repeated detections only.</p>
    <p class="small"><b>OpenStreetMap information is descriptive.</b> "Present" means a mapped element with a
      matching tag exists near the cluster; "none found" means none is mapped (OpenStreetMap is incomplete,
      especially in rural areas); "unknown" means the lookup failed or is missing and is never the same as
      "none found". The industrial-type tag list is under review and is not a classification of heat
      sources: for example, quarries and landfills are listed under land-use tags, not as industrial-type,
      so a cluster can show a quarry and still read "none found" for industrial-type tags.</p>
    <p class="small">The FIRMS "type 2" flag comes from the FIRMS processing chain and is not independent
      evidence. No score or ranking is computed, and no distances are shown.</p>
    <p class="small" id="provenance"></p>
  </aside>
  <div id="map" role="application" aria-label="Map of persistent thermal clusters"></div>
</div>

<script>__LEAFLET_JS__</script>
<script type="application/json" id="terra-data">__TERRA_DATA__</script>
<script>
(function () {
  "use strict";
  var payload = JSON.parse(document.getElementById("terra-data").textContent);
  var meta = payload.meta, clusters = payload.clusters;

  var CLASS_ORDER = ["10-29", "30-59", "60+", "below_threshold"];
  var CLASS_LABEL = {"10-29": "10-29 days", "30-59": "30-59 days", "60+": "60+ days", "below_threshold": "fewer than 10 days"};
  var CLASS_COLOR = {"10-29": "#fdae6b", "30-59": "#e6550d", "60+": "#7f2704", "below_threshold": "#bbbbbb"};
  var FLAG_LABEL = {"present": "present", "none_found": "none found in OpenStreetMap", "unknown": "unknown"};

  function el(tag, text, cls) {
    var e = document.createElement(tag);
    if (text !== undefined && text !== null) { e.textContent = String(text); }
    if (cls) { e.className = cls; }
    return e;
  }
  function pct(x) { return (x === null || x === undefined) ? "n/a" : Math.round(x * 100) + "%"; }
  function num(x, d) { return (x === null || x === undefined) ? "n/a" : Number(x).toFixed(d); }
  function int(x) { return (x === null || x === undefined) ? "n/a" : Number(x).toLocaleString("en-US"); }
  function tags(list) {
    if (!list || !list.length) { return null; }
    return list.map(function (kv) { return kv[0] + " \u00d7" + kv[1]; }).join(", ");
  }

  // ---- header text
  var window_txt = (meta.first_detection && meta.last_detection)
    ? "Detections from " + meta.first_detection + " to " + meta.last_detection + " (NASA FIRMS, NOAA-20 VIIRS)"
    : "NASA FIRMS, NOAA-20 VIIRS detections";
  var thr = meta.min_active_days ? ("on at least " + meta.min_active_days + " different days") : "on many different days";
  document.getElementById("notice").textContent =
    window_txt + ". Shows places with thermal detections " + thr + ", and what OpenStreetMap maps nearby. " +
    "It does not identify or confirm what causes any detection. Exploratory research prototype; not independently validated.";
  var prov = "TERRA " + meta.terra_version + ". " + meta.n_clusters + " clusters. OpenStreetMap queried" +
    (meta.osm_queried_utc ? " on " + meta.osm_queried_utc : "") + (meta.osm_radius_m ? ", search radius " + meta.osm_radius_m + " m" : "") + ".";
  var files = meta.inputs_sha256 || {};
  var fk = Object.keys(files);
  if (fk.length) { prov += " Input file fingerprints (sha256, first 12): " + fk.map(function (k) { return k + " " + files[k]; }).join("; ") + "."; }
  document.getElementById("provenance").textContent = prov;

  // ---- map
  var map = L.map("map", {worldCopyJump: false, minZoom: 3}).setView([22.5, 80], 5);
  var tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
  }).addTo(map);
  var tileErrors = 0;
  tiles.on("tileerror", function () { tileErrors += 1; if (tileErrors >= 3) { document.getElementById("tile-banner").style.display = "block"; } });

  // ---- markers
  var group = L.layerGroup().addTo(map);
  var items = clusters.map(function (c) {
    var unknownCtx = !c.avail;
    var marker = L.circleMarker([c.lat, c.lon], {
      radius: 4 + Math.min(10, Math.sqrt(c.cells || 1) * 1.6),
      color: unknownCtx ? "#000000" : "#222222",
      weight: unknownCtx ? 2.5 : 1,
      dashArray: unknownCtx ? "3 3" : null,
      fillColor: CLASS_COLOR[c.cls] || "#999999",
      fillOpacity: 0.85
    });
    marker.bindPopup(function () { return popup(c); }, {maxWidth: 320});
    return {c: c, marker: marker};
  });
  var byId = {};
  items.forEach(function (it) { byId[it.c.id.toUpperCase()] = it; });

  function section(parent, title, rows) {
    parent.appendChild(el("h4", title));
    var t = el("table");
    rows.forEach(function (r) {
      var tr = el("tr");
      tr.appendChild(el("td", r[0]));
      tr.appendChild(el("td", r[1]));
      t.appendChild(tr);
    });
    parent.appendChild(t);
  }
  function popup(c) {
    var box = el("div", null, "pop");
    box.appendChild(el("h3", c.id));
    box.appendChild(el("div", c.lat.toFixed(4) + ", " + c.lon.toFixed(4), "small"));
    section(box, "Thermal detections (FIRMS, NOAA-20 VIIRS)", [
      ["Days with a detection", c.days + " (" + (CLASS_LABEL[c.cls] || c.cls) + " class)"],
      ["First / last detection", (c.first || "n/a") + " / " + (c.last || "n/a")],
      ["Detections (pixels)", int(c.obs)],
      ["Night-time detections", pct(c.night)],
      ["Mean radiative power", c.frp === null ? "n/a" : num(c.frp, 1) + " MW"],
      ["Detections flagged by FIRMS as 'other static land source' (type 2)", pct(c.t2)],
      ["Cluster size", (c.cells === null ? "n/a" : c.cells) + " grid cell(s) of ~1 km"]
    ]);
    var osmRows = [];
    if (c.avail) {
      osmRows.push(["Lookup status", "succeeded"]);
      osmRows.push(["Industrial-type tagged element", FLAG_LABEL[c.ind] + (c.ind === "present" ? " (" + c.n_ind + " mapped)" : "")]);
      var it = tags(c.ind_tags); if (it) { osmRows.push(["Industrial-type tags", it]); }
      var lu = tags(c.landuse); if (lu) { osmRows.push(["Land-use tags", lu]); }
      osmRows.push(["Roads", FLAG_LABEL[c.road] + (c.road === "present" ? " (" + c.n_road + " mapped)" : "")]);
    } else {
      var why = {"failed": "the lookup failed", "not_attempted": "the lookup was not attempted", "missing_osm_record": "there is no record for this cluster"}[c.osm] || "context unavailable";
      osmRows.push(["Context", "UNKNOWN: " + why]);
    }
    section(box, "OpenStreetMap context" + (meta.osm_radius_m ? " (within " + meta.osm_radius_m + " m of the centre)" : ""), osmRows);
    box.appendChild(el("div", c.avail
      ? "'None found' means none is mapped in OpenStreetMap, not that none exists. Descriptive only; this does not show what causes the detections."
      : "Unknown is not the same as 'none found'.", "note"));
    var links = el("div", null, "note");
    var sat = el("a", "Satellite imagery (Google Maps)");
    sat.href = "https://www.google.com/maps/@?api=1&map_action=map&center=" + c.lat.toFixed(6) + "," + c.lon.toFixed(6) + "&zoom=17&basemap=satellite";
    var osmLink = el("a", "OpenStreetMap");
    osmLink.href = "https://www.openstreetmap.org/#map=17/" + c.lat.toFixed(6) + "/" + c.lon.toFixed(6);
    [sat, osmLink].forEach(function (a) { a.target = "_blank"; a.rel = "noopener noreferrer"; });
    links.appendChild(document.createTextNode("Look at this location: "));
    links.appendChild(sat); links.appendChild(document.createTextNode(" | ")); links.appendChild(osmLink);
    box.appendChild(links);
    return box;
  }

  // ---- filters
  var present = {};
  clusters.forEach(function (c) { present[c.cls] = (present[c.cls] || 0) + 1; });
  var classBox = document.getElementById("class-filters");
  var classChecks = {};
  CLASS_ORDER.forEach(function (k) {
    if (!present[k]) { return; }
    var lab = el("label");
    var cb = el("input"); cb.type = "checkbox"; cb.checked = true; cb.value = k;
    cb.addEventListener("change", apply);
    classChecks[k] = cb;
    var sw = el("span", null, "swatch"); sw.style.background = CLASS_COLOR[k];
    lab.appendChild(cb); lab.appendChild(sw);
    lab.appendChild(document.createTextNode(CLASS_LABEL[k] + " (" + present[k] + ")"));
    classBox.appendChild(lab);
  });
  var maxDays = clusters.reduce(function (m, c) { return Math.max(m, c.days || 0); }, 1);
  var minDays = document.getElementById("min-days");
  minDays.max = String(maxDays);
  var indSel = document.getElementById("ind-filter");
  var ids = document.getElementById("ids");
  clusters.forEach(function (c) { var o = el("option"); o.value = c.id; ids.appendChild(o); });

  function apply() {
    var thr = Number(minDays.value);
    document.getElementById("min-days-val").textContent = String(thr);
    var shown = 0;
    items.forEach(function (it) {
      var c = it.c;
      var ok = (!classChecks[c.cls] || classChecks[c.cls].checked) &&
               (indSel.value === "all" || c.ind === indSel.value) &&
               (c.days || 0) >= thr;
      if (ok) { if (!group.hasLayer(it.marker)) { group.addLayer(it.marker); } shown += 1; }
      else if (group.hasLayer(it.marker)) { group.removeLayer(it.marker); }
    });
    document.getElementById("count").textContent = "Showing " + shown + " of " + clusters.length + " clusters";
  }
  minDays.addEventListener("input", apply);
  indSel.addEventListener("change", apply);

  function fitAll() {
    if (clusters.length) {
      map.fitBounds(L.latLngBounds(clusters.map(function (c) { return [c.lat, c.lon]; })), {padding: [30, 30]});
    }
  }
  document.getElementById("find").addEventListener("change", function () {
    var it = byId[this.value.trim().toUpperCase()];
    if (!it) { return; }
    if (!group.hasLayer(it.marker)) { group.addLayer(it.marker); }
    map.setView([it.c.lat, it.c.lon], Math.max(map.getZoom(), 11));
    it.marker.openPopup();
  });
  document.getElementById("reset").addEventListener("click", function () {
    Object.keys(classChecks).forEach(function (k) { classChecks[k].checked = true; });
    indSel.value = "all"; minDays.value = "1"; document.getElementById("find").value = "";
    map.closePopup(); apply(); fitAll();
  });

  // ---- legend
  var legend = document.getElementById("legend");
  CLASS_ORDER.forEach(function (k) {
    if (!present[k]) { return; }
    var row = el("div"); var sw = el("span", null, "swatch"); sw.style.background = CLASS_COLOR[k];
    row.appendChild(sw); row.appendChild(document.createTextNode("Detected on " + CLASS_LABEL[k]));
    legend.appendChild(row);
  });
  var rowU = el("div"); rowU.appendChild(el("span", null, "swatch unknown"));
  rowU.appendChild(document.createTextNode("Dashed outline: OpenStreetMap context unknown" + (meta.n_context_unknown ? " (" + meta.n_context_unknown + ")" : " (none in this build)")));
  legend.appendChild(rowU);

  apply(); fitAll();
  window.__terra = {count: function () { return group.getLayers().length; }, total: clusters.length};
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
