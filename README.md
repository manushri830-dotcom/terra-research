# TERRA: persistent thermal-anomaly analysis (NASA FIRMS VIIRS, India)

Exploratory research prototype. It identifies locations with *recurrent* satellite thermal detections
and adds descriptive geographic context. It does **not** identify or confirm what causes any anomaly.

## Status
| Stage | Component | State |
|---|---|---|
| 1 | Ingest + cleaning (`ingest.py`) | verified on real data (260,303 rows) |
| 2 | Persistence + adjacent-cell clustering (`persistence.py`) | verified: 716 persistent cells -> 314 clusters |
| 3 | Exploratory FIRMS type-2 overlap (`compare.py`) | verified; descriptive only. Very small p-values are reported as log10 p (they underflow to 0.0 as plain floats). |
| 4 | OSM context enrichment (`osm_client.py`, `osm_context.py`, `osm_verify.py`) | completed and verified: all 314 clusters have definitive OSM query results; 306 original successes and 8 recovered after HTTP 502 failures. Geographic context is descriptive, not source confirmation. |
| A | Validated cluster/OSM join and descriptive profile (`analysis.py`, `cluster_profile.py`) | added after the project audit; see below |
| B | Interactive map (`map_view.py`) | added: one self-contained HTML file; same validated join as Stage A |
| L | Blind visual labelling sheet and small-sample check (`labelling.py`) | added; labelling itself is manual |
| 6-7 | API, ML | not built |

Stage 4 completed on 25 October 2026. The verifier reported VALID AND COMPLETE for all 314 clusters. OSM results reflect the time of querying and may be incomplete.

## Scientific scope and limitations
* Persistence = detections on >= 10 distinct UTC dates in a 0.01 deg cell; adjacent cells are merged
  (cluster active days are a union of dates). Window: Jan-Mar 2026, NOAA-20 VIIRS only.
* FIRMS `type 2` ("other static land source") is **not** confirmed industrial heat and may be partly
  circular with persistence. The overlap in `reports/type2_overlap.json` is descriptive only.
* OSM tags are volunteer-contributed, incomplete (especially in rural India), and were queried at run
  time, not in Jan-Mar 2026. They describe surroundings; they never confirm a heat source.
* The OSM search is centred on the cluster centroid with a fixed radius (default 1000 m); large
  multi-cell clusters can extend beyond it.
* `ok_no_features` = query succeeded, nothing matched. `failed` = query did not succeed, context
  unknown. These must never be merged.
* No external ground truth (e.g. a verified facility inventory) is used anywhere.
* `cluster_id` (TC-00001, ...) is a **rank label**, not a stable identifier: re-running with other
  parameters can give the same label to a different place. `terra.analysis` therefore only joins
  clusters to OSM context after checking coordinates, cell counts and the recomputed query hash.
* Persistence is reported separately from OSM context. There is **no combined or weighted score and
  no ranking**: the two quantities are unrelated, and a single score would imply a prediction about
  heat sources that this data cannot support (a former exploratory score was withdrawn for this reason).
* OSM distances are measured to a single centre point of each element, not to its geometry, so they
  can exceed the search radius. They are kept for transparency only and must not be used as results.
* The OSM tag set is under review (it includes e.g. solar/wind generators; it excludes quarries,
  landfills and `building=industrial`). `industrial_tagged_in_radius` is not a source classification.
* In this dataset 89% of detections inside persistent cells are night-time, so "persistent" mostly
  means "persistently detected at night". There is no denominator of observation opportunities.

## Run (PowerShell, from the project folder)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# place the FIRMS CSV at data\raw\fire_archive_J1V-C2_810603.csv
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m terra.pipeline                       # Stages 1-3
.\.venv\Scripts\python.exe -m unittest discover -s tests           # expect: Ran 191 tests ... OK

# Stage 4 (public Overpass API; be polite)
.\.venv\Scripts\python.exe -m terra.osm_context --dry-run
.\.venv\Scripts\python.exe -m terra.osm_context --contact "you@example.com"   # resumable
.\.venv\Scripts\python.exe -m terra.osm_verify                     # exit 0 = valid and complete

# Stage A: validated join + descriptive profile (read the OSM outputs, change nothing upstream)
.\.venv\Scripts\python.exe -m terra.analysis                          # -> data\processed\cluster_features.csv
.\.venv\Scripts\python.exe -m terra.cluster_profile                   # -> data\processed\cluster_profile.csv
.\.venv\Scripts\python.exe -m terra.compare                           # recompute reports\type2_overlap.json only

# Stage B: interactive map (open the resulting file in a web browser; background tiles need internet)
.\.venv\Scripts\python.exe -m terra.map_view                          # -> reports\terra_map.html

# Blind visual labelling (manual step in between; read labelling\PROTOCOL.md first)
.\.venv\Scripts\python.exe -m terra.labelling draw                    # -> labelling\labelling_sheet.csv (refuses to overwrite)
.\.venv\Scripts\python.exe -m terra.labelling evaluate                # after labelling -> reports\labelling_summary.json
```
Both Stage A tools stop with an error if the OSM file does not match the clusters, or if any cluster's
OSM context is unknown. Add `--allow-incomplete` to keep such clusters explicitly flagged `unknown`
(they are never dropped and never filled with zeros).

Re-running `terra.osm_context` resumes: finished clusters are skipped, failed ones are retried.
Do not change `--radius-m` mid-way: it changes every query and invalidates earlier results.

## Outputs
Stages 1-3: `data/processed/persistent_clusters.csv`, `reports/type2_overlap.json`, `reports/run_manifest.json`, ...
Stage 4 (separate files; Stage 1-3 outputs are never modified): `data/cache/osm/`, `data/interim/osm_progress.jsonl`,
`data/processed/osm_context.csv`, `reports/osm_failures.csv`, `reports/osm_enrichment_summary.json`.
Stage B: `reports/terra_map.html` (a single file: data, page and the Leaflet map library are all inside it).
Stage A: `data/processed/cluster_features.csv` (validated join), `data/processed/cluster_profile.csv`
(persistence class + OSM presence flags, ordered by active days for presentation only) and
`reports/cluster_profile_summary.json`. Each context flag is `present`, `none_found` or `unknown`.

## The map (`reports/terra_map.html`)
Each dot is a persistent cluster. Colour = persistence class (days with a detection); size = number of
~1 km cells; a dashed outline means the OpenStreetMap lookup is unknown. Click a dot for the details and
links to look at the location on satellite imagery. The map uses the same validated join as Stage A and
refuses mismatched OSM data. It shows **no score, no ranking and no distances**, and it makes no claim
about what causes a detection. Leaflet 1.9.4 (BSD-2-Clause) is bundled in `src/terra/assets/leaflet/`
(unmodified; npm integrity hash recorded in `SOURCE.txt`). Map tiles are loaded from OpenStreetMap
(&copy; OpenStreetMap contributors) and need an internet connection.

## Blind visual check of the OpenStreetMap flags (`labelling/`)
36 clusters (12 per persistence class) are drawn reproducibly (seed 2026, ranked by a hash of cluster
geometry, not by the rank-based `cluster_id`). The sheet shows only coordinates and imagery links, so the
labeller does not see persistence or OpenStreetMap flags. After labelling, `terra.labelling evaluate` reports
counts with 95% Wilson intervals, including the base rate of the OpenStreetMap flag. This is visual
interpretation by one labeller with unknown imagery dates and a small sample: it is a sanity check of the
flags, **not ground truth and not a validation of any source attribution**.
