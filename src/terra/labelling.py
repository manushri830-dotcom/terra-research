"""Blind visual-labelling sheet and small-sample comparison with OpenStreetMap flags.

Purpose
-------
Create a first, honest check of whether the OpenStreetMap presence flags agree with what a person
sees on satellite imagery at a sample of clusters. This is visual interpretation by one labeller:
it is NOT ground truth and says nothing about what causes a thermal detection.

Design (each rule exists to avoid a specific mistake)
-----------------------------------------------------
* BLIND: the sheet contains only an id, coordinates and imagery links. Persistence class, OSM
  flags, FIRMS type-2 share and day counts are withheld, because seeing "industrial tag present"
  first biases what a person sees.
* STRATIFIED + REPRODUCIBLE: the same number of clusters per persistence class. Clusters are ranked
  within a class by SHA-256(seed | geometry fingerprint), so the draw does not depend on row order,
  numpy/python versions, or on the rank-based cluster_id.
* IDENTITY CHECKED: cluster_id values are rank labels and can move between runs. Evaluation checks
  that every labelled row's coordinates still match its cluster and that the sheet is exactly the
  sample that would be drawn from the current clusters.
* NEVER LOSE WORK: drawing refuses to overwrite an existing sheet unless --force is given.
* DESCRIPTIVE ONLY: counts with 95% Wilson intervals. The sample is stratified with equal
  allocation, so pooled proportions do not estimate population shares.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .analysis import (IncompleteContextError, JoinIntegrityError, load_and_join,
                       verify_osm_outputs)
from .cluster_profile import FLAG_VALUES, build_profile
from .compare import dumps_strict
from .config import PROJECT_ROOT

DEFAULT_SEED = 2026
DEFAULT_PER_CLASS = 12
SAMPLE_CLASSES = ("60+", "30-59", "10-29")
COORD_TOLERANCE_DEG = 1e-4  # spreadsheet programs may round coordinates on export

CATEGORIES = [
    "industrial_looking",
    "mining_quarry",
    "waste_landfill",
    "farmland_vegetation",
    "built_up_residential",
    "water_other",
    "cannot_tell",
]
SHEET_COLUMNS = ["label_id", "cluster_id", "latitude", "longitude", "satellite_url", "osm_url",
                 "visible_category", "confidence_1_to_3", "imagery_date_seen", "notes"]
FILL_COLUMNS = ["visible_category", "confidence_1_to_3", "imagery_date_seen", "notes"]

LIMITATIONS = [
    "Visual interpretation by a single labeller; not ground truth and not independently reviewed.",
    "Imagery dates vary and are generally not the January-March detection window.",
    "The labeller had seen the interactive map before; rows noted 'seen before' are counted in the result.",
    "The sample is stratified with equal allocation per persistence class, so pooled proportions "
    "do not estimate shares among all clusters.",
    "Samples are small, so the 95% Wilson intervals are wide.",
    "A visible land-cover category does not identify what causes a thermal detection.",
    "OpenStreetMap flags describe what is mapped, not what exists or what causes a detection.",
]

PROTOCOL = """# Labelling protocol (blind visual interpretation)

Goal: record what you SEE on satellite imagery at each sampled location. You are not deciding what
causes the heat, and you must not look anything up that would tell you the OpenStreetMap context.

## Rules
1. **Stay blind.** Do not open `reports/terra_map.html`, `cluster_profile.csv` or any report for these
   clusters until every row is labelled. The sheet deliberately hides persistence, OpenStreetMap
   flags and FIRMS information.
2. Open `satellite_url` for a row. Zoom in to street level (the link starts at zoom 17), then zoom out
   once to see the surroundings. Spend about 2-3 minutes per location.
3. Choose the single category that best describes what is at the marked point (look within about 300 m).
4. Give a confidence: **1** = a guess, **2** = fairly sure, **3** = clear.
5. If a map label or place name is shown, you may note it in `notes`, but choose the category from what
   you see in the imagery.
6. If imagery is too old, blurred, cloudy or the point is ambiguous, choose `cannot_tell`.
7. Optionally write the imagery date you saw in `imagery_date_seen`.
8. Edit only these columns: `visible_category`, `confidence_1_to_3`, `imagery_date_seen`, `notes`.
   Keep the header row. Save as **CSV (UTF-8)** under the same name.
9. Do not regenerate the sheet after you have started: it refuses to overwrite your work unless forced.
10. You have probably looked at the interactive map before. If you recognise a location, or remember its
    OpenStreetMap information from the map, write **seen before** in `notes`. The evaluation reports how
    many rows carry that note, so the limitation is measured instead of hidden.

## Categories (write the code exactly as shown)
| code | use when you see |
|---|---|
| `industrial_looking` | large sheds or plant buildings, chimneys, tanks, furnaces or kilns, storage yards, conveyors, rail sidings serving a facility |
| `mining_quarry` | open pits, excavation benches, spoil heaps, haul roads, exposed rock faces |
| `waste_landfill` | large heaps of dumped or mixed material, waste mounds, sorting or dumping yards |
| `farmland_vegetation` | fields, orchards, forest, scrub or grass with no dominant built structures |
| `built_up_residential` | houses, streets, markets, villages or towns |
| `water_other` | water bodies, bare ground, roads only, or anything not listed above |
| `cannot_tell` | imagery unusable or the point is ambiguous |

## After labelling
Run `python -m terra.labelling evaluate`. It joins your labels to the OpenStreetMap flags and reports
plain counts with wide intervals. It will refuse to run if a category is misspelt, a confidence is
missing, or the sheet no longer matches the current clusters.

## What this can and cannot show
One labeller, unknown imagery dates and a small sample. The result is a first sanity check of the
OpenStreetMap flags, not a validation of any source attribution.
"""


# ------------------------------------------------------------------ helpers
class LabelSheetError(ValueError):
    """The labelling sheet is malformed or no longer matches the current clusters."""


def satellite_url(lat: float, lon: float) -> str:
    return (f"https://www.google.com/maps/@?api=1&map_action=map&center={lat:.6f},{lon:.6f}"
            "&zoom=17&basemap=satellite")


def osm_url(lat: float, lon: float) -> str:
    return f"https://www.openstreetmap.org/#map=17/{lat:.6f}/{lon:.6f}"


def _rank_key(seed: int, tag: str, fingerprint: str) -> str:
    return hashlib.sha256(f"{seed}|{tag}|{fingerprint}".encode("utf-8")).hexdigest()


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion. None when n == 0."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == n else min(1.0, centre + half)  # exact at the boundaries (no float noise)
    return (lo, hi)


def draw_sample(profile: pd.DataFrame, per_class: int = DEFAULT_PER_CLASS,
                seed: int = DEFAULT_SEED) -> tuple[pd.DataFrame, list[str]]:
    """Stratified, reproducible sample. Returns (sample, warnings).

    The sample keeps the class column for later use; it is never written to the blind sheet.
    """
    needed = ["cluster_id", "geometry_fingerprint", "latitude", "longitude", "persistence_class"]
    missing = [c for c in needed if c not in profile.columns]
    if missing:
        raise ValueError(f"profile is missing columns: {missing}")
    if per_class < 1:
        raise ValueError("per_class must be at least 1")
    parts, warnings = [], []
    for cls in SAMPLE_CLASSES:
        sub = profile[profile["persistence_class"] == cls].copy()
        sub["_k"] = [_rank_key(seed, "stratum", fp) for fp in sub["geometry_fingerprint"]]
        sub = sub.sort_values("_k", kind="mergesort").head(per_class)
        if len(sub) < per_class:
            warnings.append(f"class {cls}: only {len(sub)} clusters available (wanted {per_class})")
        parts.append(sub)
    sample = pd.concat(parts, ignore_index=True)
    sample["_o"] = [_rank_key(seed, "order", fp) for fp in sample["geometry_fingerprint"]]
    sample = sample.sort_values("_o", kind="mergesort").drop(columns=["_k", "_o"]).reset_index(drop=True)
    width = max(2, len(str(len(sample))))
    sample.insert(0, "label_id", [f"L{i + 1:0{width}d}" for i in range(len(sample))])
    return sample, warnings


def build_sheet(sample: pd.DataFrame) -> pd.DataFrame:
    """The blind sheet: id, coordinates, links and empty answer columns. Nothing else."""
    sheet = pd.DataFrame({
        "label_id": sample["label_id"],
        "cluster_id": sample["cluster_id"],
        "latitude": sample["latitude"].astype(float).round(6),
        "longitude": sample["longitude"].astype(float).round(6),
    })
    sheet["satellite_url"] = [satellite_url(a, b) for a, b in zip(sheet["latitude"], sheet["longitude"])]
    sheet["osm_url"] = [osm_url(a, b) for a, b in zip(sheet["latitude"], sheet["longitude"])]
    for col in FILL_COLUMNS:
        sheet[col] = ""
    return sheet[SHEET_COLUMNS]


# ------------------------------------------------------------------ reading a filled sheet
def _normalise_category(value: str) -> str:
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def read_sheet(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise LabelSheetError(f"labelling sheet not found: {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing = [c for c in SHEET_COLUMNS if c not in raw.columns]
    if missing:
        raise LabelSheetError(f"sheet is missing columns: {missing}")
    for col in raw.columns:
        raw[col] = raw[col].astype(str).str.strip()
    if (raw["label_id"] == "").any() or raw["label_id"].duplicated().any():
        raise LabelSheetError("label_id values must be present and unique")
    if raw["cluster_id"].duplicated().any():
        raise LabelSheetError("cluster_id appears more than once in the sheet")
    return raw


def parse_labels(sheet: pd.DataFrame) -> pd.DataFrame:
    """Validate answers. Rows with a blank category are unlabelled; everything else must be valid."""
    problems: list[str] = []
    out = sheet.copy()
    out["category"] = out["visible_category"].map(lambda v: _normalise_category(v) if v else "")
    bad_cat = out[(out["category"] != "") & (~out["category"].isin(CATEGORIES))]
    if len(bad_cat):
        problems.append("unknown category in rows " + ", ".join(
            f"{r.label_id} ('{r.visible_category}')" for r in bad_cat.itertuples()))

    def parse_conf(v: str):
        if v == "":
            return None
        try:
            f = float(v)
        except ValueError:
            return float("nan")
        return int(f) if f in (1.0, 2.0, 3.0) else float("nan")

    out["confidence"] = out["confidence_1_to_3"].map(parse_conf).astype(object)
    labelled = out["category"] != ""
    bad_conf = out[labelled & out["confidence"].map(lambda c: c is None or (isinstance(c, float) and math.isnan(c)))]
    if len(bad_conf):
        problems.append("confidence must be 1, 2 or 3 for every labelled row; check "
                        + ", ".join(bad_conf["label_id"]))
    if problems:
        raise LabelSheetError("labelling sheet problems:\n  - " + "\n  - ".join(problems))
    out["labelled"] = labelled
    return out


# ------------------------------------------------------------------ evaluation
def _prop(successes: int, n: int) -> dict:
    ci = wilson_interval(successes, n)
    return {"x": int(successes), "n": int(n),
            "proportion": (successes / n) if n else None,
            "wilson95": [ci[0], ci[1]] if ci else None}


def evaluate_labels(sheet: pd.DataFrame, profile: pd.DataFrame, metadata: dict | None = None) -> dict:
    """Compare labels with the OSM flags. Raises LabelSheetError if the sheet is stale/mismatched."""
    lab = parse_labels(sheet)

    prof = profile.set_index(profile["cluster_id"].astype(str))
    unknown_ids = [c for c in lab["cluster_id"] if c not in prof.index]
    if unknown_ids:
        raise LabelSheetError("sheet has cluster_id values that no longer exist: " + ", ".join(unknown_ids[:5]))
    lat = pd.to_numeric(lab["latitude"], errors="coerce")
    lon = pd.to_numeric(lab["longitude"], errors="coerce")
    cur_lat = prof.loc[lab["cluster_id"], "latitude"].astype(float).to_numpy()
    cur_lon = prof.loc[lab["cluster_id"], "longitude"].astype(float).to_numpy()
    moved = (np.abs(lat.to_numpy() - cur_lat) > COORD_TOLERANCE_DEG) | \
            (np.abs(lon.to_numpy() - cur_lon) > COORD_TOLERANCE_DEG) | lat.isna().to_numpy() | lon.isna().to_numpy()
    if moved.any():
        raise LabelSheetError(
            "coordinates in the sheet no longer match their cluster_id (cluster ids are rank labels "
            "and changed since the sheet was drawn): " + ", ".join(lab.loc[moved, "label_id"].head(5)))

    redraw_note = None
    if metadata:
        sample, _ = draw_sample(profile, metadata["per_class"], metadata["seed"])
        if set(sample["cluster_id"]) != set(lab["cluster_id"]):
            raise LabelSheetError("the sheet is not the sample that the recorded seed draws from the "
                                  "current clusters; the cluster data changed or the sheet was edited")
        redraw_note = f"sheet matches a fresh draw (seed {metadata['seed']}, {metadata['per_class']} per class)"

    seen_before = lab["notes"].str.lower().str.contains("seen before", regex=False)
    cur = prof.loc[lab["cluster_id"], ["persistence_class", "industrial_tagged_in_radius", "road_in_radius"]]
    lab = lab.assign(persistence_class=cur["persistence_class"].to_numpy(),
                     ind_flag=cur["industrial_tagged_in_radius"].to_numpy(),
                     road_flag=cur["road_in_radius"].to_numpy())
    done = lab[lab["labelled"]]

    def counts(frame, col, order):
        vc = frame[col].value_counts()
        return {k: int(vc.get(k, 0)) for k in order}

    cross = {c: counts(done[done["category"] == c], "ind_flag", FLAG_VALUES) for c in CATEGORIES}
    by_class = {k: counts(done[done["persistence_class"] == k], "category", CATEGORIES) for k in SAMPLE_CLASSES}

    def tag_rate(frame):
        known = frame[frame["ind_flag"] != "unknown"]
        return _prop(int((known["ind_flag"] == "present").sum()), len(known))

    ind = done[done["category"] == "industrial_looking"]
    other = done[~done["category"].isin(["industrial_looking", "cannot_tell"])]
    conf2 = done[done["confidence"] >= 2]
    comparison = {
        "question": "share of labelled clusters with an industrial-type OSM tag in the search radius",
        "all_labelled_clusters_base_rate": tag_rate(done),
        "industrial_looking": tag_rate(ind),
        "other_visible_categories_excluding_cannot_tell": tag_rate(other),
        "industrial_looking_confidence_2_or_3": tag_rate(conf2[conf2["category"] == "industrial_looking"]),
        "other_categories_confidence_2_or_3": tag_rate(
            conf2[~conf2["category"].isin(["industrial_looking", "cannot_tell"])]),
        "clusters_with_unknown_osm_context_excluded": int((done["ind_flag"] == "unknown").sum()),
    }
    return {
        "terra_version": __version__,
        "n_in_sheet": int(len(lab)),
        "n_labelled": int(len(done)),
        "n_unlabelled": int(len(lab) - len(done)),
        "n_rows_noted_seen_before": int((seen_before & lab["labelled"]).sum()),
        "sample_check": redraw_note,
        "category_counts": counts(done, "category", CATEGORIES),
        "category_counts_by_persistence_class": by_class,
        "category_by_industrial_type_osm_flag": cross,
        "comparison": comparison,
        "confidence_counts": {str(k): int((done["confidence"] == k).sum()) for k in (1, 2, 3)},
        "limitations": LIMITATIONS,
    }


# ------------------------------------------------------------------ command line
def _paths(root: Path) -> dict:
    d = Path(root) / "labelling"
    return {"dir": d, "sheet": d / "labelling_sheet.csv", "protocol": d / "PROTOCOL.md",
            "meta": d / "sample_metadata.json", "summary": Path(root) / "reports" / "labelling_summary.json"}


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _load_profile(args) -> pd.DataFrame:
    root = Path(args.root)
    if not args.skip_verify:
        verify_osm_outputs(root)
    features, _ = load_and_join(root, allow_incomplete=args.allow_incomplete)
    return build_profile(features)


def cmd_draw(args) -> int:
    root = Path(args.root)
    p = _paths(root)
    if p["sheet"].exists() and not args.force:
        print(f"ERROR: {p['sheet']} already exists and may contain your labels. Not overwriting. "
              "Use --force only if you really want to discard it.", file=sys.stderr)
        return 1
    profile = _load_profile(args)
    sample, warnings = draw_sample(profile, args.per_class, args.seed)
    sheet = build_sheet(sample)
    p["dir"].mkdir(parents=True, exist_ok=True)
    sheet.to_csv(p["sheet"], index=False, encoding="utf-8-sig", lineterminator="\n")
    _write_text(p["protocol"], PROTOCOL)
    clusters_file = root / "data" / "processed" / "persistent_clusters.csv"
    meta = {"seed": args.seed, "per_class": args.per_class, "classes": list(SAMPLE_CLASSES),
            "n_sampled": int(len(sample)), "terra_version": __version__,
            "persistent_clusters_sha256": hashlib.sha256(clusters_file.read_bytes()).hexdigest()
            if clusters_file.exists() else None}
    _write_text(p["meta"], dumps_strict(meta))
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"Drew {len(sample)} clusters ({args.per_class} per persistence class, seed {args.seed}).")
    print(f"Sheet:    {p['sheet']}\nProtocol: {p['protocol']}\nRead the protocol first; stay blind until done.")
    return 0


def cmd_evaluate(args) -> int:
    root = Path(args.root)
    p = _paths(root)
    try:
        sheet = read_sheet(p["sheet"])
        metadata = json.loads(p["meta"].read_text(encoding="utf-8")) if p["meta"].exists() else None
        profile = _load_profile(args)
        result = evaluate_labels(sheet, profile, metadata)
    except (LabelSheetError, JoinIntegrityError, IncompleteContextError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    _write_text(p["summary"], dumps_strict(result))
    print(f"Labelled {result['n_labelled']} of {result['n_in_sheet']} clusters "
          f"({result['n_unlabelled']} still blank). Rows noted 'seen before': {result['n_rows_noted_seen_before']}.")
    print("\nWhat you saw (all labelled clusters):")
    print(pd.Series(result["category_counts"]).to_string())
    print("\nVisible category x industrial-type OSM tag in radius (counts):")
    print(pd.DataFrame(result["category_by_industrial_type_osm_flag"]).T[FLAG_VALUES].to_string())
    for key in ("all_labelled_clusters_base_rate", "industrial_looking",
                "other_visible_categories_excluding_cannot_tell"):
        c = result["comparison"][key]
        ci = c["wilson95"]
        txt = f"{c['x']} of {c['n']}" + (f" (95% interval {ci[0]:.0%}-{ci[1]:.0%})" if ci else "")
        print(f"\nOSM industrial-type tag present, {key.replace('_', ' ')}: {txt}")
    print("\nRead the first line as the base rate: the tag is common among all clusters, so a visible "
          "category only matters if it differs clearly from it.")
    print("Caution: small sample, one labeller, stratified (equal per class). Descriptive only; "
          "this does not show what causes any detection.")
    print(f"Saved: {p['summary']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Blind labelling sheet and comparison with OSM flags")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("draw", "evaluate"):
        sp = sub.add_parser(name)
        sp.add_argument("--root", type=Path, default=PROJECT_ROOT)
        sp.add_argument("--allow-incomplete", action="store_true")
        sp.add_argument("--skip-verify", action="store_true")
        if name == "draw":
            sp.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS)
            sp.add_argument("--seed", type=int, default=DEFAULT_SEED)
            sp.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    args = ap.parse_args(argv)
    try:
        return cmd_draw(args) if args.command == "draw" else cmd_evaluate(args)
    except (JoinIntegrityError, IncompleteContextError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
