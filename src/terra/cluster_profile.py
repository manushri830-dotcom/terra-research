"""Descriptive cluster profile (Stage A). Replaces the withdrawn composite priority score.

Two SEPARATE descriptive dimensions are reported for every persistent cluster:

1. Persistence   - how many distinct UTC dates the cluster had a detection (``active_days``),
                   plus an ordinal ``persistence_class``.
2. OSM context   - raw OpenStreetMap counts/distances and explicit presence flags
                   ("present" / "none_found" / "unknown").

Nothing is weighted, scaled, combined or ranked. Reasons (from the project audit):
  * persistence and OSM context are unrelated quantities (Spearman ~0.00 in this dataset), so a
    weighted sum has no scientific meaning and its ordering changes under reasonable alternatives;
  * most of the old context score only encoded "is any industrial-tagged feature mapped nearby";
  * a combined "priority" reads as a prediction about heat sources, which this data cannot support.

The output row order (active_days descending) is for presentation only and is NOT a ranking.
Context flags describe what is mapped in OpenStreetMap near a cluster; they say nothing about
what causes a thermal anomaly.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .analysis import (IncompleteContextError, JoinIntegrityError, load_and_join,
                       verify_osm_outputs)
from .compare import dumps_strict
from .config import PROJECT_ROOT

CLASS_BELOW_THRESHOLD = "below_threshold"
CLASS_ORDER = [CLASS_BELOW_THRESHOLD, "10-29", "30-59", "60+"]
FLAG_VALUES = ["present", "none_found", "unknown"]
DISTANCE_BASIS = "element_centre_point"

LEADING_COLUMNS = [
    "cluster_id", "geometry_fingerprint", "latitude", "longitude", "n_cells",
    # persistence dimension
    "active_days", "persistence_class", "observation_count", "first_detection", "last_detection",
    "night_ratio", "mean_frp", "median_frp", "max_frp", "high_conf_ratio",
    "type2_count", "type2_fraction",
    # OSM context dimension
    "osm_status", "osm_context_available",
    "industrial_tagged_in_radius", "n_industrial_tagged_features",
    "nearest_industrial_tagged_m", "nearest_industrial_tagged_tag",
    "road_in_radius", "n_road_features", "nearest_road_m", "nearest_road_class",
    "osm_distance_basis",
]
REQUIRED_COLUMNS = [
    "cluster_id", "active_days", "observation_count", "osm_status", "osm_context_available",
    "n_industrial_tagged_features", "nearest_industrial_tagged_m",
    "n_road_features", "nearest_road_m",
]

METHOD = (
    "Descriptive profile. Persistence and OpenStreetMap context are reported as separate "
    "dimensions. No weights, combined scores or rankings are computed. Row order "
    "(active_days descending) is for presentation only."
)
LIMITATIONS = [
    "'industrial_tagged_in_radius' means an OpenStreetMap element with one of the tags listed in "
    "osm_context.py was found within the search radius. That tag set is under review: it includes "
    "e.g. solar and wind generators and excludes quarries, landfills and building=industrial. "
    "It is not a classification of heat sources.",
    "Distances are measured to a single centre point of each OpenStreetMap element, not to its "
    "geometry, and can exceed the search radius. They are retained for transparency only "
    "(osm_distance_basis = element_centre_point) and are not used in any derived quantity.",
    "OpenStreetMap completeness varies by region. 'none_found' means no matching element is "
    "tagged in OpenStreetMap within the radius, not that nothing exists there.",
    "'unknown' means the OpenStreetMap query failed, was not attempted, or has no record. It is "
    "never the same as 'none_found'.",
    "Some clusters extend beyond the search radius around their centroid, so the context may not "
    "cover the whole cluster.",
    "Persistence counts distinct UTC dates with at least one detection; there is no denominator of "
    "observation opportunities (cloud cover, overpass geometry) and it mostly reflects "
    "night-time detections.",
    "No statement is made about what causes any thermal anomaly.",
]


def minmax(series: pd.Series) -> pd.Series:
    """Scale to [0, 1] using the observed min and max.

    Missing values stay missing, in every case. Non-finite values are treated as missing. If the
    scale is undefined (all values missing, a single value, or no spread) every output is NaN:
    inventing 0.0 would read as 'lowest'. Not used by any published output; kept as a tested
    utility for later rank-robustness analysis.
    """
    s = pd.to_numeric(series, errors="coerce").astype(float)
    s = s.where(np.isfinite(s))
    out = pd.Series(np.nan, index=s.index, dtype=float)
    valid = s.dropna()
    if valid.empty:
        return out
    lo, hi = float(valid.min()), float(valid.max())
    if hi == lo:
        return out
    return (s - lo) / (hi - lo)


def persistence_class(active_days: pd.Series) -> pd.Series:
    """Ordinal class from active days: 10-29, 30-59, 60+ (and 'below_threshold' if < 10)."""
    d = pd.to_numeric(active_days, errors="coerce")
    if d.isna().any():
        raise ValueError("active_days must be present for every cluster")
    labels = np.select([d < 10, d < 30, d < 60], [CLASS_BELOW_THRESHOLD, "10-29", "30-59"], "60+")
    return pd.Series(labels, index=active_days.index, dtype=object)


def context_flag(count: pd.Series, available: pd.Series) -> pd.Series:
    """'present' / 'none_found' / 'unknown'. Unknown context is never reported as none_found."""
    cnt = pd.to_numeric(count, errors="coerce")
    avail = available.astype(bool)
    flag = pd.Series("unknown", index=count.index, dtype=object)
    flag[avail & (cnt > 0)] = "present"
    flag[avail & (cnt == 0)] = "none_found"
    return flag


def build_profile(features: pd.DataFrame) -> pd.DataFrame:
    """Add descriptive columns to the validated feature table. No row is dropped or rescored."""
    missing = [c for c in REQUIRED_COLUMNS if c not in features.columns]
    if missing:
        raise ValueError(f"feature table is missing required columns: {missing}")
    p = features.copy()
    p["persistence_class"] = persistence_class(p["active_days"])
    p["industrial_tagged_in_radius"] = context_flag(p["n_industrial_tagged_features"],
                                                    p["osm_context_available"])
    p["road_in_radius"] = context_flag(p["n_road_features"], p["osm_context_available"])
    p["osm_distance_basis"] = DISTANCE_BASIS
    lead = [c for c in LEADING_COLUMNS if c in p.columns]
    rest = [c for c in p.columns if c not in lead]
    p = p[lead + rest]
    p = p.sort_values(["active_days", "observation_count", "cluster_id"],
                      ascending=[False, False, True], kind="mergesort").reset_index(drop=True)
    return p


def _counts(series: pd.Series, order: list[str]) -> dict:
    vc = series.value_counts()
    return {k: int(vc.get(k, 0)) for k in order}


def _crosstab(profile: pd.DataFrame, flag_col: str) -> dict:
    out = {}
    for cls in CLASS_ORDER:
        sub = profile.loc[profile["persistence_class"] == cls, flag_col]
        out[cls] = _counts(sub, FLAG_VALUES)
    return out


def summarise_profile(profile: pd.DataFrame, join_report: dict | None = None) -> dict:
    join_report = join_report or {}
    radius = sorted({int(r) for r in pd.to_numeric(profile.get("osm_radius_m", pd.Series(dtype=float)),
                                                   errors="coerce").dropna()})
    status_counts = profile["osm_status"].value_counts()
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "terra_version": __version__,
        "n_clusters": int(len(profile)),
        "method": METHOD,
        "inputs_sha256": join_report.get("input_files"),
        "join_check": {k: join_report.get(k) for k in (
            "n_matched", "missing_osm_ids", "orphan_osm_ids", "max_abs_latitude_diff_deg",
            "max_abs_longitude_diff_deg", "n_cells_mismatches", "query_hash_checked",
            "query_hash_mismatches", "warnings")},
        "persistence_classes": _counts(profile["persistence_class"], CLASS_ORDER),
        "osm_status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "osm_context_unknown": int((~profile["osm_context_available"].astype(bool)).sum()),
        "industrial_tagged_in_radius": _counts(profile["industrial_tagged_in_radius"], FLAG_VALUES),
        "road_in_radius": _counts(profile["road_in_radius"], FLAG_VALUES),
        "persistence_class_by_industrial_tagged": _crosstab(profile, "industrial_tagged_in_radius"),
        "persistence_class_by_road": _crosstab(profile, "road_in_radius"),
        "osm_radius_m": radius,
        "osm_distance_basis": DISTANCE_BASIS,
        "limitations": LIMITATIONS,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the descriptive cluster profile")
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="keep clusters whose OSM context is unknown (flagged, never zero-filled)")
    ap.add_argument("--skip-verify", action="store_true", help="skip the osm_verify gate")
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        if not args.skip_verify:
            verify_osm_outputs(root)
        features, report = load_and_join(root, allow_incomplete=args.allow_incomplete)
    except (JoinIntegrityError, IncompleteContextError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    profile = build_profile(features)
    summary = summarise_profile(profile, report)

    out_csv = root / "data" / "processed" / "cluster_profile.csv"
    out_json = root / "reports" / "cluster_profile_summary.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    profile.to_csv(out_csv, index=False, lineterminator="\n")
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_strict(summary))

    print(f"Clusters: {summary['n_clusters']}   OSM context unknown: {summary['osm_context_unknown']}")
    print("\nPersistence class x 'industrial-tagged element in OSM radius' (descriptive only):")
    table = pd.DataFrame(summary["persistence_class_by_industrial_tagged"]).T[FLAG_VALUES]
    print(table.to_string())
    print(f"\nSaved: {out_csv}\nSaved: {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
