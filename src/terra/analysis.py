"""Validated join of persistent clusters with OSM context (Stage A).

Why this module is strict
-------------------------
* ``cluster_id`` values (TC-00001, ...) are RANK LABELS assigned in Stage 2. They are not stable
  identifiers: re-running with other parameters or data can give the same label to a different
  place. So a join on ``cluster_id`` alone can silently attach one place's OSM context to another.
  Before joining we therefore prove the two tables describe the same clusters by comparing
  coordinates, cell counts and the recomputed Overpass ``query_hash``.
* OSM context may be unknown (query failed, not attempted, or no OSM record). Unknown is NOT the
  same as "nothing found". Unknown rows are kept, labelled ``osm_status``/``osm_context_available``
  and never filled with zeros.

Meaning of the context columns (for rows where context is available)
---------------------------------------------------------------------
* ``n_*`` counts are real counts (0 = the query succeeded and found none).
* ``nearest_*_m`` is NaN exactly when the matching count is 0 ("none found in the search radius").
For rows where context is unknown, all counts and distances are NaN.

This module describes surroundings only. It makes no statement about what causes a thermal anomaly.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .osm_client import query_hash
from .osm_context import build_query

AVAILABLE_STATUSES = ("ok_features", "ok_no_features")
UNKNOWN_STATUSES = ("failed", "not_attempted")
MISSING_RECORD = "missing_osm_record"
COORD_TOL_DEG = 1e-6

# OSM provenance columns get an "osm_" prefix in the joined table.
OSM_PROVENANCE_COLUMNS = [
    "status", "error_type", "error_detail", "http_attempts", "from_cache",
    "queried_utc", "query_version", "query_hash", "radius_m",
]
# Geometry columns present in both inputs; verified equal, then the OSM copy is dropped.
OSM_DUPLICATE_GEOMETRY = ["latitude", "longitude", "n_cells"]

# (count column, nearest-distance column) pairs whose NaN-semantics are checked.
COUNT_DISTANCE_PAIRS = [
    ("n_industrial_tagged_features", "nearest_industrial_tagged_m"),
    ("n_road_features", "nearest_road_m"),
]
CONTEXT_VALUE_COLUMNS = [
    "n_elements", "n_elements_without_location", "n_landuse_features", "landuse_industrial",
    "landuse_farmland", "landuse_forest", "landuse_residential", "n_natural_features",
    "n_industrial_tagged_features", "nearest_industrial_tagged_m", "n_road_features",
    "nearest_road_m",
]

_CLUSTER_REQUIRED = ["cluster_id", "latitude", "longitude", "n_cells"]
_OSM_REQUIRED = ["cluster_id", "latitude", "longitude", "n_cells", "status", "radius_m",
                 "query_hash"]


class JoinIntegrityError(ValueError):
    """The cluster table and the OSM table do not describe the same clusters (or are malformed)."""


class IncompleteContextError(ValueError):
    """Some clusters have unknown OSM context and allow_incomplete was not requested."""


def _head(items, n: int = 5) -> str:
    items = list(items)
    more = f" (+{len(items) - n} more)" if len(items) > n else ""
    return ", ".join(map(str, items[:n])) + more


def _check_ids(frame: pd.DataFrame, name: str, required: list[str]) -> None:
    missing_cols = [c for c in required if c not in frame.columns]
    if missing_cols:
        raise JoinIntegrityError(f"{name} is missing required columns: {missing_cols}")
    ids = frame["cluster_id"]
    if ids.isna().any():
        raise JoinIntegrityError(f"{name} contains missing cluster_id values")
    as_text = ids.astype(str)
    if (as_text != as_text.str.strip()).any() or (as_text.str.strip() == "").any():
        raise JoinIntegrityError(f"{name} has cluster_id values that are empty or padded with spaces")
    dup = as_text[as_text.duplicated()].unique()
    if len(dup):
        raise JoinIntegrityError(f"{name} contains duplicate cluster_id values: {_head(dup)}")


def validate_cluster_osm_alignment(clusters: pd.DataFrame, osm: pd.DataFrame,
                                   coord_tol: float = COORD_TOL_DEG,
                                   check_hash: bool = True) -> dict:
    """Prove that the OSM table describes the same clusters as the cluster table.

    Raises JoinIntegrityError listing every problem found. Returns a report dict on success.
    Clusters that have no OSM row are NOT an error here (see ``missing_ids`` in the report); the
    caller decides whether that is acceptable.
    """
    _check_ids(clusters, "persistent clusters", _CLUSTER_REQUIRED)
    _check_ids(osm, "OSM context", _OSM_REQUIRED)

    c = clusters.copy()
    o = osm.copy()
    c["cluster_id"] = c["cluster_id"].astype(str)
    o["cluster_id"] = o["cluster_id"].astype(str)
    c = c.set_index("cluster_id")
    o = o.set_index("cluster_id")

    ids_c, ids_o = set(c.index), set(o.index)
    orphans = sorted(ids_o - ids_c)
    missing = sorted(ids_c - ids_o)
    both = sorted(ids_c & ids_o)

    problems: list[str] = []
    warnings: list[str] = []

    if orphans:
        problems.append(f"{len(orphans)} OSM record(s) have no matching cluster "
                        f"(stale OSM file?): {_head(orphans)}")

    max_dlat = max_dlon = 0.0
    n_geo_bad = n_cells_bad = n_hash_bad = n_hash_checked = 0
    if both:
        cb, ob = c.loc[both], o.loc[both]
        dlat = (pd.to_numeric(cb["latitude"], errors="coerce")
                - pd.to_numeric(ob["latitude"], errors="coerce")).abs()
        dlon = (pd.to_numeric(cb["longitude"], errors="coerce")
                - pd.to_numeric(ob["longitude"], errors="coerce")).abs()
        bad_geo = dlat.isna() | dlon.isna() | (dlat > coord_tol) | (dlon > coord_tol)
        n_geo_bad = int(bad_geo.sum())
        if n_geo_bad:
            problems.append(
                f"{n_geo_bad} cluster(s) have different coordinates in the cluster table and the "
                f"OSM table (same cluster_id, different place - stale or mismatched file): "
                f"{_head(bad_geo[bad_geo].index)}")
        finite_lat, finite_lon = dlat.dropna(), dlon.dropna()
        max_dlat = float(finite_lat.max()) if len(finite_lat) else 0.0
        max_dlon = float(finite_lon.max()) if len(finite_lon) else 0.0

        cells_c = pd.to_numeric(cb["n_cells"], errors="coerce")
        cells_o = pd.to_numeric(ob["n_cells"], errors="coerce")
        bad_cells = cells_c.isna() | cells_o.isna() | (cells_c != cells_o)
        n_cells_bad = int(bad_cells.sum())
        if n_cells_bad:
            problems.append(f"{n_cells_bad} cluster(s) have different n_cells in the two tables: "
                            f"{_head(bad_cells[bad_cells].index)}")

        if check_hash:
            bad_hash_ids = []
            for cid in both:
                qh, rad = ob.at[cid, "query_hash"], ob.at[cid, "radius_m"]
                if pd.isna(qh) or pd.isna(rad):
                    continue  # e.g. 'not_attempted' rows carry no query
                n_hash_checked += 1
                expected = query_hash(build_query(float(cb.at[cid, "latitude"]),
                                                  float(cb.at[cid, "longitude"]), int(rad)))
                if expected != qh:
                    bad_hash_ids.append(cid)
            n_hash_bad = len(bad_hash_ids)
            if n_hash_bad:
                problems.append(
                    f"{n_hash_bad} OSM record(s) were not produced by the current query for these "
                    f"coordinates (query_hash mismatch): {_head(bad_hash_ids)}")

    radius_values = sorted({int(r) for r in pd.to_numeric(o["radius_m"], errors="coerce").dropna()})
    if len(radius_values) > 1:
        warnings.append(f"OSM records use more than one search radius: {radius_values}")

    rounded = c[["latitude", "longitude"]].astype(float).round(6)
    dup_geo = rounded[rounded.duplicated(keep=False)]
    if len(dup_geo):
        warnings.append(f"{len(dup_geo)} clusters share identical coordinates: {_head(dup_geo.index)}")

    if problems:
        raise JoinIntegrityError("Cluster/OSM join refused:\n  - " + "\n  - ".join(problems))

    return {
        "n_clusters": int(len(c)),
        "n_osm_records": int(len(o)),
        "n_matched": int(len(both)),
        "missing_osm_ids": missing,
        "orphan_osm_ids": orphans,
        "max_abs_latitude_diff_deg": max_dlat,
        "max_abs_longitude_diff_deg": max_dlon,
        "n_cells_mismatches": n_cells_bad,
        "query_hash_checked": int(n_hash_checked),
        "query_hash_mismatches": int(n_hash_bad),
        "radius_m_values": radius_values,
        "warnings": warnings,
    }


def geometry_fingerprint(latitude, longitude, n_cells) -> str:
    """Short hash of a cluster's geometry. Unlike cluster_id it does not depend on rank order."""
    text = f"{float(latitude):.6f}|{float(longitude):.6f}|{int(n_cells)}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def check_context_semantics(features: pd.DataFrame) -> None:
    """Enforce the meaning of counts / NaN distances (see module docstring). Raises on violation."""
    problems: list[str] = []
    avail = features["osm_context_available"].astype(bool)
    known, unknown = features[avail], features[~avail]
    for count_col, dist_col in COUNT_DISTANCE_PAIRS:
        for col in (count_col, dist_col):
            if col not in features.columns:
                raise JoinIntegrityError(f"joined table is missing context column {col}")
        cnt = pd.to_numeric(known[count_col], errors="coerce")
        dist = pd.to_numeric(known[dist_col], errors="coerce")
        for label, bad in {
            f"{count_col} is missing for a row whose OSM context is available": cnt.isna(),
            f"{count_col} is negative": cnt < 0,
            f"{count_col} == 0 but {dist_col} has a value": (cnt == 0) & dist.notna(),
            f"{count_col} > 0 but {dist_col} is missing": (cnt > 0) & dist.isna(),
        }.items():
            if bad.any():
                problems.append(f"{label}: {_head(known.loc[bad, 'cluster_id'])}")
    for col in CONTEXT_VALUE_COLUMNS:
        if col in unknown.columns and pd.to_numeric(unknown[col], errors="coerce").notna().any():
            ids = unknown.loc[pd.to_numeric(unknown[col], errors="coerce").notna(), "cluster_id"]
            problems.append(f"{col} holds a value for a row whose OSM context is unknown: {_head(ids)}")
    if problems:
        raise JoinIntegrityError("Inconsistent OSM context values:\n  - " + "\n  - ".join(problems))


def join_clusters_and_osm(clusters: pd.DataFrame, osm: pd.DataFrame,
                          allow_incomplete: bool = False) -> tuple[pd.DataFrame, dict]:
    """Validated join. Returns (features, report). Never drops or zero-fills a cluster."""
    report = validate_cluster_osm_alignment(clusters, osm)

    bad_status = sorted(set(osm["status"].dropna().astype(str))
                        - set(AVAILABLE_STATUSES) - set(UNKNOWN_STATUSES))
    if bad_status or osm["status"].isna().any():
        raise JoinIntegrityError(f"OSM table has invalid or missing status values: {bad_status}")

    o = osm.copy()
    o["cluster_id"] = o["cluster_id"].astype(str)
    o = o.drop(columns=[c for c in OSM_DUPLICATE_GEOMETRY if c in o.columns])
    o = o.rename(columns={c: f"osm_{c}" for c in OSM_PROVENANCE_COLUMNS if c in o.columns})

    c = clusters.copy()
    c["cluster_id"] = c["cluster_id"].astype(str)
    c = c.drop(columns=[x for x in ("cluster_label",) if x in c.columns])  # internal label

    features = c.merge(o, on="cluster_id", how="left", validate="one_to_one", indicator=True)
    if len(features) != len(clusters):
        raise JoinIntegrityError("the join changed the number of clusters")

    features["osm_status"] = features["osm_status"].where(features["_merge"] == "both", MISSING_RECORD)
    features = features.drop(columns="_merge")
    features["osm_context_available"] = features["osm_status"].isin(AVAILABLE_STATUSES)
    features["geometry_fingerprint"] = [
        geometry_fingerprint(a, b, n)
        for a, b, n in zip(features["latitude"], features["longitude"], features["n_cells"])
    ]

    counts = features["osm_status"].value_counts().to_dict()
    n_unknown = int((~features["osm_context_available"]).sum())
    report["osm_status_counts"] = {str(k): int(v) for k, v in counts.items()}
    report["n_context_unknown"] = n_unknown

    if n_unknown and not allow_incomplete:
        ids = features.loc[~features["osm_context_available"], "cluster_id"]
        raise IncompleteContextError(
            f"{n_unknown} of {len(features)} clusters have unknown OSM context "
            f"({report['osm_status_counts']}): {_head(ids)}. Unknown is not 'none found'. "
            "Re-run the OSM stage, or pass allow_incomplete=True / --allow-incomplete to keep "
            "them explicitly flagged.")

    check_context_semantics(features)
    return features, report


def load_and_join(root: Path, allow_incomplete: bool = False) -> tuple[pd.DataFrame, dict]:
    processed = Path(root) / "data" / "processed"
    clusters_path = processed / "persistent_clusters.csv"
    osm_path = processed / "osm_context.csv"
    for path in (clusters_path, osm_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")
    clusters = pd.read_csv(clusters_path)
    osm = pd.read_csv(osm_path)
    features, report = join_clusters_and_osm(clusters, osm, allow_incomplete=allow_incomplete)
    report["input_files"] = {
        "persistent_clusters.csv": _sha256(clusters_path),
        "osm_context.csv": _sha256(osm_path),
    }
    return features, report


def build_feature_table(root: Path, allow_incomplete: bool = False) -> pd.DataFrame:
    """Join persistent-cluster statistics with OSM context (validated; see module docstring)."""
    features, _ = load_and_join(root, allow_incomplete=allow_incomplete)
    return features


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_osm_outputs(root: Path) -> None:
    """Gate used by the command-line tools: refuse to proceed if Stage 4 outputs are invalid."""
    from .osm_verify import verify
    result = verify(Path(root))
    if not result.get("valid", False):
        raise JoinIntegrityError("osm_verify reports problems: " + "; ".join(result.get("problems", [])))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validated join of clusters and OSM context")
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="keep clusters whose OSM context is unknown (flagged, never zero-filled)")
    ap.add_argument("--skip-verify", action="store_true", help="skip the osm_verify gate")
    args = ap.parse_args(argv)
    try:
        if not args.skip_verify:
            verify_osm_outputs(args.root)
        features, report = load_and_join(args.root, allow_incomplete=args.allow_incomplete)
    except (JoinIntegrityError, IncompleteContextError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Persistent clusters : {report['n_clusters']}")
    print(f"OSM records         : {report['n_osm_records']}")
    print(f"Matched             : {report['n_matched']}  (orphans: {len(report['orphan_osm_ids'])}, "
          f"missing: {len(report['missing_osm_ids'])})")
    print(f"Max coordinate diff : {report['max_abs_latitude_diff_deg']} / "
          f"{report['max_abs_longitude_diff_deg']} deg")
    print(f"query_hash checked  : {report['query_hash_checked']} (mismatches: "
          f"{report['query_hash_mismatches']})")
    print(f"OSM status          : {report['osm_status_counts']}")
    for w in report["warnings"]:
        print(f"WARNING: {w}")

    out = Path(args.root) / "data" / "processed" / "cluster_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(out, index=False, lineterminator="\n")
    print(f"Saved feature table to: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
