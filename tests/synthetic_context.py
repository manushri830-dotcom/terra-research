"""Synthetic cluster and OSM-context tables for Stage A tests (no network, no real data)."""
import _path  # noqa: F401
import numpy as np
import pandas as pd

from terra.osm_client import query_hash
from terra.osm_context import build_query

CONTEXT_COLUMNS = [
    "n_elements", "n_elements_without_location", "n_landuse_features", "landuse_industrial",
    "landuse_farmland", "landuse_forest", "landuse_residential", "n_natural_features",
    "n_industrial_tagged_features", "nearest_industrial_tagged_m", "n_road_features",
    "nearest_road_m",
]

# (n_industrial, nearest_industrial_m, n_roads, nearest_road_m) for cluster index 0, 1, 2, 0, ...
_PATTERNS = [(0, np.nan, 2, 40.0), (3, 120.0, 4, 15.0), (1, 800.0, 0, np.nan)]


def make_clusters(n: int = 3, active_days=None) -> pd.DataFrame:
    active_days = active_days or [90 - 20 * i for i in range(n)]
    rows = []
    for i in range(n):
        rows.append({
            "cluster_id": f"TC-{i + 1:05d}", "cluster_label": i + 1,
            "observation_count": 100 + 10 * i, "active_days": active_days[i],
            "first_detection": "2026-01-01", "last_detection": "2026-03-31",
            "mean_frp": 1.5, "median_frp": 1.2, "max_frp": 4.0,
            "latitude": 20.123456 + i, "longitude": 80.654321 + i,
            "night_ratio": 0.9, "high_conf_ratio": 0.0, "type2_count": 5, "type2_fraction": 0.5,
            "n_cells": 2 + i,
        })
    return pd.DataFrame(rows)


def make_osm(clusters: pd.DataFrame, radius_m: int = 1000) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(clusters.itertuples(index=False)):
        n_ind, d_ind, n_road, d_road = _PATTERNS[i % len(_PATTERNS)]
        rows.append({
            "cluster_id": c.cluster_id, "latitude": c.latitude, "longitude": c.longitude,
            "n_cells": c.n_cells, "radius_m": radius_m, "status": "ok_features",
            "error_type": None, "error_detail": None, "http_attempts": 1, "from_cache": False,
            "queried_utc": "2026-10-25T06:00:00Z", "query_version": "1",
            "query_hash": query_hash(build_query(float(c.latitude), float(c.longitude), radius_m)),
            "n_elements": n_ind + n_road + 1, "n_elements_without_location": 0,
            "n_landuse_features": 1, "landuse_industrial": 0, "landuse_farmland": 0,
            "landuse_forest": 0, "landuse_residential": 0, "n_natural_features": 0,
            "n_industrial_tagged_features": n_ind, "nearest_industrial_tagged_m": d_ind,
            "nearest_industrial_tagged_tag": "landuse=industrial" if n_ind else None,
            "n_road_features": n_road, "nearest_road_m": d_road,
            "nearest_road_class": "primary" if n_road else None,
        })
    return pd.DataFrame(rows)


def set_unknown(osm: pd.DataFrame, cluster_id: str, status: str = "failed") -> pd.DataFrame:
    """Mark one OSM record as unknown the way Stage 4 does: context values empty (NaN)."""
    out = osm.copy()
    m = out["cluster_id"] == cluster_id
    out.loc[m, "status"] = status
    for col in CONTEXT_COLUMNS + ["nearest_industrial_tagged_tag", "nearest_road_class"]:
        out.loc[m, col] = np.nan if col in CONTEXT_COLUMNS else None
    if status == "failed":
        out.loc[m, "error_type"] = "http_502"
    else:  # not_attempted rows carry no query information
        out.loc[m, ["radius_m", "query_hash", "query_version", "http_attempts"]] = np.nan
    return out
