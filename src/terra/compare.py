"""Stage 3: EXPLORATORY comparison of persistent candidates with FIRMS 'type 2' detections.

FIRMS type 2 = "other static land source". This is NOT a verified industrial label:
  * it is assigned by the FIRMS processing chain, so it is not independent ground truth;
  * a static-source mask is plausibly itself derived from recurrent detections, so some
    agreement with a persistence analysis is expected by construction (circularity);
  * 'static land source' is broader than industry and can include other fixed heat sources.
Therefore results here are descriptive overlap statistics, never accuracy/precision/recall of
industrial-source detection.

Statistical reporting (Stage A correction)
------------------------------------------
The test itself is unchanged: a two-sided conditional Fisher exact test on a 2x2 table, as
implemented by ``scipy.stats.fisher_exact``. Only the *representation* of the p-value changed:
a double-precision float cannot hold probabilities below ~1e-308, so SciPy returns exactly 0.0
for very extreme tables. A p-value is never exactly zero, so we now report

  * ``fisher_log10_p_value``  exact log10 of the two-sided p-value, computed in log space with
                              the same "probability <= observed" rule SciPy uses;
  * ``fisher_p_value``        the ordinary float when it is >= 1e-300, otherwise ``null``;
  * ``fisher_p_value_report`` a display string such as "= 1.2e-33" or "< 1e-300 (log10 p = -1230.5)".

The Fisher test treats cells as independent. Neighbouring cells are spatially dependent, so the
p-values are descriptive only (see LIMITATIONS).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import fisher_exact, hypergeom

from .config import PROJECT_ROOT

P_VALUE_FLOAT_FLOOR = 1e-300

LIMITATIONS = [
    "FIRMS type 2 is a product flag for 'other static land source', not confirmed industrial heat.",
    "The flag is produced by the FIRMS algorithm and is not independent of persistence, "
    "so overlap may be partly circular.",
    "Persistent cells necessarily have many detections, which gives them more chances to carry "
    "a type-2 flag. The comparison labelled 'exposure-matched' only requires comparison cells to "
    "have at least min_active_days detections; it does NOT match them to persistent cells on "
    "active days or detection counts (comparison cells have far fewer), so it does not remove "
    "this exposure effect.",
    "Fisher p-values are cell-level and assume independent cells; neighbouring cells are spatially "
    "dependent, so p-values are descriptive. Extremely small p-values are reported as log10 p "
    "because they underflow ordinary floating-point numbers.",
    "Results describe one 90-day winter-season window (Jan-Mar 2026) and one satellite (NOAA-20).",
    "No external ground truth (e.g. a verified facility inventory) is used.",
]

FISHER_TEST_DESCRIPTION = (
    "two-sided conditional Fisher exact test (SciPy fisher_exact semantics); cell-level, "
    "assumes independent cells"
)


def fisher_log10_p_two_sided(a: int, b: int, c: int, d: int, rel_tol: float = 1e-7) -> float:
    """Exact log10 of the two-sided Fisher p-value for the table [[a, b], [c, d]].

    Same definition as SciPy: the sum of probabilities of all tables (with the same margins)
    whose probability is <= that of the observed table (with a small relative tolerance).
    Computed in log space, so it stays finite when the p-value underflows a float.
    """
    a, b, c, d = int(a), int(b), int(c), int(d)
    row1, row2, col1, col2 = a + b, c + d, a + c, b + d
    total = row1 + row2
    if min(row1, row2, col1, col2) <= 0:
        return 0.0  # only one table is possible, so p = 1
    support = np.arange(max(0, col1 - row2), min(col1, row1) + 1)
    logpmf = hypergeom.logpmf(support, total, row1, col1)
    observed = hypergeom.logpmf(a, total, row1, col1)
    keep = logpmf <= observed + np.log1p(rel_tol)
    log10_p = float(logsumexp(logpmf[keep]) / np.log(10.0))
    return min(0.0, log10_p)


def _finite_or_none(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def _table(a: pd.Series, b: pd.Series) -> dict:
    """2x2 table of boolean series a (rows) x b (cols) with a Fisher exact test.

    Rows: group a / group b.  Columns: with / without a type-2 detection.
    (These are exposure/overlap counts, not classification results.)
    """
    a = a.astype(bool)
    b = b.astype(bool)
    a_t2 = int((a & b).sum())
    a_no = int((a & ~b).sum())
    b_t2 = int((~a & b).sum())
    b_no = int((~a & ~b).sum())
    n_a, n_b = a_t2 + a_no, b_t2 + b_no

    odds = p_float = log10_p = None
    note = None
    if n_a and n_b:
        raw_odds, raw_p = fisher_exact([[a_t2, a_no], [b_t2, b_no]])
        odds = _finite_or_none(raw_odds)
        if odds is None:
            note = "odds ratio undefined or infinite (a table cell is zero)"
        raw_p = float(raw_p)
        p_float = raw_p if raw_p >= P_VALUE_FLOAT_FLOOR else None
        log10_p = fisher_log10_p_two_sided(a_t2, a_no, b_t2, b_no)

    if log10_p is None:
        report = "undefined (a group is empty)"
    elif p_float is None:
        report = f"< 1e-300 (log10 p = {log10_p:.1f})"
    else:
        report = f"= {p_float:.3g}"

    out = {
        "group_a_with_type2": a_t2, "group_a_without_type2": a_no,
        "group_b_with_type2": b_t2, "group_b_without_type2": b_no,
        "share_a_with_type2": a_t2 / n_a if n_a else None,
        "share_b_with_type2": b_t2 / n_b if n_b else None,
        "fisher_test": FISHER_TEST_DESCRIPTION,
        "fisher_odds_ratio": odds,
        "fisher_p_value": p_float,
        "fisher_log10_p_value": log10_p,
        "fisher_p_value_report": report,
    }
    if note:
        out["fisher_odds_ratio_note"] = note
    return out


def type2_overlap(cell_stats: pd.DataFrame, clusters: pd.DataFrame, min_active_days: int) -> dict:
    s = cell_stats
    persistent = s["active_days"] >= min_active_days
    has_t2 = s["has_type2"]

    result: dict = {"min_active_days": int(min_active_days), "limitations": LIMITATIONS}

    # (a) persistent cells vs all other occupied cells
    result["persistent_vs_all_other_cells"] = _table(persistent, has_t2)

    # (b) comparison restricted to cells with >= min_active_days detections.
    #     NOTE: this is NOT matched on active days or detection counts (see LIMITATIONS).
    matched_pool = persistent | (s["observation_count"] >= min_active_days)
    sub = s[matched_pool]
    result["persistent_vs_exposure_matched_cells"] = _table(sub["active_days"] >= min_active_days,
                                                            sub["has_type2"])
    result["persistent_vs_exposure_matched_cells"]["n_matched_non_persistent_cells"] = \
        int((sub["active_days"] < min_active_days).sum())
    result["persistent_vs_exposure_matched_cells"]["comparator_definition"] = (
        f"non-persistent cells having at least {int(min_active_days)} detections in total; "
        "not matched to persistent cells on active days or detection counts"
    )

    # (c) detection-level share of type-2 detections
    t2_in = int(s.loc[persistent, "type2_count"].sum()); n_in = int(s.loc[persistent, "observation_count"].sum())
    t2_out = int(s.loc[~persistent, "type2_count"].sum()); n_out = int(s.loc[~persistent, "observation_count"].sum())
    result["detection_level"] = {
        "type2_share_in_persistent_cells": t2_in / n_in if n_in else None,
        "type2_share_in_other_cells": t2_out / n_out if n_out else None,
        "type2_detections_total": t2_in + t2_out,
        "type2_detections_in_persistent_cells": t2_in,
    }

    # (d) coverage of type-2 cells by persistent cells
    n_t2_cells = int(has_t2.sum())
    result["type2_cell_coverage"] = {
        "cells_with_type2": n_t2_cells,
        "of_which_persistent": int((has_t2 & persistent).sum()),
        "share_persistent": float((has_t2 & persistent).sum() / n_t2_cells) if n_t2_cells else None,
    }

    # (e) cluster-level categories
    if len(clusters):
        frac = clusters["type2_fraction"]
        result["cluster_level"] = {
            "n_clusters": int(len(clusters)),
            "no_type2_detections": int((clusters["type2_count"] == 0).sum()),
            "some_type2_detections": int(((clusters["type2_count"] > 0) & (frac < 0.5)).sum()),
            "majority_type2_detections": int((frac >= 0.5).sum()),
        }
    else:
        result["cluster_level"] = {"n_clusters": 0}
    return result


# ------------------------------------------------------------------ standalone regeneration
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def dumps_strict(obj) -> str:
    """JSON text that is valid strict JSON (raises on NaN/Infinity instead of writing them)."""
    return json.dumps(obj, indent=2, default=_json_default, allow_nan=False)


def main(argv=None) -> int:
    """Recompute only reports/type2_overlap.json from saved Stage 2 outputs.

    Avoids re-running the whole pipeline (which would rewrite every Stage 1-3 output).
    """
    ap = argparse.ArgumentParser(description="Recompute reports/type2_overlap.json")
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--min-active-days", type=int, default=None,
                    help="default: value recorded in reports/run_manifest.json (else 10)")
    args = ap.parse_args(argv)
    root = Path(args.root)

    cells_path = root / "data" / "processed" / "cell_statistics.csv.gz"
    clusters_path = root / "data" / "processed" / "persistent_clusters.csv"
    for p in (cells_path, clusters_path):
        if not p.exists():
            print(f"ERROR: missing input {p}", file=sys.stderr)
            return 1

    min_days = args.min_active_days
    if min_days is None:
        manifest = root / "reports" / "run_manifest.json"
        min_days = 10
        if manifest.exists():
            min_days = int(json.loads(manifest.read_text(encoding="utf-8"))
                           .get("params", {}).get("min_active_days", 10))

    cells = pd.read_csv(cells_path)
    clusters = pd.read_csv(clusters_path)
    result = type2_overlap(cells, clusters, min_days)

    out = root / "reports" / "type2_overlap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_strict(result))
    for key in ("persistent_vs_all_other_cells", "persistent_vs_exposure_matched_cells"):
        t = result[key]
        print(f"{key}: OR={t['fisher_odds_ratio']}, p {t['fisher_p_value_report']}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
