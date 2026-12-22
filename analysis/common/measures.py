"""Loaders for the per-run and per-organism measures in data/measures/.

Used by the scripts of Fig. 4, the Supplementary Figs. on length, speed, Froude number and
mobility, the Supplementary Tables of champions and tests, and the in-text numbers.
The structure of the files is documented in data/measures/README.md.
"""
import csv
import gzip
import json
import math
from functools import lru_cache

from .paths import DATA, DIMENSIONS, MAIN_SEEDS, MOBILE_FROUDE, ROLLING_PENALISED_SEEDS

MEASURES = DATA / "measures"
CAMPAIGN_SEEDS = {"main": MAIN_SEEDS, "rolling_penalised": ROLLING_PENALISED_SEEDS}
_INT_COLUMNS = {"uid", "parent", "lineage", "generation_born", "age", "cells", "nodes", "plan_nodes", "muscles",
                "first_mobile_iteration", "generation_born_uncorrected"}
_TEXT_COLUMNS = {"kind", "mutation"}


def run_id(d, seed):
    """Run id used everywhere in the data, e.g. '4D_seed42'."""
    return f"{d}D_seed{seed}"


@lru_cache(maxsize=1)
def run_metrics():
    """The whole of run_metrics.json as a dict."""
    return json.loads((MEASURES / "run_metrics.json").read_text())


def champion(d, seed, campaign="main"):
    """Measures of a run's champion: the 'champion' block of a main run, or the rolling-penalised entry."""
    m = run_metrics()
    if campaign == "main":
        return m["main"][run_id(d, seed)]["champion"]
    return m["rolling_penalised"][run_id(d, seed)]


def _convert(column, text):
    if text == "":
        return None
    if column in _TEXT_COLUMNS:
        return text
    if column in _INT_COLUMNS:
        return int(text)
    return float(text)


@lru_cache(maxsize=64)
def _organisms(campaign, d, seed):
    path = MEASURES / "organisms" / campaign / f"{run_id(d, seed)}.csv.gz"
    with gzip.open(path, "rt") as f:
        rows = list(csv.DictReader(f))
    return tuple({k: _convert(k, v) for k, v in r.items()} for r in rows)


def organisms(d, seed, campaign="main"):
    """Rows of one run's organism table: a list of dicts (missing values are None), in file order."""
    return [dict(r) for r in _organisms(campaign, d, seed)]


def organisms_by_uid(d, seed, campaign="main"):
    """One run's organism table as {uid: row}."""
    return {r["uid"]: r for r in organisms(d, seed, campaign)}


def all_runs(campaign="main"):
    """(d, seed) of every run of a campaign, in the paper's order."""
    return [(d, s) for d in DIMENSIONS for s in CAMPAIGN_SEEDS[campaign]]


def is_mobile(row, threshold=MOBILE_FROUDE):
    """True if the organism's Froude number Fr_L is at least the threshold (False if it has none)."""
    fr = row.get("froude")
    return fr is not None and math.isfinite(fr) and fr >= threshold


def wilson(x, n, z=1.96):
    """Wilson score interval (lower, upper) of x successes in n trials; z = 1.96 gives 95 %."""
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)
