"""Build data/measures/run_metrics.json, the per-run measures of the paper.

Serves every figure, table and in-text number that quotes a champion's speed, length or
Froude number, or the mobile fraction of newborns and lineages (Fig. 4, Supplementary
Figs. "Length, speed and Froude number", "Mobile newborns and lineages", Supplementary
Tables "Every run's champion" and "Tests between dimensions").

Input: the measures file written from the full run folders (path given on the command line).
Output: run_metrics.json with the same numbers and the paper's names for blocks and runs.

Run: python analysis/build/measures_run_metrics.py --source <measures json>
"""
import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run_id(key):
    d, s = re.fullmatch(r"(\d)D_s(\d+)", key).groups()
    return f"{d}D_seed{s}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=str(REPO / "data/measures/run_metrics.json"))
    a = ap.parse_args()
    src = json.loads(Path(a.source).read_text())

    out = {
        "description": "Frozen per-run measures of the main and rolling-penalised runs; see README.md in this folder.",
        "speed_window_s": [4, 10],
        "mobile_froude_threshold": src["threshold_FrL"],
        "cell_edge_m": src["edge"],
        "mobile_threshold_rederivation": {
            "n": src["threshold_rederived_4to10"]["n"],
            "pooled_median_FrL_fitness_18_22": src["threshold_rederived_4to10"]["pooled_median_FrL_fitness_18_22"],
            "rounded_2sf": src["threshold_rederived_4to10"]["rounded_2sf"],
        },
    }

    main_runs = {}
    for key, r in src["runs"].items():
        assert r["tumble_mode"] == "off" and not r["estimated"] and not r["final_generation_pending"]
        main_runs[run_id(key)] = {
            "last_generation": r["last_gen"],
            "n_organisms": r["n_individuals"],
            "n_organisms_with_speed": r["n_telemetry"],
            "curve_generations": r["curve_gens"],
            "curve_best_fitness": r["curve_best"],
            "champion": r["champion"],
            "best30": r["best30"],
            "best30_generation": r["best30_gen"],
            "best5": r["best5"],
            "improve_5_30": r["improve_5_30"],
            "lineage_outcomes": r["lineage_outcomes"],
        }
    out["main"] = main_runs
    out["main_per_dimension"] = src["per_dim"]
    out["main_lineage"] = src["lineage"]

    rolling = {}
    for d, seeds in src["rolling"].items():
        for s, r in seeds.items():
            r = dict(r)
            # The source note of the first replay set ends in "replay)"; the later set names its folder only.
            r["replay_set"] = 1 if r.pop("source").endswith("replay)") else 2
            rolling[f"{d}D_seed{s}"] = r
    out["main_rolling"] = rolling

    pen = {}
    for d, rows in src["anti_roll"].items():
        for r in rows:
            r = dict(r)
            pen[f"{d}D_seed{r.pop('seed')}"] = r
    out["rolling_penalised"] = pen
    # The generation-born-corrected lineage table is the one the paper draws (see README.md).
    out["rolling_penalised_lineage"] = src["anti_roll_lineage_gbfix"]

    text = json.dumps(out, indent=1)
    assert "/home" not in text and "/tmp" not in text
    Path(a.out).write_text(text + "\n")
    print("wrote", a.out, len(text), "bytes")


if __name__ == "__main__":
    main()
