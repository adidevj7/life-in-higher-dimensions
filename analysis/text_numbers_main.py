"""In-text numbers of the Results (main text) and of Supplementary S12-S15 that come from the per-run measures.

Prints each sentence fragment with the value computed from the data, and writes them all to
outputs/text_numbers_main.json. Covers: relative speed and Froude number "about twice" 2D; 2D bodies
"more than twice as long" (7.56 against 3.41 m); 4D ahead of 3D by 0.43 body lengths per second (0.42
in the rolling-penalised runs); p = 0.019 over all 16 runs, 0.087 in the main runs alone, 0.20 in the
rolling-penalised runs alone; two of five 4D and all five 5D champions ralk; the mobile threshold
0.16; mobile newborns (nearly half in 2D, 16 of 1,980 in 4D, none of 1,980 in 5D, Wilson upper bound
0.19 %); mobile lineages within eight generations; the degrees-of-freedom sentences of S13; the
8 to 13 turns of the ralkers; CPU replays within 2 %; GPU-hours (about 2,300 in 5D); the compute sentence of
the Methods (about 30,000 organisms, a 5D run 8 to 12 days on two GPUs against under two days on one GPU in 2D).

Inputs: data/measures/ (run_metrics.json, organisms/, champion_replays.csv, compute_runs.csv, compute_segments.csv).
Output: outputs/text_numbers_main.json.
Run: python analysis/text_numbers_main.py   (a few seconds; no simulator)
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import statsmodels.api as sm
from scipy import stats

from analysis.common import measures as M
from analysis.common.paths import DATA, DIMENSIONS as DIMS, MAIN_SEEDS as SEEDS, MOBILE_FROUDE, output_path
from analysis.common.paths import ROLLING_PENALISED_SEEDS as PEN_SEEDS
from analysis.table_tests_pooled import strat_p

NAME = "text_numbers_main"
OUT = []


def plain(v):
    """NumPy numbers to plain Python numbers, so that the values print and save cleanly."""
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def say(where, fragment, value, printed):
    """Record one in-text number: where it is, the sentence fragment, the computed value and what the paper prints."""
    value = plain(value)
    OUT.append(dict(where=where, fragment=fragment, value=value, printed=printed))
    print(f"[{where}] {fragment}\n    computed: {value}    paper: {printed}")


def champ(d, key, campaign="main"):
    seeds = SEEDS if campaign == "main" else PEN_SEEDS
    return np.array([M.champion(d, s, campaign)[key] for s in seeds], float)


def main():
    m = M.run_metrics()
    rel = {d: champ(d, "body_lengths_per_s").mean() for d in DIMS}
    fr = {d: champ(d, "Fr_L").mean() for d in DIMS}
    length = {d: champ(d, "L_dir").mean() for d in DIMS}
    say("Results", "3D and 4D champions cover about twice as many body lengths per second as 2D ones (ratio of means 3D/2D, 4D/2D)",
        [round(rel[3] / rel[2], 3), round(rel[4] / rel[2], 3)], "about twice")
    say("Results", "and their Froude numbers are about twice as high (ratio of means 3D/2D, 4D/2D)",
        [round(fr[3] / fr[2], 3), round(fr[4] / fr[2], 3)], "about twice")
    say("Results", "2D bodies are more than twice as long as 3D ones (mean length 2D, 3D in m; ratio)",
        [round(length[2], 3), round(length[3], 3), round(length[2] / length[3], 3)], "more than twice; 7.56 vs 3.41 m (Supplementary Table tests)")

    gap_main = rel[4] - rel[3]
    gap_pen = champ(4, "body_lengths_per_s", "rolling_penalised").mean() - champ(3, "body_lengths_per_s", "rolling_penalised").mean()
    say("Results; S14", "4D is ahead of 3D in relative speed by (main runs; rolling-penalised runs), body lengths per second",
        [round(gap_main, 4), round(gap_pen, 4)], "0.43; 0.42")
    a4, a3 = champ(4, "body_lengths_per_s"), champ(3, "body_lengths_per_s")
    p4, p3 = champ(4, "body_lengths_per_s", "rolling_penalised"), champ(3, "body_lengths_per_s", "rolling_penalised")
    p_all, n_all, _ = strat_p([(a4, a3), (p4, p3)])
    p_main, n_main, _ = strat_p([(a4, a3)])
    p_pen, n_pen, _ = strat_p([(p4, p3)])
    say("Abstract; Results; Fig. 1; S14", f"over all 16 runs of 3D and 4D the gap is significant (stratified permutation test, {n_all} relabellings)",
        round(p_all, 4), "p = 0.02 (0.019 in S14)")
    say("S14", f"the main runs alone give ({n_main} splits)", round(p_main, 4), "0.087")
    say("S14", f"and the three penalised runs alone ({n_pen} splits; smallest possible p {2 / n_pen:.2f})", round(p_pen, 4), "0.20; smallest 0.1")

    replays = list(csv.DictReader(open(DATA / "measures" / "champion_replays.csv")))
    rollers = {d: sum(1 for r in replays if r["campaign"] == "main" and r["run"].startswith(f"{d}D_") and r["turns_rigid_fit"]
                      and abs(float(r["turns_rigid_fit"])) > 0.9) for d in (3, 4, 5)}
    say("Results; S13", "champions that turn more than 0.9 times in 10 s in the plane of travel and gravity (3D, 4D, 5D, of five)",
        [rollers[3], rollers[4], rollers[5]], "none in 3D; two of five 4D; all five 5D")
    turns = sorted(abs(float(r["turns_rigid_fit"])) for r in replays if r["campaign"] == "main" and r["turns_rigid_fit"]
                   and abs(float(r["turns_rigid_fit"])) > 0.9)
    say("S13", "the 4D and 5D ralkers turn over (range of net turns in 10 s)", [round(turns[0], 2), round(turns[-1], 2)], "8 to 13 times")
    pen_turns = [abs(float(r["turns_rigid_fit"])) for r in replays if r["campaign"] == "rolling_penalised"]
    say("S13", "none of the 12 rolling-penalised champions rolls (largest net turns)", round(max(pen_turns), 3), "none rolls")
    rel_replay = []
    for r in replays:
        d, s = int(r["run"][0]), int(r["run"].split("seed")[1])
        rel_replay.append(abs(float(r["cpu_replay_distance_m"]) / M.champion(d, s, r["campaign"])["fitness"] - 1))
    say("Methods; S12", "CPU replays of the 32 champions reproduce their stored distance within (largest relative difference, per cent)",
        round(100 * max(rel_replay), 2), "within 2%")

    th = m["mobile_threshold_rederivation"]
    say("Results; S13", f"mobile threshold: median Fr_L of the {th['n']} rolling-penalised organisms with fitness 18-22 m, pooled",
        round(th["pooled_median_FrL_fitness_18_22"], 4), "0.16")
    cmin = min(min(champ(d, "Fr_L").min(), champ(d, "Fr_L", "rolling_penalised").min()) for d in DIMS)
    say("S13", "every champion lies far above it (smallest champion Fr_L, all 32 runs)", round(cmin, 3), "far above 0.16")

    lin = m["main_lineage"]
    for d in DIMS:
        x, n = lin[str(d)]["0"]["x"], lin[str(d)]["0"]["n"]
        say("Results; Fig. 4", f"{d}D newborns that are mobile once trained", f"{x} of {n:,} ({100 * x / n:.1f} %)",
            {2: "nearly half", 3: "", 4: "16 of 1,980", 5: "none of 1,980"}[d])
    x5, n5 = lin["5"]["0"]["x"], lin["5"]["0"]["n"]
    say("S14", "95 % Wilson upper bound on the share of mobile 5D newborns (per cent)", round(100 * M.wilson(x5, n5)[1], 3), "0.19%")
    say("Results; S13", "lineages with a mobile member within eight generations of their newborn, 4D and 5D (per cent)",
        [round(100 * lin["4"]["8"]["p"], 2), round(100 * lin["5"]["8"]["p"], 2)], "a few per cent")
    say("S13", "the same in 2D and 3D, against the share of mobile newborns (per cent; k = 8, k = 0)",
        [[round(100 * lin[str(d)]["8"]["p"], 1), round(100 * lin[str(d)]["0"]["p"], 1)] for d in (2, 3)], "close to the share of mobile newborns")

    # S13, degrees of freedom: newborns of 2D-4D, logistic in ln(muscles)
    rows = [(d, r["muscles"], int((r["froude"] or 0.0) >= MOBILE_FROUDE)) for d in DIMS for s in SEEDS for r in M.organisms(d, s)
            if r["kind"] == "newborn"]
    A = np.array(rows, float)
    Dd, Mu, Yy = A[:, 0], A[:, 1], A[:, 2]
    m3 = Dd == 3
    terc = np.quantile(Mu[m3], [1 / 3, 2 / 3])
    low, high = m3 & (Mu <= terc[0]), m3 & (Mu > terc[1])
    say("S13", "within 3D, the third of newborns with the most muscles is mobile (share relative to the third with the fewest)",
        round(Yy[high].mean() / Yy[low].mean(), 3), "half as often")
    k = Dd < 5
    lx = np.log(Mu)
    f1 = sm.Logit(Yy[k], sm.add_constant(lx[k])).fit(disp=0)
    f2 = sm.Logit(Yy[k], np.column_stack([sm.add_constant(lx[k]), Dd[k] == 3, Dd[k] == 4]).astype(float)).fit(disp=0)
    exp4 = float(f1.predict(sm.add_constant(lx[Dd == 4], has_constant="add")).sum())
    say("S13", "one logistic curve in ln(muscles) fitted to 2D-4D newborns expects this many mobile 4D newborns (observed; ratio)",
        [round(exp4, 1), int(Yy[Dd == 4].sum()), round(exp4 / Yy[Dd == 4].sum(), 2)], "about three times as many")
    p_lr = float(stats.chi2.sf(2 * (f2.llf - f1.llf), 2))
    say("S13", "letting the dimension shift the curve improves the fit (likelihood ratio p)", float(f"{p_lr:.3g}"), "p < 1e-13")

    comp = list(csv.DictReader(open(DATA / "measures" / "compute_runs.csv")))
    gh = {d: sum(float(r["gpu_hours"]) for r in comp if r["campaign"] == "main" and r["run"].startswith(f"{d}D_")) for d in DIMS}
    say("Results", "the five-dimensional runs alone took (GPU-hours, five main runs)", round(gh[5], 1), "about 2,300")
    n_org = sum(len(M.organisms(d, s)) for d in DIMS for s in SEEDS)
    say("Methods", "the 20 main runs trained about 30,000 organisms (rows of the organism tables)", n_org, "about 30,000")
    segs = list(csv.DictReader(open(DATA / "measures" / "compute_segments.csv")))
    gpus = {d: sorted({int(r["n_gpu"]) for r in segs if r["campaign"] == "main" and r["run"].startswith(f"{d}D_")}) for d in (2, 5)}
    wall = {d: [float(r["wall_hours"]) for r in comp if r["campaign"] == "main" and r["run"].startswith(f"{d}D_")] for d in (2, 5)}
    say("Methods", "a single 5D run took (days of wall-clock time, shortest and longest; GPUs per run)",
        [round(min(wall[5]) / 24, 2), round(max(wall[5]) / 24, 2), gpus[5]], "8 to 12 days on two GPUs")
    say("Methods", "against (hours of wall-clock time of a 2D run, shortest and longest; GPUs per run)",
        [round(min(wall[2]), 2), round(max(wall[2]), 2), gpus[2]], "under two days on one GPU")
    say("Results", "runs per dimension; newborns per dimension", [len(SEEDS), lin["2"]["0"]["n"]], "five; 1,980")

    output_path(NAME + ".json").write_text(json.dumps(OUT, indent=1) + "\n")
    print("wrote", output_path(NAME + ".json"))


if __name__ == "__main__":
    main()
