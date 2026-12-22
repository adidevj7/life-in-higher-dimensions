"""Supplementary Table "Tests between dimensions, main and rolling-penalised runs" (Supplementary S14).

Top: 4D against 3D on five measures of the champions (relative speed, Froude number Fr_L, speed,
length, distance). Bottom: relative speed for every pair of dimensions. For each: the difference of
means in the five main runs, in the three rolling-penalised runs, and in all 16 runs of the two
dimensions with a 95 % interval; p of an exact two-sided permutation test over the 16 runs with the
dimension labels exchanged only within each campaign (252 x 20 = 5,040 relabellings), and Holm's
adjustment over the five measures (top) or the six pairs (bottom). This gives the p = 0.02 of the
abstract (4D against 3D, relative speed).

Also computed (values file only): the dimension x campaign interaction for 3D and 4D, leave-one-run-out
and leave-one-seed-out ranges of p, seed-cluster tests, and the check that a main run and the
rolling-penalised run with the same seed start from the same newborns.

The paper's table is typed below as the expected values; the script stops with an error if any
cell of the table it writes differs (the values file is written first).

Inputs: data/measures/run_metrics.json, data/measures/organisms/, data/measures/genome_hashes/.
Outputs: outputs/table_tests_pooled.tex (table body), outputs/table_tests_pooled.csv, outputs/table_tests_pooled_values.json.
Run: python analysis/table_tests_pooled.py   (about four minutes on one CPU; --no-independence skips the newborn check)
"""
import argparse
import csv
import gzip
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats

from analysis.common import measures as M
from analysis.common.paths import DATA, DIMENSIONS as DIMS, GRAVITY, MAIN_SEEDS as SEEDS, output_path
from analysis.common.paths import ROLLING_PENALISED_SEEDS as PEN_SEEDS

NAME = "table_tests_pooled"

# Expected values: Supplementary Table "Tests between dimensions, main and rolling-penalised runs",
# as printed. The script stops with an error if any cell of the table it writes differs.
PAPER = r"""
\toprule
\textit{4D against 3D} & Main & Penalised & All 16 [95\% interval] & $p$ & Holm $p$ \\
Relative speed (body lengths\,s$^{-1}$) & +0.43 & +0.42 & +0.43 [+0.09, +0.74] & 0.019 & 0.056 \\
Froude number $\mathrm{Fr}_L$ & +0.21 & +0.17 & +0.20 [$-$0.14, +0.53] & 0.224 & 0.224 \\
Speed (m\,s$^{-1}$) & $-$0.56 & $-$0.62 & $-$0.58 [$-$1.10, $-$0.07] & 0.027 & 0.056 \\
Length (m) & $-$0.67 & $-$0.70 & $-$0.68 [$-$1.07, $-$0.26] & 0.006 & \textbf{0.032} \\
Distance (m) & $-$5.5 & $-$6.3 & $-$5.8 [$-$10.1, $-$1.5] & 0.012 & \textbf{0.048} \\
\midrule
\textit{Relative speed} & Main & Penalised & All 16 [95\% interval] & $p$ & Holm $p$ \\
3D $-$ 2D & +1.33 & +1.23 & +1.29 [+1.05, +1.53] & 0.0004 & \textbf{0.002} \\
4D $-$ 2D & +1.76 & +1.65 & +1.72 [+1.38, +2.04] & 0.0004 & \textbf{0.002} \\
5D $-$ 2D & +1.55 & +0.77 & +1.26 [+0.78, +1.74] & 0.0004 & \textbf{0.002} \\
4D $-$ 3D & +0.43 & +0.42 & +0.43 [+0.09, +0.74] & 0.019 & 0.056 \\
5D $-$ 3D & +0.22 & $-$0.46 & $-$0.03 [$-$0.50, +0.43] & 0.878 & 0.878 \\
5D $-$ 4D & $-$0.20 & $-$0.88 & $-$0.46 [$-$0.97, +0.07] & 0.083 & 0.167 \\
\bottomrule
"""
MEASURES = ["body_lengths_per_s", "Fr_L", "speed", "fitness", "L_dir"]          # fitness = distance walked in 10 s (m)
PAIRS = [(3, 2), (4, 2), (5, 2), (4, 3), (5, 3), (5, 4)]
LABELS = {"body_lengths_per_s": (r"Relative speed (body lengths\,s$^{-1}$)", 2), "Fr_L": (r"Froude number $\mathrm{Fr}_L$", 2),
          "speed": (r"Speed (m\,s$^{-1}$)", 2), "L_dir": (r"Length (m)", 2), "fitness": (r"Distance (m)", 1)}
TABLE_ORDER = ["body_lengths_per_s", "Fr_L", "speed", "L_dir", "fitness"]


def val(d, campaign, key):
    """Champion values of one dimension and campaign ('main' or 'pen'), in seed order."""
    if campaign == "main":
        return [M.champion(d, s)[key] for s in SEEDS]
    return [M.champion(d, s, "rolling_penalised")[key] for s in PEN_SEEDS]


def splits(N, n):
    idx = np.array(list(itertools.combinations(range(N), n)))
    mask = np.zeros((len(idx), N), bool)
    mask[np.arange(len(idx))[:, None], idx] = True
    return mask


def strat_null(strata):
    w = np.array([len(a) + len(b) for a, b in strata], float)
    w = w / w.sum()
    per = [(splits(len(a) + len(b), len(a)), len(a), len(a) + len(b)) for a, b in strata]
    return w, per


def strat_T(strata, w):
    """Weighted sum over strata of the difference of means; w_k = n_k / sum n_k."""
    return float(sum(wk * (np.mean(a) - np.mean(b)) for wk, (a, b) in zip(w, strata)))


def strat_perm_dist(strata, w, per):
    """T for every combination of within-stratum relabellings (full product)."""
    parts = []
    for (a, b), (mk, n, N) in zip(strata, per):
        pool = np.r_[a, b]
        s1 = mk @ pool
        parts.append(s1 / n - (pool.sum() - s1) / (N - n))
    T = np.zeros(1)
    for wk, g in zip(w, parts):
        T = (T[:, None] + wk * g[None, :]).ravel()
    return T


def strat_p(strata):
    strata = [(np.asarray(a, float), np.asarray(b, float)) for a, b in strata]
    w, per = strat_null(strata)
    T = strat_perm_dist(strata, w, per)
    t0 = strat_T(strata, w)
    return float(np.mean(np.abs(T) >= abs(t0) - 1e-12)), len(T), t0


def strat_ci(strata, alpha=0.05, ngrid=16001):
    """Shifts of the higher dimension (all strata) that the stratified two-sided test does not reject at alpha."""
    strata = [(np.asarray(a, float), np.asarray(b, float)) for a, b in strata]
    w, per = strat_null(strata)
    d0 = strat_T(strata, w)
    allv = np.concatenate([np.r_[a, b] for a, b in strata])
    W = 3 * (np.ptp(allv) + abs(d0)) + 1e-9
    grid = np.linspace(d0 - W, d0 + W, ngrid)
    keep = []
    for dl in grid:
        sh = [(a - dl, b) for a, b in strata]
        T = strat_perm_dist(sh, w, per)
        keep.append(np.mean(np.abs(T) >= abs(strat_T(sh, w)) - 1e-12) > alpha)
    keep = np.array(keep)
    if keep[0] or keep[-1]:          # the test cannot reject anywhere (3 v 3: smallest p 0.1): the interval is unbounded
        return [None, None], float(grid[1] - grid[0])
    return [float(grid[keep].min()), float(grid[keep].max())], float(grid[1] - grid[0])


def two_sample(a, b):
    p, n, t0 = strat_p([(a, b)])
    ci, _ = strat_ci([(a, b)])
    return p, n, t0, ci


def holm(ps):
    order = np.argsort(ps); m = len(ps); run = 0; out = [None] * m
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        out[j] = run
    return out


def compare(hi, lo, key):
    am, bm, ap, bp = (np.array(val(hi, "main", key)), np.array(val(lo, "main", key)),
                      np.array(val(hi, "pen", key)), np.array(val(lo, "pen", key)))
    rec = {"values": {f"{hi}D_main": am.tolist(), f"{lo}D_main": bm.tolist(), f"{hi}D_pen": ap.tolist(), f"{lo}D_pen": bp.tolist()}}
    for tag, a, b in (("main", am, bm), ("pen", ap, bp), ("pooled", np.r_[am, ap], np.r_[bm, bp])):
        p, n, t0, ci = two_sample(a, b)
        rec[tag] = dict(mean_hi=float(a.mean()), mean_lo=float(b.mean()), gap=t0, ci=ci, p=p, n_perm=n,
                        design=f"{len(a)} v {len(b)}, all splits of the {len(a) + len(b)} runs")
    p, n, t0 = strat_p([(am, bm), (ap, bp)])
    ci, res = strat_ci([(am, bm), (ap, bp)])
    rec["stratified"] = dict(gap=t0, ci=ci, p=p, n_perm=n, ci_grid_step=res, weights=[10 / 16, 6 / 16],
                             design="labels permuted within main (C(10,5)=252) and within rolling penalised (C(6,3)=20): 5040 relabellings")
    assert abs(t0 - rec["pooled"]["gap"]) < 1e-12      # with balanced strata T equals the pooled difference of means
    return rec


def pooling_check():
    """Relative speed, 3D and 4D: campaign effect and dimension x campaign interaction."""
    key = "body_lengths_per_s"
    pc = {}
    for d in (3, 4):
        p, n, t0, ci = two_sample(val(d, "main", key), val(d, "pen", key))
        pc[f"{d}D_main_minus_pen"] = dict(gap=t0, ci=ci, p=p, n_perm=n)
    y = np.r_[val(3, "main", key), val(4, "main", key), val(3, "pen", key), val(4, "pen", key)]
    D4 = np.r_[np.zeros(5), np.ones(5), np.zeros(3), np.ones(3)]
    PEN = np.r_[np.zeros(10), np.ones(6)]
    X = np.c_[np.ones(16), D4, PEN, D4 * PEN]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = 16 - 4
    se = np.sqrt(np.diag(res @ res / dof * np.linalg.inv(X.T @ X)))
    tcrit = stats.t.ppf(0.975, dof)
    pc["ols_dim_x_condition"] = {nm: dict(est=float(b), se=float(e), ci=[float(b - tcrit * e), float(b + tcrit * e)],
                                          p_t=float(2 * stats.t.sf(abs(b / e), dof)))
                                 for nm, b, e in zip(["3D_main_mean", "4D_minus_3D_main", "pen_minus_main_3D",
                                                      "interaction_(4D-3D)pen_minus_(4D-3D)main"], beta, se)}
    a3, a4 = np.r_[val(3, "main", key), val(3, "pen", key)], np.r_[val(4, "main", key), val(4, "pen", key)]
    mk = splits(8, 3)
    pen3 = (mk @ a3) / 3; main3 = (a3.sum() - mk @ a3) / 5; pen4 = (mk @ a4) / 3; main4 = (a4.sum() - mk @ a4) / 5
    I = ((pen4[:, None] - pen3[None, :]) - (main4[:, None] - main3[None, :])).ravel()
    I0 = (np.mean(val(4, "pen", key)) - np.mean(val(3, "pen", key))) - (np.mean(val(4, "main", key)) - np.mean(val(3, "main", key)))
    pc["interaction_perm"] = dict(est=float(I0), p=float(np.mean(np.abs(I) >= abs(I0) - 1e-12)), n_perm=len(I),
                                  design="campaign labels permuted within 3D and within 4D (C(8,3)^2)")
    return pc


def robustness():
    """Relative speed, 4D against 3D: p when one run, or one seed, is left out."""
    key = "body_lengths_per_s"
    base = {(d, c): list(zip(SEEDS if c == "main" else PEN_SEEDS, val(d, c, key))) for d in (3, 4) for c in ("main", "pen")}
    loo = []
    for (d, c), lst in base.items():
        for s, _ in lst:
            B = {k: [x for sx, x in v if not (k == (d, c) and sx == s)] for k, v in base.items()}
            p, n, t0 = strat_p([(B[(4, "main")], B[(3, "main")]), (B[(4, "pen")], B[(3, "pen")])])
            pu, nu, tu = strat_p([(B[(4, "main")] + B[(4, "pen")], B[(3, "main")] + B[(3, "pen")])])
            loo.append(dict(dropped=f"{d}D_seed{s}_{'main' if c == 'main' else 'rolling_penalised'}", strat_T=t0, strat_p=p, n_perm=n,
                            pooled_gap=tu, pooled_p=pu))
    lso = []
    for s in SEEDS:
        B = {k: [x for sx, x in v if sx != s] for k, v in base.items()}
        strata = [(B[(4, "main")], B[(3, "main")])] + ([(B[(4, "pen")], B[(3, "pen")])] if B[(4, "pen")] else [])
        p, n, t0 = strat_p(strata)
        lso.append(dict(dropped_seed=s, strat_T=t0, strat_p=p, n_perm=n))
    B = {k: [x for sx, x in v if not (k == (4, "main") and sx in (7, 2026))] for k, v in base.items()}
    p, n, t0 = strat_p([(B[(4, "main")], B[(3, "main")]), (B[(4, "pen")], B[(3, "pen")])])
    return dict(leave_one_run_out=loo, loo_strat_p_range=[min(x["strat_p"] for x in loo), max(x["strat_p"] for x in loo)],
                loo_pooled_p_range=[min(x["pooled_p"] for x in loo), max(x["pooled_p"] for x in loo)],
                leave_one_seed_out=lso, lso_strat_p_range=[min(x["strat_p"] for x in lso), max(x["strat_p"] for x in lso)],
                without_4D_main_ralkers_seed7_seed2026=dict(strat_T=t0, strat_p=p, n_perm=n, note="3 v 5 main + 3 v 3 penalised; weights n_k/14"),
                loo_weights_note="when a run is dropped, w_k = n_k / sum n_k with the reduced n_k")


def seed_clusters(out):
    clus = {}
    for k in MEASURES:
        sv = {d: {s: [x] for s, x in zip(SEEDS, val(d, "main", k))} for d in (3, 4)}
        for d in (3, 4):
            for s, x in zip(PEN_SEEDS, val(d, "pen", k)):
                sv[d][s].append(x)
        a = [np.mean(sv[4][s]) for s in SEEDS]; b = [np.mean(sv[3][s]) for s in SEEDS]
        p, n, t0, ci = two_sample(a, b)
        cl = [sv[4][s] for s in SEEDS] + [sv[3][s] for s in SEEDS]
        mk = splits(10, 5)
        sums = np.array([sum(c) for c in cl]); cnt = np.array([len(c) for c in cl])
        T = (mk @ sums) / (mk @ cnt) - ((~mk) @ sums) / ((~mk) @ cnt)
        T0 = float(np.mean(sum(cl[:5], [])) - np.mean(sum(cl[5:], [])))
        clus[k] = dict(seed_means_5v5=dict(gap=t0, ci=ci, p=p, n_perm=n),
                       cluster_perm_pooled_stat=dict(gap=T0, p=float(np.mean(np.abs(T) >= abs(T0) - 1e-12)), n_perm=len(T)))
    out["seed_cluster_tests_4D_3D"] = dict(results=clus, note="seed_means_5v5: each seed's value is the mean of its main and penalised "
                                           "champion (seeds 42, 7, 123) or the main champion alone; cluster_perm: the 10 seed clusters swap "
                                           "labels as wholes (252 relabellings), statistic = difference of the 16-run means.")
    for hi, lo in PAIRS:
        sm = {}
        for d in (hi, lo):
            sv = {s: [x] for s, x in zip(SEEDS, val(d, "main", "body_lengths_per_s"))}
            for s, x in zip(PEN_SEEDS, val(d, "pen", "body_lengths_per_s")):
                sv[s].append(x)
            sm[d] = [np.mean(sv[s]) for s in SEEDS]
        p, n, t0, ci = two_sample(sm[hi], sm[lo])
        out["pairs_rel_speed"][f"{hi}D-{lo}D"]["seed_means_5v5"] = dict(gap=t0, ci=ci, p=p, n_perm=n)


def shared_newborns():
    """Do a main run and the rolling-penalised run with the same seed start from the same newborns?"""
    def hashes(campaign, d, s):
        with gzip.open(DATA / "measures" / "genome_hashes" / campaign / f"{M.run_id(d, s)}.csv.gz", "rt") as f:
            return {int(r["uid"]): r["genome_hash"] for r in csv.DictReader(f)}
    out = {}
    for d in DIMS:
        for s in PEN_SEEDS:
            om, op = M.organisms_by_uid(d, s, "main"), M.organisms_by_uid(d, s, "rolling_penalised")
            hm, hp = hashes("main", d, s), hashes("rolling_penalised", d, s)
            fm = {u for u, r in om.items() if r["parent"] is None}
            fp = {u for u, r in op.items() if r["parent"] is None}
            com = sorted(fm & fp)
            g0 = [u for u in com if om[u]["generation_born"] == 0]
            ch = {}
            for u in set(om) & set(op):
                if om[u]["parent"] is None or om[u]["generation_born"] > 4:
                    continue
                g = om[u]["generation_born"]
                ch.setdefault(g, [0, 0])
                ch[g][1] += 1
                ch[g][0] += int(hm.get(u) == hp.get(u))
            out[M.run_id(d, s)] = dict(newborns_main=len(fm), newborns_penalised=len(fp), newborns_same_uid=len(com),
                                       newborns_identical_genome=sum(1 for u in com if u in hm and hm[u] == hp.get(u)),
                                       generation0_identical=sum(1 for u in g0 if hm.get(u) == hp.get(u)), generation0_n=len(g0),
                                       children_identical_by_generation={str(g): f"{a}/{b}" for g, (a, b) in sorted(ch.items())})
    return out


def num(x, dec):
    s = f"{x:+.{dec}f}"
    if float(s) == 0:
        s = s.lstrip("+-")
    return s.replace("-", "$-$")


def pfmt(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"


def table(out):
    rows = [r"\textit{4D against 3D} & Main & Penalised & All 16 [95\% interval] & $p$ & Holm $p$ \\"]
    flat = []

    def row(label, R, dec, holm_key):
        st = R["stratified"]
        h = f"{st[holm_key]:.3f}"
        h = r"\textbf{%s}" % h if st[holm_key] < 0.05 else h
        flat.append(dict(row=label, main=R["main"]["gap"], penalised=R["pen"]["gap"], all16=st["gap"], ci_lo=st["ci"][0], ci_hi=st["ci"][1],
                         p=st["p"], holm_p=st[holm_key]))
        return "%s & %s & %s & %s [%s, %s] & %s & %s \\\\" % (label, num(R["main"]["gap"], dec), num(R["pen"]["gap"], dec),
                                                            num(st["gap"], dec), num(st["ci"][0], dec), num(st["ci"][1], dec), pfmt(st["p"]), h)
    for k in TABLE_ORDER:
        lab, dec = LABELS[k]
        rows.append(row(lab, out["4D_vs_3D"][k], dec, "holm_family_A"))
    rows.append(r"\midrule")
    rows.append(r"\textit{Relative speed} & Main & Penalised & All 16 [95\% interval] & $p$ & Holm $p$ \\")
    for hi, lo in PAIRS:
        rows.append(row(f"{hi}D $-$ {lo}D", out["pairs_rel_speed"][f"{hi}D-{lo}D"], 2, "holm_family_B"))
    return rows, flat


def check_against_paper(lines, paper):
    """Compare the table's lines with the paper's, cell by cell; return a list of mismatches."""
    want = paper.strip("\n").split("\n")
    bad = []
    if len(lines) != len(want):
        bad.append(f"number of lines: paper {len(want)}, code {len(lines)}")
    for i, (w, g) in enumerate(zip(want, lines), 1):
        if w == g:
            continue
        wc, gc = w.split(" & "), g.split(" & ")
        cells = [f"column {j}: paper {a!r}, code {b!r}" for j, (a, b) in enumerate(zip(wc, gc), 1) if a != b]
        if len(wc) != len(gc):
            cells.append(f"paper {len(wc)} cells, code {len(gc)}")
        bad.append(f"line {i} ({w.split(' & ')[0]}): " + "; ".join(cells))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-independence", action="store_true", help="skip the check that main and penalised runs share newborns")
    a = ap.parse_args()
    for d in DIMS:                                    # the definitions hold on the stored values
        for c in ("main", "pen"):
            for v, L, b, F in zip(val(d, c, "speed"), val(d, c, "L_dir"), val(d, c, "body_lengths_per_s"), val(d, c, "Fr_L")):
                assert abs(v / L - b) < 1e-9 and abs(v * v / (GRAVITY * L) - F) < 1e-3 * F, (d, c)
    out = {"exploratory": "the pooled and stratified tests were chosen after the five-seed and penalised values had been seen",
           "statistic": "T = sum_k w_k (mean_hi_k - mean_lo_k) over campaigns k (main, rolling penalised), w_k = n_k / 16 = 5/8, 3/8; "
                        "equal to the pooled 8 v 8 difference of means. Two-sided p = share of relabellings with |T*| >= |T_obs|, "
                        "observed labelling included. 95% interval: shifts subtracted from the higher dimension's values at which p > 0.05 "
                        "(grid of 16001 points)."}
    out["4D_vs_3D"] = {k: compare(4, 3, k) for k in MEASURES}
    for k, h in zip(MEASURES, holm([out["4D_vs_3D"][k]["stratified"]["p"] for k in MEASURES])):
        out["4D_vs_3D"][k]["stratified"]["holm_family_A"] = h
    out["pairs_rel_speed"] = {f"{hi}D-{lo}D": compare(hi, lo, "body_lengths_per_s") for hi, lo in PAIRS}
    for pr, h in zip(out["pairs_rel_speed"], holm([v["stratified"]["p"] for v in out["pairs_rel_speed"].values()])):
        out["pairs_rel_speed"][pr]["stratified"]["holm_family_B"] = h
    out["pooling_check_rel_speed_3D_4D"] = pooling_check()
    out["robustness_rel_speed_4D_3D"] = robustness()
    seed_clusters(out)
    if not a.no_independence:
        out["shared_newborns"] = shared_newborns()
    output_path(NAME + "_values.json").write_text(json.dumps(out, indent=1) + "\n")
    rows, flat = table(out)
    output_path(NAME + ".tex").write_text("\n".join([r"\toprule"] + rows + [r"\bottomrule"]) + "\n")
    with open(output_path(NAME + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        w.writeheader(); w.writerows(flat)
    print("\n".join(rows))
    for ext in (".tex", ".csv", "_values.json"):
        print("wrote", output_path(NAME + ext))
    r = out["4D_vs_3D"]["body_lengths_per_s"]
    print("4D against 3D, relative speed: all 16 runs p = %.4f; main runs alone p = %.4f" % (r["stratified"]["p"], r["main"]["p"]))
    bad = check_against_paper([r"\toprule"] + rows + [r"\bottomrule"], PAPER)
    if bad:
        raise SystemExit("MISMATCH between the code and the paper's table:\n  " + "\n  ".join(bad))
    print(f"all {len(flat)} rows and every cell equal the paper's table")


if __name__ == "__main__":
    main()
