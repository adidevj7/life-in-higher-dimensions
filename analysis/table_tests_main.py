"""Supplementary Table "Tests between dimensions, main runs" (Supplementary S14).

For four pairs of dimensions (3D-2D, 4D-2D, 4D-3D, 5D-4D) and six measures of the five main runs
(the champions' relative speed, Froude number, speed, length and distance; the share of lineages
with a mobile member within k = 8 generations), the difference of the means with a 95 % interval
(inverting the exact permutation test), the exact two-sided permutation p over all 252 splits, and
Holm's adjustment over the six measures of each pair.

The paper's table is typed below as the expected values; the script stops with an error if any
cell of the table it writes differs.

Inputs: data/measures/run_metrics.json.
Outputs: outputs/table_tests_main.tex (table body), outputs/table_tests_main.csv, outputs/table_tests_main_values.json.
Run: python analysis/table_tests_main.py   (about a minute: the intervals scan 16,001 shifts per test)
"""
import csv
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import measures as M
from analysis.common.paths import MAIN_SEEDS as SEEDS, output_path

NAME = "table_tests_main"

# Expected values: Supplementary Table "Tests between dimensions, main runs", as printed.
# The script stops with an error if any cell of the table it writes differs.
PAPER = r"""
\toprule
\textit{3D against 2D} & Mean 3D & Mean 2D & 3D $-$ 2D [95\% interval] & $p$ & Holm $p$ \\
Relative speed (body lengths\,s$^{-1}$) & 2.51 & 1.18 & +1.33 [+0.94, +1.74] & 0.008 & \textbf{0.048} \\
Froude number $\mathrm{Fr}_L$ & 2.17 & 1.03 & +1.14 [+0.82, +1.49] & 0.008 & \textbf{0.048} \\
Speed (m\,s$^{-1}$) & 8.49 & 8.54 & $-$0.06 [$-$0.47, +0.36] & 0.706 & 1.000 \\
Length (m) & 3.41 & 7.56 & $-$4.15 [$-$6.21, $-$2.27] & 0.008 & \textbf{0.048} \\
Distance (m) & 77.9 & 78.0 & $-$0.1 [$-$2.9, +2.9] & 0.952 & 1.000 \\
Mobile lineages, $k=8$ (\%) & 18.7 & 49.5 & $-$30.7 [$-$33.3, $-$28.0] & 0.008 & \textbf{0.048} \\
\midrule
\textit{4D against 2D} & Mean 4D & Mean 2D & 4D $-$ 2D [95\% interval] & $p$ & Holm $p$ \\
Relative speed (body lengths\,s$^{-1}$) & 2.94 & 1.18 & +1.76 [+1.22, +2.28] & 0.008 & \textbf{0.048} \\
Froude number $\mathrm{Fr}_L$ & 2.38 & 1.03 & +1.35 [+0.75, +1.99] & 0.008 & \textbf{0.048} \\
Speed (m\,s$^{-1}$) & 7.92 & 8.54 & $-$0.62 [$-$1.53, +0.37] & 0.143 & 0.286 \\
Length (m) & 2.75 & 7.56 & $-$4.82 [$-$6.85, $-$2.90] & 0.008 & \textbf{0.048} \\
Distance (m) & 72.3 & 78.0 & $-$5.7 [$-$12.9, +2.3] & 0.143 & 0.286 \\
Mobile lineages, $k=8$ (\%) & 4.2 & 49.5 & $-$45.3 [$-$47.6, $-$42.7] & 0.008 & \textbf{0.048} \\
\midrule
\textit{4D against 3D} & Mean 4D & Mean 3D & 4D $-$ 3D [95\% interval] & $p$ & Holm $p$ \\
Relative speed (body lengths\,s$^{-1}$) & 2.94 & 2.51 & +0.43 [$-$0.10, +0.95] & 0.087 & 0.349 \\
Froude number $\mathrm{Fr}_L$ & 2.38 & 2.17 & +0.21 [$-$0.41, +0.78] & 0.397 & 0.429 \\
Speed (m\,s$^{-1}$) & 7.92 & 8.49 & $-$0.56 [$-$1.47, +0.44] & 0.206 & 0.429 \\
Length (m) & 2.75 & 3.41 & $-$0.67 [$-$1.32, +0.03] & 0.056 & 0.278 \\
Distance (m) & 72.3 & 77.9 & $-$5.5 [$-$13.0, +2.8] & 0.143 & 0.429 \\
Mobile lineages, $k=8$ (\%) & 4.2 & 18.7 & $-$14.5 [$-$16.7, $-$12.3] & 0.008 & \textbf{0.048} \\
\midrule
\textit{5D against 4D} & Mean 5D & Mean 4D & 5D $-$ 4D [95\% interval] & $p$ & Holm $p$ \\
Relative speed (body lengths\,s$^{-1}$) & 2.73 & 2.94 & $-$0.20 [$-$0.96, +0.46] & 0.516 & 0.905 \\
Froude number $\mathrm{Fr}_L$ & 1.85 & 2.38 & $-$0.53 [$-$1.21, +0.17] & 0.111 & 0.413 \\
Speed (m\,s$^{-1}$) & 6.63 & 7.92 & $-$1.29 [$-$2.28, $-$0.32] & 0.016 & 0.095 \\
Length (m) & 2.50 & 2.75 & $-$0.24 [$-$0.99, +0.48] & 0.452 & 0.905 \\
Distance (m) & 58.4 & 72.3 & $-$13.9 [$-$22.9, $-$5.4] & 0.016 & 0.095 \\
Mobile lineages, $k=8$ (\%) & 2.9 & 4.2 & $-$1.3 [$-$3.0, +0.2] & 0.103 & 0.413 \\
\bottomrule
"""
MEASURES = ["body_lengths_per_s", "Fr_L", "speed", "L_dir", "fitness", "lineage8"]
PAIRS = [(3, 2), (4, 2), (4, 3), (5, 4)]
LABELS = {"body_lengths_per_s": (r"Relative speed (body lengths\,s$^{-1}$)", 2), "Fr_L": (r"Froude number $\mathrm{Fr}_L$", 2),
          "speed": (r"Speed (m\,s$^{-1}$)", 2), "L_dir": (r"Length (m)", 2), "fitness": (r"Distance (m)", 1),
          "lineage8": (r"Mobile lineages, $k=8$ (\%)", 1)}


def per_run(key, d):
    """The five per-run values of a measure in dimension d, in seed order."""
    m = M.run_metrics()
    if key == "lineage8":                       # per cent of newborns whose lineage is mobile within 8 generations
        return [100 * m["main_lineage"][str(d)]["8"]["per_seed"][str(s)] for s in SEEDS]
    return [m["main"][M.run_id(d, s)]["champion"][key] for s in SEEDS]


def _split_masks(n, N):
    idx = np.array(list(itertools.combinations(range(N), n)))
    mask = np.zeros((len(idx), N), bool)
    mask[np.arange(len(idx))[:, None], idx] = True
    return mask


def perm_p(a, b):
    """Exact two-sided permutation p of the difference of means, over every split of the pooled values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a); N = n + len(b); pool = np.r_[a, b]
    mask = _split_masks(n, N)
    s1 = mask @ pool; m1 = s1 / n; m2 = (pool.sum() - s1) / (N - n)
    return float(np.mean(np.abs(m1 - m2) >= abs(a.mean() - b.mean()) - 1e-12)), len(mask)


def perm_ci(a, b, alpha=0.05, ngrid=16001):
    """All shifts delta of (a - delta) against b that the exact two-sided permutation test does not reject at alpha."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a); N = n + len(b)
    mask = _split_masks(n, N)
    d0 = a.mean() - b.mean(); W = 3 * (np.ptp(np.r_[a, b]) + abs(d0)) + 1e-9
    grid = np.linspace(d0 - W, d0 + W, ngrid)
    keep = []
    for dl in grid:
        pool = np.r_[a - dl, b]
        s1 = mask @ pool; m1 = s1 / n; m2 = (pool.sum() - s1) / (N - n)
        keep.append(np.mean(np.abs(m1 - m2) >= abs((a - dl).mean() - b.mean()) - 1e-12) > alpha)
    keep = np.array(keep)
    return [float(grid[keep].min()), float(grid[keep].max())]


def holm(ps):
    order = np.argsort(ps); m = len(ps); run = 0; out = [None] * m
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        out[j] = run
    return out


def test(key, hi, lo):
    a, b = per_run(key, hi), per_run(key, lo)
    p, n = perm_p(a, b)
    return dict(mean_hi=float(np.mean(a)), mean_lo=float(np.mean(b)), diff=float(np.mean(a) - np.mean(b)), ci=perm_ci(a, b), p=p,
                splits=n, per_seed_hi=a, per_seed_lo=b)


def num(x, dec, sign=False):
    s = f"{x:+.{dec}f}" if sign else f"{x:.{dec}f}"
    if float(s) == 0:
        s = s.lstrip("+-")                      # never print "-0.00"
    return s.replace("-", "$-$")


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
    V = {"family": "six measures within each pair (Holm); no correction across pairs", "measures": MEASURES, "pairs": {}}
    for hi, lo in PAIRS:
        rec = {k: test(k, hi, lo) for k in MEASURES}
        for k, h in zip(MEASURES, holm([rec[k]["p"] for k in MEASURES])):
            rec[k]["holm"] = h
        V["pairs"][f"{hi}D-{lo}D"] = rec
    output_path(NAME + "_values.json").write_text(json.dumps(V, indent=1) + "\n")

    rows, flat = [], []
    for key, rec in V["pairs"].items():
        hi, lo = key.split("-")
        rows.append(r"\textit{%s against %s} & Mean %s & Mean %s & %s $-$ %s [95\%% interval] & $p$ & Holm $p$ \\" % (hi, lo, hi, lo, hi, lo))
        for k in MEASURES:
            r = rec[k]; lab, dec = LABELS[k]
            hp = f"{r['holm']:.3f}"
            hp = r"\textbf{%s}" % hp if r["holm"] < 0.05 else hp
            rows.append("%s & %s & %s & %s [%s, %s] & %s & %s \\\\" % (lab, num(r["mean_hi"], dec), num(r["mean_lo"], dec),
                        num(r["diff"], dec, True), num(r["ci"][0], dec, True), num(r["ci"][1], dec, True), f"{r['p']:.3f}", hp))
            flat.append(dict(pair=key, measure=k, mean_hi=r["mean_hi"], mean_lo=r["mean_lo"], diff=r["diff"], ci_lo=r["ci"][0],
                             ci_hi=r["ci"][1], p=r["p"], holm_p=r["holm"]))
        rows.append(r"\midrule")
    body = "\n".join(rows[:-1]) + "\n"
    output_path(NAME + ".tex").write_text(r"\toprule" + "\n" + body + r"\bottomrule" + "\n")
    with open(output_path(NAME + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        w.writeheader(); w.writerows(flat)
    print(body)
    bad = check_against_paper((r"\toprule" + "\n" + body + r"\bottomrule").split("\n"), PAPER)
    if bad:
        raise SystemExit("MISMATCH between the code and the paper's table:\n  " + "\n  ".join(bad))
    print(f"all {len(flat)} rows and every cell equal the paper's table")
    for ext in (".tex", ".csv", "_values.json"):
        print("wrote", output_path(NAME + ext))


if __name__ == "__main__":
    main()
