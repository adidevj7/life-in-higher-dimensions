"""Supplementary Table "Every run's champion" (Supplementary S13).

One row per run (20 main runs, 12 rolling-penalised runs): cells and muscles of the champion's body,
distance (fitness, m), speed (m/s, 4-10 s), length L (m), relative speed (L/s), Froude number Fr_L,
net turns in the plane of travel and gravity (rigid-rotation fit of a CPU replay; no such fit was
made for the 2D main champions, shown as "--"), and the distance of a CPU replay (m).

Inputs: data/champions/champions.csv (cells, muscles of the stored champions; champion organism and
full-precision fitness, checked against the measures), data/measures/run_metrics.json (distance, speed,
length, relative speed, Froude number), data/measures/champion_replays.csv (replay distance and turns).
The paper's table is typed below as the expected values; the script stops with an error if any
cell of the table it writes differs.

Outputs: outputs/table_champions.tex (the table), outputs/table_champions.csv, outputs/table_champions_values.json.
Run: python analysis/table_champions.py   (under a second; no simulator)
"""
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.common import measures as M
from analysis.common.paths import CHAMPIONS, DATA, DIMENSIONS as DIMS, GRAVITY, output_path

NAME = "table_champions"

# Expected values: Supplementary Table "Every run's champion", as printed.
# The script stops with an error if any cell of the table it writes differs.
PAPER = r"""
\begin{tabular}{@{}rrlrrrrrrrrr@{}}
\toprule
Dim. & Seed & Campaign & Cells & Muscles & \shortstack{Distance\\(m)} & \shortstack{Speed\\(m\,s$^{-1}$)} & \shortstack{Length\\(m)} & \shortstack{Rel. speed\\($L\,\mathrm{s}^{-1}$)} & $\mathrm{Fr}_L$ & Turns & \shortstack{Replay\\(m)} \\
\midrule
2D & 42 & main & 80 & 143 & 79.0 & 8.89 & 5.98 & 1.49 & 1.35 & -- & 78.7 \\
2D & 7 & main & 220 & 382 & 79.8 & 8.68 & 9.34 & 0.93 & 0.82 & -- & 81.3 \\
2D & 123 & main & 162 & 281 & 78.4 & 8.40 & 9.37 & 0.90 & 0.77 & -- & 78.0 \\
2D & 2026 & main & 102 & 185 & 76.9 & 8.48 & 7.40 & 1.14 & 0.99 & -- & 77.2 \\
2D & 2718 & main & 80 & 148 & 75.8 & 8.28 & 5.72 & 1.45 & 1.22 & -- & 76.0 \\
\addlinespace[2pt]
3D & 42 & main & 81 & 356 & 81.2 & 8.85 & 3.86 & 2.29 & 2.07 & 0.05 & 81.1 \\
3D & 7 & main & 119 & 480 & 77.0 & 8.21 & 2.98 & 2.75 & 2.30 & 0.01 & 76.7 \\
3D & 123 & main & 107 & 477 & 78.8 & 8.64 & 3.31 & 2.61 & 2.30 & 0.10 & 78.8 \\
3D & 2026 & main & 81 & 340 & 76.0 & 8.33 & 3.12 & 2.67 & 2.27 & 0.00 & 76.0 \\
3D & 2718 & main & 114 & 471 & 76.2 & 8.40 & 3.78 & 2.22 & 1.90 & 0.18 & 76.2 \\
\addlinespace[2pt]
4D & 42 & main & 190 & 1{,}689 & 63.5 & 6.84 & 2.37 & 2.89 & 2.02 & 0.07 & 63.6 \\
4D & 7 & main & 148 & 1{,}610 & 80.7 & 8.86 & 2.79 & 3.17 & 2.87 & 11.38 & 80.7 \\
4D & 123 & main & 169 & 1{,}423 & 68.8 & 7.47 & 2.35 & 3.18 & 2.43 & 0.11 & 68.9 \\
4D & 2026 & main & 306 & 2{,}128 & 78.2 & 8.65 & 2.66 & 3.25 & 2.87 & 9.81 & 78.2 \\
4D & 2718 & main & 183 & 1{,}597 & 70.4 & 7.79 & 3.55 & 2.19 & 1.74 & 0.15 & 70.3 \\
\addlinespace[2pt]
5D & 42 & main & 239 & 7{,}164 & 63.9 & 7.09 & 2.73 & 2.59 & 1.88 & 10.74 & 63.8 \\
5D & 7 & main & 231 & 4{,}641 & 57.8 & 6.52 & 2.28 & 2.86 & 1.90 & 12.56 & 57.6 \\
5D & 123 & main & 190 & 3{,}563 & 56.6 & 6.59 & 2.00 & 3.29 & 2.22 & 10.94 & 56.5 \\
5D & 2026 & main & 177 & 3{,}088 & 59.2 & 6.72 & 2.24 & 3.00 & 2.06 & 11.73 & 59.5 \\
5D & 2718 & main & 1{,}100 & 12{,}108 & 54.6 & 6.22 & 3.25 & 1.91 & 1.21 & 7.96 & 54.4 \\
\midrule
2D & 42 & rolling penalised & 131 & 225 & 74.3 & 8.07 & 6.40 & 1.26 & 1.04 & 0.02 & 74.1 \\
2D & 7 & rolling penalised & 171 & 295 & 81.1 & 8.73 & 6.72 & 1.30 & 1.16 & 0.00 & 81.4 \\
2D & 123 & rolling penalised & 149 & 259 & 86.7 & 9.51 & 8.55 & 1.11 & 1.08 & 0.04 & 87.1 \\
\addlinespace[2pt]
3D & 42 & rolling penalised & 82 & 373 & 77.9 & 8.34 & 3.60 & 2.32 & 1.97 & 0.02 & 78.7 \\
3D & 7 & rolling penalised & 170 & 640 & 76.6 & 8.25 & 3.11 & 2.65 & 2.23 & 0.02 & 76.7 \\
3D & 123 & rolling penalised & 189 & 754 & 75.8 & 8.25 & 3.45 & 2.39 & 2.01 & 0.04 & 75.7 \\
\addlinespace[2pt]
4D & 42 & rolling penalised & 119 & 1{,}113 & 69.5 & 7.56 & 2.44 & 3.10 & 2.39 & 0.12 & 69.7 \\
4D & 7 & rolling penalised & 161 & 1{,}437 & 70.8 & 7.75 & 3.04 & 2.55 & 2.01 & 0.10 & 71.1 \\
4D & 123 & rolling penalised & 175 & 1{,}503 & 71.0 & 7.68 & 2.58 & 2.98 & 2.33 & 0.11 & 71.1 \\
\addlinespace[2pt]
5D & 42 & rolling penalised & 298 & 5{,}716 & 39.7 & 4.40 & 3.07 & 1.44 & 0.64 & 0.09 & 39.7 \\
5D & 7 & rolling penalised & 258 & 4{,}804 & 49.0 & 5.52 & 2.23 & 2.48 & 1.39 & 0.06 & 48.8 \\
5D & 123 & rolling penalised & 138 & 2{,}778 & 47.0 & 5.37 & 2.61 & 2.06 & 1.13 & 0.06 & 46.9 \\
\bottomrule
\end{tabular}
"""


def sig(x, n):
    """x to n significant figures, as text."""
    if x == 0:
        return "0"
    return f"{x:.{max(0, n - 1 - int(math.floor(math.log10(abs(x)))))}f}"


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


def rows():
    stored = {(r["campaign"], int(r["dimension"]), int(r["seed"])): r for r in csv.DictReader(open(CHAMPIONS / "champions.csv"))}
    replays = {(r["campaign"], r["run"]): r for r in csv.DictReader(open(DATA / "measures" / "champion_replays.csv"))}
    out = []
    for campaign in ("main", "rolling_penalised"):
        for d, s in M.all_runs(campaign):
            st = stored[(campaign, d, s)]
            c = M.champion(d, s, campaign)
            rp = replays[(campaign, M.run_id(d, s))]
            assert abs(float(st["fitness_full_precision"]) - c["fitness"]) < 1e-5, (campaign, d, s)
            if campaign == "main":
                assert int(st["champion_uid"]) == c["uid"] and int(st["cells"]) == c["n_cells"], (d, s)
            assert abs(c["Fr_L"] - c["speed"] ** 2 / (GRAVITY * c["L_dir"])) < 1e-9 * c["Fr_L"]
            out.append(dict(dimension=d, seed=s, campaign=campaign, cells=int(st["cells"]), muscles=int(st["muscles"]),
                            distance_m=c["fitness"], speed_m_per_s=c["speed"], length_m=c["L_dir"],
                            relative_speed_L_per_s=c["body_lengths_per_s"], froude_L=c["Fr_L"],
                            turns=float(rp["turns_rigid_fit"]) if rp["turns_rigid_fit"] else None,
                            cpu_replay_m=float(rp["cpu_replay_distance_m"])))
    return out


def tex_body(R):
    lines = []
    for i, r in enumerate(R):
        if i == 20:
            lines.append(r"\midrule")
        elif i > 0 and r["dimension"] != R[i - 1]["dimension"]:
            lines.append(r"\addlinespace[2pt]")
        camp = "main" if r["campaign"] == "main" else "rolling penalised"
        cells = [f"{r['dimension']}D", str(r["seed"]), camp, thousands(r["cells"]), thousands(r["muscles"]),
                 f"{r['distance_m']:.1f}", sig(r["speed_m_per_s"], 3), sig(r["length_m"], 3),
                 f"{r['relative_speed_L_per_s']:.2f}", f"{r['froude_L']:.2f}",
                 "--" if r["turns"] is None else f"{abs(r['turns']):.2f}", f"{r['cpu_replay_m']:.1f}"]
        lines.append(" & ".join(cells) + r" \\")
    return lines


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
    R = rows()
    body = tex_body(R)
    header = (r"Dim. & Seed & Campaign & Cells & Muscles & \shortstack{Distance\\(m)} & \shortstack{Speed\\(m\,s$^{-1}$)} & "
              r"\shortstack{Length\\(m)} & \shortstack{Rel. speed\\($L\,\mathrm{s}^{-1}$)} & $\mathrm{Fr}_L$ & Turns & \shortstack{Replay\\(m)} \\")
    tex = "\n".join([r"\begin{tabular}{@{}rrlrrrrrrrrr@{}}", r"\toprule", header, r"\midrule"] + body
                    + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    output_path(NAME + ".tex").write_text(tex)
    with open(output_path(NAME + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(R[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(R)
    rel = [abs(r["cpu_replay_m"] / r["distance_m"] - 1) for r in R]
    V = dict(rows=R, largest_relative_replay_difference=max(rel),
             rollers_rigid_fit_over_0p9_turns={f"{d}D": sum(1 for r in R if r["campaign"] == "main" and r["dimension"] == d
                                                           and r["turns"] is not None and abs(r["turns"]) > 0.9) for d in DIMS})
    output_path(NAME + "_values.json").write_text(json.dumps(V, indent=1) + "\n")
    print(tex)
    print("largest |replay / distance - 1|: %.2f %%" % (100 * max(rel)))
    bad = check_against_paper(tex.strip("\n").split("\n"), PAPER)
    if bad:
        raise SystemExit("MISMATCH between the code and the paper's table:\n  " + "\n  ".join(bad))
    print(f"all {len(R)} rows and every cell equal the paper's table")
    for ext in (".tex", ".csv", "_values.json"):
        print("wrote", output_path(NAME + ext))


if __name__ == "__main__":
    main()
