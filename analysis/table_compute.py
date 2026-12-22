"""Supplementary Table "Compute" (Supplementary S15).

For the 20 main runs, per dimension: the GPUs and bodies per batch most runs used (runs that differ
are footnoted), the range of wall-clock hours per run (from the run logs, including the learning of
the first population), the range over runs of the median hours per generation (generations 1-30),
and GPU-hours (hours times GPUs in use) summed over the five runs of that dimension. There is no total over
the dimensions: the runs of different dimensions used different GPUs, so their GPU-hours are not added. The
12 rolling-penalised runs are summed per dimension in the values file.

Inputs: data/measures/compute_runs.csv (per run) and data/measures/compute_segments.csv (per launch
segment of a run), both read from the run logs.
Hours are rounded half up (Python's round() would print the 4D lower bound of hours per
generation, 3.15, as 3.1; the paper prints 3.2). The paper's table is typed below as the expected
values; the script stops with an error if any cell of the table differs.

Outputs: outputs/table_compute.tex (table body and footnotes), outputs/table_compute.csv, outputs/table_compute_values.json.
Run: python analysis/table_compute.py   (under a second)
"""
import csv
import json
import os
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.common.paths import DATA, DIMENSIONS as DIMS, output_path

NAME = "table_compute"
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}

# Expected values: Supplementary Table "Compute", as printed, from \toprule to \bottomrule
# (the footnotes are written but not compared: the paper's carry more text). The script stops with an error if
# any cell of the table it writes differs.
PAPER = r"""
\toprule
Dim. & GPUs per run & \shortstack{Bodies\\per batch} & \shortstack{Hours\\per run} & \shortstack{Hours per\\generation} & GPU-hours \\
\midrule
2D & 1 $\times$ RTX 2080 Ti & 48 & 34--42 & 1.1--1.3 & 184 \\
3D & 1 $\times$ RTX 2080 Ti$^{a}$ & 24$^{a}$ & 45--97 & 1.5--3.0 & 414 \\
4D & 1 $\times$ RTX PRO 6000 Blackwell$^{b}$ & 48$^{b}$ & 118--136 & 3.2--4.5 & 969 \\
5D & 2 $\times$ H200 & 24 & 199--287 & 6.2--9.7 & 2,269 \\
\bottomrule
"""


def half_up(x, places):
    """Round half away from zero (the stored values carry two decimals already).

    Used for the hours so that the table matches the paper: the 4D lower bound of hours per
    generation is 3.15, which round() gives as 3.1 (binary floating point) and the paper prints as 3.2."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def load():
    runs = list(csv.DictReader(open(DATA / "measures" / "compute_runs.csv")))
    segs = list(csv.DictReader(open(DATA / "measures" / "compute_segments.csv")))
    for r in runs:
        for k in ("wall_hours", "median_hours_per_generation_1_to_30", "gpu_hours"):
            r[k] = float(r[k])
    return runs, segs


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
    runs, segs = load()
    V = {"definition": "hours: wall-clock from the run logs (start to end of each launch segment, summed), including the learning of the "
                       "first population; GPU-hours: hours times GPUs in use",
         "rounding_note": "hours in the table are rounded half up, as in the paper: the 4D lower bound of hours per generation, "
                          "3.15, is printed 3.2 (Python's round() would give 3.1)",
         "per_dimension": {}, "footnotes": []}
    lines, flat = [], []
    letters = iter("ab")
    for d in DIMS:
        rr = [r for r in runs if r["campaign"] == "main" and r["run"].startswith(f"{d}D_")]
        setup = {}
        for r in rr:
            ss = [s for s in segs if s["campaign"] == "main" and s["run"] == r["run"]]
            setup[r["run"]] = tuple((s["gpu"], int(s["n_gpu"]), s["bodies_per_batch"]) for s in ss)
        common = Counter(v[0] for v in setup.values() if len(set(v)) == 1).most_common(1)[0][0]
        odd = [run for run, v in setup.items() if set(v) != {common}]
        mark = ""
        if odd:
            mark = "$^{%s}$" % next(letters)
            for run in odd:
                parts = []
                for s in [s for s in segs if s["campaign"] == "main" and s["run"] == run]:
                    if parts and parts[-1][0] == (s["gpu"], s["n_gpu"], s["bodies_per_batch"]):
                        parts[-1][1][1] = s["last_generation"]
                        continue
                    parts.append([(s["gpu"], s["n_gpu"], s["bodies_per_batch"]), [s["first_generation"], s["last_generation"]]])
                seed = run.split("seed")[1]
                if len(parts) == 1:
                    (g, n, b), _ = parts[0]
                    text = f"Seed {seed}: {NUMBER_WORDS[int(n)]} {g}, batch {b}."
                else:
                    text = f"Seed {seed}: " + ", then ".join(
                        f"{NUMBER_WORDS[int(n)]} {g}{'s' if int(n) > 1 and g.startswith('H') else ''} at batch {b} for generations {a}--{z}"
                        for (g, n, b), (a, z) in parts) + "."
                V["footnotes"].append(dict(mark=mark, run=run, text=text))
        g, n, b = common
        wall = [r["wall_hours"] for r in rr]
        per_gen = [r["median_hours_per_generation_1_to_30"] for r in rr]
        gpu_h = sum(r["gpu_hours"] for r in rr)
        V["per_dimension"][f"{d}D"] = dict(runs=len(rr), gpus=int(n), gpu=g, bodies_per_batch=int(b), odd_runs=odd,
                                           hours_per_run=[min(wall), max(wall)], hours_per_generation=[min(per_gen), max(per_gen)],
                                           gpu_hours=gpu_h)
        lines.append(f"{d}D & {n} $\\times$ {g}{mark} & {b}{mark} & {half_up(min(wall), 0)}--{half_up(max(wall), 0)} & "
                     f"{half_up(min(per_gen), 1)}--{half_up(max(per_gen), 1)} & {round(gpu_h):,} \\\\")
        flat.append(dict(dimension=d, gpus=f"{n} x {g}", bodies_per_batch=b, hours_min=min(wall), hours_max=max(wall),
                         hours_per_generation_min=min(per_gen), hours_per_generation_max=max(per_gen), gpu_hours=gpu_h))
    # No total over the dimensions: their GPUs differ (RTX 2080 Ti to H200), so the GPU-hours are not added up.
    pen = {f"{d}D": sum(r["gpu_hours"] for r in runs if r["campaign"] == "rolling_penalised" and r["run"].startswith(f"{d}D_")) for d in DIMS}
    V.update(gpu_hours_rolling_penalised=pen)
    tex = "\n".join([r"\toprule", r"Dim. & GPUs per run & \shortstack{Bodies\\per batch} & \shortstack{Hours\\per run} & "
                     r"\shortstack{Hours per\\generation} & GPU-hours \\", r"\midrule"] + lines + [r"\bottomrule"]
                    + [" ".join(f"{f['mark']}{f['text']}" for f in V["footnotes"])]) + "\n"
    output_path(NAME + ".tex").write_text(tex)
    with open(output_path(NAME + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        w.writeheader(); w.writerows(flat)
    output_path(NAME + "_values.json").write_text(json.dumps(V, indent=1) + "\n")
    print(tex)
    bad = check_against_paper(tex.split("\n")[:tex.split("\n").index(r"\bottomrule") + 1], PAPER)
    if bad:
        raise SystemExit("MISMATCH between the code and the paper's table:\n  " + "\n  ".join(bad))
    print("every cell of the table equals the paper's")
    for ext in (".tex", ".csv", "_values.json"):
        print("wrote", output_path(NAME + ext))
    print("GPU-hours per dimension, main runs: " + ", ".join("%s %.1f" % (k, v["gpu_hours"]) for k, v in V["per_dimension"].items())
          + "; rolling-penalised runs: " + ", ".join("%s %.1f" % kv for kv in pen.items()))


if __name__ == "__main__":
    main()
