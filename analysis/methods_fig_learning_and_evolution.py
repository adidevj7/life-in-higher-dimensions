"""Methods figure "How an organism learns and evolves (3D)" (Methods, Inner loop and Outer loop; main run 3D seed 2718).

The figure is a stored drawing, redrawn path by path and checked against the run's data (below).

A, the outer loop; the inner loop trains each new body's brain for 400 iterations. B, generation-0
newborns learning from scratch (orange, the best). C, one stride of an organism of generation 26
on the champion's line. D, six kinds of mutation of one parent. E, every organism tried (grey)
and those kept after generations 5-25 and 30, by distance and youth 1/(1 + age). F, the run: best
so far, four lineages (offset), every organism (grey), and six bodies along the way.

It is redrawn (analysis/common/recorded_drawing.py) from
data/figures/methods_fig_learning_and_evolution/figure.{json,npz}, every path and text of the
paper's figure in page coordinates and drawing order: the bodies as projected polygons and the
curves and points as drawn.

The script checks the drawn graphs against the run's data in data/measures/: the points of E
(distance of every organism), the points of F (distance and generation of every organism) and the
black best-so-far line of F are read back from the drawing (axes.json gives the plot boxes and
limits) and compared with data/measures/organisms/main/3D_seed2718.csv.gz and run_metrics.json.
It stops with an error if they disagree by more than 0.01 m (0.3 generations for the horizontal
jitter of F's points). If the large file large_data/figure_inputs/newborn_curves/ is present (Git LFS; see large_data/README.md),
the 36 learning curves of B are also compared with the stored curves of the generation-0 newborns
(tolerance 0.1 m: the drawing drops vertices that lie on a straight line within 0.1 pt).

Inputs: data/figures/methods_fig_learning_and_evolution/{figure.json, figure.npz, axes.json};
data/measures/ (checks only).
Outputs: outputs/methods_fig_learning_and_evolution.{pdf,png}, outputs/methods_fig_learning_and_evolution_values.json.
Run: python analysis/methods_fig_learning_and_evolution.py   (about 10 s on a CPU; no simulator)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

from analysis.common import measures, paths, recorded_drawing, style

NAME = "methods_fig_learning_and_evolution"
DATA = paths.FIGURE_DATA / NAME
RUN = (3, 2718)                                   # main run 3D seed 2718
GREY_E, GREY_F = (0.8235, 0.8235, 0.8235), (0.8549, 0.8549, 0.8549)   # face colours of every organism in E and F
BEST_LINE = dict(rgba=(0.0667, 0.0667, 0.0667), lw=1.9)                 # the run's best so far in F (#111111)
TOL_M, TOL_GEN = 0.01, 0.3
CURVE_B = dict(rgba=(0.7686, 0.7686, 0.7686), lw=0.45)       # grey learning curves of B (#c4c4c4); the best is orange
CURVE_BEST = dict(rgba=(0.8588, 0.4078, 0.3098), lw=1.0)     # #db684f
TOL_CURVE = 0.1          # m; drawing drops vertices that lie within about 0.1 pt of a straight line (0.07 m in B)
NEWBORN_CURVES = paths.LARGE_DATA / "figure_inputs" / "newborn_curves" / "newborn_curves.npz"


# ---------------------------------------------------------------- checks against data/measures
def to_data(P, box):
    """Page points -> data units of a linear plot box."""
    x0, y0, w, h = box["box_pt"]
    return np.c_[box["xlim"][0] + (P[:, 0] - x0) / w * (box["xlim"][1] - box["xlim"][0]),
                 box["ylim"][0] + (P[:, 1] - y0) / h * (box["ylim"][1] - box["ylim"][0])]


def marks(head, z, face, box):
    """Centres (data units) of the filled marks of one face colour inside a plot box, in drawing order."""
    x0, y0, w, h = box["box_pt"]
    out = []
    for i in np.nonzero(z["kind"] == 0)[0]:
        f = z["face"][i]
        if np.isnan(f[0]) or np.abs(f[:3] - face).max() > 1e-3:
            continue
        P = z["verts"][z["start"][i]:z["start"][i + 1]].astype(float)
        c = (P.min(0) + P.max(0)) / 2
        if x0 - 2 <= c[0] <= x0 + w + 2 and y0 - 2 <= c[1] <= y0 + h + 2:
            out.append(c)
    return to_data(np.array(out), box)


def best_line(head, z, box):
    """Vertices (data units) of the run's best-so-far line in F (the longest path of its style; the
    legend's sample line is the short one)."""
    found = []
    for i in np.nonzero(z["kind"] == 0)[0]:
        s = head["styles"][z["style"][i]]
        if np.isnan(z["face"][i][0]) and abs(s["lw"] - BEST_LINE["lw"]) < 1e-3 and \
                np.abs(z["edge"][i][:3] - BEST_LINE["rgba"]).max() < 1e-3:
            found.append(z["verts"][z["start"][i]:z["start"][i + 1]].astype(float))
    if not found:
        raise SystemExit("best-so-far line of F not found in the drawing")
    return to_data(max(found, key=len), box)


def drawn_lines(head, z, spec, box):
    """Every drawn polyline of one colour and width, in data units."""
    out = []
    for i in np.nonzero(z["kind"] == 0)[0]:
        st = head["styles"][z["style"][i]]
        if np.isnan(z["face"][i][0]) and abs(st["lw"] - spec["lw"]) < 1e-3 and np.abs(z["edge"][i][:3] - spec["rgba"]).max() < 2e-3:
            out.append(to_data(z["verts"][z["start"][i]:z["start"][i + 1]].astype(float), box))
    return out


def check_curves(head, z, box, orgs):
    """B against the learning curves of the 36 newborns of generation 0 (large file; skipped if absent)."""
    status = paths.large_status(NEWBORN_CURVES)        # "missing", "pointer" (Git LFS, not fetched) or "ok"
    if status != "ok":
        what = "missing" if status == "missing" else "a Git LFS pointer, not fetched"
        print(f"SKIPPED  B learning curves: large file {NEWBORN_CURVES.relative_to(paths.REPO)} is {what}"
              ' -> python scripts/fetch_large_data.py figures  (or git lfs pull --include "large_data/figure_inputs/**")')
        return dict(skipped="large file large_data/figure_inputs not present"), True
    with np.load(NEWBORN_CURVES, allow_pickle=False) as npz:
        nb = {k: npz[k] for k in npz.files}
    gen0 = {o["uid"] for o in orgs if o["kind"] == "newborn" and o["generation_born"] == 0}
    sel = (nb["dimension"] == RUN[0]) & (nb["seed"] == RUN[1]) & np.isin(nb["uid"], list(gen0))
    data = nb["curve"][sel].astype(float)
    lines = drawn_lines(head, z, CURVE_B, box) + drawn_lines(head, z, CURVE_BEST, box)
    it = np.arange(data.shape[1])
    worst, used = 0.0, set()
    for L in lines:
        y = np.interp(it, L[:, 0], L[:, 1])
        d = np.abs(data - y).max(1); j = int(np.argmin(d)); used.add(j); worst = max(worst, float(d[j]))
    ok = len(lines) == len(data) == len(used) == 36 and worst <= TOL_CURVE
    print(f"{'OK' if ok else 'MISMATCH':8s} B learning curves: {len(lines)} drawn, {len(data)} in the large file, "
          f"largest difference {worst:.3g} m (tolerance {TOL_CURVE})")
    return dict(drawn=len(lines), in_large_file=int(len(data)), matched=len(used), max_abs_difference_m=worst), ok


def checks(head, z):
    axes = json.loads((DATA / "axes.json").read_text())["axes"]
    orgs = measures.organisms(*RUN)
    fit = np.array([o["fitness"] for o in orgs]); gen = np.array([o["generation_born"] for o in orgs])
    out, bad = {}, []
    E = marks(head, z, GREY_E, axes["E"])
    dE = np.abs(E[:, 0] - fit).max() if len(E) == len(fit) else np.inf
    out["E_every_organism"] = dict(drawn=len(E), in_data=len(fit), max_abs_distance_difference_m=float(dE))
    F = marks(head, z, GREY_F, axes["F"])
    if len(F) == len(fit):
        dF, dG = float(np.abs(F[:, 1] - fit).max()), float(np.abs(F[:, 0] - gen).max())
    else:
        dF = dG = np.inf
    out["F_every_organism"] = dict(drawn=len(F), in_data=len(fit), max_abs_distance_difference_m=dF,
                                   max_abs_generation_offset=dG)
    B = best_line(head, z, axes["F"])
    curve = measures.run_metrics()["main"][measures.run_id(*RUN)]["curve_best_fitness"]
    # the line is drawn as steps (each generation's value held to the next generation): the value of
    # generation g is the last vertex drawn at x = g
    drawn = np.array([B[np.abs(B[:, 0] - g) < 0.05][-1, 1] for g in range(len(curve))])
    dB = float(np.abs(drawn - np.array(curve)).max())
    out["F_best_so_far"] = dict(drawn_vertices=len(B), generations=len(curve), max_abs_difference_m=dB)
    out["B_learning_curves"], ok_b = check_curves(head, z, axes["B"], orgs)
    if not ok_b:
        bad.append("B_learning_curves")
    for key, val, tol in (("E_every_organism", dE, TOL_M), ("F_every_organism", dF, TOL_M),
                          ("F_every_organism generation", dG, TOL_GEN), ("F_best_so_far", dB, TOL_M)):
        ok = val <= tol
        print(f"{'OK' if ok else 'MISMATCH':8s} {key}: largest difference {val:.4g} (tolerance {tol})")
        if not ok:
            bad.append(key)
    return out, bad


def main():
    head, z = recorded_drawing.load(DATA / "figure")
    style.apply()
    fig = plt.figure(figsize=(head["width_pt"] / 72, head["height_pt"] / 72))
    recorded_drawing.replay(fig, head, z)
    stem = paths.output_path(NAME)
    fig.savefig(f"{stem}.pdf", dpi=head["dpi"]); fig.savefig(f"{stem}.png", dpi=300)
    out, bad = checks(head, z)
    out["figure"] = "Methods figure How an organism learns and evolves (3D)"
    out["run"] = f"main {measures.run_id(*RUN)}"
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(out, indent=1))
    for p in (f"{stem}.pdf", f"{stem}.png", paths.output_path(f"{NAME}_values.json")):
        print("wrote", p)
    if bad:
        raise SystemExit("MISMATCH between the drawn graphs and data/measures: " + ", ".join(bad))


if __name__ == "__main__":
    main()
