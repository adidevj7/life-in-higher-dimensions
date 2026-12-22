"""Supplementary Fig. "Learning with and without inheritance" (Supplementary S5) and the S5 numbers.

Best 10-s distance so far during the 400 learning iterations, for newborns and for children that
start from their parent's weights, in generation 1 and in generations 20 to 30 of the main runs
(median line, middle half shaded). The four panels are widened to the canvas edges by measuring the
ink of the labels. Also the S5 numbers: the share of a child's muscles that keep
the parent's weights ("nine in ten"), and how often the best weights come in the last 50 of the 400
iterations (65 % of 2D and 84 % of 5D newborns, against about a third of children).

Inputs:  data/figures/supp_fig_inheritance/<d>D_seed<seed>.npz (per organism: whether it inherits
         weights, iteration of its best weights, iterations run, share of its muscles that the
         parent also has; best-so-far curves every 5th iteration for the organisms drawn) and
         data/measures/organisms/main/<d>D_seed<seed>.csv.gz (generation born, parent).
Outputs: outputs/supp_fig_inheritance.{pdf,png}, outputs/supp_fig_inheritance_values.json.
Run:     python analysis/supp_fig_inheritance.py      (a few seconds; no simulator needed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import paths  # noqa: E402

NAME = "supp_fig_inheritance"
DATA = paths.FIGURE_DATA / NAME
DIMS, SEEDS = paths.DIMENSIONS, paths.MAIN_SEEDS
N_ITER, EVERY = 400, 5


def load_run(d, s):
    """One main run: a table per organism (inheritance, best iteration, generation born, parent) and the stored curves."""
    z = np.load(DATA / f"{d}D_seed{s}.npz", allow_pickle=False)
    org = pd.read_csv(paths.DATA / "measures" / "organisms" / "main" / f"{d}D_seed{s}.csv.gz")
    t = pd.DataFrame({"uid": z["uid"], "inherits": z["inherits_weights"].astype(bool), "best_iter": z["best_iteration"],
                      "n_iter": z["iterations"], "share": z["share_muscles_inherited"]})
    t = t.merge(org[["uid", "generation_born", "parent"]], on="uid", how="left", validate="one_to_one")
    assert t.generation_born.notna().all(), (d, s)
    curves = dict(zip(z["curve_uid"].tolist(), z["best_so_far"]))
    return t, curves


def measure():
    """Quartiles of the best-so-far curves per group and dimension, and the S5 numbers."""
    V = {"dims": {}}
    curves_q = {}
    for d in DIMS:
        runs = [load_run(d, s) for s in SEEDS]
        T = pd.concat([t for t, _ in runs])
        newborn = T.parent.isna()
        child = ~newborn
        sel = {"newborn": [], "gen1": [], "late": []}
        for t, cv in runs:
            for r in t.itertuples():
                c = cv.get(r.uid)
                if c is None:
                    continue
                if pd.isna(r.parent):
                    sel["newborn"].append(c)
                elif r.inherits and r.generation_born == 1:
                    sel["gen1"].append(c)
                elif r.inherits and r.generation_born >= 20:
                    sel["late"].append(c)
        curves_q[d] = {k: np.percentile(np.array(v), [25, 50, 75], axis=0) for k, v in sel.items()}
        sh = T.share[child & T.share.notna()].to_numpy()
        bi = {}
        for k, m in (("newborn", newborn), ("child", child)):
            v = T.best_iter[m & (T.n_iter == N_ITER) & (T.best_iter >= 0)].to_numpy()
            bi[k] = {"n": int(v.size), "last50": float((v >= 350).mean()), "zero": float((v == 0).mean()),
                     "median": float(np.median(v))}
        V["dims"][d] = {
            "n_newborn": int(newborn.sum()), "n_child": int(child.sum()), "n_child_inherits": int((child & T.inherits).sum()),
            "n_curves": {k: len(v) for k, v in sel.items()},
            "median_end": {k: float(q[1][-1]) for k, q in curves_q[d].items()},
            "share_muscles_inherited": {"n": int(sh.size), "median": float(np.median(sh)), "q25": float(np.percentile(sh, 25)),
                                        "q75": float(np.percentile(sh, 75)), "mean": float(sh.mean())},
            "best_iteration": bi}
    return V, curves_q


def widen_panels(fig, axes, W, y0, y1, L0, R0):
    """Widen the four panels inside the fixed canvas: the left margin ends at the y label's ink, the right margin at the
    last tick label's ink (2 pt from each edge), and the gaps are the smallest that keep the '400' and '0' tick labels of
    neighbouring panels 3 pt apart. Three passes, since moving the axes moves the labels. Returns the new L0, R0, gap and panel width."""
    pt = 1 / 72 / W                                         # one point as a fraction of the figure width
    for _ in range(3):
        fig.canvas.draw(); rend = fig.canvas.get_renderer(); tf = fig.transFigure.inverted()
        ext = lambda a: a.get_window_extent(rend).transformed(tf)  # noqa: E731
        left_ink = min(ext(axes[0].yaxis.label).x0, min(ext(lab).x0 for lab in axes[0].get_yticklabels()))
        xl = [[ext(lab) for lab in a.get_xticklabels() if lab.get_text()] for a in axes]
        right_ink = max(b.x1 for b in xl[-1])
        over_r = max(b.x1 for b in xl[0]) - ext(axes[0]).x1          # '400' reaches past its axis by this much
        over_l = ext(axes[1]).x0 - min(b.x0 for b in xl[1])          # '0' reaches before its axis by this much
        L0 = L0 - (left_ink - 2 * pt)
        R0 = R0 - (right_ink - (1 - 2 * pt))
        gap = over_r + over_l + 3 * pt
        wpan = (R0 - L0 - 3 * gap) / 4
        for i, a in enumerate(axes):
            a.set_position([L0 + i * (wpan + gap), y0, wpan, y1 - y0])
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    allx = [[lab.get_window_extent(rend) for lab in a.get_xticklabels() if lab.get_text()] for a in axes]
    for i in range(3):
        assert max(b.x1 for b in allx[i]) + 2.9 * fig.dpi / 72 <= min(b.x0 for b in allx[i + 1]), "tick labels too close"
    for a in axes:
        tb = a.get_tightbbox(rend); assert tb.x0 >= fig.bbox.x0 and tb.x1 <= fig.bbox.x1, "ink outside the canvas"
    return L0, R0, gap, wpan


def main():
    V, curves = measure()
    it = np.arange(0, N_ITER, EVERY)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from analysis.common import style
    style.apply()
    COL = style.DIM_COLOURS
    INK, GREY = "#222222", "#8c8c8c"
    FS_T, FS_L, FS_K = 9.5, 9, 8.5
    plt.rcParams.update({"font.size": FS_K, "font.weight": "bold", "axes.labelweight": "bold", "axes.labelsize": FS_L,
                         "xtick.labelsize": FS_K, "ytick.labelsize": FS_K, "legend.fontsize": FS_K,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.major.size": 3.5,
                         "ytick.major.size": 3.5, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "text.color": INK, "axes.labelcolor": INK})
    W, H = 183 / 25.4, 58 / 25.4
    fig = plt.figure(figsize=(W, H))
    L0, R0, gap = 0.075, 0.99, 0.03
    y0, y1 = 0.19, 0.87
    wpan = (R0 - L0 - 3 * gap) / 4
    ymax = max(float(curves[d][k][2].max()) for d in DIMS for k in curves[d]) * 1.04
    axes = []
    for i, d in enumerate(DIMS):
        ax = fig.add_axes([L0 + i * (wpan + gap), y0, wpan, y1 - y0]); axes.append(ax)
        for k, col, ls in (("newborn", GREY, "-"), ("gen1", COL[d], (0, (3, 1.6))), ("late", COL[d], "-")):
            q = curves[d][k]
            ax.fill_between(it, q[0], q[2], color=col, alpha=0.05 if k == "gen1" else 0.15, lw=0)
            ax.plot(it, q[1], color=col, lw=1.5, ls=ls)
        ax.set_xlim(0, N_ITER)
        ax.set_xticks([0, 200, 400])
        ax.set_ylim(0, ymax)
        ax.text(0.04, 0.97, f"{d}D", transform=ax.transAxes, fontsize=FS_T, fontweight="bold", color=COL[d], va="top", ha="left")
        if i == 0:
            ax.set_ylabel("best distance (m)")
        else:
            ax.set_yticklabels([])
    L0, R0, gap, wpan = widen_panels(fig, axes, W, y0, y1, L0, R0)
    V["layout"] = dict(L0=L0, R0=R0, gap=gap, wpan=wpan)
    hl = [Line2D([], [], color=GREY, lw=1.5), Line2D([], [], color=INK, lw=1.5, ls=(0, (3, 1.6))), Line2D([], [], color=INK, lw=1.5)]
    fig.legend(hl, ["newborn", "child, generation 1", "child, generation 20 to 30"], loc="lower center",
               bbox_to_anchor=((L0 + R0) / 2, y1 + 0.03), ncol=3, frameon=False, handlelength=2.0, borderaxespad=0.0,
               columnspacing=2.0)
    fig.text((L0 + R0) / 2, y0 - 0.115, "training iteration", ha="center", va="top", fontsize=FS_L, fontweight="bold")
    fig.savefig(paths.output_path(f"{NAME}.pdf"))
    fig.savefig(paths.output_path(f"{NAME}.png"), dpi=300, facecolor="white")
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(V, indent=1))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", paths.output_path(f"{NAME}{ext}"))
    for d in DIMS:
        v = V["dims"][d]
        print(f"{d}D: muscles keeping the parent's weights, median {v['share_muscles_inherited']['median']:.2f}; best weights "
              f"in the last 50 iterations: newborns {v['best_iteration']['newborn']['last50']:.2f}, "
              f"children {v['best_iteration']['child']['last50']:.2f}")


if __name__ == "__main__":
    main()
