"""Supplementary Fig. "The brain" (Supplementary S4).

a, the brain drawn on a 2D newborn (seed 42, uid 76): clock and node inputs, three 512-unit sine
layers, one output per muscle; the body is drawn twice, read on the left and driven on the right.
b, inputs (10 + 2dN for N nodes) and outputs (one per muscle) of the median trained body of each
dimension. c, six muscle commands of new 2D and 5D brains over one clock period with the body at
rest. d, their amplitude (standard deviation over a period, % of rest length; mean and s.d. of 20
draws of the starting weights) for a 120-cell body and the median body.

The new brains of c and d are drawn by a NumPy re-implementation of the brain's starting weights
(sine layers with frequency scale omega0 = 0.5, Xavier-normal first and last layers with gain 1.7
on the first; see lihd/learning/brain.py) and of its forward pass with the body at rest, where only the ten clock inputs act. The
draws use NumPy generators seeded 1000-1019; they are not the weights of any run.

Inputs:  data/figures/supp_fig_brain/brain_sizes.json (body sizes of the sampled trained bodies),
         data/figures/supp_fig_brain/example_newborn_2D.json (mesh of the drawn newborn), and, for a
         cross-check of the sample, data/measures/organisms/main/*.csv.gz.
Outputs: outputs/supp_fig_brain.{pdf,png}, outputs/supp_fig_brain_values.json.
Run:     python analysis/supp_fig_brain.py      (about 10 s; no simulator needed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import paths  # noqa: E402

NAME = "supp_fig_brain"
DATA = paths.FIGURE_DATA / NAME
DIMS = paths.DIMENSIONS
H, NCLK, W0 = 512, 10, 0.5          # hidden width, clock inputs, sine frequency scale of the hidden layers
AMPLITUDE = 0.4                     # muscle command range +-0.4 of rest length


def init_drive(nin, n_muscles, draws=20, T=100):
    """Muscle commands of new brains with the body at rest, over one clock period (100 control steps).

    Returns the per-draw mean over muscles of the s.d. of the command over the period, and six
    commands of the first draw (mean removed)."""
    c = np.arange(T)
    # clock: sin(omega c + 2 pi k / 10), omega = 0.02 pi rad per 120-Hz control step (1.2 Hz)
    clk = np.sin(0.02 * np.pi * c[:, None] + 2 * np.pi * np.arange(NCLK)[None, :] / NCLK)
    amps, ex = [], None
    for k in range(draws):
        rng = np.random.default_rng(1000 + k)
        W1 = rng.normal(0, np.sqrt(2 / (nin + H)), (H, NCLK)) * 1.7      # only the clock columns of W1 act at rest
        b1 = rng.uniform(-np.pi / (2 * W0), np.pi / (2 * W0), H)
        h = np.sin(W0 * (clk @ W1.T + b1))
        for _ in range(2):                                                 # the second and third hidden layers
            lim = np.sqrt(6 / H) / W0
            h = np.sin(W0 * (h @ rng.uniform(-lim, lim, (H, H)).T + rng.uniform(-np.pi / (2 * W0), np.pi / (2 * W0), H)))
        W2 = rng.normal(0, np.sqrt(2 / (H + n_muscles)), (int(n_muscles), H))
        a = AMPLITUDE * np.tanh(h @ W2.T)
        amps.append(float(a.std(0).mean()))
        if ex is None:
            ex = a[:, :6] - a[:, :6].mean(0)
    return np.array(amps), ex


def sizes():
    """Inputs, outputs and weights of the brain of the sampled bodies (120 cells and the median body) per dimension."""
    S = json.loads((DATA / "brain_sizes.json").read_text())["dimensions"]
    out = {}
    for d in DIMS:
        out[d] = {"median_cells_all_trained": S[str(d)]["median_cells_all_trained"]}
        for band in ("c120", "median"):
            b = S[str(d)][band]
            nin = NCLK + 2 * d * b["nodes"]
            weights = H * nin + H + 2 * (H * H + H) + b["muscles"] * H + b["muscles"]
            out[d][band] = {**{k: b[k] for k in ("n", "cells", "nodes", "muscles")}, "inputs": nin, "weights": weights,
                            "io_share": (H * nin + b["muscles"] * H) / weights}
    return out


def sample_check(S):
    """Re-select the sampled bodies from the per-organism tables and compare cells and nodes (the
    tables hold the simulated node count but the muscles of the stored body plan)."""
    import pandas as pd
    rows = {}
    for d in DIMS:
        T = []
        for s in paths.MAIN_SEEDS:
            p = paths.DATA / "measures" / "organisms" / "main" / f"{d}D_seed{s}.csv.gz"
            if not p.exists():
                return None
            t = pd.read_csv(p)
            t["seed"] = s
            T.append(t)
        T = pd.concat(T)
        med = float(np.median(T.cells))
        rows[d] = {"median_cells_all": med, "equal_to_sizes_file": med == S[d]["median_cells_all_trained"]}
        for band, (lo, hi) in (("c120", (110, 130)), ("median", (med - 5, med + 5))):
            sel = pd.concat([T[(T.seed == s) & (T.cells >= lo) & (T.cells <= hi)].sort_values("uid")
                             for s in paths.MAIN_SEEDS]).head(16)
            rows[d][band] = {"cells": float(np.median(sel.cells)), "nodes": float(np.median(sel.nodes)),
                             "plan_muscles": float(np.median(sel.muscles)),
                             "cells_nodes_equal": (float(np.median(sel.cells)) == S[d][band]["cells"]
                                                   and float(np.median(sel.nodes)) == S[d][band]["nodes"])}
    return rows


def main():
    S = sizes()
    V = {"sizes": S, "drive": {}, "sample_check": sample_check(S)}
    for d in DIMS:
        for band in ("c120", "median"):
            a, ex = init_drive(S[d][band]["inputs"], S[d][band]["muscles"])
            V["drive"].setdefault(d, {})[band] = {"mean": float(a.mean()), "sd": float(a.std())}
            if band == "c120":
                V["drive"][d]["example"] = ex.tolist()
    V["ratio_2D_over_5D"] = {b: V["drive"][2][b]["mean"] / V["drive"][5][b]["mean"] for b in ("c120", "median")}
    body = json.loads((DATA / "example_newborn_2D.json").read_text())
    xy = np.array(body["node_xy_m"])
    tris, muscles = body["triangles"], body["muscles"]
    V["example_body"] = {"run": body["run"], "uid": body["uid"], "nodes": len(xy), "muscles": len(muscles),
                         "cells": len(body["cells"])}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D
    from analysis.common import style
    style.apply()
    COL = style.DIM_COLOURS
    INK, GREY, LGREY = "#222222", "#8c8c8c", "#c8c8c8"
    HULL, EDGE2D = "#db684f", "#6e2c1e"
    FS_T, FS_L, FS_K = 9.5, 9, 8.5
    plt.rcParams.update({"font.size": FS_K, "font.weight": "bold", "axes.labelweight": "bold", "axes.labelsize": FS_L,
                         "xtick.labelsize": FS_K, "ytick.labelsize": FS_K, "legend.fontsize": FS_K,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.major.size": 3.5,
                         "ytick.major.size": 3.5, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "text.color": INK, "axes.labelcolor": INK, "mathtext.fontset": "custom",
                         "mathtext.rm": f"{style.FONT_FAMILY}:bold", "mathtext.default": "rm"})
    W, Hh = 183 / 25.4, 104 / 25.4
    fig = plt.figure(figsize=(W, Hh))

    def letter(ax, L, title):
        p = ax.get_position()
        x = max(p.x0 - 0.075, 0.006)
        fig.text(x, p.y1 + 0.035, L, fontsize=10, fontweight="bold", va="bottom", ha="left")
        fig.text(x + 0.022, p.y1 + 0.035, title, fontsize=FS_T, fontweight="bold", va="bottom", ha="left")

    # a: the brain drawn on a real body
    ya0, ya1 = 0.555, 0.985
    axa = fig.add_axes([0.0, ya0, 1.0, ya1 - ya0])
    axa.set_xlim(0, 183)
    ytop = 183 * (ya1 - ya0) * Hh / W
    axa.set_ylim(0, ytop)
    fig.text(0.006, ya1, "a", fontsize=10, fontweight="bold", va="top", ha="left")
    fig.text(0.028, ya1, "The brain", fontsize=FS_T, fontweight="bold", va="top", ha="left")
    axa.axis("off")
    yc, hspan = ytop * 0.52, ytop * 0.62
    cols = [("in", 58.0, 9), ("h1", 80.0, 8), ("h2", 97.0, 8), ("h3", 114.0, 8), ("out", 133.0, 9)]
    pos = {name: np.c_[np.full(n, x), yc + hspan / 2 - np.arange(n) * hspan / (n - 1)] for name, x, n in cols}
    for (a_, _, _), (b_, _, _) in zip(cols[:-1], cols[1:]):
        axa.add_collection(LineCollection([[p, q] for p in pos[a_] for q in pos[b_]], colors=LGREY, linewidths=0.35, zorder=1))
    for name, x, n in cols:
        g = 3 if name == "in" else n // 2
        keep = [i for i in range(n) if i != g]
        axa.scatter(pos[name][keep, 0], pos[name][keep, 1], s=16, c="white", edgecolors=INK, linewidths=0.9, zorder=3)
        axa.text(x, pos[name][g, 1], "⋮", ha="center", va="center", fontsize=FS_K, zorder=3)
    t = np.linspace(0, 1, 40)
    for j, (px, py) in enumerate(pos["in"][:3]):           # clock inputs: three phase-shifted sines
        axa.plot(px - 10 + 7 * t, py + 0.9 * np.sin(2 * np.pi * t + 2 * np.pi * j / 3), color=INK, lw=0.9)
    axa.text(pos["in"][0, 0] - 11.5, pos["in"][1, 1], "clock", ha="right", va="center", fontsize=FS_K)
    xb = xy - xy.min(0)
    sc = min(36.0 / xb[:, 0].max(), (ytop * 0.55) / xb[:, 1].max())
    drawn = []
    for B0 in (np.array([3.0, 3.0]), np.array([145.0, 3.0])):
        bxy = B0 + xb * sc
        axa.add_collection(PolyCollection([bxy[list(tr)] for tr in tris], facecolor=HULL, alpha=0.9, edgecolor="none", zorder=1))
        axa.add_collection(LineCollection([[bxy[a_], bxy[b_]] for a_, b_ in muscles], colors=EDGE2D, linewidths=0.5, zorder=2))
        axa.plot([B0[0] - 1, bxy[:, 0].max() + 1], [B0[1] - 0.3] * 2, color=INK, lw=1.0)
        drawn.append(bxy)
    L_, R_ = drawn
    # inputs: four nodes spread over the body, each to an input unit
    qx = np.quantile(L_[:, 0], [0.1, 0.4, 0.7, 0.95])
    picks = sorted([int(np.argmin(np.abs(L_[:, 0] - q) + 0.2 * (L_[:, 1].max() - L_[:, 1]))) for q in qx], key=lambda i: -L_[i, 1])
    for k_, i in enumerate(picks):
        q = pos["in"][4 + k_]
        axa.plot([L_[i, 0], q[0] - 1.3], [L_[i, 1], q[1]], color=INK, lw=0.6, zorder=4)
        axa.scatter(*L_[i], s=10, c=INK, zorder=5)
    # outputs: four muscles spread over the body, each driven by its own output unit
    mid = np.array([(R_[a_] + R_[b_]) / 2 for a_, b_ in muscles])
    qx = np.quantile(mid[:, 0], [0.08, 0.36, 0.64, 0.92])
    ymed = np.median(mid[:, 1])
    picks = sorted(set(int(np.argmin(np.abs(mid[:, 0] - q) + 0.15 * np.abs(mid[:, 1] - ymed))) for q in qx), key=lambda m: -mid[m, 1])
    for k_, m in enumerate(picks):
        a_, b_ = muscles[m]
        o = pos["out"][[0, 2, 5, 7][k_]]
        axa.plot([R_[a_, 0], R_[b_, 0]], [R_[a_, 1], R_[b_, 1]], color=INK, lw=2.8, zorder=4, solid_capstyle="round")
        axa.plot([o[0] + 1.3, mid[m, 0]], [o[1], mid[m, 1]], color=INK, lw=0.6, zorder=4)
    ylab = yc - hspan / 2 - 2.0
    for name, lab in (("in", "inputs\n10 + 2dN"), ("h2", "three sine layers\n512 units each"), ("out", "one output\nper muscle")):
        axa.text(pos[name][0, 0], ylab, lab, ha="center", va="top", fontsize=FS_K, linespacing=1.05)
    # b: sizes
    yr0, yr1 = 0.10, 0.44
    axb = fig.add_axes([0.105, yr0, 0.205, yr1 - yr0])
    xs = np.array(DIMS)
    inp = [S[d]["median"]["inputs"] for d in DIMS]
    mus = [S[d]["median"]["muscles"] for d in DIMS]
    axb.plot(xs, inp, color=INK, lw=1.0, zorder=1)
    axb.plot(xs, mus, color=INK, lw=1.0, ls=(0, (3, 1.6)), zorder=1)
    for d, a_, m_ in zip(DIMS, inp, mus):
        axb.plot(d, a_, "o", ms=5.5, color=COL[d], zorder=3)
        axb.plot(d, m_, "o", ms=5.5, color=COL[d], zorder=3)
    axb.axhline(H, color=GREY, lw=1.0)
    axb.text(3.3, 2300, "inputs", ha="center", va="bottom", fontsize=FS_K)
    axb.text(4.55, 1150, "outputs", ha="center", va="top", fontsize=FS_K)
    axb.text(5.35, H * 0.88, "hidden (512)", ha="right", va="top", fontsize=FS_K)
    axb.set_yscale("log")
    axb.set_ylim(100, 12000)
    axb.set_xlim(1.6, 5.4)
    axb.set_yticks([100, 1000, 10000])
    axb.set_yticklabels(["100", "1,000", "10,000"])
    axb.minorticks_off()
    axb.set_xticks(xs)
    axb.set_xticklabels([f"{d}D" for d in DIMS])
    for tl, d in zip(axb.get_xticklabels(), DIMS):
        tl.set_color(COL[d])
    axb.set_ylabel("count")
    letter(axb, "b", "Brain size")
    # c: commands of a new brain (% of rest length)
    axc = fig.add_axes([0.42, yr0, 0.24, yr1 - yr0])
    tt = np.arange(100) / 120
    for d, off in ((2, 0.0), (5, -5.0)):
        ex = 100 * np.array(V["drive"][d]["example"])
        for k in range(ex.shape[1]):
            axc.plot(tt, ex[:, k] + off, color=COL[d], lw=1.0)
        axc.text(-0.02, off, f"{d}D", color=COL[d], fontsize=FS_L, fontweight="bold", ha="right", va="center")
    axc.plot([0.88, 0.88], [-3.5, -1.5], color=INK, lw=1.4)
    axc.text(0.895, -2.5, "2%", ha="left", va="center", fontsize=FS_K)
    axc.set_xlim(0, 0.95)
    axc.set_xticks([0, 0.4, 0.8])
    axc.set_xlabel("time (s)")
    axc.set_ylim(-8, 3)
    axc.set_yticks([])
    axc.spines["left"].set_visible(False)
    letter(axc, "c", "Muscle commands")
    # d: amplitude of new brains
    axd = fig.add_axes([0.775, yr0, 0.205, yr1 - yr0])
    for d in DIMS:
        a1, s1 = 100 * V["drive"][d]["c120"]["mean"], 100 * V["drive"][d]["c120"]["sd"]
        a2, s2 = 100 * V["drive"][d]["median"]["mean"], 100 * V["drive"][d]["median"]["sd"]
        axd.errorbar(d - 0.12, a1, yerr=s1, fmt="o", ms=5.5, color=COL[d], elinewidth=1.0, capsize=0, zorder=3)
        axd.errorbar(d + 0.12, a2, yerr=s2, fmt="o", ms=5.5, mfc="white", mec=COL[d], mew=1.3, ecolor=COL[d],
                     elinewidth=1.0, capsize=0, zorder=3)
    axd.set_xticks(xs)
    axd.set_xticklabels([f"{d}D" for d in DIMS])
    axd.set_xlim(1.6, 5.4)
    for tl, d in zip(axd.get_xticklabels(), DIMS):
        tl.set_color(COL[d])
    axd.set_ylim(0, 2.0)
    axd.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    axd.set_ylabel("amplitude (%)")
    hl = [Line2D([], [], ls="", marker="o", ms=5, color=INK),
          Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK, mew=1.2)]
    axd.legend(hl, ["120 cells", "median body"], loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0)
    letter(axd, "d", "Drive strength")
    fig.savefig(paths.output_path(f"{NAME}.pdf"))
    fig.savefig(paths.output_path(f"{NAME}.png"), dpi=300, facecolor="white")
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(V, indent=1))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", paths.output_path(f"{NAME}{ext}"))
    print("median body, inputs and outputs:", {d: (S[d]["median"]["inputs"], S[d]["median"]["muscles"]) for d in DIMS})
    print("drive ratio 2D / 5D:", V["ratio_2D_over_5D"])


if __name__ == "__main__":
    main()
