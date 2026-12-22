"""Supplementary Fig. "Bodies in the reported runs" (Supplementary S8) and its numbers.

a, size of the newborns (cells) in each dimension, grey band the target of 90 to 150 cells; the five
newborns above 500 cells are off scale. b, size by generation born: median and, in 4D and 5D, the
95th percentile; dotted, the 320-cell cap on mutants. c, share of each cell type (type 1 and type d
are the two mirror-image simplices, the others filler cells).
Also the S8 sentence "in one 5D run a newborn of 1,100 cells founded the lineage of that run's
champion", checked from the lineages of the per-organism tables.

Inputs:  data/measures/organisms/main/<d>D_seed<seed>.csv.gz (cells, generation born, kind, lineage)
         and data/figures/supp_fig_bodies/<d>D_seed<seed>.npz (cell-type counts of every stored body).
Outputs: outputs/supp_fig_bodies.{pdf,png}, outputs/supp_fig_bodies_values.json.
Run:     python analysis/supp_fig_bodies.py      (a few seconds; no simulator needed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import paths  # noqa: E402

NAME = "supp_fig_bodies"
DIMS, SEEDS = paths.DIMENSIONS, paths.MAIN_SEEDS
MUTANT_CAP = 320
SHOWN_UP_TO = 500            # cells; larger newborns are marked off scale in a
INK = "#222222"
MM = 1 / 25.4


def load():
    """One table of every organism of the main runs, with its cell-type counts."""
    T = []
    for d in DIMS:
        for s in SEEDS:
            t = pd.read_csv(paths.DATA / "measures" / "organisms" / "main" / f"{d}D_seed{s}.csv.gz")
            z = np.load(paths.FIGURE_DATA / NAME / f"{d}D_seed{s}.npz", allow_pickle=False)
            k = pd.DataFrame(z["cell_type_counts"], columns=[f"type{i}" for i in range(1, d + 1)])
            k["uid"] = z["uid"]
            t = t.merge(k, on="uid", how="left", validate="one_to_one")
            assert (t[[f"type{i}" for i in range(1, d + 1)]].sum(axis=1) == t.cells).all(), (d, s)
            t["dim"], t["seed"] = d, s
            T.append(t)
    return pd.concat(T, ignore_index=True)


def compute(T):
    """The numbers of the figure and of the S8 text."""
    V = {"composition": {}, "newborns": {}, "mutants": {}, "by_generation": {}, "champions_cells": {},
         "newborns_over_500": {}, "largest_newborn_lineage": {}}
    for d in DIMS:
        R = T[T.dim == d]
        tot = {k: int(R[f"type{k}"].sum()) for k in range(1, d + 1)}
        n = sum(tot.values())
        V["composition"][d] = {"n_organisms": len(R), "n_cells": n, "share": {k: tot[k] / n for k in tot}}
        F = R.cells[R.kind == "newborn"].to_numpy()
        M = R.cells[R.kind == "child"].to_numpy()
        V["newborns"][d] = {"n": len(F), "median": float(np.median(F)), "min": int(F.min()), "max": int(F.max()),
                            "n_in_target": int(((F >= 90) & (F <= 150)).sum())}
        V["newborns_over_500"][d] = sorted(int(x) for x in F[F > SHOWN_UP_TO])
        V["mutants"][d] = {"n": len(M), "min": int(M.min()), "max": int(M.max()), "n_over320": int((M > MUTANT_CAP).sum())}
        bg = {}
        for g in range(0, 31):
            x = R.cells[R.generation_born == g].to_numpy()
            if len(x):
                bg[g] = {"n": len(x), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": int(x.max())}
        V["by_generation"][d] = bg
        cs = []
        for s in SEEDS:      # champion = highest fitness of the run
            r = R[R.seed == s]
            cs.append(int(r.loc[r.fitness.idxmax(), "cells"]))
        V["champions_cells"][d] = {"cells": cs, "median": float(np.median(cs))}
    # The largest newborn and its lineage
    nb = T[T.kind == "newborn"]
    big = nb.loc[nb.cells.idxmax()]
    run = T[(T.dim == big.dim) & (T.seed == big.seed)]
    champ = run.loc[run.fitness.idxmax()]
    V["largest_newborn_lineage"] = {"run": f"{int(big.dim)}D_seed{int(big.seed)}", "newborn_uid": int(big.uid),
                                    "newborn_cells": int(big.cells), "champion_uid": int(champ.uid),
                                    "champion_lineage": int(champ.lineage), "champion_cells": int(champ.cells),
                                    "champion_descends_from_it": bool(int(champ.lineage) == int(big.uid))}
    return V


def figure(V, T):
    """Draw panels a-c."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.common import style
    style.apply()
    COL = style.DIM_COLOURS
    FS_T, FS_L, FS_K = 9.5, 9, 8.5
    plt.rcParams.update({"font.size": FS_K, "font.weight": "bold", "axes.labelweight": "bold", "axes.labelsize": FS_L,
                         "xtick.labelsize": FS_K, "ytick.labelsize": FS_K, "legend.fontsize": FS_K,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.major.size": 3, "ytick.major.size": 3,
                         "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                         "axes.labelcolor": INK, "mathtext.fontset": "custom", "mathtext.rm": f"{style.FONT_FAMILY}:bold",
                         "mathtext.default": "rm"})
    CAP = SHOWN_UP_TO
    fig = plt.figure(figsize=(183 * MM, 57 * MM))
    gs = fig.add_gridspec(1, 3, left=0.085, right=0.99, top=0.86, bottom=0.2, wspace=0.42)
    # a: newborn sizes, log axes up to 500 cells
    ax = fig.add_subplot(gs[0, 0])
    bins = np.unique(np.round(np.r_[np.geomspace(90, 150, 6), np.geomspace(150, CAP, 19)[1:]], 6))
    ax.axvspan(90, 150, color="#e6e6e6", lw=0, zorder=0)
    for d in DIMS:
        F = T.cells[(T.dim == d) & (T.kind == "newborn")].to_numpy()
        h, e = np.histogram(F[F <= CAP], bins=bins)
        ax.stairs(np.where(h > 0, h, 0.3), e, color=COL[d], lw=1.0, baseline=0.3)
    ax.plot([CAP * 0.985], [1], marker=">", ms=5, color=INK, clip_on=False, zorder=6, mew=0)
    over = sorted(sum(V["newborns_over_500"].values(), []))
    ax.text(CAP * 1.0, 8, f"{len(over)} above 500:\n{over[0]}-{over[-2]}, {over[-1]:,}", color=INK, ha="right", va="bottom",
            fontsize=FS_K - 1.5, linespacing=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(80, CAP)
    ax.set_ylim(0.4, 1000)
    ax.set_xticks([100, 200, 500])
    ax.set_xticklabels(["100", "200", "500"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1,000"])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("cells")
    ax.set_ylabel("newborns")
    ax.set_title("Newborn size", fontsize=FS_T, fontweight="bold")
    for i, d in enumerate(DIMS):
        ax.text(0.97, 0.97 - 0.11 * i, f"{d}D", color=COL[d], transform=ax.transAxes, ha="right", va="top")
    # b: size by generation born
    ax = fig.add_subplot(gs[0, 1])
    ax.axhspan(90, 150, color="#e6e6e6", lw=0, zorder=0)
    for d in DIMS:
        bg = V["by_generation"][d]
        g = sorted(bg)
        ax.plot(g, [bg[x]["median"] for x in g], color=COL[d], lw=1.5)
        if d >= 4:
            ax.plot(g, [bg[x]["p95"] for x in g], color=COL[d], lw=1.3, ls=(0, (5, 2)))
    ax.axhline(MUTANT_CAP, color=INK, lw=1.0, ls=(0, (1, 2)), zorder=1)
    ax.text(0.3, MUTANT_CAP * 1.04, "320 cap", ha="left", va="bottom", fontsize=FS_K - 1)
    big = V["largest_newborn_lineage"]
    ax.plot([8.5], [CAP], marker="^", ms=5, color=COL[5], clip_on=False, zorder=6, mew=0)
    ax.text(10.2, CAP * 0.99, f"{big['newborn_cells']:,}", color=COL[5], ha="left", va="center", fontsize=FS_K - 0.5)
    ax.set_yscale("log")
    ax.set_ylim(70, CAP)
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([100, 200, 500])
    ax.set_yticklabels(["100", "200", "500"])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.plot([], [], color=INK, lw=1.5, label="median")
    ax.plot([], [], color=INK, lw=1.3, ls=(0, (5, 2)), label="95th pct.")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.03, 0.98), handlelength=1.6, handletextpad=0.4,
              borderaxespad=0, labelspacing=0.2, fontsize=FS_K - 0.5)
    ax.set_xlabel("generation born")
    ax.set_ylabel("cells")
    ax.set_title("Size by generation", fontsize=FS_T, fontweight="bold")
    # c: cell types
    ax = fig.add_subplot(gs[0, 2])
    for i, d in enumerate(DIMS):
        sh = V["composition"][d]["share"]
        bottom = 0
        base = np.array(matplotlib.colors.to_rgb(COL[d]))
        for k in range(1, d + 1):
            w = 100 * sh[k]
            f = 1.0 - 0.75 * (k - 1) / max(d - 1, 1)
            col = base * f + (1 - f) * np.ones(3)
            ax.bar(i, w, bottom=bottom, color=col, edgecolor="white", lw=0.8, width=0.7)
            if w >= 7:
                lum = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2]
                ax.text(i, bottom + w / 2, f"{k}", ha="center", va="center", fontsize=FS_K, color="white" if lum < 0.5 else INK)
            bottom += w
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{d}D" for d in DIMS])
    for t, d in zip(ax.get_xticklabels(), DIMS):
        t.set_color(COL[d])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("cells (%)")
    ax.set_xlim(-0.55, 3.55)
    ax.set_title("Cell types", fontsize=FS_T, fontweight="bold")
    for L_, a_ in zip("abc", fig.axes):
        a_.text(-0.3, 1.05, L_, transform=a_.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    fig.savefig(paths.output_path(f"{NAME}.pdf"))
    fig.savefig(paths.output_path(f"{NAME}.png"), dpi=300)


def main():
    T = load()
    V = compute(T)
    figure(V, T)
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(V, indent=1, default=float))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", paths.output_path(f"{NAME}{ext}"))
    print("newborns above 500 cells:", V["newborns_over_500"])
    print("largest newborn:", V["largest_newborn_lineage"])
    print("champion cells:", {d: v["cells"] for d, v in V["champions_cells"].items()})


if __name__ == "__main__":
    main()
