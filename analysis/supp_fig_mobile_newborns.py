"""Supplementary Fig. "Mobile newborns and lineages" (Supplementary S13).

a: share of newborns that are mobile against learning iteration (main runs). b: share of lineages
with a mobile member within k generations of their newborn, with the share expected by chance.
c: the same at k = 8 against dimension for three thresholds (0.08, 0.16, 0.32). d: as b, for the
rolling-penalised runs. Intervals are Wilson 95 % on pooled counts.

Panel a: the length of a body is not stored at every learning iteration, so a newborn counts as
mobile at iteration t if its best distance so far is at least F sqrt(0.16 / Fr_L), F and Fr_L its
final distance and Froude number (column first_mobile_iteration of the organism tables; see
data/measures/README.md). Newborns whose learning curve was not stored count at the last iteration.

Inputs: data/measures/organisms/{main,rolling_penalised}/, data/measures/run_metrics.json (the
lineage blocks are recomputed here and asserted equal).
Outputs: outputs/supp_fig_mobile_newborns.{pdf,png}, outputs/supp_fig_mobile_newborns_values.json.
Run: python analysis/supp_fig_mobile_newborns.py   (a few seconds; no simulator)
"""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import measures as M
from analysis.common.measures import wilson
from analysis.common.paths import DIMENSIONS as DIMS, MAIN_SEEDS as SEEDS, MOBILE_FROUDE as THR, output_path
from analysis.common.paths import ROLLING_PENALISED_SEEDS as PEN_SEEDS

NAME = "supp_fig_mobile_newborns"
KS = (0, 1, 2, 4, 8, 16)
N_ITER = 400
LAST_GENERATION = 30


def panel_a():
    A = {}
    for d in DIMS:
        first, n_nocurve, nocurve_mobile = [], 0, 0
        for s in SEEDS:
            for r in M.organisms(d, s):
                if r["kind"] != "newborn":
                    continue
                mob = M.is_mobile(r)
                if r["first_mobile_iteration"] is None:   # no stored curve: final verdict only, at the last iteration
                    n_nocurve += 1
                    nocurve_mobile += mob
                    first.append(N_ITER - 1 if mob else -1)
                else:
                    assert (r["first_mobile_iteration"] >= 0) == mob
                    first.append(r["first_mobile_iteration"])
        first = np.array(first)
        n = len(first)
        end_mobile = int((first >= 0).sum())
        share = np.array([np.sum((first >= 0) & (first <= t)) for t in range(N_ITER)]) / n
        A[d] = dict(n=n, n_all=n, n_nocurve=n_nocurve, nocurve_mobile=nocurve_mobile, x_end=end_mobile, p_end=end_mobile / n,
                    wilson_end=wilson(end_mobile, n), share=share.tolist(),
                    median_first_iter_among_mobile=(float(np.median(first[first >= 0])) if end_mobile else None),
                    share_at={t: float(share[t - 1]) for t in (100, 200, 300, 400)})
        lin = M.run_metrics()["main_lineage"][str(d)]["0"]
        assert n == lin["n"] and end_mobile == lin["x"]
    return A


def lineage_table(threshold, campaign, seeds):
    """Share of lineages with a mobile member within k generations of their newborn, and the chance level."""
    T = {}
    for d in DIMS:
        T[d] = {}
        per = {s: {} for s in seeds}
        size = {k: [] for k in KS}
        own = []
        for s in seeds:
            rows = M.organisms_by_uid(d, s, campaign)
            members = {}
            for r in rows.values():
                members.setdefault(r["lineage"], []).append(r)
            for k in KS:
                o = []
                for root, mem in members.items():
                    f0 = rows.get(root)
                    if f0 is None or f0["parent"] is not None:
                        continue
                    if f0["generation_born"] + k > LAST_GENERATION:   # not followed for k generations
                        continue
                    o.append(int(any(M.is_mobile(r, threshold) for r in mem if r["generation_born"] <= f0["generation_born"] + k)))
                    size[k].append(sum(1 for r in mem if r["generation_born"] <= f0["generation_born"] + k))
                    if k == 0:
                        own.append(int(M.is_mobile(f0, threshold)))
                per[s][k] = o
        for k in KS:
            x = sum(sum(per[s][k]) for s in seeds)
            n = sum(len(per[s][k]) for s in seeds)
            lo, hi = wilson(x, n)
            T[d][k] = dict(x=x, n=n, p=x / n, lo=lo, hi=hi, per_seed={s: sum(per[s][k]) / len(per[s][k]) for s in seeds},
                           mean_members=float(np.mean(size[k])))
        p0 = float(np.mean(own))           # chance: each member mobile independently at the newborn rate
        T[d]["newborn_rate"] = p0
        if p0 == 0:
            p0 = wilson(0, len(own))[1]    # no mobile newborn: use the upper 95 % bound, not zero
        T[d]["chance_rate"] = p0
        for k in KS:
            T[d][k]["chance"] = float(np.mean(1 - (1 - p0) ** np.array(size[k])))
    return T


def check_against_frozen(T, block):
    frozen = M.run_metrics()[block]
    for d in DIMS:
        for k in KS:
            j = frozen[str(d)][str(k)]
            t = T[d][k]
            assert (t["x"], t["n"]) == (j["x"], j["n"]) and abs(t["lo"] - j["lo"]) < 1e-12 and abs(t["hi"] - j["hi"]) < 1e-12, (block, d, k)


def draw(A, T, TAR):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy

    from analysis.common.style import DIM_COLOURS as COL
    LB = {d: T[0.16][d] for d in DIMS}
    ink, grey = "#222222", "#8c8c8c"
    fs_t, fs_l, fs_k = 9.5, 9, 8.5
    plt.rcParams.update({"font.size": fs_k, "font.weight": "bold", "axes.labelweight": "bold", "axes.labelsize": fs_l,
                         "xtick.labelsize": fs_k, "ytick.labelsize": fs_k, "legend.fontsize": fs_k,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
                         "axes.edgecolor": ink, "xtick.color": ink, "ytick.color": ink, "text.color": ink, "axes.labelcolor": ink,
                         "mathtext.fontset": "custom", "mathtext.rm": "Latin Modern Roman:bold",
                         "mathtext.it": "Latin Modern Roman:bold:italic", "mathtext.bf": "Latin Modern Roman:bold",
                         "mathtext.default": "rm"})
    floor, top = 0.015, 100                        # per cent, log axis shared by all panels
    fig = plt.figure(figsize=(183 / 25.4, 50 / 25.4))
    mmw, mmh, side, x0, gaps, yb0 = 183.0, 50.0, 32.5, 13.0, (17.0, 9.0, 6.5), 11.0
    xs_ = [x0, x0 + side + gaps[0], x0 + 2 * side + gaps[0] + gaps[1], x0 + 3 * side + sum(gaps)]
    axs = [fig.add_axes([x / mmw, yb0 / mmh, side / mmw, side / mmh]) for x in xs_]

    def logy(ax, ylabel=None, brk=True):
        ax.set_yscale("log"); ax.set_ylim(floor, top)
        ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter()); ax.tick_params(which="minor", length=1.5, width=0.6)
        if ylabel:
            ax.set_ylabel(ylabel, labelpad=1)
        ax.set_box_aspect(1)
        if not brk:
            return
        yb = (np.log10(0.05) - np.log10(floor)) / (np.log10(top) - np.log10(floor)) * 0.55   # break mark: the floor row means zero
        for dy in (-0.016, 0.016):
            ax.plot([-0.03, 0.03], [yb + dy - 0.014, yb + dy + 0.014], transform=ax.transAxes, color=ink, lw=1.1,
                    clip_on=False, zorder=7)
        ax.plot([0, 0], [yb - 0.016, yb + 0.016], transform=ax.transAxes, color="white", lw=2.4, clip_on=False, zorder=6.5,
                solid_capstyle="butt")

    def floor_zero(ax, x, c, mfc=None, dx=0.0):     # a zero: triangle standing on the floor
        tr = offset_copy(ax.transData, fig=ax.figure, x=dx, y=3.4, units="points")
        ax.plot([x], [floor], "^", ms=4.8, color=c, mfc=mfc or c, mew=0.9 if mfc else 0, clip_on=False, zorder=6, transform=tr)

    def endlab(ax, d, y, f5=0.88):
        ax.text(21.5, y * {2: 1.0, 3: 1.0, 4: 1.12, 5: f5}[d], f"{d}D", color=COL[d], fontsize=fs_k, ha="left", va="center")

    def kaxis(ax):
        ax.set_xscale("symlog", linthresh=1, linscale=0.4); ax.set_xlim(-0.12, 30); ax.spines["bottom"].set_bounds(0, 16)
        ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("generations, $k$")
        bx = ax.transData.transform((0.5, 1))[0]     # break mark between k = 0 and 1: log spacing starts after 0
        bx = ax.transAxes.inverted().transform((bx, 0))[0]
        for dx in (-0.014, 0.014):
            ax.plot([bx + dx - 0.012, bx + dx + 0.012], [-0.035, 0.035], transform=ax.transAxes, color=ink, lw=1.1,
                    clip_on=False, zorder=7)
        ax.plot([bx - 0.014, bx + 0.014], [0, 0], transform=ax.transAxes, color="white", lw=2.2, clip_on=False, zorder=6.5,
                solid_capstyle="butt")

    def kcurve(ax, tab, d, ls="-", lw=1.5, ms=3.8, bars=True, mfc=None, shift=1.0, zdx=0.0):
        c = COL[d]
        x = np.array(KS, float) * shift
        p = np.array([100 * tab[k]["p"] for k in KS])
        lo = np.array([100 * tab[k]["lo"] for k in KS]); hi = np.array([100 * tab[k]["hi"] for k in KS]); m = p > 0
        ax.plot(x[m], p[m], color=c, lw=lw, ls=ls, zorder=3, solid_capstyle="round")
        ax.plot(x[m], p[m], "o", ms=ms, color=c, mfc=mfc or c, mew=0.9, zorder=4, ls="none")
        if bars:
            ax.vlines(x[m], np.maximum(lo[m], floor), hi[m], color=c, lw=0.7, zorder=2)
        for xi in x[~m]:
            floor_zero(ax, xi, c, mfc=mfc, dx=zdx)

    ax = axs[0]                                    # a: newborns mobile against learning iteration
    it = np.arange(1, N_ITER + 1)
    for d in DIMS:
        sh = 100 * np.array(A[d]["share"])
        if A[d]["x_end"] == 0:
            floor_zero(ax, N_ITER, COL[d])
            ax.text(N_ITER + 8, floor * 1.6, f"{d}D", color=COL[d], fontsize=fs_k, ha="left", va="center", clip_on=False)
            continue
        n = A[d]["n"]
        xs = np.round(np.array(A[d]["share"]) * n).astype(int)
        lo = np.array([100 * wilson(x_, n)[0] for x_ in xs]); hi = np.array([100 * wilson(x_, n)[1] for x_ in xs]); m = sh > 0
        mb = xs >= 2                               # band from the second mobile newborn
        ax.fill_between(it[mb], np.maximum(lo[mb], floor), hi[mb], color=COL[d], alpha=0.18, lw=0)
        ax.plot(it[m], sh[m], color=COL[d], lw=1.5)
        ax.text(N_ITER + 8, sh[-1], f"{d}D", color=COL[d], fontsize=fs_k, ha="left", va="center", clip_on=False)
    logy(ax, "mobile newborns (%)")
    ax.set_xlim(0, N_ITER + 52); ax.spines["bottom"].set_bounds(0, N_ITER); ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("training iteration")
    ax.set_title("Mobile newborns", fontsize=fs_t, fontweight="bold")

    ax = axs[1]                                    # b: mobile lineages
    for d in DIMS:
        kcurve(ax, LB[d], d)
        ax.plot(KS, [100 * T[0.16][d][k]["chance"] for k in KS], color=COL[d], lw=1.15, alpha=0.6, zorder=1)
        endlab(ax, d, 100 * LB[d][16]["p"], f5=0.74)
    logy(ax, "mobile lineages (%)"); kaxis(ax); ax.set_title("Mobile lineages", fontsize=fs_t, fontweight="bold")

    ax = axs[2]                                    # c: k = 8 against dimension at three thresholds
    styles = {0.08: (0, (3.2, 1.6)), 0.16: "-", 0.32: (0, (0.9, 1.4))}
    for t, ls in styles.items():
        tab = {d: T[t][d][8] for d in DIMS}
        ax.plot(DIMS, [100 * tab[d]["p"] for d in DIMS], color=grey, lw=1.2, ls=ls, zorder=2)
        for d in DIMS:
            ax.vlines(d, max(100 * tab[d]["lo"], floor), 100 * tab[d]["hi"], color=COL[d], lw=1.0, zorder=3)
            ax.plot([d], [100 * tab[d]["p"]], "o", ms=3.8, color=COL[d], mfc=COL[d] if t == 0.16 else "white", mew=1.0, zorder=4)
    logy(ax, brk=False); ax.set_yticklabels([]); ax.set_xlim(1.7, 5.3); ax.spines["bottom"].set_bounds(2, 5)
    ax.legend([Line2D([], [], color=grey, lw=1.2, ls=styles[t], marker="o", ms=3.8, mfc=ink if t == 0.16 else "white", mec=ink)
               for t in styles], [f"{t:.2f}" + (" (main)" if t == 0.16 else "") for t in styles], title="Fr$_L$ threshold",
              frameon=False, loc="lower left", handlelength=3.2, handletextpad=0.4, borderaxespad=0.1, title_fontsize=fs_k)
    ax.set_xticks(DIMS); ax.set_xticklabels([f"{d}D" for d in DIMS]); ax.set_xlabel("spatial dimension ($k$ = 8)")
    ax.set_title("Mobility threshold", fontsize=fs_t, fontweight="bold")

    ax = axs[3]                                    # d: rolling-penalised runs
    for d in DIMS:
        kcurve(ax, TAR[d], d)
        endlab(ax, d, 100 * TAR[d][16]["p"])
        ax.plot(KS, [100 * TAR[d][k]["chance"] for k in KS], color=COL[d], lw=1.15, alpha=0.6, zorder=1)
    logy(ax); ax.set_yticklabels([]); kaxis(ax); ax.set_title("Rolling penalised", fontsize=fs_t, fontweight="bold")

    for ax, L in zip(axs, "abcd"):
        ax.text({"a": -0.32, "b": -0.32, "c": -0.1, "d": -0.1}[L], 1.06, L, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom", ha="left")
    fig.savefig(output_path(NAME + ".pdf"))
    fig.savefig(output_path(NAME + ".png"), dpi=300, facecolor="white")


def main():
    A = panel_a()
    T = {t: lineage_table(t, "main", SEEDS) for t in (0.08, 0.16, 0.32)}
    TAR = lineage_table(THR, "rolling_penalised", PEN_SEEDS)
    check_against_frozen(T[0.16], "main_lineage")
    check_against_frozen(TAR, "rolling_penalised_lineage")
    draw(A, T, TAR)

    def entry(t, d, k, chance=True):
        e = dict(x=t[d][k]["x"], n=t[d][k]["n"], pct=100 * t[d][k]["p"], lo=100 * t[d][k]["lo"], hi=100 * t[d][k]["hi"])
        if chance:
            e.update(chance_pct=100 * t[d][k]["chance"], mean_members=t[d][k]["mean_members"])
        return e

    V = dict(interval="Wilson 95% on pooled counts (lineages or newborns)",
             panel_a=dict(criterion="mobile by iteration t if running-best distance >= F*sqrt(0.16/Fr_L), F and Fr_L the newborn's final values",
                          **{str(d): {k: v for k, v in A[d].items() if k != "share"} for d in DIMS}),
             panel_b={str(d): {str(k): dict(entry(T[0.16], d, k), per_seed_pct={str(s): 100 * v for s, v in T[0.16][d][k]["per_seed"].items()})
                               for k in KS} for d in DIMS},
             panel_c={str(t): {str(d): {str(k): entry(T[t], d, k, False) for k in KS} for d in DIMS} for t in (0.08, 0.32)},
             panel_d_newborn_rate={str(d): TAR[d]["newborn_rate"] for d in DIMS},
             chance_rate_used={"b": {str(d): T[0.16][d]["chance_rate"] for d in DIMS}, "d": {str(d): TAR[d]["chance_rate"] for d in DIMS}},
             panel_d={str(d): {str(k): entry(TAR, d, k) for k in KS} for d in DIMS})
    output_path(NAME + "_values.json").write_text(json.dumps(V, indent=1, default=float) + "\n")
    for d in DIMS:
        print("%dD: newborns mobile %d/%d; lineages mobile within 8 generations %d/%d (main), %d/%d (rolling penalised)"
              % (d, A[d]["x_end"], A[d]["n"], T[0.16][d][8]["x"], T[0.16][d][8]["n"], TAR[d][8]["x"], TAR[d][8]["n"]))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", output_path(NAME + ext))


if __name__ == "__main__":
    main()
