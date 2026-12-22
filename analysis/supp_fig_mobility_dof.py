"""Supplementary Fig. "Mobility against degrees of freedom" (Supplementary S13).

a: per dimension, the mean number of muscles of a newborn (degrees of freedom of its brain) against
the share of newborns that are mobile (Fr_L >= 0.16), mean and t-based 95 % interval over the five
main runs. b: every newborn binned by its own number of muscles (log bins, pooled within a
dimension), with Wilson 95 % intervals. Also computes the test of whether degrees of freedom alone
explain the mobile share (within-dimension terciles; logistic fits and a likelihood-ratio test).

Inputs: data/measures/organisms/main/ (newborn rows), data/measures/run_metrics.json (checked equal).
Outputs: outputs/supp_fig_mobility_dof.{pdf,png}, outputs/supp_fig_mobility_dof_values.json.
Run: python analysis/supp_fig_mobility_dof.py   (a few seconds; needs statsmodels; no simulator)
"""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import statsmodels.api as sm
from scipy import stats

from analysis.common import measures as M
from analysis.common.paths import DIMENSIONS as DIMS, MAIN_SEEDS as SEEDS, MOBILE_FROUDE as THR, output_path

NAME = "supp_fig_mobility_dof"


def tci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h


def compute():
    rows = []                                          # one row per newborn; no Froude number counts as not mobile
    for d in DIMS:
        for s in SEEDS:
            for r in M.organisms(d, s):
                if r["kind"] != "newborn":
                    continue
                fr = r["froude"] if r["froude"] is not None else 0.0
                rows.append((d, s, r["muscles"], int(fr >= THR)))
    A = np.array(rows)
    Dd, Ss, Mu, Yy = A[:, 0], A[:, 1], A[:, 2].astype(float), A[:, 3]
    lineage0 = M.run_metrics()["main_lineage"]
    V = {"threshold_FrL": THR, "degrees_of_freedom": "muscles per newborn = lattice edges of its stored body plan",
         "per_dimension": {}, "bins": {}}
    for d in DIMS:
        m = Dd == d
        x, n = int(Yy[m].sum()), int(m.sum())
        assert (x, n) == (lineage0[str(d)]["0"]["x"], lineage0[str(d)]["0"]["n"]) == (x, 1980), (d, x, n)
        sh = [Yy[m & (Ss == s)].mean() for s in SEEDS]
        assert np.allclose(sh, [lineage0[str(d)]["0"]["per_seed"][str(s)] for s in SEEDS], atol=1e-12)
        mus_run = [Mu[m & (Ss == s)].mean() for s in SEEDS]
        mean, lo, hi = tci(sh) if x else (0.0, 0.0, 0.0)
        wl, wh = M.wilson(x, n)
        terc = np.quantile(Mu[m], [1 / 3, 2 / 3])
        tt = []
        for a, b in ((-1, terc[0]), (terc[0], terc[1]), (terc[1], 1e9)):
            mm = m & (Mu > a) & (Mu <= b)
            tt.append(dict(muscles=[int(Mu[mm].min()), int(Mu[mm].max())], x=int(Yy[mm].sum()), n=int(mm.sum()),
                           share=float(Yy[mm].mean())))
        V["per_dimension"][str(d)] = dict(
            x=x, n=n, share_seed_mean=float(mean), t_lo=float(max(0, lo)), t_hi=float(hi), wilson=[wl, wh],
            dof_mean_of_run_means=float(np.mean(mus_run)), dof_median=float(np.median(Mu[m])),
            dof_range=[int(Mu[m].min()), int(Mu[m].max())],
            dof_p5_p95=[float(np.percentile(Mu[m], 5)), float(np.percentile(Mu[m], 95))], terciles=tt)

    # Do degrees of freedom alone explain the mobile share? Logistic fits on 2D-4D (5D has no mobile newborn).
    k = Dd < 5
    lx = np.log(Mu)
    f1 = sm.Logit(Yy[k], sm.add_constant(lx[k])).fit(disp=0)
    X2 = np.column_stack([sm.add_constant(lx[k]), Dd[k] == 3, Dd[k] == 4]).astype(float)
    f2 = sm.Logit(Yy[k], X2).fit(disp=0)
    LR = 2 * (f2.llf - f1.llf)
    pred = {str(d): float(f1.predict(sm.add_constant(lx[Dd == d], has_constant="add")).sum()) for d in DIMS}
    within = {}
    for d in (2, 3, 4):
        m = Dd == d
        g = sm.Logit(Yy[m], sm.add_constant(lx[m])).fit(disp=0)
        within[str(d)] = dict(slope_per_ln_muscles=float(g.params[1]), se=float(g.bse[1]), p=float(g.pvalues[1]))
    overlap = {}
    for a, b in ((3, 4), (4, 5)):
        lo_, hi_ = max(Mu[Dd == a].min(), Mu[Dd == b].min()), min(Mu[Dd == a].max(), Mu[Dd == b].max())
        overlap[f"{a}D_{b}D"] = dict(range=[int(lo_), int(hi_)], **{
            f"{d}D": [int(Yy[(Dd == d) & (Mu >= lo_) & (Mu <= hi_)].sum()), int(((Dd == d) & (Mu >= lo_) & (Mu <= hi_)).sum())]
            for d in (a, b)})
    V["dof_alone"] = dict(model="logit(mobile) ~ ln(muscles), newborns of 2D-4D", slope=float(f1.params[1]),
                          observed={str(d): int(Yy[Dd == d].sum()) for d in DIMS}, expected_from_dof_alone=pred,
                          plus_dimension_LR=float(LR), plus_dimension_p=float(stats.chi2.sf(LR, 2)),
                          plus_dimension_coefs=dict(ln_muscles=float(f2.params[1]), d3=float(f2.params[2]), d4=float(f2.params[3])),
                          within_dimension=within, overlap_of_dof_ranges=overlap)

    # Bins of panel b: log-spaced, 10 per decade, pooled within a dimension; only bins with >= 100 newborns.
    edges = 10 ** np.arange(2.0, 4.21, 0.1)
    for d in DIMS:
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            mm = (Dd == d) & (Mu >= a) & (Mu < b)
            n = int(mm.sum())
            if n < 100:
                continue
            x = int(Yy[mm].sum())
            wl, wh = M.wilson(x, n)
            out.append(dict(edges=[float(a), float(b)], x_plot=float(np.exp(np.log(Mu[mm]).mean())), x=x, n=n, share=x / n,
                            wilson=[wl, wh]))
        V["bins"][str(d)] = out
        V["per_dimension"][str(d)]["in_drawn_bins"] = int(sum(o["n"] for o in out))
    return V


def draw(V):
    import matplotlib.pyplot as plt
    from matplotlib.transforms import offset_copy

    from analysis.common.style import DIM_COLOURS as COL
    lw, fs, ink, linegrey, floor = 2.0, 9.5, "#222222", "#5f5f5f", 0.05
    plt.rcParams.update({"font.size": fs, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "axes.linewidth": lw, "xtick.major.width": lw, "ytick.major.width": lw, "xtick.major.size": 4,
                         "ytick.major.size": 4, "xtick.minor.size": 2, "xtick.minor.width": 1.0, "axes.labelsize": fs,
                         "axes.titlesize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "text.color": ink, "axes.labelcolor": ink, "mathtext.default": "bf", "mathtext.fontset": "cm"})
    ms, mew, elw, cap = 4.5, 1.0, 1.1, 1.4

    def floor_zero(ax, x, color, size=ms * 1.15):    # a zero drawn as a triangle standing on the floor of the log axis
        tr = offset_copy(ax.transData, fig=ax.figure, x=0, y=lw / 2 + size * 0.42, units="points")
        ax.plot(x, floor, "^", ms=size, color=color, mew=0, transform=tr, clip_on=False, zorder=6)

    def axis_break(ax, y=0.075):
        for dy in (-0.014, 0.014):
            ax.plot([-0.022, 0.022], [y + dy - 0.012, y + dy + 0.012], transform=ax.transAxes, color=ink, lw=1.1,
                    clip_on=False, zorder=7)
        ax.plot([0, 0], [y - 0.014, y + 0.014], transform=ax.transAxes, color="white", lw=lw * 1.6, clip_on=False,
                zorder=6.5, solid_capstyle="butt")

    def style_axes(ax, ylabel):
        ax.set_xscale("log"); ax.set_xlim(110, 16000)
        ax.set_xticks([100, 1000, 10000]); ax.set_xticklabels(["100", "1,000", "10,000"])
        ax.set_yscale("log"); ax.set_ylim(floor, 100)
        ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"] if ylabel else [])
        ax.yaxis.set_minor_formatter(plt.NullFormatter()); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.tick_params(axis="y", which="minor", length=0)
        if ylabel:
            ax.set_ylabel("mobile newborns (%)", labelpad=2)
        ax.set_xlabel("degrees of freedom", labelpad=2)
        ax.set_box_aspect(1)
        axis_break(ax)

    fig = plt.figure(figsize=(3.55, 2.05))
    axa = fig.add_axes([0.165, 0.20, 0.36, 0.62])
    axb = fig.add_axes([0.60, 0.20, 0.36, 0.62])
    P = V["per_dimension"]
    xs = [P[str(d)]["dof_mean_of_run_means"] for d in DIMS]
    axa.plot(xs[:3], [100 * P[str(d)]["share_seed_mean"] for d in DIMS[:3]], color=linegrey, lw=1.5, zorder=2)
    axa.plot(xs[2:], [100 * P["4"]["share_seed_mean"], floor * 1.25], color=linegrey, lw=1.2, ls=(0, (1, 1.8)), zorder=2)
    for d, x in zip(DIMS, xs):
        p = P[str(d)]
        if p["x"]:
            m, lo, hi = 100 * p["share_seed_mean"], 100 * p["t_lo"], 100 * p["t_hi"]
            axa.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=ms, color=COL[d], mec=COL[d], mew=mew, elinewidth=elw,
                         capsize=cap, capthick=elw, zorder=4)
        else:                                          # no mobile newborn: the Wilson upper bound above a floor triangle
            axa.plot([x, x], [floor * 1.25, 100 * p["wilson"][1]], color=COL[d], lw=elw, zorder=3)
            axa.plot([x - 0.04 * x, x + 0.04 * x], [100 * p["wilson"][1]] * 2, color=COL[d], lw=elw, zorder=3)
            floor_zero(axa, x, COL[d])
    axa.text(xs[3] * 1.22, floor * 1.45, "0 of 1,980", ha="left", va="bottom", fontsize=7.5, color=ink)
    axa.set_title("Per dimension", pad=6)
    style_axes(axa, True)
    for d in DIMS:
        B = V["bins"][str(d)]
        nz = [b for b in B if b["x"]]
        if len(nz) > 1:
            axb.plot([b["x_plot"] for b in nz], [100 * b["share"] for b in nz], color=COL[d], lw=1.0, zorder=2)
        for b in B:
            if b["x"]:
                m, lo, hi = 100 * b["share"], 100 * b["wilson"][0], 100 * b["wilson"][1]
                axb.errorbar(b["x_plot"], m, yerr=[[m - lo], [hi - m]], fmt="o", ms=ms * 0.8, color=COL[d], mec=COL[d], mew=mew,
                             elinewidth=0.8, capsize=0, zorder=4)
            else:
                axb.plot([b["x_plot"]] * 2, [floor * 1.25, 100 * b["wilson"][1]], color=COL[d], lw=0.8, zorder=3)
                floor_zero(axb, b["x_plot"], COL[d], size=ms * 0.95)
    for d, (tx, ty) in zip(DIMS, ((150, 17), (330, 3.4), (560, 0.22), (4100, 0.55))):
        axb.text(tx, ty, f"{d}D", color=COL[d], fontsize=fs, ha="left", va="center")
    axb.set_title("Within dimensions", pad=6)
    style_axes(axb, False)
    fig.text(0.005, 0.95, "a", fontsize=10.5, fontweight="bold", va="top")
    fig.text(0.535, 0.95, "b", fontsize=10.5, fontweight="bold", va="top")
    fig.savefig(output_path(NAME + ".pdf"))
    fig.savefig(output_path(NAME + ".png"), dpi=300)
    plt.close(fig)


def main():
    V = compute()
    output_path(NAME + "_values.json").write_text(json.dumps(V, indent=1) + "\n")
    draw(V)
    P, T = V["per_dimension"], V["dof_alone"]
    for d in DIMS:
        print(f"{d}D: {P[str(d)]['x']} of {P[str(d)]['n']} newborns mobile; mean muscles {P[str(d)]['dof_mean_of_run_means']:.0f}; "
              "terciles " + ", ".join(f"{t['x']}/{t['n']}" for t in P[str(d)]["terciles"]))
    print("expected mobile from degrees of freedom alone:", {d: round(v, 1) for d, v in T["expected_from_dof_alone"].items()},
          "observed:", T["observed"], "likelihood ratio p = %.2g" % T["plus_dimension_p"])
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", output_path(NAME + ext))


if __name__ == "__main__":
    main()
