"""Supplementary Fig. "Length, speed and Froude number" (Supplementary S13).

Per dimension, the champions of the five main runs: body length L, speed v, relative speed v/L and
Froude number Fr_L = v^2/(gL), each run as a point and the mean with a t-based 95 % interval
(panels a-d); and the calibration of the mobile threshold (panel e): Fr_L of every organism of the
rolling-penalised runs with fitness 18-22 m, whose pooled median rounds to 0.16.

Inputs: data/measures/run_metrics.json, data/measures/organisms/rolling_penalised/.
Outputs: outputs/supp_fig_length_speed_froude.{pdf,png}, outputs/supp_fig_length_speed_froude_values.json.
Run: python analysis/supp_fig_length_speed_froude.py   (a few seconds; no simulator needed)
"""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats

from analysis.common import measures as M
from analysis.common.paths import DIMENSIONS as DIMS, GRAVITY as G, MAIN_SEEDS as SEEDS, MOBILE_FROUDE as THR, output_path
from analysis.common.paths import ROLLING_PENALISED_SEEDS as PEN_SEEDS

NAME = "supp_fig_length_speed_froude"
KEYS = ("L_dir", "speed", "body_lengths_per_s", "Fr_L")


def ci(v):
    """Mean and t-based 95 % interval of the mean."""
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def compute():
    X = {k: {d: np.array([M.champion(d, s)[k] for s in SEEDS], float) for d in DIMS} for k in KEYS}
    per_dim = M.run_metrics()["main_per_dimension"]
    for d in DIMS:                                    # the definitions hold on the stored values
        assert np.allclose(X["Fr_L"][d], X["speed"][d] ** 2 / (G * X["L_dir"][d]), rtol=1e-6)
        assert np.allclose(X["body_lengths_per_s"][d], X["speed"][d] / X["L_dir"][d], rtol=1e-6)
        for k in KEYS:
            assert abs(X[k][d].mean() - per_dim[str(d)][k]) < 1e-9

    # Calibration of the threshold: organisms with fitness 18-22 m in the rolling-penalised runs.
    cal = {}
    for d in DIMS:
        v = [r["froude"] for s in PEN_SEEDS for r in M.organisms(d, s, "rolling_penalised")
             if r["froude"] is not None and r["fitness"] is not None and 18 <= r["fitness"] <= 22]
        cal[d] = np.array(v, float)
    pooled = np.concatenate([cal[d] for d in DIMS])
    pooled_median = float(np.median(pooled))
    assert round(pooled_median, 2) == THR, pooled_median

    V = dict(interval="mean of 5 runs, t-based 95% interval", g=G, champions={}, per_dim={}, change={})
    for k in KEYS:
        V["champions"][k] = {f"{d}D": {str(s): float(x) for s, x in zip(SEEDS, X[k][d])} for d in DIMS}
        V["per_dim"][k] = {f"{d}D": dict(zip(("mean", "lo95", "hi95"), ci(X[k][d]))) for d in DIMS}
    mean = {k: {d: X[k][d].mean() for d in DIMS} for k in KEYS}
    for a, b in ((2, 3), (3, 4), (4, 5), (2, 4), (2, 5)):
        V["change"][f"{a}D_to_{b}D_pct"] = {k: float(100 * (mean[k][b] / mean[k][a] - 1)) for k in KEYS}
    V["change"]["L_ratio_2D_over_5D"] = float(mean["L_dir"][2] / mean["L_dir"][5])
    V["change"]["speed_ratio_2D_over_5D"] = float(mean["speed"][2] / mean["speed"][5])
    V["threshold"] = dict(
        definition="pooled median Fr_L of all organisms with fitness 18-22 m in the rolling-penalised runs, all generations",
        pooled_median=pooled_median, pooled_n=int(len(pooled)),
        per_dim={f"{d}D": dict(n=int(len(cal[d])), median=float(np.median(cal[d])), q25=float(np.percentile(cal[d], 25)),
                               q75=float(np.percentile(cal[d], 75)), min=float(cal[d].min()), max=float(cal[d].max()))
                 for d in DIMS},
        n_below_axis_floor_drawn_at_floor_0p03={f"{d}D": int((cal[d] < 0.03).sum()) for d in DIMS},
        threshold_used=THR, champions_min_FrL=float(min(X["Fr_L"][d].min() for d in DIMS)))
    v_bar = float(np.mean([X["speed"][d].mean() for d in DIMS]))    # mean speed over the four dimensions
    eq = {d: v_bar / X["L_dir"][d].mean() for d in DIMS}              # relative speed each dimension would have at that speed
    V["equal_speed_ticks_c"] = dict(definition="mean of the four per-dimension mean speeds / that dimension's mean length",
                                    v_bar=v_bar, values={f"{d}D": float(eq[d]) for d in DIMS})
    return X, cal, eq, V


def draw(X, cal, eq):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter

    from analysis.common.style import DIM_COLOURS as COL
    ink = "#222222"
    fs_t, fs_l, fs_k = 8.5, 8.5, 8
    plt.rcParams.update({"font.size": fs_k, "font.weight": "bold", "axes.labelweight": "bold", "axes.labelsize": fs_l,
                         "xtick.labelsize": fs_k, "ytick.labelsize": fs_k, "legend.fontsize": fs_k,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
                         "xtick.major.size": 3.5, "ytick.major.size": 3.5, "ytick.minor.size": 2,
                         "axes.edgecolor": ink, "xtick.color": ink, "ytick.color": ink, "text.color": ink, "axes.labelcolor": ink,
                         "mathtext.fontset": "custom", "mathtext.rm": "Latin Modern Roman:bold",
                         "mathtext.it": "Latin Modern Roman:bold:italic", "mathtext.bf": "Latin Modern Roman:bold",
                         "mathtext.default": "rm"})
    mm = 1 / 25.4
    fig = plt.figure(figsize=(183 * mm, 36 * mm))
    gs = fig.add_gridspec(1, 5, left=0.062, right=0.962, top=0.84, bottom=0.135, wspace=0.62)
    pts_dx, mean_dx = -0.15, 0.2
    jitter = np.array([-0.12, -0.06, 0.0, 0.06, 0.12])   # fixed, in seed order 42, 7, 123, 2026, 2718

    def champ_panel(ax, k):
        for d in DIMS:
            ax.plot(d + pts_dx + jitter, X[k][d], "o", ms=3.0, color=COL[d], mec="none", alpha=0.85, zorder=3, ls="none")
            m, lo, hi = ci(X[k][d])
            ax.errorbar(d + mean_dx, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=4.6, color=COL[d], mfc=COL[d], mec=COL[d],
                        elinewidth=1.0, capsize=2.6, capthick=1.0, zorder=4)
        ax.set_xticks(DIMS, [f"{d}D" for d in DIMS])
        ax.set_xlim(1.55, 5.55)

    titles = ("Length", "Speed", "Relative speed", "Froude number", "Mobile threshold")
    ylabels = ("length L (m)", "speed v (m / s)", "body lengths / s", r"Fr$_L$ = v²/(g·L)", r"Fr$_L$")
    ylims = ((0, 10), (0, 10), (0, 4), None, None)
    axs = []
    for i, k in enumerate(KEYS):
        ax = fig.add_subplot(gs[0, i])
        axs.append(ax)
        champ_panel(ax, k)
        if ylims[i]:
            ax.set_ylim(*ylims[i])
            ax.set_yticks(np.arange(0, ylims[i][1] + 0.01, 2 if ylims[i][1] > 5 else 1))
    for d in DIMS:                                    # c: the relative speed each dimension would have at the mean speed
        axs[2].plot([d + mean_dx + 0.12, d + mean_dx + 0.3], [eq[d]] * 2, color=ink, lw=1.2, zorder=5, solid_capstyle="butt")
    axs[2].legend([Line2D([], [], color=ink, lw=1.2)], ["equal speed"], loc="lower right",
                  frameon=False, handlelength=0.9, handletextpad=0.3, borderaxespad=0.0, borderpad=0.2)
    fr_lim = (0.03, 3.6)
    axs[3].set_yscale("log")
    axs[3].set_ylim(*fr_lim)

    ax = fig.add_subplot(gs[0, 4], sharey=axs[3])     # e: calibration of the threshold
    axs.append(ax)
    rng = np.random.default_rng(0)
    for d in DIMS:
        v = cal[d]
        xj = d + rng.uniform(-0.28, 0.28, len(v))
        ok = v >= fr_lim[0]
        ax.scatter(xj[ok], v[ok], s=2.2, color=COL[d], alpha=0.6, lw=0, zorder=2)
        n_low = int((~ok).sum())                      # below the axis: drawn as triangles on the floor
        if n_low:
            ax.plot(d + np.linspace(-0.25, 0.25, n_low) if n_low > 1 else [d], np.full(n_low, fr_lim[0] * 1.2), "v",
                    ms=3.2, color=COL[d], mew=0, zorder=2, clip_on=False)
        md = float(np.median(v))
        ax.plot([d - 0.3, d + 0.3], [md, md], color=ink, lw=1.5, zorder=3, solid_capstyle="butt")
    ax.set_xticks(DIMS, [f"{d}D" for d in DIMS])
    ax.set_xlim(1.45, 5.55)
    for d in DIMS:
        ax.text(d, 2.3, f"{len(cal[d])}", ha="center", va="center", fontsize=7)
    for a in (axs[3], axs[4]):
        a.axhline(THR, color=ink, lw=1.0, ls=(0, (4, 2)), zorder=1)
    axs[4].text(5.65, THR, "0.16", ha="left", va="center", fontsize=fs_k, clip_on=False)
    for i, ax in enumerate(axs):
        ax.set_title(titles[i], fontsize=fs_t, fontweight="bold", loc="center", pad=4, x=0.47 if i == 2 else 0.5)
        if i < 4:
            ax.set_ylabel(ylabels[i], labelpad=2 if i != 3 else 3.5)
        ax.text(-0.5 if i < 4 else -0.24, 1.035, "abcde"[i], transform=ax.transAxes, fontsize=10, fontweight="bold",
                va="bottom", ha="left")
    for a in (axs[3], axs[4]):
        a.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3]))
        a.yaxis.set_minor_formatter(NullFormatter())
        a.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"])
    axs[4].tick_params(labelleft=False)
    fig.savefig(output_path(NAME + ".pdf"))
    fig.savefig(output_path(NAME + ".png"), dpi=300, facecolor="white")


def main():
    X, cal, eq, V = compute()
    draw(X, cal, eq)
    output_path(NAME + "_values.json").write_text(json.dumps(V, indent=1) + "\n")
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", output_path(NAME + ext))
    print("pooled median Fr_L at fitness 18-22 m: %.4f (n = %d)" % (V["threshold"]["pooled_median"], V["threshold"]["pooled_n"]))


if __name__ == "__main__":
    main()
