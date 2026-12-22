"""Supplementary Fig. "Rolling and ralking" (Supplementary S13).

a, absolute net turns in 10 s in every coordinate plane for the 3D-5D champions of the main runs
(rigid-rotation fit; shaded, the plane of travel and gravity; dashed, the rolling criterion of 0.9
turns). b, forward speed of a 4D ralker (seed 7) over two turns, split at the ground contacts into
rolling and change of shape, with the ground contacts of eight body parts below. c, the same split
of the whole distance for three ralkers and three walkers.

Inputs:  data/measures/rolling/main/*__replay_A.json (3D-5D) and main/2D_seed42__replay_B.json, and
         data/figures/supp_fig_rolling_ralking/ralker_4D_seed7.npz, all written by
         analysis/build/rolling_measures.py from the dense CPU replays.
Outputs: outputs/supp_fig_rolling_ralking.{pdf,png} and outputs/supp_fig_rolling_ralking_values.json.
Run:     python analysis/supp_fig_rolling_ralking.py      (a few seconds; no simulator needed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import paths  # noqa: E402
from analysis.common.rolling import ROLL_THRESHOLD  # noqa: E402

NAME = "supp_fig_rolling_ralking"
MEASURES = paths.DATA / "measures" / "rolling" / "main"
SERIES = paths.FIGURE_DATA / NAME / "ralker_4D_seed7.npz"
INK, GREY = "#222222", "#9a9a9a"
FS_L, FS_K = 8, 7.5
LETTERS = "XYZWV"
SEEDS = paths.MAIN_SEEDS
PANEL_C = [("4D_seed7__replay_A", "4D ralker, seed 7"), ("4D_seed2026__replay_A", "4D ralker, seed 2026"),
           ("5D_seed42__replay_A", "5D ralker, seed 42"), ("4D_seed123__replay_A", "4D walker, seed 123"),
           ("3D_seed7__replay_A", "3D walker, seed 7"), ("2D_seed42__replay_B", "2D walker, seed 42")]


def measures(stem):
    p = MEASURES / f"{stem}.json"
    if not p.exists():
        raise SystemExit(f"missing {p}: run analysis/build/rolling_measures.py (needs the dense replays)")
    return json.loads(p.read_text())


def plane_turns(d, turns):
    """Turns per plane named by axis letters; the plane of travel and gravity is signed so that rolling forward is positive."""
    tg = "X" + LETTERS[d - 1]
    out = {}
    for key, v in turns.items():
        name = LETTERS[int(key[0])] + LETTERS[int(key[1])]
        out[name] = -v if name == tg else v
    return out


def planes_of(d):
    tg = "X" + LETTERS[d - 1]
    names = {LETTERS[i] + LETTERS[j] for i in range(d) for j in range(i + 1, d)}
    return sorted(names, key=lambda p: (p != tg, LETTERS.index(p[0]), LETTERS.index(p[1])))


def smooth(y, n):
    return np.convolve(y, np.ones(n) / n, mode="same")


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.common import style
    style.apply()
    plt.rcParams.update({"font.size": FS_K, "font.weight": "bold", "axes.labelweight": "bold", "axes.labelsize": FS_L,
                         "xtick.labelsize": FS_K, "ytick.labelsize": FS_K, "axes.titlesize": 8.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
                         "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 3, "ytick.major.size": 3,
                         "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                         "axes.labelcolor": INK})
    return plt, style.DIM_COLOURS


def main():
    plt, COL = setup_mpl()
    from matplotlib.gridspec import GridSpec
    values = {"threshold_turns": ROLL_THRESHOLD, "panel_a_abs_turns": {}, "rollers": [], "panel_b": {}, "panel_c": {}}
    W, H = 183 / 25.4, 4.9
    fig = plt.figure(figsize=(W, H))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.05], hspace=0.62, left=0.085, right=0.985, top=0.95, bottom=0.10)
    # a: net turns per plane
    ga = gs[0].subgridspec(1, 3, width_ratios=[len(planes_of(d)) + 0.6 for d in (3, 4, 5)], wspace=0.10)
    axa = []
    for c, d in enumerate((3, 4, 5)):
        ax = fig.add_subplot(ga[c], sharey=axa[0] if axa else None)
        axa.append(ax)
        P = planes_of(d)
        ax.axvspan(-0.5, 0.5, color=GREY, alpha=0.22, lw=0, zorder=0)
        ax.plot([-0.5, 0.5], [ROLL_THRESHOLD, ROLL_THRESHOLD], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for si, s in enumerate(SEEDS):
            m = measures(f"{d}D_seed{s}__replay_A")
            t = plane_turns(d, m["rigid_rotation"]["turns"])
            roller = abs(m["rigid_rotation"]["turns"][f"0{d - 1}"]) > ROLL_THRESHOLD
            if roller:
                values["rollers"].append(f"{d}D_seed{s}")
            values["panel_a_abs_turns"][f"{d}D_seed{s}"] = {p: round(abs(t[p]), 3) for p in P}
            x = np.arange(len(P)) + (si - 2) * 0.12
            ax.plot(x, [abs(t[p]) for p in P], "o", ms=3.6 if roller else 3.3, mew=0 if roller else 0.9, color=COL[d],
                    mfc=COL[d] if roller else "white", zorder=3)
        ax.set_xticks(range(len(P)))
        ax.set_xticklabels(P)
        ax.set_xlim(-0.6, len(P) - 0.4)
        ax.set_ylim(-0.7, 13.5)
        ax.text(0.97, 0.96, f"{d}D", transform=ax.transAxes, fontsize=FS_L, color=COL[d], ha="right", va="top")
        if c:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("plane", labelpad=2)
    axa[0].text(0.55, ROLL_THRESHOLD, "0.9", fontsize=FS_K, ha="left", va="center")
    axa[0].set_ylabel("absolute net turns")
    axa[0].set_yticks([0, 5, 10])
    hr = axa[1].plot([], [], "o", ms=3.6, mew=0, color=INK)[0]
    hw = axa[1].plot([], [], "o", ms=3.3, mew=0.9, mfc="white", color=INK)[0]
    axa[1].legend([hr, hw], ["roller", "walker"], frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                  fontsize=FS_K, handletextpad=0.2, borderaxespad=0.1)
    # b: two turns of the 4D ralker
    if not SERIES.exists():
        raise SystemExit(f"missing {SERIES}: run analysis/build/rolling_measures.py")
    z = np.load(SERIES, allow_pickle=False)
    D, dt = 4, float(z["dt"])
    gb = gs[1].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.42)
    gbb = gb[0].subgridspec(2, 1, height_ratios=[1.5, 1.0], hspace=0.12)
    axs = fig.add_subplot(gbb[0])
    axf = fig.add_subplot(gbb[1], sharex=axs)
    ang = np.degrees(z["roll_angle"])
    i0 = int(4.0 / dt)                                   # from 4 s, for two full turns
    i1 = int(np.searchsorted(ang, ang[i0] + 720.0))
    sl = slice(i0, i1)
    xa = ang[sl] - ang[i0]
    n5 = max(1, int(round(0.08 / dt)))
    rr = smooth(np.nan_to_num(z["roll_travel_gravity"]), n5)[sl]
    dd = smooth(np.nan_to_num(z["shape_change"]), n5)[sl]
    vv = smooth(z["forward_speed"], n5)[sl]
    axs.fill_between(xa, 0, rr, color=COL[D], lw=0, label="rolling")
    axs.fill_between(xa, rr, rr + dd, color=COL[D], alpha=0.35, lw=0, label="shape change")
    axs.fill_between(xa, rr + dd, vv, where=vv > rr + dd, color="white", edgecolor=GREY, hatch="////", lw=0,
                     label="air, sliding")
    axs.plot(xa, vv, color=INK, lw=1.0, label="body")
    axs.set_ylabel("forward speed\n(m/s)")
    axs.set_ylim(0, max(vv.max(), (rr + dd).max()) * 1.08)
    plt.setp(axs.get_xticklabels(), visible=False)
    axs.legend(frameon=False, fontsize=FS_K, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.25), handlelength=1.0,
               columnspacing=0.6, handletextpad=0.3)
    ras = z["feet_down"][:, sl]
    for gi in range(ras.shape[0]):
        on = ras[gi]
        d_ = np.diff(np.r_[0, on.astype(int), 0])
        s0s, e0s = np.where(d_ == 1)[0], np.where(d_ == -1)[0]
        axf.broken_barh([(xa[s0], xa[min(e0, len(xa) - 1)] - xa[s0]) for s0, e0 in zip(s0s, e0s)], (gi + 0.1, 0.8),
                        color=INK, lw=0)
    axf.set_ylim(0, ras.shape[0])
    axf.set_yticks([0.5, ras.shape[0] - 0.5])
    axf.set_yticklabels(["1", str(ras.shape[0])])
    axf.set_ylabel("foot")
    axf.set_xlabel("roll angle of a 4D ralker (degrees)")
    axf.set_xlim(0, 720)
    axf.set_xticks([0, 180, 360, 540, 720])
    values["panel_b"] = {"start_s": i0 * dt, "end_s": i1 * dt, "mean_speed": float(vv.mean()),
                         "mean_rolling": float(rr.mean()), "mean_shape_change": float(dd.mean())}
    # c: split of the whole distance
    axc = fig.add_subplot(gb[1])
    for i, (stem, label) in enumerate(PANEL_C):
        m = measures(stem)
        sh = m["contact_split"]["split_share"]
        colr = COL[m["dimension"]]
        rl = max(sh["roll"], 0)
        df = sh["deformation"]
        rest = max(0.0, 1 - rl - df)
        values["panel_c"][stem] = {"rolling": sh["roll"], "shape_change": df, "rest": rest}
        axc.barh(i, rl, color=colr, lw=0, height=0.7)
        axc.barh(i, df, left=rl, color=colr, alpha=0.35, lw=0, height=0.7)
        axc.barh(i, rest, left=rl + df, color="white", edgecolor=GREY, hatch="////", lw=0.6, height=0.7)
    axc.set_yticks(range(len(PANEL_C)))
    axc.set_yticklabels([x[1] for x in PANEL_C])
    axc.invert_yaxis()
    axc.set_xlim(0, 1.0)
    axc.set_xticks([0, 0.5, 1])
    axc.set_xlabel("share of distance", labelpad=1)
    pos = axc.get_position()                 # room for the longer row labels of c
    axc.set_position([pos.x0 + 0.050, pos.y0, pos.width - 0.050, pos.height])
    for x, y, s in ((0.005, 0.965, "a"), (0.005, 0.47, "b"), (0.66, 0.47, "c")):
        fig.text(x, y, s, fontsize=10, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(paths.output_path(f"{NAME}.{ext}"), dpi=300 if ext == "png" else None)
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(values, indent=1))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", paths.output_path(f"{NAME}{ext}"))
    print("rollers:", values["rollers"])


if __name__ == "__main__":
    main()
