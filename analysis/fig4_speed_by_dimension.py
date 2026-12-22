"""Fig. 4 of the paper: relative speed, Froude number and mobile newborns against dimension.

a: relative speed of the champions (body lengths per second); b: their Froude number Fr_L = v^2/(gL).
Filled circles and solid line: main runs (rolling allowed, five runs per dimension); open circles and
dashed line: rolling-penalised runs (three per dimension). Mean of the runs with a t-based 95 %
interval. c: share of newborns that are mobile (Fr_L >= 0.16), mean and t-based 95 % interval of the
five per-run shares (5D: 0 of 1,980, drawn as a triangle on the floor of the log axis), with the mean
number of muscles of a newborn (degrees of freedom) on a light-grey right axis.

Text labels ("mobile at birth", the "0 of 1,980" note, the rolling key) are placed by a search for
the first free spot, as in the paper's figure.

Inputs: data/measures/run_metrics.json, data/measures/organisms/main/.
Outputs: outputs/fig4_speed_by_dimension.{pdf,png}, outputs/fig4_speed_by_dimension_values.json.
Run: python analysis/fig4_speed_by_dimension.py   (about 10 s; no simulator)
"""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats

from analysis.common import measures as M
from analysis.common.paths import DIMENSIONS as DIMS, MAIN_SEEDS as SEEDS, MOBILE_FROUDE, output_path
from analysis.common.paths import ROLLING_PENALISED_SEEDS as PEN_SEEDS

NAME = "fig4_speed_by_dimension"
KEYS = ("blps", "Fr_L")
SRC = {"blps": "body_lengths_per_s", "Fr_L": "Fr_L"}


def ci(v):
    """Mean and t-based 95 % interval of the mean."""
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h


# ---------------------------------------------------------------- data
MAIN = {(k, d): np.array([M.champion(d, s)[SRC[k]] for s in SEEDS], float) for k in KEYS for d in DIMS}
PEN = {(k, d): np.array([M.champion(d, s, "rolling_penalised")[SRC[k]] for s in PEN_SEEDS], float) for k in KEYS for d in DIMS}

MOB = {}            # mobile newborns per dimension: pooled count and the five per-run shares
DOF = {}            # muscles per newborn: mean over runs of the run means
for d in DIMS:
    seed_x, seed_n, run_muscles = [], [], []
    for s in SEEDS:
        newborns = [r for r in M.organisms(d, s) if r["kind"] == "newborn"]
        seed_x.append(sum(M.is_mobile(r, MOBILE_FROUDE) for r in newborns))
        seed_n.append(len(newborns))
        run_muscles.append(float(np.mean([r["muscles"] for r in newborns])))
    shares = [x / n for x, n in zip(seed_x, seed_n)]
    x, n = sum(seed_x), sum(seed_n)
    entry = dict(x=x, n=n, seeds=shares, seed_x=seed_x, seed_n=seed_n, mean=float(np.mean(shares)), w_hi=M.wilson(x, n)[1])
    if x:
        m, lo, hi = ci(shares)
        entry.update(mean=float(m), t_lo=float(max(0, lo)), t_hi=float(hi))
    lineage0 = M.run_metrics()["main_lineage"][str(d)]["0"]
    assert (x, n) == (lineage0["x"], lineage0["n"])
    MOB[d] = entry
    DOF[d] = float(np.mean(run_muscles))
N5S = f"{MOB[5]['n']:,}"

# ---------------------------------------------------------------- style
LW = 2.0
GREY, LINEGREY, INK = "#8c8c8c", "#5f5f5f", "#222222"
LG_LINE, LG_TEXT = "#c4c4c4", "#a6a6a6"            # the degrees-of-freedom layer: lighter than every other grey
DDASH = (0, (5, 1.6, 1.2, 1.6))
FLOOR = 0.05                                        # bottom of the log axis of panel c; a zero stands on it
_f = 0.60
ST = dict(msa=7.5 * _f, msp=6.5 * _f, mew=1.6 * _f, elwa=1.8 * _f, elwp=1.0 * _f, capa=1.4, capp=1.0, ox=0.11, palpha=0.75)
TITLE = {"blps": "Relative speed", "Fr_L": "Froude number"}
YLAB = {"blps": "speed (body lengths / s)", "Fr_L": "Fr = v²/(g·L)"}
YTOP = {k: 1.32 * max(max(ci(MAIN[k, d])[2], ci(PEN[k, d])[2]) for d in DIMS) for k in KEYS}


def rc(plt, fs=9.5):
    from analysis.common import style
    style.apply()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 6,
                         "font.size": fs, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                         "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 4,
                         "ytick.major.size": 4, "axes.labelsize": fs, "axes.titlesize": fs, "xtick.labelsize": fs,
                         "ytick.labelsize": fs,
                         "mathtext.fontset": "custom", "mathtext.rm": "Latin Modern Roman:bold",
                         "mathtext.bf": "Latin Modern Roman:bold", "mathtext.it": "Latin Modern Roman:bold", "mathtext.default": "bf"})


# ---------------------------------------------------------------- placement of text on free space
def data_points(ax):
    """Display coordinates of every data mark of an axes (and of its twin): markers, points along lines, collections."""
    from matplotlib.collections import LineCollection
    pts = [data_points(t) for t in getattr(ax, "_twins", [])]
    for ln in ax.lines:
        tr = ln.get_transform()
        xy = np.column_stack(ln.get_data()).astype(float)
        if len(xy) == 0:
            continue
        if ln.get_linestyle() not in ("None", "", " ") and len(xy) > 1:
            if ax.get_yscale() == "log" and tr == ax.transData:      # sample along the line as drawn (straight in log y)
                ly = np.log10(xy[:, 1])
                xy = np.vstack([np.column_stack([np.linspace(xy[i, 0], xy[i + 1, 0], 25), 10 ** np.linspace(ly[i], ly[i + 1], 25)])
                                for i in range(len(xy) - 1)])
            else:
                xy = np.vstack([np.linspace(xy[i], xy[i + 1], 25) for i in range(len(xy) - 1)])
        pts.append(tr.transform(xy))
    for c in ax.collections:
        if isinstance(c, LineCollection):
            for seg in c.get_segments():
                seg = np.asarray(seg, float)
                if len(seg) > 1:
                    if ax.get_yscale() == "log":
                        P = tr.transform(seg)
                        pts.append(np.vstack([np.linspace(P[i], P[i + 1], 25) for i in range(len(P) - 1)]))
                    else:
                        pts.append(tr.transform(np.vstack([np.linspace(seg[i], seg[i + 1], 25) for i in range(len(seg) - 1)])))
        else:
            off = c.get_offsets()
            if len(off):
                pts.append(tr.transform(np.asarray(off, float)))
    pts = [q for q in pts if len(q)]
    return np.vstack(pts) if pts else np.zeros((0, 2))


def covers(bb, pts, r):
    return bool(len(pts)) and bool(np.any((pts[:, 0] > bb.x0 - r) & (pts[:, 0] < bb.x1 + r) & (pts[:, 1] > bb.y0 - r) & (pts[:, 1] < bb.y1 + r)))


def polydist(c, ax, pts):
    P = ax.transData.transform(np.asarray(pts, float))
    best = np.inf
    for p0, p1 in zip(P[:-1], P[1:]):
        dv = p1 - p0
        t = np.clip(np.dot(c - p0, dv) / max(np.dot(dv, dv), 1e-12), 0, 1)
        best = min(best, np.hypot(*(c - p0 - t * dv)))
    return best


def place_label(ax, txt, own_disp, other_disp, color, fs=8):
    """Direct label: on a 40 x 40 grid, the free spot nearest the series' own line (and nearer to it than to the other)."""
    fig = ax.figure
    fig.canvas.draw()
    R = fig.canvas.get_renderer()
    pts = data_points(ax)
    boxes = [t.get_window_extent(R) for t in ax.texts]
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); best = None
    if ax.get_yscale() == "log":
        ys = 10 ** np.linspace(np.log10(y0) + 0.03 * np.log10(y1 / y0), np.log10(y1) - 0.03 * np.log10(y1 / y0), 40)
    else:
        ys = np.linspace(y0 + 0.03 * (y1 - y0), y1 - 0.03 * (y1 - y0), 40)
    inv = ax.transData.inverted()
    own = inv.transform(np.asarray(own_disp)); oth = inv.transform(np.asarray(other_disp))
    for gx in np.linspace(x0 + 0.05, x1 - 0.05, 40):
        for gy in ys:
            t = ax.text(gx, gy, txt, fontsize=fs, fontweight="bold", color=color, ha="center", va="center", linespacing=1.0)
            b = t.get_window_extent(R).padded(2)
            t.remove()
            ab = ax.get_window_extent(R)
            if b.x0 < ab.x0 + 2 or b.x1 > ab.x1 - 2 or b.y0 < ab.y0 + 2 or b.y1 > ab.y1 - 2:
                continue
            if covers(b, pts, 3.5 * fig.dpi / 72) or any(b.overlaps(o) for o in boxes):
                continue
            c = ax.transData.transform((gx, gy))
            dn, do = polydist(c, ax, own), polydist(c, ax, oth)
            score = dn + (40 if do < dn else 0)
            if best is None or score < best[0]:
                best = (score, gx, gy)
    if best is None:
        return None
    return ax.text(best[1], best[2], txt, fontsize=fs, fontweight="bold", color=color, ha="center", va="center", linespacing=1.0)


def place_note(ax, txt, xy, fs=7.5):
    """Small note beside a marker: the first offset that covers no data, no text and stays inside the axes."""
    fig = ax.figure
    fig.canvas.draw()
    R = fig.canvas.get_renderer()
    pts = data_points(ax)
    r = 3.6 * fig.dpi / 72
    ab = ax.get_window_extent(R)
    others = [t.get_window_extent(R) for t in ax.texts]
    for dx, dy, ha, va in [(0, 6, "center", "bottom"), (-6, 0, "right", "center"), (-5, 5, "right", "bottom"), (0, 10, "center", "bottom"),
                           (-9, 0, "right", "center"), (-8, 8, "right", "bottom"), (0, -7, "center", "top"), (-6, -5, "right", "top"),
                           (-4, 9, "right", "bottom"), (-3, 13, "right", "bottom"), (0, 14, "center", "bottom"),
                           (-12, 3, "right", "bottom"), (-15, 3, "right", "bottom"), (-18, 3, "right", "bottom")]:
        t = ax.annotate(txt, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fs, fontweight="bold",
                        color=INK, linespacing=1.0)
        b = t.get_window_extent(R)
        if (b.x0 > ab.x0 + 2 and b.x1 < ab.x1 - 2 and b.y0 > ab.y0 + 2 and b.y1 < ab.y1 - 2 and not covers(b, pts, r)
                and not any(b.overlaps(o) for o in others)):
            return t
        t.remove()
    raise AssertionError(("no place for note", txt))


def rolling_key(fig, ax):
    """Small frameless key (solid, filled = rolling allowed; dashed, open = rolling penalised) in the first free corner."""
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=LINEGREY, lw=1.5, marker="o", ms=ST["msa"], mfc=LINEGREY, mec=LINEGREY, mew=ST["mew"]),
          Line2D([], [], color=LINEGREY, lw=1.3, ls=(0, (4, 2.2)), marker="o", ms=ST["msp"], mfc="white", mec=LINEGREY, mew=ST["mew"])]
    R = fig.canvas.get_renderer()
    for loc in ("upper left", "lower right", "upper right", "lower left"):
        lg = ax.legend(hs, ["rolling allowed", "rolling penalised"], loc=loc, frameon=False, fontsize=7.5, handlelength=2.2,
                       handletextpad=0.4, borderaxespad=0.1, borderpad=0.15, labelspacing=0.15, labelcolor=LINEGREY)
        fig.canvas.draw()
        bb = lg.get_window_extent(R)
        if not covers(bb, data_points(ax), 2.0 * fig.dpi / 72) and not any(bb.overlaps(t.get_window_extent(R)) for t in ax.texts):
            return loc
        lg.remove()
    raise AssertionError("no free corner for the rolling key")


# ---------------------------------------------------------------- panels
def dimaxis(ax):
    ax.set_xticks(DIMS)
    ax.set_xticklabels([f"{d}D" for d in DIMS])
    ax.set_xlim(1.55, 5.45)


def overlay_panel(ax, k):
    from analysis.common.style import DIM_COLOURS as COL
    a = {d: ci(MAIN[k, d]) for d in DIMS}
    p = {d: ci(PEN[k, d]) for d in DIMS}
    ox = ST["ox"]
    ax.plot([d - ox for d in DIMS], [a[d][0] for d in DIMS], color=LINEGREY, lw=1.5, zorder=2)
    ax.plot([d + ox for d in DIMS], [p[d][0] for d in DIMS], color=LINEGREY, lw=1.3, ls=(0, (4, 2.2)), zorder=1)
    for d in DIMS:
        m, lo, hi = a[d]
        ax.errorbar(d - ox, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=ST["msa"], color=COL[d], mfc=COL[d], mec=COL[d], mew=ST["mew"],
                    ecolor=COL[d], elinewidth=ST["elwa"], capsize=ST["capa"], capthick=ST["elwa"], zorder=4)
        m, lo, hi = p[d]
        ax.plot(d + ox, m, "o", ms=ST["msp"], mfc="white", mec=COL[d], mew=ST["mew"], zorder=3.5)
        ax.errorbar(d + ox, m, yerr=[[m - lo], [hi - m]], fmt="none", color=COL[d], elinewidth=ST["elwp"], capsize=ST["capp"],
                    capthick=ST["elwp"], alpha=ST["palpha"], zorder=3)
    dimaxis(ax)
    ax.set_ylabel(YLAB[k], labelpad=2)
    ax.set_xlabel("spatial dimension", labelpad=2)
    ax.set_title(TITLE[k], loc="center", pad=8, va="bottom", linespacing=1.05)
    ax.set_ylim(0, YTOP[k])
    ax.set_box_aspect(1)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def floor_zero(ax, x, color):
    """A zero on the log axis: a filled triangle standing on the floor."""
    from matplotlib.transforms import offset_copy
    ms = ST["msa"] * 1.15
    tr = offset_copy(ax.transData, fig=ax.figure, x=0, y=LW / 2 + ms * 0.42, units="points")
    ax.plot(x, FLOOR, "^", ms=ms, color=color, mew=0, transform=tr, clip_on=False, zorder=6)


def axis_break(ax, y=0.075):
    """Break mark on the left spine just above the floor: the floor stands for zero, not 0.05 %."""
    for dy in (-0.014, 0.014):
        ax.plot([-0.022, 0.022], [y + dy - 0.012, y + dy + 0.012], transform=ax.transAxes, color=INK, lw=1.1, clip_on=False, zorder=7)
    ax.plot([0, 0], [y - 0.014, y + 0.014], transform=ax.transAxes, color="white", lw=LW * 1.6, clip_on=False, zorder=6.5,
            solid_capstyle="butt")


def mobile_panel(ax):
    import matplotlib.pyplot as plt
    from analysis.common.style import DIM_COLOURS as COL
    ok = [d for d in DIMS if MOB[d]["x"]]
    ax.plot(ok, [100 * MOB[d]["mean"] for d in ok], color=LINEGREY, lw=1.5, zorder=2)
    ax.plot([4, 5], [100 * MOB[4]["mean"], FLOOR], color=LINEGREY, lw=1.2, ls=(0, (1, 1.8)), zorder=2)   # dotted: to a zero, not a mean
    for d in ok:
        m, lo, hi = 100 * MOB[d]["mean"], 100 * MOB[d]["t_lo"], 100 * MOB[d]["t_hi"]
        ax.errorbar(d, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=ST["msa"], color=COL[d], mfc=COL[d], mec=COL[d], mew=ST["mew"],
                    elinewidth=ST["elwa"], capsize=ST["capa"], capthick=ST["elwa"], zorder=4)
    assert MOB[5]["x"] == 0
    floor_zero(ax, 5, COL[5])
    ax.set_yscale("log"); ax.set_ylim(0.05, 100)
    ax.set_yticks([0.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    dimaxis(ax)
    ax.set_ylabel("mobile newborns (%)", labelpad=2)
    ax.set_xlabel("spatial dimension", labelpad=2)
    ax.set_box_aspect(1)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    ax.set_title("Mobile newborns and\ndegrees of freedom", loc="center", pad=8, va="bottom", linespacing=1.05)


def dof_axis(c):
    """Light-grey right axis (log, 100-10,000) with the muscles per newborn, drawn behind the coloured series."""
    from matplotlib.ticker import FixedLocator, NullFormatter
    c2 = c.twinx()
    c._twins = [c2]
    c2.set_position(c.get_position())
    c2.set_box_aspect(1)
    ys = [DOF[d] for d in DIMS]
    c2.set_zorder(c.get_zorder() - 1)
    c.patch.set_visible(False)
    c2.plot(DIMS, ys, color=LG_LINE, lw=1.3, ls=DDASH, zorder=2)
    c2.plot(DIMS, ys, "s", ms=ST["msa"], mfc=LG_LINE, mec=LG_LINE, mew=ST["mew"], zorder=3)
    c2.set_yscale("log"); c2.set_ylim(100, 10000)
    c2.yaxis.set_major_locator(FixedLocator([100, 1000, 10000]))
    c2.set_yticklabels(["100", "1,000", "10,000"])
    c2.yaxis.set_minor_locator(FixedLocator([k * 10 ** e for e in (2, 3) for k in range(2, 10)]))
    c2.yaxis.set_minor_formatter(NullFormatter())
    sp = c2.spines["right"]
    sp.set_visible(True); sp.set_color(LG_LINE); sp.set_linewidth(LW)
    c2.tick_params(axis="y", which="major", colors=LG_LINE, width=LW, length=4, labelsize=9.5, labelcolor=LG_TEXT)
    c2.tick_params(axis="y", which="minor", colors=LG_LINE, width=1.0, length=2.2)
    for lab in c2.get_yticklabels():
        lab.set_fontweight("bold"); lab.set_color(LG_TEXT)
    c2.set_ylabel("degrees of freedom\n(muscles per newborn)", labelpad=4, color=LG_TEXT, rotation=270, va="bottom", linespacing=1.0)
    return c2, list(zip(DIMS, ys))


def draw():
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox
    rc(plt)
    mm = 1 / 25.4
    Wf_mm, Hf_mm = 170.2, 62.0
    fig = plt.figure(figsize=(Wf_mm * mm, Hf_mm * mm))
    S0 = 38.0 / Wf_mm
    a = fig.add_axes([0.05, 0.16, S0, S0 * Wf_mm / Hf_mm])
    b = fig.add_axes([0.38, 0.16, S0, S0 * Wf_mm / Hf_mm])
    c = fig.add_axes([0.70, 0.16, S0, S0 * Wf_mm / Hf_mm])
    overlay_panel(a, "blps")
    overlay_panel(b, "Fr_L")
    mobile_panel(c)
    note = (c, f"0 of {N5S}", (5, FLOOR))
    c2, own_mu = dof_axis(c)
    own_mo = [(d, 100 * MOB[d]["mean"]) for d in DIMS if MOB[d]["x"]] + [(5, FLOOR)]

    # Equal square panels; gaps and margins from the tight boxes (four passes converge).
    groups = [[a], [b], [c, c2]]

    def place(S_mm, y0_mm):
        for ax_ in (a, b, c):
            ax_.set_position([ax_.get_position().x0, y0_mm / Hf_mm, S_mm / Wf_mm, S_mm / Hf_mm])
    S, y0 = 38.0, 10.0
    for _ in range(4):
        place(S, y0); c2.set_position(c.get_position()); fig.canvas.draw()
        R = fig.canvas.get_renderer(); px = 25.4 / fig.dpi
        tb = [Bbox.union([x_.get_tightbbox(R) for x_ in g_]) for g_ in groups]
        box = [Bbox.union([x_.get_window_extent(R) for x_ in g_]) for g_ in groups]
        L = [(bx.x0 - t.x0) * px for t, bx in zip(tb, box)]
        Rr = [(t.x1 - bx.x1) * px for t, bx in zip(tb, box)]
        bot_ext = max((bx.y0 - t.y0) * px for t, bx in zip(tb, box))
        top_ext = max((t.y1 - bx.y1) * px for t, bx in zip(tb, box))
        g = 3.0
        S_w = (Wf_mm - 0.6 - 2.2 - sum(L) - sum(Rr) - 2 * g) / 3
        S_h = Hf_mm - 1.0 - bot_ext - top_ext
        S_new = min(S_w, S_h)
        if S_new == S_h:
            g = (Wf_mm - 0.6 - 2.2 - sum(L) - sum(Rr) - 3 * S_new) / 2
        S = S_new
        y0 = 0.5 + bot_ext + (Hf_mm - 1.0 - bot_ext - top_ext - S) / 2
        x = 0.6
        for g_, Li, Ri in zip(groups, L, Rr):
            p = g_[0].get_position()
            g_[0].set_position([(x + Li) / Wf_mm, p.y0, p.width, p.height])
            x += Li + S + Ri + g
    place(S, y0); c2.set_position(c.get_position()); fig.canvas.draw()
    axis_break(c, y=0.075)
    key_a = rolling_key(fig, a)
    key_b = rolling_key(fig, b)
    place_note(*note)
    own = c.transData.transform(np.asarray(own_mo)); oth = c2.transData.transform(np.asarray(own_mu))
    for txt, fs in (("mobile at birth", 8), ("mobile at birth", 7.5), ("mobile\nat birth", 8), ("mobile\nat birth", 7.5)):
        if place_label(c, txt, own, oth, LINEGREY, fs=fs) is not None:
            break
    fig.savefig(output_path(NAME + ".pdf"), facecolor="white")
    fig.savefig(output_path(NAME + ".png"), dpi=300, facecolor="white")
    plt.close(fig)
    return dict(rolling_key=[key_a, key_b], panel_mm=round(S, 2))


def main():
    layout = draw()

    def cdict(v):
        m, lo, hi = ci(v)
        return dict(mean=float(m), lo95=float(lo), hi95=float(hi), seeds=[float(x) for x in v])
    V = dict(
        overlay={"note": "champion of each run; mean of runs, t-based 95% interval; allowed = main runs (5 seeds), "
                         "penalised = rolling-penalised runs (3 seeds)",
                 "measures": {k: {str(d): dict(allowed=cdict(MAIN[k, d]), penalised=cdict(PEN[k, d])) for d in DIMS} for k in KEYS}},
        mobile_newborns={str(d): dict(MOB[d], pct_pooled=100 * MOB[d]["x"] / MOB[d]["n"], pct_mean=100 * MOB[d]["mean"]) for d in DIMS},
        mobile_newborns_5D_wilson95_upper_pct=100 * MOB[5]["w_hi"],
        degrees_of_freedom_mean_muscles_per_newborn={str(d): DOF[d] for d in DIMS},
        layout=layout)
    output_path(NAME + "_values.json").write_text(json.dumps(V, indent=1) + "\n")
    for d in DIMS:
        print("%dD: relative speed %.2f / %.2f body lengths/s, Fr_L %.2f / %.2f (main / rolling penalised); mobile newborns %d of %d; "
              "%.0f muscles per newborn" % (d, MAIN["blps", d].mean(), PEN["blps", d].mean(), MAIN["Fr_L", d].mean(), PEN["Fr_L", d].mean(),
                                            MOB[d]["x"], MOB[d]["n"], DOF[d]))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", output_path(NAME + ext))


if __name__ == "__main__":
    main()
