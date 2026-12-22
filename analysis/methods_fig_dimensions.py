"""Methods figure "A body in any number of dimensions" (Methods, Higher dimensions; Supplementary S9).

Panels a and b are a stored drawing, redrawn path by path. Panels c-e are computed here from the
body model.

a, the cell of each dimension, every node's position and velocity, and the ground; b, settings
shared by all runs; c-e, for a compact body of 120 cells: muscles per cell and mass per cell (c),
the two rules, spring scale and mass scale (d), and what they hold level, cell stiffness and body
mass relative to 2D, with dashed lines for the values without the rule (e).

Panels c-e: the body is the compact 120-cell core of the body model
(lihd.body.compact_core(d, 120)), made a solid ball as at build time and meshed with
lihd.body.build_mesh; muscles per cell = muscles / cells; mass per cell = the summed node mass at
density 18 before the mass scale, divided by the cell count; cell stiffness = muscles per cell x
48 x spring scale; body mass = mass x mass scale. The spring and mass scales are read from the 32
recorded configurations (configs/recorded/). The layout of c-e (positions in mm) is that of the
paper's figure.

Panels a and b are redrawn (analysis/common/recorded_drawing.py) from
data/figures/methods_fig_dimensions/panels_ab.{json,npz}, every path and text of those panels as
drawn in the paper's figure (page coordinates, drawing order).

Inputs: lihd.body; configs/recorded/*.json; data/figures/methods_fig_dimensions/panels_ab.{json,npz}.
Outputs: outputs/methods_fig_dimensions.{pdf,png}, outputs/methods_fig_dimensions_values.json.
Run: python analysis/methods_fig_dimensions.py   (about 20 s on a CPU; body model only, no simulator)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from analysis.common import paths, recorded_drawing, style
from lihd.body import mesh as M
from lihd.body import newborn as NB
from lihd.body import repair as RP

NAME = "methods_fig_dimensions"
DATA = paths.FIGURE_DATA / NAME
RECORDED = paths.REPO / "configs" / "recorded"
DIMS = (2, 3, 4, 5)
DCOL = style.DIM_COLOURS
INK, MUTED, LINEGREY, GREY = "#222222", "#555555", "#5f5f5f", "#8c8c8c"
W_MM, H_MM, MARGIN = 183.0, 145.5665144, 1.6         # page size of the paper's figure; drawing inset 1.6 mm per side
FS_TICK, FS_NUM, FS_TITLE, FS_HEAD, FS_YLAB = 9.05, 8.05, 8.62, 9.77, 8.47   # pt
BODY_CELLS = 120


# ---------------------------------------------------------------- values of panels c-e
def recorded_scales():
    """Spring and mass scale of each dimension from the recorded configurations (all runs of a dimension agree)."""
    ss, ms = {}, {}
    for f in sorted(RECORDED.glob("*D_seed*.json")):
        cfg = json.loads(f.read_text())["config"]
        ss.setdefault(int(cfg["dim"]), set()).add(float(cfg["spring_scale"]))
        ms.setdefault(int(cfg["dim"]), set()).add(float(cfg["mass_scale"]))
    assert all(len(ss[d]) == 1 and len(ms[d]) == 1 for d in DIMS), (ss, ms)
    return {d: ss[d].pop() for d in DIMS}, {d: ms[d].pop() for d in DIMS}


def compact_body(d):
    """Counts of the compact 120-cell body: the core of the body model, made a solid ball and meshed."""
    cells = sorted(RP.fill_until_solid_ball(d, sorted(NB.compact_core(d, BODY_CELLS))))
    nodes, muscles, elements = M.build_mesh(d, cells)
    return dict(cells=len(cells), nodes=len(nodes), muscles=len(muscles), elements=len(elements),
                mass_before_mass_scale=float(sum(n.mass for n in nodes)))


def values():
    ss, ms = recorded_scales()
    body = {d: compact_body(d) for d in DIMS}
    mpc = {d: body[d]["muscles"] / body[d]["cells"] for d in DIMS}
    mass = {d: body[d]["mass_before_mass_scale"] for d in DIMS}
    stiff = {d: mpc[d] * M.MUSCLE_STIFFNESS * ss[d] for d in DIMS}        # muscle stiffness per cell
    return dict(
        body=body, spring_scale=ss, mass_scale=ms, muscles_per_cell=mpc,
        mass_per_cell_rel2D={d: (mass[d] / body[d]["cells"]) / (mass[2] / body[2]["cells"]) for d in DIMS},
        cell_stiffness_rel2D={d: stiff[d] / stiff[2] for d in DIMS},
        cell_stiffness_rel2D_without_rule={d: mpc[d] / mpc[2] for d in DIMS},
        body_mass_rel2D={d: mass[d] * ms[d] / (mass[2] * ms[2]) for d in DIMS},
        body_mass_rel2D_without_rule={d: mass[d] / mass[2] for d in DIMS})


# ---------------------------------------------------------------- panels c-e
# Plot boxes in page mm (x0, y0, w, h) and the texts and arrows around them, as in the paper's figure.
BOX = {("c", 0): (77.008, 44.957), ("c", 1): (77.008, 6.744), ("d", 0): (116.8, 44.957), ("d", 1): (116.8, 6.744),
       ("e", 0): (156.592, 44.957), ("e", 1): (156.592, 6.744)}
BOX_W, BOX_H = 23.335, 23.228
# The texts below are in the coordinates of the drawing (mm before the 1.6 mm inset).
HEADS = {"c": (65.4, "Geometry"), "d": (105.9, "Rule"), "e": (146.4, "Result")}
HEAD_Y, HEAD_DX = 79.78, 4.2
TITLES = {("c", 0): "more muscles per cell", ("c", 1): "less material per cell", ("d", 0): "softer muscles",
          ("d", 1): "denser material", ("e", 0): "same cell stiffness", ("e", 1): "same body weight"}
TITLE_X = {"c": 76.75, "d": 117.25, "e": 157.75}
TITLE_Y = {0: 70.282, 1: 31.21}
YLABELS = {("c", 0): ("muscles per cell", 71.676, 44.332), ("c", 1): ("mass per cell", 69.199, 5.26),
           ("d", 0): ("spring scale", 111.287, 44.332), ("d", 1): ("mass scale", 111.287, 5.26),
           ("e", 0): ("cell stiffness", 151.787, 44.332), ("e", 1): ("body mass", 150.199, 5.26)}
ARROWS = [((101.1, 56.206704), (105.7, 56.206704)), ((101.1, 17.135), (105.7, 17.135)),
          ((141.6, 56.206704), (146.2, 56.206704)), ((141.6, 17.135), (146.2, 17.135))]


def specs(V):
    fg = lambda v: f"{v:g}"
    return {
        ("c", 0): dict(y=[V["muscles_per_cell"][d] for d in DIMS], fmt=lambda v: f"{v:.1f}", ylim=(0.7, 30), yticks=[1, 3, 10]),
        ("c", 1): dict(y=[V["mass_per_cell_rel2D"][d] for d in DIMS], fmt=lambda v: f"{v:.2g}", ylim=(0.0055, 1.0),
                       yticks=[0.01, 0.1, 1]),
        ("d", 0): dict(y=[V["spring_scale"][d] for d in DIMS], fmt=fg, ylim=(1.0, 45), yticks=[2.5, 5, 10, 20]),
        ("d", 1): dict(y=[V["mass_scale"][d] for d in DIMS], fmt=fg, ylim=(0.022, 14), yticks=[0.1, 1, 10]),
        ("e", 0): dict(y=[V["cell_stiffness_rel2D"][d] for d in DIMS], cf=[V["cell_stiffness_rel2D_without_rule"][d] for d in DIMS],
                       ylim=(0.015, 45), yticks=[0.1, 1, 10], nolabels=True),
        ("e", 1): dict(y=[V["body_mass_rel2D"][d] for d in DIMS], cf=[V["body_mass_rel2D_without_rule"][d] for d in DIMS],
                       ylim=(0.006, 15), yticks=[0.01, 0.1, 1, 10], nolabels=True)}


def mini_plot(fig, box, sp):
    """One small log-scale plot against dimension: grey line, a dot per dimension in its colour, end labels;
    a dashed grey line with open circles for the value without the rule."""
    a = fig.add_axes([box[0] / W_MM, box[1] / H_MM, BOX_W / W_MM, BOX_H / H_MM])
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(INK); a.spines[s].set_linewidth(0.8)
    a.tick_params(colors=INK, labelcolor=INK, labelsize=FS_TICK, length=2.2, width=0.8, pad=1.2)
    dims = np.array(DIMS)
    if sp.get("cf") is not None:
        a.plot(dims, sp["cf"], color=GREY, lw=1.0, ls=(0, (3, 1.6)), zorder=1)
        a.plot(dims[1:], sp["cf"][1:], "o", ms=3.0, mfc="white", mec=GREY, mew=0.7, zorder=2)
    a.plot(dims, sp["y"], color=LINEGREY, lw=1.4, zorder=3)
    for d_, v in zip(dims, sp["y"]):
        a.plot(d_, v, "o", ms=4.2, color=DCOL[int(d_)], mew=0, zorder=4)
    if not sp.get("nolabels"):
        y = sp["y"]; rise0 = y[1] > y[0]; rise1 = y[-1] > y[-2]
        kw = dict(textcoords="offset points", fontsize=FS_NUM, color=INK)
        if rise0:
            a.annotate(sp["fmt"](y[0]), (2, y[0]), xytext=(3.0, -3.2), ha="left", va="top", **kw)
        else:
            a.annotate(sp["fmt"](y[0]), (2, y[0]), xytext=(1.5, 4.0), ha="center", va="bottom", **kw)
        if rise1:
            a.annotate(sp["fmt"](y[-1]), (5, y[-1]), xytext=(-1.5, 4.0), ha="center", va="bottom", **kw)
        else:
            a.annotate(sp["fmt"](y[-1]), (5, y[-1]), xytext=(-1.5, -4.0), ha="center", va="top", **kw)
    a.set_yscale("log")
    a.set_ylim(*sp["ylim"]); a.set_xlim(1.6, 5.4); a.minorticks_off()
    a.set_yticks(sp["yticks"]); a.set_yticklabels([f"{t:g}" for t in sp["yticks"]])
    a.set_xticks(dims); a.set_xticklabels([f"{d_}D" for d_ in dims])
    for tl, d_ in zip(a.get_xticklabels(), dims):
        tl.set_color(DCOL[int(d_)]); tl.set_fontweight("bold")
    if sp.get("cf") is not None:                       # label of the dashed line, in the empty corner
        up_ = sp["cf"][-1] > 1
        a.text(0.04, 0.97 if up_ else 0.03, "without\nthe rule", transform=a.transAxes, linespacing=0.95, ha="left",
               va="top" if up_ else "bottom", fontsize=FS_NUM, color=MUTED)
    if a.get_ylim()[1] <= 1.0001:                      # a plot that ends at 1: no clipping, no "1" label at 2D
        for ln in a.lines:
            ln.set_clip_on(False)
        for t in list(a.texts):
            if t.get_text() == "1":
                t.remove()
    if any(t.get_text() == "20" for t in a.get_yticklabels()):   # the 2D value is a tick label already
        for t in list(a.texts):
            if t.get_text() == "20":
                t.remove()
    return a


def panels_ce(fig, V):
    c = fig.add_axes([MARGIN / W_MM, MARGIN / H_MM, (W_MM - 2 * MARGIN) / W_MM, (H_MM - 2 * MARGIN) / H_MM])
    c.set_xlim(0, W_MM); c.set_ylim(0, H_MM); c.axis("off"); c.patch.set_alpha(0)
    for L, (x, head) in HEADS.items():
        c.text(x, HEAD_Y, L, fontsize=FS_HEAD, fontweight="bold", color=INK, va="top", zorder=10)
        c.text(x + HEAD_DX, HEAD_Y, head, fontsize=FS_HEAD, fontweight="bold", color=INK, va="top", linespacing=0.95, zorder=10)
    for (L, r), t in TITLES.items():
        c.text(TITLE_X[L], TITLE_Y[r], t, fontsize=FS_TITLE, color=INK, va="bottom", zorder=10)
    for (L, r), (t, x, y) in YLABELS.items():
        c.text(x, y, t, fontsize=FS_YLAB, color=MUTED, ha="left", va="bottom", rotation=90, rotation_mode="anchor", zorder=10)
    for p, q in ARROWS:
        c.add_patch(FancyArrowPatch(p, q, connectionstyle="arc3,rad=0.0", arrowstyle="-|>", mutation_scale=5, color=INK,
                                    lw=0.8, zorder=6, shrinkA=0, shrinkB=0))
    sp = specs(V)
    for key, box in BOX.items():
        mini_plot(fig, box, sp[key])
    return sp


def main():
    V = values()
    style.apply()
    plt.rcParams.update({"font.size": 7})
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    head, z = recorded_drawing.load(DATA / "panels_ab")
    recorded_drawing.replay(fig, head, z)
    sp = panels_ce(fig, V)
    stem = paths.output_path(NAME)
    fig.savefig(f"{stem}.pdf", facecolor="white", dpi=head["dpi"])
    fig.savefig(f"{stem}.png", dpi=300, facecolor="white")
    out = dict(figure="Methods figure A body in any number of dimensions",
               compact_body_120_cells={f"{d}D": V["body"][d] for d in DIMS},
               **{k: {f"{d}D": V[k][d] for d in DIMS} for k in V if k != "body"},
               drawn_labels={f"{L}{r}": [t.get_text() for t in fig.axes[-6 + i].texts]
                             for i, (L, r) in enumerate(sp)})
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(out, indent=1))
    for k in ("muscles_per_cell", "mass_per_cell_rel2D", "cell_stiffness_rel2D", "body_mass_rel2D"):
        print(f"{k:28s}", "  ".join(f"{d}D {V[k][d]:.4g}" for d in DIMS))
    for p in (f"{stem}.pdf", f"{stem}.png", paths.output_path(f"{NAME}_values.json")):
        print("wrote", p)


if __name__ == "__main__":
    main()
