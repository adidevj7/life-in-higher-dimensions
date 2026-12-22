"""Supplementary Fig. "The six mutation operators" (Supplementary S6; Supplementary Table "The six mutation operators").

Each row shows one operator on a parent from the main runs and the child it produced, 2D left and
3D right, each pair at one scale (one scale per dimension down a column). Blue, cells added;
orange outlines, cells removed. The bodies are the stored genomes (after repair) of 12 archived
parent/child pairs, shipped in data/figures/supp_fig_mutation_operators/pairs.json.

The script also re-applies the operator with the body model (``lihd.body.mutation``): for each
pair it seeds the mutation as the runs did, seeded_rng(run seed, generation, child slot), on the
stored parent with the 80-320 cell range, and checks that it gives the stored child and names the
operator recorded in the archive. The archive does not record the child slot; the slot stored
with each pair is the one found by the search of the paper's original check (slots 0-47 of the
generation). If that slot does not reproduce the child, all 48 slots of the generation and of the
one before are searched. Use --no-verify to skip this.

Inputs: data/figures/supp_fig_mutation_operators/pairs.json; lihd.body.
Outputs: outputs/supp_fig_mutation_operators.{pdf,png}, outputs/supp_fig_mutation_operators_values.json.
Run: python analysis/supp_fig_mutation_operators.py [--no-verify]   (about 10 s on a CPU; no simulator)
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch, Rectangle

from analysis.common import paths, style
from lihd.body import lattice as L
from lihd.body import mutation as MU
from lihd.body import seeds as SD

NAME = "supp_fig_mutation_operators"
DATA = paths.FIGURE_DATA / NAME
MM = 1 / 25.4
DCOL = style.DIM_COLOURS

HULL = np.array([0.86, 0.41, 0.31])          # terracotta body colour
EDGE2D = "#6e2c1e"                           # dark terracotta cell edges in 2D
INK = "#222222"
ADD = "#2166ac"; REM = "#e08214"             # cells added / removed
REM_LW3 = 0.6                                # edge width of removed cells in 3D
VIEW3 = (-58, 30)                            # azimuth, elevation of the 3D view
W_MM, ROW_H, TOP_H = 183.0, 32.0, 7.0
FS_OP, FS_D, FS_H = 8.5, 7.5, 8.5
LABEL = {"limb": "Limb", "add": "Add", "remove": "Remove", "remodel": "Remodel",
         "graft_prune": "Graft and prune", "amputate": "Amputate"}
DESC = {"limb": "grows one limb", "add": "adds cells at\nscattered sites", "remove": "removes cells at\nscattered sites",
        "remodel": "adds and\nremoves cells", "graft_prune": "grows a limb,\ncuts a far block", "amputate": "cuts off one block"}

style.apply()
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- body-model helpers
def norm(cells):
    return sorted({(int(k), tuple(int(x) for x in t)) for k, t in cells})


def cverts(n, c):
    return L.cell_vertices_int(n, c[0], c[1])


def centroid(n, c):
    return L.embed(cverts(n, c), n).mean(0)


def boundary_tris(n, cells):
    """Boundary facets (owned by exactly one cell) as polygons, with the owning cell."""
    f2c = defaultdict(list)
    for c in cells:
        for f in L.cell_facets(n, c[0], c[1]):
            f2c[f].append(c)
    out = []
    for f, cs in f2c.items():
        if len(cs) != 1:
            continue
        V = L.embed(np.array(sorted(f), float), n)
        if len(V) > 3:                       # order the polygon's vertices around its centre
            m = V.mean(0); nrm = np.cross(V[1] - V[0], V[2] - V[0]); nrm /= np.linalg.norm(nrm)
            u = V[0] - m; u /= np.linalg.norm(u); w = np.cross(nrm, u)
            V = V[np.argsort(np.arctan2((V - m) @ w, (V - m) @ u))]
        out.append((V, cs[0]))
    return out


# ---------------------------------------------------------------- drawing (page in mm, y up)
class View:
    """Orthographic camera at azimuth az and elevation el (degrees), z up; light from above and in front."""
    def __init__(self, az, el):
        a, e = math.radians(az), math.radians(el)
        self.c = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])   # towards the camera
        self.r = np.cross([0, 0, 1.0], self.c); self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.c, self.r)
        Lv = 0.55 * self.c + 0.75 * np.array([0, 0, 1.0]) - 0.35 * self.r
        self.L = Lv / np.linalg.norm(Lv)

    def proj(self, X):
        return np.c_[X @ self.r, X @ self.u], X @ self.c


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))
        self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.set_xlim(0, w); self.ax.set_ylim(0, h); self.ax.axis("off")

    def text(self, x, y, s, size=7.0, color=INK, ha="left", va="baseline", bold=False, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight="bold" if bold else "normal",
                            fontstyle="normal", zorder=10, **kw)

    def arrow(self, p, q, color=INK, lw=0.7, ms=6):
        self.ax.add_patch(FancyArrowPatch(p, q, connectionstyle="arc3,rad=0.0", arrowstyle="-|>", mutation_scale=ms,
                                          color=color, lw=lw, zorder=6, shrinkA=0, shrinkB=0))


def shade3(base, k):
    b = np.asarray(matplotlib.colors.to_rgb(base) if isinstance(base, str) else base, float)
    return tuple(np.clip(b * (0.34 + 0.74 * k) + 0.08 * max(k - 0.75, 0), 0, 1))


def cells2d(ax, cells, origin, scale, added, lo):
    V = {c: L.embed(cverts(2, c), 2) for c in cells}
    allv = np.vstack(list(V.values()))
    ylo, yhi = allv[:, 1].min(), allv[:, 1].max()
    polys, fc = [], []
    for c in cells:
        sh = 0.62 + 0.38 * (V[c][:, 1].mean() - ylo) / max(yhi - ylo, 1e-6)
        polys.append((V[c] - lo) * scale + origin); fc.append(ADD if c in added else tuple(np.clip(HULL * sh, 0, 1)))
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors=EDGE2D, linewidths=0.16, zorder=3))


def cells3d(ax, cells, view, origin, scale, added=(), removed=(), center=None):
    """Boundary faces of a 3D body, back to front; removed cells drawn as white faces with orange edges."""
    allc = norm(set(cells) | set(removed))
    items = []
    for V, c in boundary_tris(3, allc):
        cc = centroid(3, c); n = np.cross(V[1] - V[0], V[2] - V[0]); n /= np.linalg.norm(n)
        if n @ (V.mean(0) - cc) < 0:
            n = -n
        Vw = (V - center)[:, [0, 2, 1]]; nw = n[[0, 2, 1]]
        if nw @ view.c < -1e-9:
            continue
        k = max(0.0, float(nw @ view.L)); s2, dep = view.proj(Vw)
        if c in removed:
            items.append((dep.mean(), s2 * scale + origin, (1, 1, 1), REM, REM_LW3))
        else:
            fc = shade3(np.array(matplotlib.colors.to_rgb(ADD)) if c in added else HULL, k)
            items.append((dep.mean(), s2 * scale + origin, fc, tuple(np.array(fc) * 0.55), 0.12))
    items.sort(key=lambda t: t[0])
    ax.add_collection(PolyCollection([t[1] for t in items], facecolors=[t[2] for t in items],
                                     edgecolors=[t[3] for t in items], linewidths=[t[4] for t in items], zorder=3))


def geom(d, cells, cen=None):
    """Page-plane points (model units) of every cell's vertices: 2D as is; 3D projected with the figure's view."""
    if d == 2:
        return np.vstack([L.embed(cverts(2, q), 2) for q in cells]), None
    allc = norm(cells); cen = np.mean([centroid(3, q) for q in allc], axis=0) if cen is None else cen
    A = np.vstack([L.embed(cverts(3, q), 3) for q in allc]) - cen
    return View(*VIEW3).proj(A[:, [0, 2, 1]])[0], cen


def draw_cells(ax, d, cells, x, y, sc, ref_lo, cen=None, added=(), removed=()):
    """A body with its reference corner ref_lo (model units) at page point (x, y), scale sc mm per unit."""
    o = np.array([x, y])
    if d == 2:
        cells2d(ax, cells, o, sc, added, ref_lo)
        if removed:                          # removed cells: hollow orange outlines where they were
            ax.add_collection(PolyCollection([(L.embed(cverts(2, q), 2) - ref_lo) * sc + o for q in removed],
                                             facecolors="none", edgecolors=REM, linewidths=0.9, zorder=4))
    else:
        cells3d(ax, norm(cells), View(*VIEW3), o - ref_lo * sc, sc, added=norm(added), removed=norm(removed), center=cen)


def pair_geom(d, pc, cc):
    """Shared frame of a parent/child pair: page extent of the union of their cells and the 3D centre."""
    U = norm(set(pc) | set(cc)) if d == 3 else sorted(set(pc) | set(cc))
    P, cen = geom(d, U)
    return P.min(0), np.ptp(P, 0), cen


def put_pair(c, d, pc, cc, box_p, box_c, sc):
    """Parent in box_p, child in box_c (x, y, w, h; mm, y up), same scale and same placement of shared cells."""
    lo, ext, cen = pair_geom(d, pc, cc)
    sp, scc = set(pc), set(cc)
    for (x, y, w, h), cells, kw in ((box_p, pc, {}), (box_c, cc, dict(added=scc - sp, removed=sp - scc))):
        draw_cells(c.ax, d, cells, x + (w - ext[0] * sc) / 2, y + (h - ext[1] * sc) / 2, sc, lo, cen=cen, **kw)


# ---------------------------------------------------------------- re-applying the operator
def reapply(p):
    """Re-run the seeded mutation of the body model on the stored parent; True if it gives the stored child."""
    parent = {"dim": p["dim"], "cells": [(k, tuple(t)) for k, t in p["parent_cells"]]}
    want = set(norm(p["child_cells"]))

    def child(gen, slot):
        g, op = MU.mutate(parent, SD.seeded_rng(p["seed"], gen, slot), MU.MIN_CELLS, MU.MAX_CELLS)
        cells = g["cells"] if len(g["cells"]) <= MU.MAX_CELLS else parent["cells"]   # over-cap child keeps the parent
        return set(norm(cells)), op

    tried = [(p["generation_of_search_hit"], p["child_slot_found_by_search"])]
    tried += [(g, s) for g in (p["generation_born"], p["generation_born"] - 1) for s in range(48) if (g, s) != tried[0]]
    for i, (gen, slot) in enumerate(tried):
        got, op = child(gen, slot)
        if got == want:
            return dict(reproduced=True, operator_reproduced=op, operator_matches=op == p["operator_in_archive"],
                        generation=gen, child_slot=slot, recorded_slot_used=i == 0)
    return dict(reproduced=False, slots_tried=len(tried))


# ---------------------------------------------------------------- figure
def figure(pairs):
    by = {(p["operator"], p["dim"]): p for p in pairs}
    H = TOP_H + ROW_H * len(MU.OPERATORS)
    c = Canvas(W_MM, H)
    LAB_W = 29.0
    half = (W_MM - LAB_W - 1.5) / 2
    AW = 7.0                                 # arrow slot
    bw = (half - AW - 2.0) / 2
    bh = ROW_H - 3.0
    geo = {}
    for op in MU.OPERATORS:
        for d in (2, 3):
            p = by[(op, d)]
            pc, cc = [(k, tuple(t)) for k, t in p["parent_cells"]], [(k, tuple(t)) for k, t in p["child_cells"]]
            geo[(op, d)] = (pc, cc, pair_geom(d, pc, cc)[1])
    # one scale per dimension (the largest pair sets it), so body sizes compare down a column
    SC = {d: min(min(bw / geo[(op, d)][2][0], bh / geo[(op, d)][2][1]) for op in MU.OPERATORS) for d in (2, 3)}
    for d, x0 in ((2, LAB_W), (3, LAB_W + half)):
        yb = H - 4.2
        c.text(x0 + half / 2, yb, f"{d}D", ha="center", va="baseline", size=FS_H, color=DCOL[d], bold=True)
        c.text(x0 + 1.0 + bw / 2, yb, "parent", ha="center", va="baseline", size=FS_D)
        c.text(x0 + 1.0 + bw + AW + bw / 2, yb, "child", ha="center", va="baseline", size=FS_D)
    kx, ky = 1.0, H - 4.2 + 0.9
    c.ax.add_patch(Rectangle((kx, ky - 1.0), 2.0, 2.0, fc=ADD, ec="none", zorder=5)); c.text(kx + 2.8, ky, "added", va="center", size=FS_D)
    c.ax.add_patch(Rectangle((kx + 14.0, ky - 1.0), 2.0, 2.0, fc="none", ec=REM, lw=0.9, zorder=5))
    c.text(kx + 16.8, ky, "removed", va="center", size=FS_D)
    for xs in (LAB_W, LAB_W + half):         # light-grey separators: label | 2D pair | 3D pair
        c.ax.plot([xs, xs], [1.0, H - 1.0], color="#c8c8c8", lw=0.5, solid_capstyle="butt", zorder=1)
    vals = {}
    for i, op in enumerate(MU.OPERATORS):
        y0 = H - TOP_H - (i + 1) * ROW_H; yc = y0 + ROW_H / 2
        c.text(1.0, yc + 1.2, LABEL[op], va="bottom", size=FS_OP, bold=True)
        c.text(1.0, yc - 0.2, DESC[op], va="top", size=FS_D, linespacing=1.05)
        for d, x0 in ((2, LAB_W), (3, LAB_W + half)):
            pc, cc, _ = geo[(op, d)]
            bp = (x0 + 1.0, y0 + 1.5, bw, bh); bc = (x0 + 1.0 + bw + AW, y0 + 1.5, bw, bh)
            put_pair(c, d, pc, cc, bp, bc, SC[d])
            c.arrow((x0 + 1.0 + bw - 1.0, yc), (x0 + 1.0 + bw + AW + 1.0, yc), color=INK, lw=0.8, ms=5)
            p = by[(op, d)]; sp, scc = set(pc), set(cc)
            vals[f"{op}_{d}D"] = dict(run=p["run"], parent_uid=p["parent_uid"], child_uid=p["child_uid"],
                                      generation_born=p["generation_born"], parent_cells=len(sp), child_cells=len(scc),
                                      cells_added=len(scc - sp), cells_removed=len(sp - scc))
    return c, dict(scale_mm_per_unit=SC, pairs=vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-verify", action="store_true", help="do not re-apply the operators with lihd.body.mutation")
    args = ap.parse_args()
    pairs = json.loads((DATA / "pairs.json").read_text())["pairs"]
    c, vals = figure(pairs)
    stem = paths.output_path(NAME)
    c.fig.savefig(f"{stem}.pdf"); c.fig.savefig(f"{stem}.png", dpi=300)
    vals["figure"] = "Supplementary Fig. The six mutation operators"
    if not args.no_verify:
        vals["operator_check"] = {}
        for p in pairs:
            r = reapply(p)
            key = f"{p['operator']}_{p['dim']}D"
            vals["operator_check"][key] = r
            print(f"{key:16s} {'child reproduced' if r['reproduced'] else 'NOT REPRODUCED'}"
                  + (f", operator {r['operator_reproduced']} ({'same as' if r['operator_matches'] else 'DIFFERENT FROM'} "
                     f"the archive), generation {r['generation']}, slot {r['child_slot']}" if r["reproduced"] else ""), flush=True)
        n_ok = sum(r["reproduced"] and r["operator_matches"] for r in vals["operator_check"].values())
        print(f"{n_ok} of {len(pairs)} children reproduced by lihd.body.mutation with the operator named in the archive")
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(vals, indent=1, default=float))
    for p in (f"{stem}.pdf", f"{stem}.png", paths.output_path(f"{NAME}_values.json")):
        print("wrote", p)


if __name__ == "__main__":
    main()
