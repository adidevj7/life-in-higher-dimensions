"""Supplementary Fig. "Bodies, defects and repairs" (Supplementary S7 and S8).

a, every cell type of 2D-5D (each mirror pair once); b, a genome is a list of cells whose
corners merge into nodes and whose edges merge into muscles; c, growth of a newborn from a
compact core (2D and 3D); d-h, the three defects and their repairs: a cavity in 2D (d) and in
3D (e, cut in half), a pinch where two parts meet at one corner (f), and tunnels (g, a solid
torus; h, a champion with two tunnels). Betti numbers, pinches and repairs are computed by the
body model (``lihd.body``), the same code that built the bodies of the reported runs.

Everything is computed from the body model, except the body of panel h: the champion of a pilot
3D run made before the body model tested for tunnels, which is not one of the 32 reported runs. Its
genome is data/figures/supp_fig_defects_and_repairs/pilot_champion_3D.json.

Inputs: lihd.body; data/figures/supp_fig_defects_and_repairs/pilot_champion_3D.json (panel h).
Outputs: outputs/supp_fig_defects_and_repairs.{pdf,png}, outputs/supp_fig_defects_and_repairs_values.json.
Run: python analysis/supp_fig_defects_and_repairs.py   (about 1 minute on a CPU; body model only, no simulator)
"""
import itertools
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
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon, Rectangle
from scipy.spatial import ConvexHull

from analysis.common import paths, style
from lihd.body import lattice as L
from lihd.body import mesh as M
from lihd.body import newborn as NB
from lihd.body import repair as RP

NAME = "supp_fig_defects_and_repairs"
DATA = paths.FIGURE_DATA / NAME
DCOL = style.DIM_COLOURS

HULL = np.array([0.86, 0.41, 0.31])        # terracotta body colour of the paper's 2D and 3D body drawings
EDGE2D = "#6e2c1e"                         # dark terracotta cell edges
INK = "#222222"
ADD = "#2166ac"                            # cells added
ADD_RGB = np.array(matplotlib.colors.to_rgb(ADD))
W_MM = 183.0
H_MM = 179.5
FS_P, FS_L, FS_S = 8.0, 7.0, 7.0           # panel title, label, small label (pt)

style.apply()
plt.rcParams.update({"font.size": FS_L, "font.weight": "bold", "axes.labelweight": "bold", "text.color": INK,
                     "mathtext.fontset": "custom", "mathtext.rm": "Latin Modern Roman:bold",
                     "mathtext.it": "Latin Modern Roman:bold:italic", "mathtext.bf": "Latin Modern Roman:bold",
                     "mathtext.default": "rm", "hatch.linewidth": 0.5, "hatch.color": ADD, "pdf.fonttype": 42})

fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
CV = fig.add_axes([0, 0, 1, 1]); CV.set_xlim(0, W_MM); CV.set_ylim(0, H_MM); CV.axis("off")


# ---------------------------------------------------------------- body-model helpers
def norm(cells):
    """Cells as a sorted list of (k, tuple t) with plain ints."""
    return sorted({(int(k), tuple(int(x) for x in t)) for k, t in cells})


def cverts(n, c):
    return L.cell_vertices_int(n, c[0], c[1])


def centroid(n, c):
    return L.embed(cverts(n, c), n).mean(0)


def pool(n, reach):
    """Every lattice cell in the integer box [-reach, reach]^(n+1), with its centre."""
    cs = L.enumerate_cells(n, reach)
    return cs, np.array([centroid(n, c) for c in cs])


def summary(n, cells):
    """Betti numbers, facet connectivity and pinches of a body."""
    cells = norm(cells)
    p = RP.find_pinches(n, cells)
    return {"n_cells": len(cells), "betti": [int(x) for x in RP.betti_numbers(n, cells)],
            "facet_connected": bool(RP.is_connected(n, set(cells))),
            "pinches": [{"kind": q["kind"], "nodes": [list(map(int, v)) for v in q["nodes"]],
                         "fan_components": len(q["components"])} for q in p]}


def rotmat(az, el):
    a, e = np.radians(az), np.radians(el)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return Rx @ Rz


def boundary_tris(n, cells):
    """Boundary facets (owned by exactly one body cell) as polygons, with the owning cell and the facet key."""
    f2c = defaultdict(list)
    for c in cells:
        for f in L.cell_facets(n, c[0], c[1]):
            f2c[f].append(c)
    out = []
    for f, cs in f2c.items():
        if len(cs) != 1:
            continue
        V = L.embed(np.array(sorted(f), float), n)
        if len(V) > 3:                                   # order the polygon's vertices around its centre
            m = V.mean(0); nrm = np.cross(V[1] - V[0], V[2] - V[0]); nrm /= np.linalg.norm(nrm)
            u = V[0] - m; u /= np.linalg.norm(u); w = np.cross(nrm, u)
            V = V[np.argsort(np.arctan2((V - m) @ w, (V - m) @ u))]
        out.append((V, cs[0], f))
    return out


def repaired(n, before, source):
    """A defect example before and after the build-time repair (fill_until_solid_ball), which only adds cells."""
    after = norm(RP.fill_until_solid_ball(n, before))
    added = sorted(set(after) - set(before))
    assert set(before) <= set(after), "repair must only add cells"
    e = dict(n=n, before=before, after=after, added=added, source=source,
             cavity_fill_added=len(set(RP.fill_cavities(n, before)) - set(before)),
             s_before=summary(n, before), s_after=summary(n, after))
    assert e["s_after"]["betti"] == [1] + [0] * n and not e["s_after"]["pinches"], source
    return e


# ---------------------------------------------------------------- drawing helpers (layout in mm, top-down)
def Y(y):
    return H_MM - y


def txt(x, y, s, size=FS_L, **kw):
    kw.setdefault("color", INK); kw.setdefault("va", "baseline")
    return CV.text(x, Y(y), s, fontsize=size, fontweight="bold", **kw)


def head(x, y, letter, title):
    txt(x, y, letter, size=FS_P + 1, va="top")
    txt(x + 4.2, y + 0.15, title, size=FS_P, va="top")


def arrow(x0, x1, y, label=None):
    CV.annotate("", xy=(x1, Y(y)), xytext=(x0, Y(y)),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    if label:
        txt((x0 + x1) / 2, y - 1.2, label, size=FS_S, ha="center")


def fit(points, box):
    """Scale (mm per model unit) and offset that centre `points` (N, 2) in box (x, ytop, w, h)."""
    x, yt, w, h = box
    lo, hi = points.min(0), points.max(0); e = np.maximum(hi - lo, 1e-9)
    s = min(w / e[0], h / e[1])
    cx, cy = x + w / 2, Y(yt + h / 2)
    return s, np.array([cx, cy]) - (lo + hi) / 2 * s


def shade3(base, k):
    b = np.asarray(base, float)
    return tuple(np.clip(b * (0.34 + 0.74 * k) + 0.08 * max(k - 0.75, 0), 0, 1))


def items2d(cells, style_of=None, ghost=()):
    """(polygon, face, edge, width, hatch, line style) for each cell of a 2D body; style_of: {cell: 'add'|'cap'};
    ghost: empty cells drawn dashed."""
    style_of = style_of or {}
    V = {c: L.embed(cverts(2, c), 2) for c in list(cells) + list(ghost)}
    allv = np.vstack([V[c] for c in cells]); ylo, yhi = allv[:, 1].min(), allv[:, 1].max()
    out = []
    for c in cells:
        sh = 0.62 + 0.38 * (V[c][:, 1].mean() - ylo) / max(yhi - ylo, 1e-6)
        s = style_of.get(c)
        if s == "add":
            out.append((V[c], ADD, EDGE2D, 0.2, None, "-"))
        elif s == "cap":
            out.append((V[c], tuple(ADD_RGB * 0.25 + 0.75), ADD, 0.3, "/////", "-"))
        else:
            out.append((V[c], tuple(np.clip(HULL * sh, 0, 1)), EDGE2D, 0.2, None, "-"))
    for c in ghost:
        out.append((V[c], "white", ADD, 0.7, None, (0, (2.0, 1.2))))
    return out


def items3d(cells, R, light, style_of=None, center=None):
    """Boundary polygons of a 3D body under rotation R, sorted back to front; style_of: {cell: 'add'|'cap'|'ghost'}."""
    style_of = style_of or {}
    cells = norm(cells)
    bc = np.mean([centroid(3, c) for c in cells], axis=0) if center is None else center
    Lv = np.asarray(light, float); Lv /= np.linalg.norm(Lv)
    out = []
    for V, c, _ in boundary_tris(3, cells):
        cc = centroid(3, c)
        n = np.cross(V[1] - V[0], V[2] - V[0]); n /= np.linalg.norm(n)
        if n @ (V.mean(0) - cc) < 0:
            n = -n
        Q = (V - bc) @ R.T; nq = R @ n
        if nq[2] < -1e-9:
            continue
        k = max(0.0, float(nq @ Lv))
        s = style_of.get(c)
        if s == "add":
            fc = shade3(ADD_RGB * 1.15, k); ec = tuple(np.array(fc) * 0.55); hatch = None
        elif s == "cap":
            fc = tuple(ADD_RGB * 0.12 + 0.88 - 0.10 * (1 - k)); ec = ADD; hatch = "//////"
        else:
            fc = shade3(HULL, k); ec = tuple(np.array(fc) * 0.55); hatch = None
        if s == "ghost":                    # an empty cell the repair will add: white, dashed blue outline
            fc, ec, hatch = (1.0, 1.0, 1.0), ADD, "ghost"
        out.append((Q[:, 2].mean(), Q[:, :2], fc, ec, hatch))
    out.sort(key=lambda t: t[0])
    return [(P, fc, ec, 0.6, None, (0, (2.0, 1.2))) if h == "ghost" else
            (P, fc, ec, 0.15 if h is None else 0.5, h, "-") for _, P, fc, ec, h in out], bc


CUT_FC = tuple(np.clip(HULL * 0.55 + 0.45, 0, 1))   # pale terracotta: faces made by the cut
CUT_EC = tuple(HULL * 0.6)


def items3d_cut(cells, full, hollow, R, light, style_of=None, center=None):
    """Boundary faces of a 3D body cut open. full = the uncut body after repair (to tell faces made by the cut
    from the outer surface); hollow = empty cells of the cavity, whose walls are drawn dark."""
    style_of = style_of or {}
    cells = norm(cells); hollow = set(hollow)
    f2c = {}
    for c in full:
        for f in L.cell_facets(3, c[0], c[1]):
            f2c.setdefault(f, []).append(c)
    bc = np.mean([centroid(3, c) for c in cells], axis=0) if center is None else center
    Lv = np.asarray(light, float); Lv /= np.linalg.norm(Lv)
    out = []
    for V, c, fk in boundary_tris(3, cells):
        cc = centroid(3, c)
        n = np.cross(V[1] - V[0], V[2] - V[0]); n /= np.linalg.norm(n)
        if n @ (V.mean(0) - cc) < 0:
            n = -n
        Q = (V - bc) @ R.T; nq = R @ n
        if nq[2] < -1e-9:
            continue
        k = max(0.0, float(nq @ Lv))
        other = [x for x in f2c.get(fk, []) if x != c]
        if style_of.get(c) == "add":
            fc = shade3(ADD_RGB * 1.15, k); ec = tuple(np.array(fc) * 0.55)
        elif other and other[0] in hollow:  # wall of the hollow
            fc = shade3(HULL * 0.55, k); ec = tuple(np.array(fc) * 0.6)
        elif other:                         # face made by the cut
            fc, ec = CUT_FC, CUT_EC
        else:
            fc = shade3(HULL, k); ec = tuple(np.array(fc) * 0.55)
        out.append((Q[:, 2].mean(), Q[:, :2], fc, ec))
    out.sort(key=lambda t: t[0])
    return [(P, fc, ec, 0.15, None, "-") for _, P, fc, ec in out], bc


def draw_items(items, s, o, z=3):
    plain = [it for it in items if it[4] is None and it[5] == "-"]
    if len(plain) == len(items):            # one collection keeps the back-to-front order
        CV.add_collection(PolyCollection([it[0] * s + o for it in items], facecolors=[it[1] for it in items],
                                         edgecolors=[it[2] for it in items], linewidths=[it[3] for it in items],
                                         zorder=z, joinstyle="round"))
        return
    for i, (P, fc, ec, lw, hatch, ls) in enumerate(items):
        CV.add_patch(Polygon(P * s + o, closed=True, fc=fc, ec=ec, lw=lw, hatch=hatch, ls=ls, zorder=z + i * 1e-5,
                             joinstyle="round"))


def pts(items):
    return np.vstack([it[0] for it in items])


VALUES = {"figure": "Supplementary Fig. Bodies, defects and repairs",
          "all_values": "computed by this script from the body model (lihd.body)",
          "palette": {"body": matplotlib.colors.to_hex(HULL), "added": ADD, "dimension": DCOL}}


# ================================================================ a: every cell type
NAMES = {(2, 1): "triangle", (2, 2): "triangle (inverted)", (3, 1): "tetrahedron", (3, 2): "octahedron",
         (3, 3): "tetrahedron (inverted)", (4, 1): "5-cell", (4, 2): "rectified 5-cell",
         (4, 3): "rectified 5-cell (inverted)", (4, 4): "5-cell (inverted)", (5, 1): "5-simplex",
         (5, 2): "rectified 5-simplex", (5, 3): "birectified 5-simplex", (5, 4): "rectified 5-simplex (inverted)",
         (5, 5): "5-simplex (inverted)"}


def cell_stats(n, k):
    """Vertices, edges (muscles), facets and elements of the type-k cell, with its geometry."""
    ct = L.cell_type(n, k)
    Vi = ct["verts_int"]; Vg = L.embed(Vi, n) * M.CELL_EDGE
    facets = L.cell_facets(n, k, tuple([0] * (n + 1)))
    return dict(d=n, k=k, n_vertices=len(Vi), n_edges=len(ct["edges"]), n_facets=len(facets),
                n_elements=len(ct["simplices"]), hull_volume=float(ConvexHull(Vg).volume),
                Vi=Vi, Vg=Vg, edges=ct["edges"])


def rot3(P):
    """Orthographic view of a 3D cell (yaw then pitch); returns 2D coordinates and depth."""
    ya, pi = np.radians(28), np.radians(-22)
    Rz = np.array([[math.cos(ya), -math.sin(ya), 0], [math.sin(ya), math.cos(ya), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(pi), -math.sin(pi)], [0, math.sin(pi), math.cos(pi)]])
    Q = P @ Rz.T @ Rx.T
    return Q[:, [0, 2]], Q[:, 1]


def proj_plane(n, eps):
    """The Coxeter plane of A_n, tilted by eps towards the first and last lattice-basis vectors."""
    a = 2 * np.pi * np.arange(n + 1) / (n + 1)
    u, w = np.cos(a), np.sin(a)
    H = L.lattice_basis(n)
    p, q = H[:, 0], H[:, -1]
    U = u + eps * p; W = w + eps * math.sqrt(2) * q
    U -= U.mean(); W -= W.mean()
    U /= np.linalg.norm(U); W -= (W @ U) * U; W /= np.linalg.norm(W)
    return U, W


def distinct_counts(P, E, tol=2e-3):
    s = np.ptp(P, 0).max()
    vs = {tuple(np.round(p / s / tol).astype(int)) for p in P}
    segs = {frozenset((tuple(np.round(P[a] / s / tol).astype(int)), tuple(np.round(P[b] / s / tol).astype(int)))) for a, b in E}
    return len(vs), len(segs)


def choose_plane(stats_n, n):
    """Coxeter plane, tilted by the smallest amount that keeps every vertex and edge of every cell type distinct."""
    for eps in (0.0, 0.15, 0.22, 0.3, 0.37, 0.45):
        U, W = proj_plane(n, eps)
        if all(distinct_counts((st["Vi"] - st["Vi"].mean(0)) @ np.stack([U, W], 1), st["edges"]) ==
               (st["n_vertices"], st["n_edges"]) for st in stats_n):
            return U, W, eps
    raise RuntimeError(n)


def cell_xy(st, plane):
    n = st["d"]
    if n == 2:
        P = st["Vg"] - st["Vg"].mean(0); depth = np.zeros(len(P))
    elif n == 3:
        P, depth = rot3(st["Vg"] - st["Vg"].mean(0))
    else:
        P = (st["Vi"] - st["Vi"].mean(0)) @ np.stack(plane, 1); depth = np.zeros(len(P))
    return P / np.abs(P).max(), depth


CW_A = 26.0                                 # column pitch of panel a


def panel_a(x0, y0):
    head(x0, y0, "a", "Every cell type")
    stats = {n: [cell_stats(n, k) for k in range(1, n + 1)] for n in (2, 3, 4, 5)}
    planes = {n: choose_plane(stats[n], n) for n in (4, 5)}
    VALUES["a_cells"] = {}
    cw, rh, r = CW_A, 17.6, 6.3
    lw = {2: 1.3, 3: 1.2, 4: 1.0, 5: 0.9}
    for i, n in enumerate((2, 3, 4, 5)):
        yc = y0 + 11.0 + i * rh
        txt(x0, yc + 1.2, f"{n}D", size=FS_P + 1, color=DCOL[n], va="center")
        for j, st in enumerate([st for st in stats[n] if st["k"] <= (n + 1) / 2]):   # one cell of each mirror pair
            cx = x0 + 15.5 + j * cw
            P, depth = cell_xy(st, planes[n][:2] if n in planes else None)
            Q = P * r + [cx, Y(yc)]
            dn = (depth - depth.min()) / (np.ptp(depth) + 1e-9) if n == 3 else np.zeros(len(P))
            segs = [Q[[a, b]] for a, b in st["edges"]]
            al = [1.0 - 0.55 * 0.5 * (dn[a] + dn[b]) for a, b in st["edges"]]
            rgb = matplotlib.colors.to_rgb(DCOL[n])
            CV.add_collection(LineCollection(segs, colors=[(*rgb, a * (0.85 if n == 5 else 1.0)) for a in al],
                                             linewidths=lw[n], zorder=3, capstyle="round"))
            CV.scatter(Q[:, 0], Q[:, 1], s=4.5 if n <= 3 else 2.2, color=INK, zorder=4, linewidths=0)
            txt(cx, yc + r + 2.9, f"{st['n_edges']} muscles", size=FS_S, ha="center")
            txt(cx - r - 0.6, yc - r + 1.6, str(st["k"]), size=7.0, ha="left")
            VALUES["a_cells"][f"{n}D_k{st['k']}"] = dict(name=NAMES[(n, st["k"])], vertices=st["n_vertices"],
                                                        muscles_edges=st["n_edges"], facets=st["n_facets"],
                                                        elements=st["n_elements"])
    VALUES["a_projection_tilt"] = {n: planes[n][2] for n in (4, 5)}


# ================================================================ b: a genome is a list of cells with shared nodes
def panel_b(x0, y0):
    head(x0, y0, "b", "Genome: a list of cells")
    n = 2
    cells = norm(NB.compact_core(n, 10))
    nd, sp, si = M.build_mesh(n, cells, lift=False)

    def sgn(v):
        return ("$-$" if v < 0 else "") + str(abs(v))
    ytop = y0 + 7.2; lh = 2.55
    txt(x0 + 1.0, ytop, "cell", size=FS_S); txt(x0 + 7.0, ytop, "type", size=FS_S); txt(x0 + 13.6, ytop, "lattice position", size=FS_S)
    for i, (k, t) in enumerate(cells):
        yy = ytop + (i + 1) * lh + 0.3
        txt(x0 + 4.0, yy, str(i + 1), size=FS_S, ha="right")
        txt(x0 + 9.0, yy, str(k), size=FS_S, ha="center")
        txt(x0 + 13.0, yy, "(" + ", ".join(sgn(v) for v in t) + ")", size=FS_S)
    polys = {c: L.embed(cverts(2, c), 2) for c in cells}
    allP = np.vstack(list(polys.values()))
    bx1 = (x0 + 37.0, y0 + 5.5, 34.0, 27.5); bx2 = (x0 + 81.0, y0 + 5.5, 34.0, 27.5)
    s, o = fit(allP, bx1)
    items = [(it[0], tuple(HULL * 0.85), EDGE2D, 0.3, None, "-") for it in items2d(cells)]   # one flat fill
    # exploded: every cell shrunk towards its centre, so its own corners show before they merge into nodes
    items = [((P - P.mean(0)) * 0.80 + P.mean(0), fc, ec, lw, h, ls) for P, fc, ec, lw, h, ls in items]
    draw_items(items, s, o)
    Cn = np.vstack([it[0] for it in items]) * s + o
    CV.scatter(Cn[:, 0], Cn[:, 1], s=5, color=INK, zorder=7, linewidths=0)
    for i, c in enumerate(cells):
        p = polys[c].mean(0) * s + o
        CV.text(p[0], p[1], str(i + 1), fontsize=7.0, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    # corners shared by neighbouring cells become one node, shared edges one muscle
    keys = sorted({tuple(int(v) for v in vv) for c in cells for vv in cverts(2, c)})
    Qn = {kk: L.embed(np.array([kk], float), 2)[0] for kk in keys}
    E = set()
    for c in cells:
        Vc = [tuple(int(v) for v in vv) for vv in cverts(2, c)]
        for a_, b_ in itertools.combinations(Vc, 2):
            E.add(tuple(sorted((a_, b_))))
    assert len(keys) == len(nd) and len(E) == len(sp), (len(keys), len(nd), len(E), len(sp))
    s2, o2 = fit(allP, bx2)
    CV.add_collection(LineCollection([np.array([Qn[a_], Qn[b_]]) * s2 + o2 for a_, b_ in E], colors=EDGE2D,
                                     linewidths=1.1, zorder=3, capstyle="round"))
    Pn = np.array(list(Qn.values())) * s2 + o2
    CV.scatter(Pn[:, 0], Pn[:, 1], s=9, color=INK, zorder=4, linewidths=0)
    ymid = y0 + 5.5 + 13.75
    arrow(x0 + 30.0, x0 + 37.5, ymid); arrow(x0 + 72.0, x0 + 79.5, ymid)
    corners = sum(len(cverts(2, c)) for c in cells)
    txt(bx1[0] + bx1[2] / 2, y0 + 35.6, f"{len(cells)} cells, {corners} corners", size=FS_S, ha="center")
    txt(bx2[0] + bx2[2] / 2, y0 + 35.6, f"{len(nd)} nodes, {len(sp)} muscles", size=FS_S, ha="center")
    VALUES["b_genome"] = dict(cells=[[int(k), list(map(int, t))] for k, t in cells], corners=corners, nodes=len(nd),
                              muscles=len(sp), elements=len(si), source="lihd.body.compact_core(2, 10)")


# ================================================================ c: growth of a newborn from a compact core
C3_AZ, C3_EL = 30, -58
GROWTH_SEED = 11
GROWTH_SIZES = (8, 20, 45, 120)


def panel_c(x0, y0):
    head(x0, y0, "c", "Growth from a core")
    VALUES["c_growth"] = {}
    for row, n in enumerate((2, 3)):
        # each snapshot is a newborn grown to that target with the same random stream (seed 11)
        snaps = {t: norm(NB.grow_newborn(n, t, np.random.default_rng(GROWTH_SEED))) for t in GROWTH_SIZES}
        yb = y0 + 6.0 + row * 19.5
        txt(x0, yb + 9.0, f"{n}D", size=FS_P + 1, color=INK, va="center")
        w = 17.8; hb = 16.0
        if n == 2:
            allP = np.vstack([L.embed(cverts(2, c), 2) for c in snaps[GROWTH_SIZES[-1]]])
            s, _ = fit(allP, (0, 0, w, hb))
        else:
            R = rotmat(C3_AZ, C3_EL)
            big, _ = items3d(snaps[GROWTH_SIZES[-1]], R, (-0.4, 0.5, 0.75))
            s, _ = fit(pts(big), (0, 0, w, hb))
        prev = set()
        for i, t in enumerate(GROWTH_SIZES):
            cells = snaps[t]; added = set(cells) - prev if i else set()
            box = (x0 + 7.5 + i * (w + 1.0), yb + 2.6, w, hb)
            if n == 2:
                items = items2d(cells, style_of={c: "add" for c in added})
            else:
                items, _ = items3d(cells, R, (-0.4, 0.5, 0.75), style_of={c: "add" for c in added})
            P = pts(items); lo, hi = P.min(0), P.max(0)
            o = np.array([box[0] + box[2] / 2, Y(box[1] + box[3] / 2)]) - (lo + hi) / 2 * s
            draw_items(items, s, o)
            txt(box[0] + box[2] / 2, yb + 1.6, f"{len(cells)} cells", size=FS_S, ha="center")
            VALUES["c_growth"][f"{n}D_{t}"] = dict(cells=len(cells), added_since_previous=len(added))
            prev = set(cells)


# ================================================================ d-h: defects and repairs
def cavity2d_example():
    """2D cavity: a ring of triangles around an empty hexagon (b1 = 1)."""
    cs, C = pool(2, 6)
    r = np.linalg.norm(C, axis=1)
    return repaired(2, norm(c for c, x in zip(cs, r) if 0.75 < x < 2.3), "annulus 0.75 < r < 2.3 (lattice units)")


def tunnel3d_example():
    """3D tunnel: a solid torus of tetrahedra and octahedra (b1 = 1). Open at both mouths, so the cavity fill adds
    nothing and every vertex and edge fan is connected: only the homology test sees it."""
    cs, C = pool(3, 6)
    rho = np.hypot(C[:, 0], C[:, 1]); d = np.hypot(rho - 2.0, C[:, 2])
    return repaired(3, norm(c for c, x in zip(cs, d) if x < 0.8), "solid torus, radii 2.0 and 0.8 (lattice units)")


def pilot_champion_example():
    """Champion of a pilot 3D run (not a reported run), evolved before the tunnel test existed: two tunnels."""
    g = json.loads((DATA / "pilot_champion_3D.json").read_text())
    e = repaired(3, norm((k, tuple(t)) for k, t in g["cells"]),
                 "champion of a pilot 3D run (not one of the reported runs); "
                 "data/figures/supp_fig_defects_and_repairs/pilot_champion_3D.json")
    e["pilot_run_fitness_m"] = g["fitness_m"]
    return e


# A one-layer ring of 16 cells (every vertex has first lattice coordinate 0 or 1) whose two ends
# meet only at the vertex (1, 1, -1, -1).
VPINCH_CELLS = [(1, (0, -1, 0, 1)), (1, (0, -1, 1, 0)), (1, (0, 0, -1, 1)), (1, (0, 0, 1, -1)), (1, (0, 1, -1, 0)),
                (1, (0, 1, 0, -1)), (2, (0, -2, 1, 1)), (2, (0, -1, 0, 1)), (2, (0, -1, 1, 0)), (2, (0, 0, -1, 1)),
                (2, (0, 0, 1, -1)), (3, (0, -1, -1, 2)), (3, (0, -1, 0, 1)), (3, (0, -1, 1, 0)), (3, (0, 0, -1, 1)),
                (3, (0, 0, 0, 0))]


def vpinch3d_example():
    """Two ends of a ring of cells that meet corner to corner at one vertex: find_pinches reports exactly one
    pinch, of kind vertex; the pinch brace (repair_pinches) closes it, and the result equals the full build-time
    repair (fill_until_solid_ball)."""
    before = norm(VPINCH_CELLS)
    assert RP.is_connected(3, set(before))
    assert set(RP.fill_cavities(3, before)) == set(before)
    P = RP.find_pinches(3, before)
    assert len(P) == 1 and P[0]["kind"] == "vertex" and len(P[0]["components"]) == 2
    a_, b_ = ({tuple(int(x) for x in v) for v in cverts(3, c)}
              for c in (P[0]["components"][0][0], P[0]["components"][1][0]))
    assert len(P[0]["components"][0]) == len(P[0]["components"][1]) == 1 and len(a_ & b_) == 1
    braced, ok = RP.repair_pinches(3, before); assert ok
    after = norm(braced)
    assert after == norm(RP.fill_until_solid_ball(3, before))
    e = repaired(3, before, "constructed: one-layer ring of 16 lattice cells whose ends meet at one vertex")
    assert e["after"] == after
    e["pinch_vertex"] = [int(x) for x in P[0]["nodes"][0]]
    return e


def vpinch_view(spin=0.0, tilt=25.0):
    """View onto the ring's layer (looking along the layer's normal), turned by `spin` and tipped by `tilt` degrees."""
    P0 = L.embed(np.array([[0, 1, -1, 0], [0, 0, 0, 0], [0, 1, 0, -1]], float), 3)
    nrm = np.cross(P0[0] - P0[1], P0[2] - P0[1]); nrm /= np.linalg.norm(nrm)
    u = P0[0] - P0[1]; u /= np.linalg.norm(u); w = np.cross(nrm, u)
    a, t = np.radians(spin), np.radians(tilt)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return Rx @ Rz @ np.stack([u, w, nrm])


def cavity3d_example(r_in=1.5, r_out=2.5):
    """Thick spherical shell of lattice cells (centre radius r_in < r < r_out) around a hollow (b2 = 1)."""
    cs, C = pool(3, 6)
    r = np.linalg.norm(C, axis=1)
    e = repaired(3, norm(c for c, x in zip(cs, r) if r_in < x < r_out),
                 f"spherical shell {r_in} < r < {r_out} (lattice units)")
    assert e["s_before"]["betti"] == [1, 0, 1, 0] and not e["s_before"]["pinches"]
    return e


def two_3d_cut(b1, b2, e, az, el, cut):
    light = (-0.4, 0.5, 0.75)
    R = rotmat(az, el)
    it2, bc = items3d_cut(cut(e["after"]), e["after"], (), R, light, style_of={c: "add" for c in e["added"]})
    it1, _ = items3d_cut(cut(e["before"]), e["after"], e["added"], R, light, center=bc)
    s = min(fit(pts(it1), (0, 0, b1[2], b1[3]))[0], fit(pts(it2), (0, 0, b2[2], b2[3]))[0])
    P = pts(it2); lo, hi = P.min(0), P.max(0)   # one placement for both, so the two halves line up
    for items, b in ((it1, b1), (it2, b2)):
        o = np.array([b[0] + b[2] / 2, Y(b[1] + b[3] / 2)]) - (lo + hi) / 2 * s
        draw_items(items, s, o)


def blabel(s):
    return r"$\mathit{b}$" + " = (" + ", ".join(str(x) for x in s["betti"][:-1]) + ")"   # b_d is always 0


def pinch_word(s):
    """Edge pinches, plus vertex pinches that are not the end of a pinched edge."""
    edges = [q for q in s["pinches"] if q["kind"] == "edge"]
    ends = {tuple(v) for q in edges for v in q["nodes"]}
    verts = [q for q in s["pinches"] if q["kind"] == "vertex" and tuple(q["nodes"][0]) not in ends]
    w = []
    if edges:
        w.append("pinched edge" if len(edges) == 1 else f"{len(edges)} pinched edges")
    if verts:
        w.append("pinched corner" if len(verts) == 1 else f"{len(verts)} pinched corners")
    return ", ".join(w)


def pair(x0, y0, letter, title, verb, e, draw, after_word, bw=25.5, bh=24.5, gap=8.0):
    head(x0, y0, letter, title)
    b1 = (x0 + 0.5, y0 + 5.5, bw, bh); b2 = (x0 + 0.5 + bw + gap, y0 + 5.5, bw, bh)
    draw(b1, b2)
    arrow(b1[0] + bw + 1.2, b2[0] - 1.2, y0 + 5.5 + bh / 2 + 1.0, verb)
    yl = y0 + 5.5 + bh + 3.2
    p1 = pinch_word(e["s_before"])          # the legend names the pinch; only "no pinch" is written after
    txt(b1[0] + bw / 2, yl, blabel(e["s_before"]), size=FS_S, ha="center")
    txt(b2[0] + bw / 2, yl, blabel(e["s_after"]), size=FS_S, ha="center")
    txt(b2[0] + bw / 2, yl + 2.7, f"+{len(e['added'])} {after_word}" + (", no pinch" if p1 else ""), size=FS_S, ha="center")


def two_2d(b1, b2, e, style_after, ghost=()):
    it1 = items2d(e["before"], ghost=ghost); it2 = items2d(e["after"], style_of=style_after)
    s, _ = fit(np.vstack([pts(it1), pts(it2)]), (0, 0, b1[2], b1[3]))
    P = pts(it2); lo, hi = P.min(0), P.max(0)
    for items, b in ((it1, b1), (it2, b2)):
        o = np.array([b[0] + b[2] / 2, Y(b[1] + b[3] / 2)]) - (lo + hi) / 2 * s
        draw_items(items, s, o)


def two_3d(b1, b2, e, az, el, style_after, rings=(), ring_ms=7.0, caps_front=False, R=None, dots=()):
    """Before and after under one view."""
    light = (-0.4, 0.5, 0.75)
    R1 = R2 = rotmat(az, el) if R is None else R
    it2, bc = items3d(e["after"], R2, light, style_of=style_after)
    it1, _ = items3d(e["before"], R1, light, center=bc)
    if caps_front:                          # caps sit inside the tunnels' throats: drawn in front so they show
        it2 = [it for it in it2 if it[4] is None] + [it for it in it2 if it[4] is not None]
    s = min(fit(pts(it1), (0, 0, b1[2], b1[3]))[0], fit(pts(it2), (0, 0, b2[2], b2[3]))[0])
    res = []
    for items, b in ((it1, b1), (it2, b2)):
        P = pts(items); lo, hi = P.min(0), P.max(0)
        o = np.array([b[0] + b[2] / 2, Y(b[1] + b[3] / 2)]) - (lo + hi) / 2 * s
        draw_items(items, s, o); res.append(o)
    for p in dots:                          # pinched corner, before only
        q = (np.asarray(p) - bc) @ R1.T
        CV.plot(q[0] * s + res[0][0], q[1] * s + res[0][1], "o", ms=5.2, mfc=INK, mec="white", mew=0.8, zorder=9)
    for p in rings:
        q = (np.asarray(p) - bc) @ R1.T
        CV.plot(q[0] * s + res[0][0], q[1] * s + res[0][1], "o", ms=ring_ms, mfc="none", mec=INK, mew=1.4, zorder=9)


CAV_AZ, CAV_EL = 0, -58        # 3D cavity: front view onto the cut face, tilted so the hollow's back wall shows
VP_SPIN, VP_TILT = 0.0, 25.0   # vertex-pinch view
CH_AZ, CH_EL = 15, -90         # view that separates the two tunnel sites of the pilot champion


def panels_defects(y0):
    E = {"d": cavity2d_example(), "e": cavity3d_example(), "f": vpinch3d_example(), "g": tunnel3d_example(),
         "h": pilot_champion_example()}
    xs = (0.5, 61.5, 122.5); rows = (y0, y0 + 41.0)

    e = E["d"]
    pair(xs[0], rows[0], "d", "Cavity, 2D", "fill", e,
         lambda b1, b2: two_2d(b1, b2, e, {c: "add" for c in e["added"]}, ghost=e["added"]), "cells")
    e5 = E["e"]
    half = lambda cells: [c for c in cells if centroid(3, c)[1] > -0.05]
    pair(xs[1], rows[0], "e", "Cavity, 3D, cut open", "fill", e5,
         lambda b1, b2: two_3d_cut(b1, b2, e5, CAV_AZ, CAV_EL, half), "cells")
    VALUES["e_added_in_cut_half"] = sum(1 for c in e5["added"] if c in set(half(e5["added"])))
    VALUES["e_view"] = dict(az=CAV_AZ, el=CAV_EL, cut="cells with centre y > -0.05 (half body)")
    e3 = E["f"]
    vdot = [L.embed(np.array([e3["pinch_vertex"]], float), 3)[0]]
    pair(xs[2], rows[0], "f", "Pinch, 3D", "brace", e3,
         lambda b1, b2: two_3d(b1, b2, e3, 0, 0, {c: "add" for c in e3["added"]}, R=vpinch_view(VP_SPIN, VP_TILT),
                               dots=vdot), "cell")
    VALUES["f_view"] = dict(spin=VP_SPIN, tilt=VP_TILT, about="looking along the normal of the ring's lattice layer")
    e4 = E["g"]
    pair(xs[0], rows[1], "g", "Tunnel, 3D", "cap", e4,
         lambda b1, b2: two_3d(b1, b2, e4, 20, -52, {c: "cap" for c in e4["added"]}), "cap cells", bw=26.5, bh=36.0)
    e6 = E["h"]
    # each tunnel is closed by one of the two octahedral caps (adding either alone leaves b1 = 1): ring each
    octs = [c for c in e6["added"] if c[0] == 2]
    for o_ in octs:
        assert RP.betti_numbers(3, norm(list(e6["before"]) + [o_]))[1] == 1
    pair(xs[1], rows[1], "h", "Pilot champion, 3D, two tunnels", "cap", e6,
         lambda b1, b2: two_3d(b1, b2, e6, CH_AZ, CH_EL, {c: "cap" for c in e6["added"]},
                               rings=[centroid(3, c) for c in octs], ring_ms=6.0, caps_front=True),
         "cap cells", bw=52.0, bh=36.0, gap=9.0)
    keys = {"d": "d_2d_cavity", "e": "e_3d_cavity_shell", "f": "f_3d_pinch", "g": "g_3d_tunnel", "h": "h_3d_pilot_champion"}
    VALUES["defects"] = {}
    for k, e in E.items():
        VALUES["defects"][keys[k]] = dict(
            betti_before=e["s_before"]["betti"], betti_after=e["s_after"]["betti"],
            pinches_before=[q["kind"] for q in e["s_before"]["pinches"]], pinches_after=len(e["s_after"]["pinches"]),
            cells_before=len(e["before"]), cells_added=len(e["added"]), cavity_fill_added=e["cavity_fill_added"],
            repair=("cap at build time (not stored)" if k in ("g", "h") else "added to the genome"),
            source=e["source"])
    VALUES["defects_view_champion"] = dict(az=CH_AZ, el=CH_EL)
    return rows[1] + 5.5 + 36.0 + 6.5


def legend(y):
    x = 0.8
    txt(x, y + 0.2, "d–h", size=FS_S, va="center"); x += 7.5

    def sw(x, fc, ec, hatch=None, lw=0.4, ls="-"):
        CV.add_patch(Rectangle((x, Y(y) - 1.0), 2.6, 2.6, fc=fc, ec=ec, lw=lw, hatch=hatch, ls=ls, zorder=5))
    sw(x, ADD, EDGE2D); txt(x + 3.6, y + 0.2, "added to the genome", size=FS_S, va="center")
    x += 32
    sw(x, "white", ADD, "/////"); txt(x + 3.6, y + 0.2, "added when the body is built", size=FS_S, va="center")
    x += 43.5
    sw(x, "white", ADD, None, 0.7, (0, (2.0, 1.2))); txt(x + 3.6, y + 0.2, "cells to be filled", size=FS_S, va="center")
    x += 28.5
    sw(x, CUT_FC, CUT_EC, None, 0.4); txt(x + 3.6, y + 0.2, "cut face", size=FS_S, va="center")
    x += 17.5
    CV.plot(x + 1.3, Y(y) + 0.3, "o", ms=5.2, mfc=INK, mec="white", mew=0.8)
    txt(x + 3.6, y + 0.2, "pinched corner", size=FS_S, va="center")
    x += 26.5
    CV.plot(x + 1.3, Y(y) + 0.3, "o", ms=6.5, mfc="none", mec=INK, mew=1.2)
    txt(x + 3.6, y + 0.2, "tunnels", size=FS_S, va="center")


def main():
    panel_a(0.5, 0.5)
    panel_b(66.0, 0.5)
    panel_c(101.0, 38.5)
    yend = panels_defects(83.0)
    legend(yend + 3.5)
    stem = paths.output_path(NAME)
    fig.savefig(f"{stem}.pdf"); fig.savefig(f"{stem}.png", dpi=300, facecolor="white")
    VALUES["height_mm"] = H_MM
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(VALUES, indent=1, default=float))
    for p in (f"{stem}.pdf", f"{stem}.png", paths.output_path(f"{NAME}_values.json")):
        print("wrote", p)


if __name__ == "__main__":
    main()
