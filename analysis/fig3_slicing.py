"""Fig. 3: slicing a body along a hidden axis.

Fig. 3 as printed in the paper is data/figures/fig3_slicing/fig3_slicing.pdf. This script draws
its 4D and 5D rows from the data:

- 4D hypersphere: a 4-ball of radius 1 m resting on the floor, cut at four values of y; each cut
  is a 3-ball of radius sqrt(1 - y^2), drawn in x, z, w (w up). Pure geometry, exact.
- 4D evolved: the champion of the main run 4D seed 2718 at its drawn frame, cut at 20, 40, 60
  and 80 % of its extent along y (labelled from its lowest y); each cut is the 3D solid the
  hyperplane leaves, drawn in x, z, w.
- 5D hypersphere: a 5-ball, cut along y; each cut is a 4-ball, seen in x, w, v (v up) with z as
  colour (its visible surface has z = 0, so it has one colour).
- 5D evolved: the champion of the main run 5D seed 42 (frame of t = 6.14 s), cut along y; each cut
  is a 4D body, drawn in x, w, v with z as colour.

A cut is exact: every boundary facet of the body's elements is intersected with the hyperplane
y = c (edges crossing the plane give the vertices), which gives the boundary of the section.
Bodies are drawn after the heading rotation (travel along +x) with analysis/common/draw_body.py.

Inputs: data/figures/champion_poses/main/4D_seed2718, main/5D_seed42.
Outputs: outputs/fig3_slicing_method.{pdf,png}, outputs/fig3_slicing_method_values.json
(the published figure itself: data/figures/fig3_slicing/fig3_slicing.pdf).
Run: python analysis/fig3_slicing.py   (about 2 minutes on a CPU; no simulator)
"""
import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import draw_body as DB  # noqa: E402
from analysis.common import paths, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1b2430"
MM = 1 / 25.4
FRACTIONS = (0.2, 0.4, 0.6, 0.8)        # cut positions, as fractions of the extent along the cut axis
CUT_AXIS = 1                            # y
TW, TH = 600, 450                       # tile size in pixels
FLOOR = dict(shadow=DB.SHADOW_OPACITY, grid=dict(half_width=0.0022, side_fade=0.12), grid_over_shadow=True)


# ------------------------------------------------------------------ exact sections
def cut_polygons(q, cells, axis, c):
    """Polygons (lists of d-dimensional points) of the boundary of the section {q[axis] = c} of a complex.

    Every tetrahedral face of every boundary facet is cut by the hyperplane: a 1|3 split of its
    vertices gives a triangle, a 2|2 split a quadrilateral. Together they cover the section's boundary."""
    fc = Counter()
    for s in cells:
        s = sorted(int(v) for v in s)
        for i in range(len(s)):
            fc[tuple(s[:i] + s[i + 1:])] += 1
    facets = [f for f, n in fc.items() if n == 1]
    tets = set()
    for f in facets:
        tets.update(itertools.combinations(f, 4))
    f_val = q[:, axis] - c
    polys = []
    for t in tets:
        below = [v for v in t if f_val[v] < 0]; above = [v for v in t if f_val[v] >= 0]
        if not below or not above:
            continue

        def x(a, b):
            s = f_val[a] / (f_val[a] - f_val[b])
            return q[a] + s * (q[b] - q[a])
        if len(below) == 1 or len(above) == 1:
            lone, rest = (below[0], above) if len(below) == 1 else (above[0], below)
            polys.append([x(lone, r) for r in rest])
        else:
            (p_, q_), (r_, s_) = below, above
            polys.append([x(p_, r_), x(p_, s_), x(q_, s_), x(q_, r_)])
    return polys


def triangulate(polys):
    """Fan triangulation of convex polygons: vertices (V, d) and triangles (T, 3)."""
    P, T = [], []
    for poly in polys:
        i0 = len(P); P.extend(poly)
        for j in range(1, len(poly) - 1):
            T.append((i0, i0 + j, i0 + j + 1))
    return np.array(P, float), np.array(T, int)


def sphere_mesh(r, centre, n=3):
    """Triangles of a sphere of radius r (subdivided icosahedron)."""
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(n):
        mid = {}; F2 = []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                v = V[a] + V[b]; V.append(v / np.linalg.norm(v)); mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V) * r + np.asarray(centre, float), np.array(F, int)


# ------------------------------------------------------------------ drawing
def draw(P3, tris, colour="solid", attrs=None, ref_R=None, ww=None):
    """One tile: a body or section drawn with the camera distance of ``ref_R`` and the window width ``ww``."""
    R = DB.body_radius(P3)
    cam = DB.body_camera(P3, ref_R or R)
    win, _ = DB.body_window(P3, cam, TW / TH, ww=ww)
    return DB.to_uint8(DB.shade_body(P3, tris, cam, win, TW, TH, colour=colour, attrs=attrs, R=R, floor=FLOOR))


def scale_of(P3, ref_R):
    """Window width this body alone would need under the camera of ``ref_R``."""
    cam = DB.body_camera(P3, ref_R)
    return DB.body_window(P3, cam, TW / TH)[1]


def body_rows():
    """The two evolved bodies, after the heading rotation: (row label, kind, nodes, cells, drawn axes, colour axis, source)."""
    rows = []
    # 4D evolved: cut along y, drawn x, z, w
    p = DB.load_poses("main", 4, 2718); k = p.meta["frames"]["gallery"]
    q, _ = DB.heading_rotation(p.nodes(k), p.travel, (0, 1))
    rows.append(("4D", "evolved", q, p.cells, [0, 2, 3], None, f"main/4D_seed2718, frame {k} (t = {p.time[k]:.2f} s)"))
    # 5D evolved: cut along y, drawn x, w, v, colour z
    p = DB.load_poses("main", 5, 42); k = p.meta["frames"]["slicing"]
    q, _ = DB.heading_rotation(p.nodes(k), p.travel, (0, 1))
    rows.append(("5D", "evolved", q, p.cells, [0, 3, 4], 2, f"main/5D_seed42, frame {k} (t = {p.time[k]:.2f} s)"))
    return rows


def build(out_stem):
    vals = dict(figure="method of Fig. 3 (the published figure is the stored PDF)", rows=[])
    panels = []                       # (row label, [(image, caption)])
    for dim_lab, kind, q, cells, geo, col_ax, src in body_rows():
        lo, hi = q[:, CUT_AXIS].min(), q[:, CUT_AXIS].max()
        cuts = [lo + f * (hi - lo) for f in FRACTIONS]
        uncut = q[:, geo]
        tri_all = DB.boundary_triangles(cells)
        R0 = DB.body_radius(uncut)
        sec = []
        for c in cuts:
            P, T = triangulate(cut_polygons(q, cells, CUT_AXIS, c))
            sec.append((P, T))
        ww = max([scale_of(uncut, R0)] + [scale_of(P[:, geo], R0) for P, _ in sec])
        if col_ax is None:
            imgs = [draw(uncut, tri_all, ref_R=R0, ww=ww)] + [draw(P[:, geo], T, ref_R=R0, ww=ww) for P, T in sec]
        else:
            rng = np.percentile(q[:, col_ax] - q[:, col_ax].mean(), [2, 98])
            att = lambda X: np.clip((X[:, col_ax] - q[:, col_ax].mean() - rng[0]) / (rng[1] - rng[0]), 0, 1)[:, None]
            imgs = [draw(uncut, tri_all, "ramp", att(q), R0, ww)] + [draw(P[:, geo], T, "ramp", att(P), R0, ww) for P, T in sec]
        caps = ["uncut"] + [f"{DB.axis_letter(CUT_AXIS).lower()} = {c - lo:.2f}" for c in cuts]   # measured from the body's lowest y
        panels.append((f"{dim_lab}\n{kind}", list(zip(imgs, caps))))
        vals["rows"].append(dict(row=f"{dim_lab} {kind}", source=src, drawn=[DB.axis_letter(a) for a in geo],
                                 colour=None if col_ax is None else DB.axis_letter(col_ax),
                                 cut_axis=DB.axis_letter(CUT_AXIS), cuts_m=[round(c, 4) for c in cuts],
                                 cuts_from_lowest_m=[round(c - lo, 4) for c in cuts],
                                 section_triangles=[int(len(T)) for _, T in sec]))
        print("cut", dim_lab, kind, [len(T) for _, T in sec], flush=True)
    # hyperspheres: a d-ball of radius 1 m on the floor; the cut at y = c is a (d-1)-ball of radius sqrt(1 - c^2)
    for dim_lab, colour in (("4D", "solid"), ("5D", "ramp")):
        cuts = [-1 + f * 2 for f in FRACTIONS]
        unit = sphere_mesh(1.0, (0, 0, 1.0))[0]
        R1 = DB.body_radius(unit); ww1 = scale_of(unit, R1)
        imgs = []
        for c in [0.0] + cuts:
            V, F = sphere_mesh((1 - c * c) ** 0.5, (0, 0, 1.0))
            att = np.full((len(V), 1), 0.5) if colour == "ramp" else None     # the visible surface has z = 0: mid colour
            imgs.append(draw(V, F, colour, att, ref_R=R1, ww=ww1))
        caps = ["uncut"] + [f"y = {c:.2f}" for c in cuts]
        panels.insert(0 if dim_lab == "4D" else 2, (f"{dim_lab}\nhypersphere", list(zip(imgs, caps))))
        vals["rows"].append(dict(row=f"{dim_lab} hypersphere", radius_m=1.0, cuts_m=cuts,
                                 section_radius_m=[round((1 - c * c) ** 0.5, 4) for c in cuts]))
    Wmm, lab = 183.0, 18.0
    tw = (Wmm - lab) / 5; th = tw * TH / TW; cap = 4.0
    Hmm = len(panels) * (th + cap) + 2.0
    fig = plt.figure(figsize=(Wmm * MM, Hmm * MM), facecolor="white")
    for r, (rl, tiles) in enumerate(panels):
        ytop = Hmm - 1.0 - r * (th + cap)
        d = int(rl[0])
        fig.text(1.0 / Wmm, (ytop - th / 2) / Hmm, rl, fontsize=8, fontweight="bold", color=style.DIM_COLOURS[d], va="center")
        for i, (img, c) in enumerate(tiles):
            ax = fig.add_axes([(lab + i * tw) / Wmm, (ytop - th) / Hmm, tw / Wmm, th / Hmm]); ax.set_axis_off()
            ax.imshow(img, interpolation="lanczos")
            fig.text((lab + (i + 0.5) * tw) / Wmm, (ytop - th - 0.3) / Hmm, c, fontsize=7, ha="center", va="top", color=INK)
    fig.savefig(str(out_stem) + ".pdf", dpi=300, facecolor="white")
    fig.savefig(str(out_stem) + ".png", dpi=200, facecolor="white")
    plt.close(fig)
    Path(str(out_stem) + "_values.json").write_text(json.dumps(vals, indent=1))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", str(out_stem) + ext)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=paths.output_path("fig3_slicing_method"))
    a = ap.parse_args()
    style.apply()
    plt.rcParams.update({"font.size": 7})
    build(a.out)


if __name__ == "__main__":
    main()
