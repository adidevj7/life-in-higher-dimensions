"""Supplementary Fig. "Cross-sections" (Supplementary S3): the two organisms of "From four and five sides", each cut
at four values of y.

The same two rolling-penalised champions (4D seed 42, 5D seed 7) at the same frame as Supplementary Fig. "From four
and five sides" (greatest length along travel between 4 and 6 s while touching the ground), after the heading
rotation (travel along +x). Both are cut along y at one, two, three and four fifths of the body's node extent on y,
measured from its lowest value on y.
a-d: the 4D organism. Each cut is a 3D solid, drawn in x, z, w (w up; the view of panel b of "From four and five
     sides") and given one flat colour: the colour of its y on the 4D ramp of that panel (body centre +- 1 m).
e-h: the 5D organism. Each cut is a 4D body, drawn in x, w, v (v up; the view of panel e) with z as colour, the ramp
     spanning the body's own z extent at this frame.
At the left of each row, the whole body as drawn in "From four and five sides" (panel b or e) at half the scale of
the cuts; under each row, a strip of y showing where the cuts are (and, in 4D, their colour); in 5D also the z key.

A cut is exact: every boundary facet of the body's elements that straddles the hyperplane y = c is cut along its
edges (float64). In 4D each cut facet gives a triangle or a quadrilateral of the closed surface of the 3D section; in
5D each of the five tetrahedral faces of a cut facet gives a 2-face of the 4D section, and the z-buffer shows the
outer ones. A node exactly on the plane counts as above it. The script asserts that every section vertex lies on the
plane, that two independent counts of the cut boundary facets agree, that every surface element of a section is
paired (closed sections), and that the section sizes integrated over y equal the body's volume (to 1 %). It also
measures the size of every cut (the S3 numbers: the two inner 4D cuts 0.92 and 0.85 m^3, the outer two 0.09 and
0.25 m^3; the inner 5D cuts about ten times the outer ones) and its number of pieces; these go to the values file
under "text_numbers".

The slicing rule is that of fig3_slicing.py (same tie rule, cut along y), written here with shared section vertices
and one polygon id per section face, so that the faint edges are drawn between section faces only (not along the
diagonal that splits a quadrilateral). The shading is that of analysis/common/draw_body.py, with three settings of
this figure: the size that sets the edge, crease, occlusion and shadow scales is the whole body's (so the four cuts
of a row are drawn alike), and the 5D row has weaker occlusion darkening (0.25 instead of 0.55), highlight (x0.85)
and edge darkening (0.07 instead of 0.14).

Inputs: data/figures/champion_poses/rolling_penalised/{4D_seed42,5D_seed7} (drawn frame and elements).
Outputs: outputs/supp_fig_cross_sections.{pdf,png}, outputs/supp_fig_cross_sections_values.json.
Run: python analysis/supp_fig_cross_sections.py   (about 6 minutes on a CPU, most of it the volume check;
     --ngrid sets its number of cuts; no simulator)
"""
import argparse
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import draw_body as DB  # noqa: E402
from analysis.common import paths, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

CHAMPIONS = {4: ("rolling_penalised", 42), 5: ("rolling_penalised", 7)}
CUT_AXIS = 1                                    # y, in both dimensions
DRAW = {4: (0, 2, 3), 5: (0, 3, 4)}             # drawn axes: 4D x z w (panel b of "From four and five sides"), 5D x w v (e)
COLOUR_AXIS = {4: None, 5: 2}                   # 5D: z is shown as colour
VIEWS = {4: [(0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2)],              # the views of "From four and five sides": they set
         5: [(0, 3, 4), (0, 1, 4), (0, 2, 4), (0, 2, 3), (1, 2, 3)]}   # the camera distance and window of the drawn view
COL_M = 1.0                                     # m, half range of the hidden-axis colours of "From four and five sides"
GRID = dict(half_width=0.0015, side_fade=0.10)
ROW_STYLE = {4: dict(occ=0.55, hi_mix=1.0, edges=0.14), 5: dict(occ=0.25, hi_mix=0.85, edges=0.07)}
BASE_W, BASE_H = 1200, 900                      # pixels of the whole-body view
BASE_PW = (170.0 - 3 * 1.2) / 4                 # mm: the printed width of that view at the reference scale
TOL_PLANE = 1e-9
INK = "#222222"
MM = 1 / 25.4


# ------------------------------------------------------------------ exact sections
def boundary_facets(cells):
    """Boundary facets (faces of one element only, sorted node ids) and the number of faces in more than two elements."""
    s = np.sort(np.asarray(cells, np.int64), 1)
    fa = np.stack([np.delete(s, i, 1) for i in range(s.shape[1])], 1).reshape(-1, s.shape[1] - 1)
    u, cnt = np.unique(fa, axis=0, return_counts=True)
    return u[cnt == 1], int((cnt > 2).sum())


def above(sv):
    """A node exactly on the plane counts as above it."""
    return sv >= 0


def straddles(idx, pos):
    p = pos[idx]
    return p.any(1) & (~p).any(1)


def crossing(q, s, i, j):
    t = s[i] / (s[i] - s[j])
    return q[i] + t * (q[j] - q[i])


def tet_polygon(v, pos):
    """Edges (i, j) that the plane crosses in a straddling tetrahedron, in cyclic order (triangle or quadrilateral)."""
    neg = [a for a in v if not pos[a]]; pp = [a for a in v if pos[a]]
    if len(neg) == 1 or len(pp) == 1:
        lone, many = (neg[0], pp) if len(neg) == 1 else (pp[0], neg)
        return [(lone, m) for m in many]
    return [(neg[0], pp[0]), (neg[0], pp[1]), (neg[1], pp[1]), (neg[1], pp[0])]


def edge_key(e):
    return (min(e), max(e))


def ridge_structure(cells, facets):
    """Multiplicity of every boundary ridge (number of boundary facets that contain it) and, where it is not 2, the
    number of fans of elements round it (elements linked when they share a facet). A closed boundary has even
    multiplicity everywhere; 2 x fans > 2 is a pinch (two parts of the solid meeting only along that ridge)."""
    D = cells.shape[1] - 1
    rc = Counter()
    for f in facets:
        for r in itertools.combinations(sorted(int(a) for a in f), D - 1):
            rc[r] += 1
    odd = {r for r, m in rc.items() if m != 2}
    cells_of = defaultdict(list)
    for cell in cells:
        cs = sorted(int(a) for a in cell)
        for r in itertools.combinations(cs, D - 1):
            if r in odd:
                cells_of[r].append(cs)
    fans = {}
    for r in odd:
        cl = cells_of[r]; par = list(range(len(cl)))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for i, j in itertools.combinations(range(len(cl)), 2):
            if len(set(cl[i]) & set(cl[j])) == D:
                par[find(i)] = find(j)
        fans[r] = len({find(a) for a in range(len(cl))})
    return rc, fans


def section(q, c, facets, rc):
    """Boundary of the section y = c: vertices (edge key -> point), polygons (lists of edge keys) and checks. Every
    surface element of the section (4D: polygon edge; 5D: 2-face) is the cut of one boundary ridge; its count over the
    cut facets is compared with that ridge's multiplicity."""
    D = q.shape[1]
    s = q[:, CUT_AXIS] - c
    pos = above(s)
    cut = facets[straddles(facets, pos)]
    verts = {}

    def V(e):
        e = edge_key(e)
        if e not in verts:
            verts[e] = crossing(q, s, e[0], e[1])
        return e

    polys, chk = [], {}
    if D == 4:
        cnt = Counter()
        for f in cut:
            pg = [V(e) for e in tet_polygon(list(f), pos)]
            polys.append(pg)
            for a, b in zip(pg, pg[1:] + pg[:1]):
                cnt[tuple(sorted(set(a) | set(b)))] += 1
        chk["surface_edges"] = len(cnt)
        chk["surface_edges_in_pinches"] = int(sum(1 for v in cnt.values() if v != 2))
        chk["surface_edges_unpaired"] = int(sum(1 for v in cnt.values() if v % 2))
    else:
        cnt = Counter(); first = {}; open_cells = 0
        for f in cut:
            f = list(f); ec = Counter()
            for drop in range(5):
                tet = f[:drop] + f[drop + 1:]
                if not straddles(np.array([tet]), pos)[0]:
                    continue
                pg = [V(e) for e in tet_polygon(tet, pos)]
                key = tuple(sorted(int(a) for a in tet))
                cnt[key] += 1
                first.setdefault(key, pg)
                for a, b in zip(pg, pg[1:] + pg[:1]):
                    ec[tuple(sorted((a, b)))] += 1
            open_cells += int(any(v != 2 for v in ec.values()))
        polys = list(first.values())
        chk["surface_2faces"] = len(polys)
        chk["surface_2faces_in_pinches"] = int(sum(1 for v in cnt.values() if v != 2))
        chk["surface_2faces_unpaired"] = int(sum(1 for v in cnt.values() if v % 2))
        chk["cut_facets_not_closed"] = open_cells
    chk["counts_equal_ridge_multiplicity"] = bool(all(cnt[k] == rc[k] for k in cnt))
    P = np.array([verts[k] for k in verts]) if verts else np.zeros((0, D))
    chk["cut_boundary_facets"] = int(len(cut))
    chk["max_abs_y_minus_c"] = float(np.abs(P[:, CUT_AXIS] - c).max()) if len(P) else 0.0
    chk["min_abs_node_distance_to_plane"] = float(np.abs(s).min())
    return verts, polys, chk


def cut_facets_by_elements(cells, q, c):
    """Second, independent count: the straddling faces of every straddling element, kept if they occur once."""
    pos = (q[:, CUT_AXIS] - c) >= 0
    cnt = Counter()
    for sv in cells:
        sv = sorted(int(a) for a in sv)
        sp = [pos[a] for a in sv]
        if all(sp) or not any(sp):
            continue
        for i in range(len(sv)):
            fp = sp[:i] + sp[i + 1:]
            if any(fp) and not all(fp):
                cnt[tuple(sv[:i] + sv[i + 1:])] += 1
    return {k for k, v in cnt.items() if v == 1}


def section_size(cells, q, c, pieces=False):
    """(d-1)-volume of the section y = c (sum over cut elements of the convex hull of their edge crossings, y left
    out) and, optionally, its pieces: cut elements linked through a shared cut face ("pieces") or through any shared
    cut edge ("pieces_touching_merged": pieces that touch at a point or along a line count as one)."""
    D = q.shape[1]
    s = q[:, CUT_AXIS] - c; pos = above(s)
    cutc = cells[straddles(cells, pos)]
    keep = [a for a in range(D) if a != CUT_AXIS]
    tot, degen = 0.0, 0
    for cell in cutc:
        pts = np.array([crossing(q, s, i, j) for i, j in itertools.combinations(cell, 2) if pos[i] != pos[j]])[:, keep]
        try:
            tot += ConvexHull(pts).volume
        except Exception:                              # flat hull: zero volume
            degen += 1
    out = dict(size=tot, cut_elements=int(len(cutc)), flat_elements=degen)
    if pieces:
        par = list(range(len(cutc)))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        owner = {}
        for ci, cell in enumerate(cutc):
            cs = sorted(int(a) for a in cell)
            for i in range(len(cs)):
                fc = tuple(cs[:i] + cs[i + 1:])
                if not (any(pos[a] for a in fc) and not all(pos[a] for a in fc)):
                    continue
                if fc in owner:
                    par[find(ci)] = find(owner[fc])
                else:
                    owner[fc] = ci
        out["pieces"] = len({find(a) for a in range(len(cutc))})
        own_e = {}
        for ci, cell in enumerate(cutc):
            for i, j in itertools.combinations(sorted(int(a) for a in cell), 2):
                if pos[i] == pos[j]:
                    continue
                if (i, j) in own_e:
                    par[find(ci)] = find(own_e[(i, j)])
                else:
                    own_e[(i, j)] = ci
        out["pieces_touching_merged"] = len({find(a) for a in range(len(cutc))})
    return out


def element_volumes(cells, q):
    P = q[np.asarray(cells)]
    return np.abs(np.linalg.det(P[:, 1:] - P[:, :1])) / math.factorial(q.shape[1])


def triangulate(polys, verts):
    """Fan triangulation of the section polygons over the shared vertices; also the polygon id of each triangle."""
    keys = list(verts.keys()); ix = {k: i for i, k in enumerate(keys)}
    P = np.array([verts[k] for k in keys])
    tris, tp = [], []
    for pi, pg in enumerate(polys):
        for m in range(1, len(pg) - 1):
            tris.append((ix[pg[0]], ix[pg[m]], ix[pg[m + 1]])); tp.append(pi)
    return P, np.array(tris, int), np.array(tp, int)


# ------------------------------------------------------------------ bodies and checks
def load_body(D):
    camp, seed = CHAMPIONS[D]
    p = DB.load_poses(camp, D, seed)
    k = p.meta["frames"]["gallery"]
    q, angle = DB.heading_rotation(p.nodes(k), p.travel, (0, 1))
    return dict(D=D, seed=seed, poses=p, k=k, time=p.time[k], angle=angle, q=q, cen=q.mean(0),
                cells=np.asarray(p.cells, np.int64))


def analyse(B, ngrid):
    """Cut positions, the eight sections with their checks (asserted), and the volume check."""
    D, q, cells = B["D"], B["q"], B["cells"]
    facets, nonmanifold = boundary_facets(cells)
    rc, fans = ridge_structure(cells, facets)
    assert all(m == 2 * fans[r] for r, m in rc.items() if m != 2), "a ridge multiplicity other than 2 that is not a pinch"
    y = q[:, CUT_AXIS]; ymin, ymax = float(y.min()), float(y.max()); cy = float(B["cen"][CUT_AXIS])
    cuts = [ymin + k / 5 * (ymax - ymin) for k in (1, 2, 3, 4)]
    rows, B["sections"] = [], []
    for c in cuts:
        verts, polys, chk = section(q, c, facets, rc)
        pos = above(q[:, CUT_AXIS] - c)
        set_a = set(map(tuple, facets[straddles(facets, pos)].tolist()))
        set_b = cut_facets_by_elements(cells, q, c)
        cs = section_size(cells, q, c, pieces=True)
        P = np.array(list(verts.values())); up = D - 1
        row = dict(c_from_y_min=c - ymin, c_about_centre=c - cy, **chk, cut_boundary_facets_second_count=len(set_b),
                   facet_sets_equal=bool(set_a == set_b), section_vertices=len(verts), surface_polygons=len(polys),
                   cut_elements=cs["cut_elements"], flat_elements=cs["flat_elements"], pieces=cs["pieces"],
                   pieces_touching_merged=cs["pieces_touching_merged"], section_size=cs["size"], size_unit=f"m^{D - 1}",
                   extent_x=float(np.ptp(P[:, 0])), extent_up=float(np.ptp(P[:, up])))
        if COLOUR_AXIS[D] is not None:
            zr = P[:, COLOUR_AXIS[D]] - B["cen"][COLOUR_AXIS[D]]
            row["z_about_centre_min"], row["z_about_centre_max"] = float(zr.min()), float(zr.max())
        rows.append(row)
        B["sections"].append((verts, polys))
        print(f"  {D}D cut at y = {c - ymin:.3f} m from the lowest node: {chk['cut_boundary_facets']} facets, "
              f"{cs['pieces_touching_merged']} piece(s), size {cs['size']:.4f}", flush=True)
    for r in rows:
        assert r["max_abs_y_minus_c"] < TOL_PLANE, r
        assert r["cut_boundary_facets"] == r["cut_boundary_facets_second_count"] and r["facet_sets_equal"], r
        assert r["counts_equal_ridge_multiplicity"], r
        if D == 4:
            assert r["surface_edges_unpaired"] == 0, r
        else:
            assert r["surface_2faces_unpaired"] == 0 and r["cut_facets_not_closed"] == 0, r
    v_total = float(element_volumes(cells, q).sum())
    gy = np.linspace(ymin, ymax, ngrid)
    v_int = float(np.trapezoid([section_size(cells, q, c)["size"] for c in gy], gy))
    vc = dict(body_volume=v_total, integrated_section_size=v_int, relative_error=(v_int - v_total) / v_total, cuts=ngrid)
    print(f"  {D}D volume {v_total:.5f}, sections integrated {v_int:.5f}, relative error {vc['relative_error']:+.1e}", flush=True)
    assert abs(vc["relative_error"]) < 0.01, vc
    return dict(elements=int(len(cells)), boundary_facets=int(len(facets)), faces_in_more_than_two_elements=nonmanifold,
                boundary_ridge_multiplicity={str(k): v for k, v in sorted(Counter(rc.values()).items())},
                y_extent=ymax - ymin, y_about_centre=[ymin - cy, ymax - cy],
                cuts_from_y_min=[c - ymin for c in cuts], cuts_about_centre=[c - cy for c in cuts],
                z_about_centre=[float(q[:, 2].min() - B["cen"][2]), float(q[:, 2].max() - B["cen"][2])],
                per_cut=rows, volume_check=vc)


# ------------------------------------------------------------------ drawing
def view_coords(q, c, up):
    """Drawn coordinates; a third axis that is not the vertical is shifted so its lowest node is at 0."""
    P3 = q[:, list(c)].copy()
    if c[2] != up:
        P3[:, 2] -= P3[:, 2].min()
    return P3


def whole_body_view(B):
    """Camera, window, body size and the window of the drawn view as in "From four and five sides": one camera
    distance and window size from all views of the body, the window centred on this view."""
    D = B["D"]; up = D - 1; q = B["q"]
    Ps = [view_coords(q, c, up) for c in VIEWS[D]]
    Rref = max(DB.body_radius(P) for P in Ps)
    cams, spans = [], []
    for P in Ps:
        cam = DB.body_camera(P, Rref)
        sx, sy, _ = cam.proj(P)
        cams.append(cam); spans.append((sx.min(), sx.max(), sy.min(), sy.max()))
    AR = BASE_W / BASE_H
    ww = max(max((s[1] - s[0]) / 0.90 for s in spans), max((s[3] - s[2]) / 0.88 * AR for s in spans)); hh = ww / AR
    vi = VIEWS[D].index(DRAW[D])
    s, cam, P = spans[vi], cams[vi], Ps[vi]
    cx, cy = 0.5 * (s[0] + s[1]), 0.5 * (s[2] + s[3]) - 0.02 * hh
    return cam, (cx - ww / 2, cx + ww / 2, cy - hh / 2, cy + hh / 2), DB.body_radius(P)


def shade_cut(P3, tris, attrs, cam, win, W, H, R, tri_poly, occ, hi_mix, edges, ss=2):
    """Image of the sections of one cut: DB.shade_body with the ramp colour, the whole body's size R, edges between
    section polygons only, and this figure's occlusion, highlight and edge settings; grid under the shadow."""
    sx, sy, dep = cam.proj(P3)
    Wp, Hp = W * ss, H * ss
    ib, zb, ab = DB.rasterise(sx, sy, dep, tris, win, Wp, Hp, attrs)
    cov = ib >= 0
    kk = DB.shade_triangles(P3, tris, cam)
    kpix = np.where(cov, kk[np.maximum(ib, 0)], 0.0)[..., None] * hi_mix
    idx = np.clip((ab[..., 0] * 255).astype(int), 0, 255)
    col = DB.RAMP_LO[idx] + (DB.RAMP_HI[idx] - DB.RAMP_LO[idx]) * kpix
    depn = np.where(cov, zb, 0).astype(np.float32); sig = 0.012 * Wp
    avg = ndimage.gaussian_filter(depn, sig) / np.maximum(ndimage.gaussian_filter(cov.astype(np.float32), sig), 1e-4)
    col = col * (1 - occ * np.clip((avg - zb) / (0.25 * R), 0, 1) * cov)[..., None]
    pid = np.where(cov, tri_poly[np.maximum(ib, 0)], -1)
    e = np.zeros_like(cov)
    for dy, dx in ((0, 1), (1, 0)):
        b = np.roll(np.roll(pid, -dy, 0), -dx, 1); zb2 = np.roll(np.roll(zb, -dy, 0), -dx, 1)
        e |= (pid != b) & (pid >= 0) & (b >= 0) & (np.abs(zb - zb2) < 0.06 * R)
    e = ndimage.binary_dilation(e, iterations=1)
    col = np.where(e[..., None], col * (1 - edges), col)
    zz = np.where(cov, zb, zb[cov].min() - 10 * R if cov.any() else -1e9)
    crease = ((ndimage.maximum_filter(zz, 3) - ndimage.minimum_filter(zz, 3)) > 0.35 * R) & cov
    sil = cov ^ ndimage.binary_erosion(cov, iterations=1)
    sil = ndimage.binary_dilation(sil, iterations=2); crease = ndimage.binary_dilation(crease, iterations=1)
    line = np.maximum(sil * 0.85, crease * 0.45).astype(np.float32)
    FX, FY, hit = DB.floor_rays(cam, win, Wp, Hp)
    sa = DB.natural_shadow(P3, tris, FX, FY, hit, R) * DB.SHADOW_OPACITY
    bg = DB.grid_floor(np.ones((Hp, Wp, 3), np.float32), FX, FY, hit, Wp, **GRID)
    bg = bg * (1 - sa[..., None]) + DB.SHADOW_RGB * sa[..., None]
    img = np.where(cov[..., None], col, bg)
    img = img * (1 - line[..., None]) + DB.INK * line[..., None]
    return DB.downsample(np.clip(img, 0, 1), ss)


def cut_colour(B, P):
    """Ramp value of every section vertex. 4D: the cut's y about the body centre, +- COL_M (one flat colour per cut).
    5D: z over the body's z extent at this frame."""
    if B["D"] == 4:
        return np.clip((P[:, CUT_AXIS] - B["cen"][CUT_AXIS] + COL_M) / (2 * COL_M), 0, 1)[:, None]
    z0, z1 = B["q"][:, 2].min(), B["q"][:, 2].max()
    return np.clip((P[:, 2] - z0) / (z1 - z0), 0, 1)[:, None]


def row_geometry(B):
    """Camera of the row, the reference scale (mm per screen unit) and the box round the four cuts and their floor
    footprints (screen units)."""
    D = B["D"]
    cam, win, R = whole_body_view(B)
    xs, ys = [], []
    for verts, _ in B["sections"]:
        P = np.array(list(verts.values()))[:, list(DRAW[D])]
        Pf = P.copy(); Pf[:, 2] = 0.0
        sx, sy, _ = cam.proj(P); xs += [sx.min(), sx.max()]; ys += [sy.min(), sy.max()]
        sx, sy, _ = cam.proj(Pf); ys += [sy.min(), sy.max()]
    return dict(cam=cam, win_full=win, R=R, k_mm=BASE_PW / (win[1] - win[0]), box=(min(xs), max(xs), min(ys), max(ys)))


def fade(img):
    """Fade the floor to white at the sides (4 %) and the bottom (12 %)."""
    hh_, ww_ = img.shape[:2]
    fx = np.clip(np.minimum(np.arange(ww_), ww_ - 1 - np.arange(ww_)) / (0.04 * ww_), 0, 1)[None, :]
    fy = np.clip((hh_ - 1 - np.arange(hh_)) / (0.12 * hh_), 0, 1)[:, None]
    a_ = (fx * fy)[..., None]
    return img * a_ + (1 - a_)


def crop_rows(img):
    """Crop the empty bands above and below the body (3 % margin)."""
    ink = (img.min(2) < 0.985).any(1)
    rr = np.where(ink)[0]; m_ = int(0.03 * len(ink))
    return img[max(rr[0] - m_, 0):min(rr[-1] + m_, len(ink) - 1) + 1]


def draw_row(B, G, pw, px_per_mm):
    """The four cuts in windows of printed width pw (mm) at the row's scale, and the whole body as drawn in
    "From four and five sides"."""
    D = B["D"]; cam = G["cam"]; k = G["k_mm"]; up = D - 1
    x0, x1, y0, y1 = G["box"]
    ww = pw / k; hh = (y1 - y0) / 0.90
    cx = 0.5 * (x0 + x1); cy = y0 - 0.06 * hh + hh / 2           # 6 % below the floor footprint, 4 % above
    win = (cx - ww / 2, cx + ww / 2, cy - hh / 2, cy + hh / 2)
    W = int(round(pw * px_per_mm)); H = int(round(hh * k * px_per_mm))
    imgs = []
    for (verts, polys), c in zip(B["sections"], B["res"]["cuts_from_y_min"]):
        P, tris, tp = triangulate(polys, verts)
        imgs.append(shade_cut(P[:, list(DRAW[D])], tris, cut_colour(B, P), cam, win, W, H, G["R"], tp, **ROW_STYLE[D]))
        print(f"  drew {D}D cut at y = {c:.3f} m", flush=True)
    com = view_coords(B["q"], DRAW[D], up).mean(0)
    sx, sy, _ = cam.proj(np.array([com, com + [1.0, 0, 0]]))
    bar_mm = float(np.hypot(sx[1] - sx[0], sy[1] - sy[0])) * k
    hid = [i for i in range(D) if i not in DRAW[D]]               # 4D: y; 5D: y (red) and z (blue)
    attrs = np.clip((B["q"][:, hid] - B["cen"][hid] + COL_M) / (2 * COL_M), 0, 1)
    whole = DB.shade_body(view_coords(B["q"], DRAW[D], up), B["poses"].triangles, cam, G["win_full"], BASE_W, BASE_H,
                          colour="ramp" if D == 4 else "red_blue", attrs=attrs,
                          floor=dict(shadow=DB.SHADOW_OPACITY, grid=GRID, grid_over_shadow=False))
    return imgs, fade(crop_rows(whole)), dict(px=(W, H), bar_mm=bar_mm, panel_h_mm=hh * k)


def key_strip(fig, x, y, w, h, ext, cuts, letters, colour_fn, label, fs, Wmm, Hmm):
    """Strip over the body's extent along an axis, from its lowest value (0) to the extent. colour_fn(v) gives the
    ramp value for v metres from the lowest value, or None for a plain grey strip."""
    ax = fig.add_axes([x / Wmm, y / Hmm, w / Wmm, h / Hmm])
    if colour_fn is not None:
        g = np.linspace(0, ext, 256)
        ax.imshow(DB.ramp_at(DB.RAMP_STOPS, np.clip(colour_fn(g), 0, 1))[None], aspect="auto", extent=(0, ext, 0, 1))
    else:
        ax.imshow(np.full((1, 2, 3), 0.86), aspect="auto", extent=(0, ext, 0, 1))
    ax.set_xlim(0, ext); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4); sp.set_color(INK)

    def X(v):
        return (x + v / ext * w) / Wmm
    for c, l_ in zip(cuts, letters):
        fig.add_artist(plt.Line2D([X(c), X(c)], [y / Hmm, (y + h + 0.9) / Hmm], color=INK, lw=0.9))
        fig.text(X(c), (y + h + 1.1) / Hmm, l_, ha="center", va="bottom", fontsize=fs, color=INK)
    fig.text(X(0), (y - 0.5) / Hmm, "0", ha="center", va="top", fontsize=fs, color=INK)
    fig.text(X(ext), (y - 0.5) / Hmm, f"{ext:.1f}", ha="center", va="top", fontsize=fs, color=INK)
    fig.text((x + w + 2.6) / Wmm, (y + 0.5 * h) / Hmm, label, ha="left", va="center", fontsize=fs, color=INK)


def build(B4, B5, out_stem, px_per_mm=28.8):
    Wmm = 170.0; gap = 1.2
    fsL, fs, fss = 9.5, 8, 8
    tw, aw = 21.0, 7.0                          # whole-body column and 'cut' arrow column (mm)
    pw = (Wmm - tw - aw - 3 * gap) / 4
    Gs = [row_geometry(B) for B in (B4, B5)]
    shrink = []
    for G in Gs:                                # keep the reference scale unless the four cuts need more room
        f_ = min(1.0, pw / ((G["box"][1] - G["box"][0]) / 0.92 * G["k_mm"])); G["k_mm"] *= f_; shrink.append(f_)
    rows = [draw_row(B, G, pw, px_per_mm) for B, G in zip((B4, B5), Gs)]
    band, head, foot = 5.0, 4.4, 8.4
    ihs = [r[2]["panel_h_mm"] for r in rows]
    Hmm = sum(band + head + ih + foot for ih in ihs) + 0.5
    fig = plt.figure(figsize=(Wmm * MM, Hmm * MM), facecolor="white")
    letters = "abcdefgh"
    ytop = Hmm
    layout = []
    for ri, (B, (imgs, whole, info), ih) in enumerate(zip((B4, B5), rows, ihs)):
        D = B["D"]; res = B["res"]
        if ri:
            fig.add_artist(plt.Line2D([0.01, 0.99], [(ytop - 0.3) / Hmm] * 2, color="#c8c8c8", lw=0.5))
        yh = ytop - 0.9
        fig.text(0.8 / Wmm, yh / Hmm, f"{D}D", fontsize=9, fontweight="bold", va="top", color=style.DIM_COLOURS[D])
        drawn = " ".join(DB.axis_letter(i) for i in DRAW[D])
        head_txt = f"3D cuts at fixed Y, drawn {drawn}" if D == 4 else \
            f"4D cuts at fixed Y, drawn {drawn}, {DB.axis_letter(COLOUR_AXIS[D])} as colour"
        fig.text(8.5 / Wmm, yh / Hmm, head_txt, fontsize=fs + 0.5, va="top", color=INK, fontweight="bold")
        bmm = info["bar_mm"]; xb1 = Wmm - 1.5; yb = yh - 1.6           # 1 m bar of the cuts, right of the header
        fig.add_artist(plt.Line2D([(xb1 - bmm) / Wmm, xb1 / Wmm], [yb / Hmm] * 2, color=INK, lw=1.0, solid_capstyle="butt"))
        fig.text((xb1 - bmm - 1.0) / Wmm, yb / Hmm, "1 m", fontsize=fss, color=INK, ha="right", va="center")
        ytop -= band
        # whole body at exactly half the scale of the cuts: its image spans the whole-body window
        ww_full = Gs[ri]["win_full"][1] - Gs[ri]["win_full"][0]
        tw_row = 0.5 * Gs[ri]["k_mm"] * ww_full
        whole_ratio = (bmm / Gs[ri]["k_mm"] * tw_row / ww_full) / bmm
        assert abs(whole_ratio - 0.5) < 0.005, whole_ratio
        txl = max(1.0, (tw - tw_row) / 2 + 0.6)
        th_h = tw_row * whole.shape[0] / whole.shape[1]
        ybot = ytop - head - ih
        ty = ybot + (ih - th_h) / 2
        ax = fig.add_axes([txl / Wmm, ty / Hmm, tw_row / Wmm, th_h / Hmm]); ax.imshow(whole, interpolation="lanczos")
        ax.axis("off")
        ink = np.where((whole.min(2) < 0.80).any(0))[0]
        left_margin = txl + ink[0] / whole.shape[1] * tw_row
        assert left_margin >= 1.0, left_margin
        fig.text((txl + tw_row / 2) / Wmm, (ty - 0.6) / Hmm, "whole body\nhalf scale", ha="center", va="top",
                 fontsize=fs, fontweight="normal", color=INK, linespacing=1.1)
        ya = ybot + 0.45 * ih
        fig.add_artist(FancyArrowPatch(((tw + 0.8) / Wmm, ya / Hmm), ((tw + aw - 0.6) / Wmm, ya / Hmm),
                                       transform=fig.transFigure, arrowstyle="-|>,head_length=5,head_width=2.8",
                                       mutation_scale=1.0, lw=2.0, color=INK, shrinkA=0, shrinkB=0))
        fig.text((tw + aw / 2) / Wmm, (ya + 1.2) / Hmm, "cut", ha="center", va="bottom", fontsize=fs + 0.5, color=INK,
                 fontweight="bold")
        x0 = tw + aw
        for i in range(4):
            xl = x0 + i * (pw + gap)
            ax = fig.add_axes([xl / Wmm, ybot / Hmm, pw / Wmm, ih / Hmm])
            im = fade(imgs[i])
            ax.imshow(im, interpolation="lanczos"); ax.axis("off")
            ax.set_xlim(0, im.shape[1]); ax.set_ylim(im.shape[0], 0)
            fig.text((xl + 0.8) / Wmm, (ytop - 0.5) / Hmm, letters[4 * ri + i], fontsize=fsL, fontweight="bold", va="top",
                     color=INK)
            fig.text((xl + 4.4) / Wmm, (ytop - 0.9) / Hmm, f"Y = {res['cuts_from_y_min'][i]:.2f} m", fontsize=fs, va="top",
                     color=INK)
        ky = ybot - foot + 3.2
        lets = letters[4 * ri:4 * ri + 4]
        ye = res["y_about_centre"]
        if D == 4:
            key_strip(fig, x0 + 3.0, ky, 34.0, 1.8, ye[1] - ye[0], res["cuts_from_y_min"], lets,
                      lambda v, o=ye[0]: (v + o + COL_M) / (2 * COL_M), "Y (m): where each cut is, and its colour", fss,
                      Wmm, Hmm)
        else:
            key_strip(fig, x0 + 3.0, ky, 34.0, 1.8, ye[1] - ye[0], res["cuts_from_y_min"], lets, None,
                      "Y (m): where each cut is", fss, Wmm, Hmm)
            ze = res["z_about_centre"]; zx = ze[1] - ze[0]
            key_strip(fig, x0 + 84.0, ky, 26.0, 1.8, zx, [], [], lambda v, zx=zx: v / zx, "Z (m): colour", fss, Wmm, Hmm)
        layout.append(dict(dim=D, panel_w_mm=pw, panel_h_mm=ih, cut_scale_mm_per_m=bmm, cut_scale_vs_reference=shrink[ri],
                           whole_body_w_mm=tw_row, whole_body_h_mm=th_h, whole_body_to_cut_scale=whole_ratio,
                           whole_body_left_margin_mm=left_margin, render_px=list(info["px"]), **ROW_STYLE[D]))
        ytop -= head + ih + foot
    fig.savefig(str(out_stem) + ".pdf", facecolor="white", dpi=450)
    fig.savefig(str(out_stem) + ".png", dpi=300, facecolor="white")
    plt.close(fig)
    return Hmm, layout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ngrid", type=int, default=240, help="number of cuts along y for the volume check")
    ap.add_argument("--out", type=Path, default=paths.output_path("supp_fig_cross_sections"))
    a = ap.parse_args()
    style.apply()
    plt.rcParams.update({"font.size": 7.5, "font.weight": "bold", "axes.labelweight": "bold", "pdf.fonttype": 42,
                         "text.color": "#222222", "axes.unicode_minus": True})
    B4, B5 = load_body(4), load_body(5)
    for B in (B4, B5):
        print(f"{B['D']}D seed {B['seed']}: frame {B['k']}, t = {B['time']:.3f} s", flush=True)
        B["res"] = analyse(B, a.ngrid)
    Hmm, layout = build(B4, B5, a.out)
    s4 = [r["section_size"] for r in B4["res"]["per_cut"]]
    s5 = [r["section_size"] for r in B5["res"]["per_cut"]]
    text = {"4D_cut_volumes_m3": [round(v, 4) for v in s4],
            "5D_cut_sizes_m4": [round(v, 4) for v in s5],
            "5D_inner_over_outer_mean_ratio": round((s5[1] + s5[2]) / (s5[0] + s5[3]), 2),
            "5D_inner_over_outer_pairs": [round(s5[1] / s5[0], 2), round(s5[2] / s5[3], 2)],
            "pieces_per_cut_touching_merged": {letter: r["pieces_touching_merged"] for letter, r in
                                               zip("abcdefgh", B4["res"]["per_cut"] + B5["res"]["per_cut"])}}

    def body(B):
        camp, seed = CHAMPIONS[B["D"]]
        return dict(campaign=camp, run=f"{B['D']}D_seed{seed}", frame=B["k"], time_s=round(B["time"], 5),
                    heading_rotation_deg=B["angle"], nodes=int(B["q"].shape[0]),
                    drawn_axes=[DB.axis_letter(i) for i in DRAW[B["D"]]], cut_axis="Y", **B["res"])
    vals = dict(figure="Supplementary Fig. Cross-sections", size_mm=[170.0, round(Hmm, 1)],
                cut_rule="c_k = y_min + (k/5)(y_max - y_min), k = 1..4, over the node extent on y; labelled from y_min",
                tie_rule="a node with y - c >= 0 counts as above the plane",
                colour={"4D": "flat per cut: ramp value (c - y_centre + 1 m) / 2 m",
                        "5D": "z on the 4D ramp, (z - z_min) / (z_max - z_min) over the body's nodes at this frame"},
                pieces="pieces: cut elements linked through a shared cut face; pieces_touching_merged: also through a "
                       "shared cut edge (pieces that touch at a point or along a line count as one)",
                layout=layout, text_numbers=text, body_4d=body(B4), body_5d=body(B5))
    Path(str(a.out) + "_values.json").write_text(json.dumps(vals, indent=1))
    print("wrote", a.out, json.dumps(text))


if __name__ == "__main__":
    main()
