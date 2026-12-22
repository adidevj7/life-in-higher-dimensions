"""Cells on the A_d lattice: basis, cell types, facets and facet neighbours.

Body model (Methods, One cell in every dimension; Supplementary S7 and Supplementary Table
"The cell types").

A body in d dimensions is a set of cells of the A_d lattice. Points of the lattice are
written in integer coordinates of R^(d+1) that sum to zero. A cell is ``(k, t)``: its type
k in 1..d and an integer translate t (summing to zero). The vertices of cell ``(k, t)`` are
the C(d+1, k) lattice points nearest the deep hole of type k, shifted by t (Conway and
Sloane, Sphere Packings, Lattices and Groups, ch. 21). Types 1 and d are simplices; the
others are rectified simplices that fill the gaps between them. Every edge of every cell
is a minimal lattice vector, so all muscles have the same rest length.

Integer coordinates are mapped to R^d by the lattice basis (the Helmert basis of the
sum-zero hyperplane) and divided by sqrt(2), which makes every edge exactly 1 before the
cell edge length (0.48 m) is applied.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from math import comb, factorial

import numpy as np

from .facet_table import FACET_TABLE


# ── lattice basis and embedding ──────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def lattice_basis(n: int) -> np.ndarray:
    """Orthonormal (n+1) x n basis of {v in R^(n+1): sum(v) = 0} in closed form (Helmert).

    Column c (j = c + 1) holds 1/sqrt(j(j+1)) on rows 0..c and -j/sqrt(j(j+1)) on row c+1.
    A closed form gives the same bits on every machine, unlike an SVD of the degenerate
    projector, whose null-space rotation depends on the linear-algebra library."""
    B = np.zeros((n + 1, n), dtype=np.float64)
    for c in range(n):
        j = c + 1
        norm = np.sqrt(j * (j + 1.0))
        B[: c + 1, c] = 1.0 / norm
        B[c + 1, c] = -j / norm
    return B


def embed(verts: np.ndarray, n: int) -> np.ndarray:
    """Integer sum-zero vertices (m, n+1) to coordinates in R^n with unit edges."""
    return (verts @ lattice_basis(n)) / np.sqrt(2.0)


def _hole(n: int, k: int) -> np.ndarray:
    h = np.full(n + 1, -k / (n + 1))
    h[:k] = (n + 1 - k) / (n + 1)
    return h


def _sumzero_box(n: int, lo: int, hi: int) -> np.ndarray:
    return np.array([v for v in itertools.product(range(lo, hi + 1), repeat=n + 1)
                     if sum(v) == 0], dtype=float)


# ── cell types ───────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def canonical_vertices(n: int, k: int) -> np.ndarray:
    """The C(n+1, k) integer vertices of the type-k cell at the origin: the lattice points
    nearest the deep hole of type k, all at the same distance from it."""
    pts = _sumzero_box(n, -1, 1)
    h = _hole(n, k)
    d2 = ((pts - h) ** 2).sum(1)
    V = pts[np.isclose(d2, d2.min(), atol=1e-9)]
    wide = _sumzero_box(n, -2, 2)
    assert not np.any(((wide - h) ** 2).sum(1) < d2.min() - 1e-7), "non-empty circumsphere"
    assert len(V) == comb(n + 1, k), f"expected C({n+1},{k}) vertices, got {len(V)}"
    return V


@lru_cache(maxsize=None)
def cell_type(n: int, k: int):
    """Geometry of the type-k cell: integer vertices, unit-edge coordinates, edges (pairs of
    vertex indices at distance 1; every edge is a muscle) and elements (the simplices the
    cell is split into for the finite-element model, as tuples of vertex indices)."""
    Vi = canonical_vertices(n, k)
    Vg = embed(Vi, n)
    m = len(Vg)
    edges = [(a, b) for a, b in itertools.combinations(range(m), 2)
             if abs(np.linalg.norm(Vg[a] - Vg[b]) - 1.0) < 1e-6]
    simps = _triangulate(Vg, n)
    return {"k": k, "verts_int": Vi, "verts_geo": Vg, "edges": edges, "simplices": simps}


def _triangulate(Vg: np.ndarray, n: int):
    """Split a cell into elements (simplices). A simplex cell is its own single element."""
    m = len(Vg)
    if m == n + 1:
        return [tuple(range(m))]
    from scipy.spatial import Delaunay
    d = Delaunay(Vg)
    out = []
    for s in d.simplices:
        M = Vg[s[1:]] - Vg[s[0]]
        if abs(np.linalg.det(M)) > 1e-9:                    # drop flat slivers
            out.append(tuple(int(x) for x in s))
    return out


def simplex_volume(P: np.ndarray) -> float:
    """Volume of the simplex with vertex coordinates P ((n+1) x n)."""
    return abs(np.linalg.det(P[1:] - P[0])) / factorial(P.shape[1])


def cell_volume(n: int, k: int, spacing: float = 1.0) -> float:
    """Volume of one type-k cell whose edges have length ``spacing`` (sum of its elements)."""
    ct = cell_type(n, k)
    q = ct["verts_geo"] * spacing
    return float(sum(simplex_volume(q[list(s)]) for s in ct["simplices"]))


CELL_NAMES = {
    (2, 1): "triangle", (2, 2): "triangle",
    (3, 1): "tetrahedron", (3, 2): "octahedron", (3, 3): "tetrahedron",
    (4, 1): "5-cell", (4, 2): "rectified 5-cell", (4, 3): "rectified 5-cell", (4, 4): "5-cell",
    (5, 1): "5-simplex", (5, 2): "rectified 5-simplex", (5, 3): "birectified 5-simplex",
    (5, 4): "rectified 5-simplex", (5, 5): "5-simplex",
}


# ── cells at a position ──────────────────────────────────────────────────────────────────
def cell_vertices_int(n: int, k: int, t) -> np.ndarray:
    """Integer vertices of cell (k, t): the type-k vertices shifted by t."""
    return canonical_vertices(n, k) + np.asarray(t, dtype=float)


def cell_centroid(n: int, cell) -> np.ndarray:
    """Centre of a cell in unit-edge coordinates (mean of its vertices)."""
    k, t = cell
    return embed(cell_vertices_int(n, k, t), n).mean(0)


def cell_facets(n: int, k: int, t):
    """Boundary facets of cell (k, t), each as a frozenset of integer vertex tuples. A facet
    is a whole face of the polytope (all cell vertices on one supporting hyperplane), so
    facets match between cells even where the shared face is not a simplex."""
    Vi = cell_vertices_int(n, k, t)
    keys = [tuple(int(x) for x in v) for v in Vi]
    m = len(Vi)
    if m == n + 1:
        return [frozenset(keys[i] for i in range(m) if i != j) for j in range(m)]
    from scipy.spatial import ConvexHull
    Vg = embed(Vi, n)
    facets: dict = {}
    for eq in ConvexHull(Vg).equations:
        ekey = tuple(np.round(eq, 4))
        if ekey in facets:
            continue
        nrm, off = eq[:-1], eq[-1]
        facets[ekey] = frozenset(keys[i] for i in range(m)
                                 if abs(float(Vg[i] @ nrm + off)) < 1e-6)
    return list(facets.values())


def enumerate_cells(n: int, reach: int):
    """Every cell (k, t) whose vertices lie in the integer box [-reach, reach]^(n+1)."""
    trans = _sumzero_box(n, -reach, reach)
    out = []
    for k in range(1, n + 1):
        cv = canonical_vertices(n, k)
        for t in trans:
            if np.abs(cv + t).max() <= reach + 1e-9:
                out.append((k, tuple(int(x) for x in t)))
    return out


def derive_facet_stencil(n: int, reach: int = 3):
    """Facet neighbours of each cell type, derived from the geometry: for type k, a list over
    the facets of the cell at the origin of the neighbour ``(k_neighbour, translate)`` across
    that facet. The ORDER of each list depends on the convex-hull routine and the basis;
    ``facet_stencil`` uses the recorded order instead (see ``facet_table``)."""
    cells = enumerate_cells(n, reach)
    f2c: dict = {}
    for (k, t) in cells:
        for f in cell_facets(n, k, t):
            f2c.setdefault(f, []).append((k, t))
    zero = tuple([0] * (n + 1))
    sten = {}
    for k in range(1, n + 1):
        lst = []
        for f in cell_facets(n, k, zero):
            other = [c for c in f2c.get(f, []) if c != (k, zero)]
            lst.append((other[0][0], other[0][1]) if other else None)
        if any(o is None for o in lst):
            raise RuntimeError(f"facet stencil incomplete for n={n}, k={k}; raise reach")
        sten[k] = lst
    return sten


@lru_cache(maxsize=None)
def facet_stencil(n: int):
    """Facet neighbours of each cell type in the order used by every run of the paper (the
    recorded table for d = 2 to 6; derived from the geometry above that)."""
    if n in FACET_TABLE:
        return {k: list(v) for k, v in FACET_TABLE[n].items()}
    return derive_facet_stencil(n)


@lru_cache(maxsize=262144)
def _cell_neighbours_cached(n: int, k: int, t):
    return tuple((k2, tuple(t[i] + dt[i] for i in range(n + 1)))
                 for (k2, dt) in facet_stencil(n)[k])


def cell_neighbours(n: int, cell):
    """The cells that share a whole facet with ``cell``, in stencil order."""
    k, t = cell
    return list(_cell_neighbours_cached(n, int(k), tuple(int(x) for x in t)))


# ── boxes of cells ───────────────────────────────────────────────────────────────────────
def body_vertex_bbox(n, body):
    """Integer bounding box (lo, hi; arrays of length n+1) of all vertices of the body."""
    lo = hi = None
    for (k, t) in body:
        V = np.rint(cell_vertices_int(n, k, t)).astype(int)
        vmin, vmax = V.min(0), V.max(0)
        lo = vmin if lo is None else np.minimum(lo, vmin)
        hi = vmax if hi is None else np.maximum(hi, vmax)
    return lo, hi


def _cells_in_box_list(n, LO, HI):
    LO = np.asarray(LO, int)
    HI = np.asarray(HI, int)
    out = []
    for k in range(1, n + 1):
        cv = np.rint(canonical_vertices(n, k)).astype(int)
        lo_t = LO - cv.min(0)
        hi_t = HI - cv.max(0)
        if np.any(lo_t > hi_t):
            continue
        axis_ranges = [range(int(lo_t[i]), int(hi_t[i]) + 1) for i in range(n)]
        loN, hiN = int(lo_t[n]), int(hi_t[n])
        for head in itertools.product(*axis_ranges):
            last = -sum(head)                               # coordinates sum to zero
            if loN <= last <= hiN:
                out.append((k, head + (last,)))
    return out


@lru_cache(maxsize=32)
def _cells_in_box_cached(n, LO_t, HI_t):
    # Small cache: a repair queries the same box many times, other bodies use other boxes.
    return tuple(_cells_in_box_list(n, np.asarray(LO_t, int), np.asarray(HI_t, int)))


def cells_in_box(n, LO, HI):
    """Every lattice cell (all types) whose vertices all lie in the integer box [LO, HI],
    in a fixed order."""
    return _cells_in_box_cached(n, tuple(int(x) for x in LO), tuple(int(x) for x in HI))
