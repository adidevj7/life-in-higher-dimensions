"""Repairs that keep a body one solid piece: connectivity, cavities, pinches and tunnels.

Body model (Supplementary S8, Solid bodies and body size; Supplementary Fig. "Bodies,
defects and repairs").

Every simulated body
  I1 is one facet-connected piece (``is_connected``);
  I2 has the homology of a ball: no cavity (``fill_cavities``) and no tunnel
     (``fill_until_solid_ball``, checked with the Betti numbers of ``betti_numbers``);
  I3 has no pinch, a lattice vertex or edge where two parts of the body only touch
     (``find_pinches``, braced by ``repair_pinches``).
Repairs only ever add cells, and draw no random numbers.

Several functions below iterate over Python sets and break ties by that order; they are
kept statement for statement as in the code that produced the paper's runs so that the
same body is repaired to the same cells.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import ConvexHull

from .lattice import (
    body_vertex_bbox, canonical_vertices, cell_neighbours, cell_type, cell_vertices_int,
    cells_in_box, embed, _cell_neighbours_cached,
)


def _norm_cell(c):
    k, t = c
    return (int(k), tuple(int(x) for x in t))


def _norm_body(cells):
    return [_norm_cell(c) for c in cells]


# ══ I1: one facet-connected piece ═══════════════════════════════════════════════════════
def is_connected(n: int, body) -> bool:
    """True if the cells form one facet-connected piece."""
    body = set(body)
    if len(body) <= 1:
        return True
    start = next(iter(body))
    seen = {start}
    stack = [start]
    while stack:
        for nb in cell_neighbours(n, stack.pop()):
            if nb in body and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(body)


def add_candidates(n, body):
    """Empty cells that share a facet with the body, sorted."""
    return sorted({nb for c in body for nb in cell_neighbours(n, c) if nb not in body})


def _articulation_points(order, adj):
    """Articulation vertices of an undirected simple graph (iterative depth-first search)."""
    disc: dict = {}
    low: dict = {}
    art = set()
    time = 0
    for root in order:
        if root in disc:
            continue
        disc[root] = low[root] = time
        time += 1
        stack = [(root, None, iter(adj[root]))]
        root_children = 0
        while stack:
            v, parent, it = stack[-1]
            pushed = False
            for w in it:
                if w == parent:
                    continue
                if w in disc:                                # back edge
                    if disc[w] < low[v]:
                        low[v] = disc[w]
                else:                                        # tree edge
                    disc[w] = low[w] = time
                    time += 1
                    stack.append((w, v, iter(adj[w])))
                    pushed = True
                    break
            if pushed:
                continue
            stack.pop()
            if parent is None:
                continue
            if low[v] < low[parent]:
                low[parent] = low[v]
            if parent == root:
                root_children += 1
            elif low[v] >= disc[parent]:
                art.add(parent)
        if root_children >= 2:
            art.add(root)
    return art


def removable(n, body):
    """Cells whose removal leaves the body in one facet-connected piece (the cells that are
    not articulation points of the facet-adjacency graph), in the iteration order of
    ``set(body)``. A body of exactly two pieces returns its single-cell pieces."""
    body = set(body)
    if len(body) <= 1:
        return []
    order = list(body)
    adj = {c: [nb for nb in cell_neighbours(n, c) if nb in body] for c in order}
    comp: dict = {}
    ncomp = 0
    for c in order:
        if c in comp:
            continue
        comp[c] = ncomp
        stack = [c]
        while stack:
            for nb in adj[stack.pop()]:
                if nb not in comp:
                    comp[nb] = ncomp
                    stack.append(nb)
        ncomp += 1
    if ncomp > 1:
        if ncomp != 2:
            return []
        sizes = [0] * ncomp
        for c in order:
            sizes[comp[c]] += 1
        return [c for c in order if sizes[comp[c]] == 1]
    art = _articulation_points(order, adj)
    return [c for c in order if c not in art]


# ══ I2 (top dimension): cavities ════════════════════════════════════════════════════════
def fill_cavities(n, cells):
    """Return the body, sorted, with every cavity filled. A cavity is an empty cell with no
    path through empty cells to the outside. The empty cells of a box two lattice units
    wider than the body are flooded from those that touch the outside of the box; the
    empty cells not reached are cavities and are added to the body."""
    body = {(k, tuple(int(x) for x in t)) for (k, t) in cells}
    if len(body) <= 1:
        return sorted(body)
    LO, HI = body_vertex_bbox(n, body)
    MARGIN = 2
    region = set(cells_in_box(n, LO - MARGIN, HI + MARGIN)) | body
    empty = region - body
    if not empty:
        return sorted(body)

    def nbrs(cell):
        return _cell_neighbours_cached(n, cell[0], cell[1])

    exterior = set()
    for c in empty:
        if any(nb not in region for nb in nbrs(c)):
            exterior.add(c)
    stack = list(exterior)
    while stack:
        for nb in nbrs(stack.pop()):
            if nb in empty and nb not in exterior:
                exterior.add(nb)
                stack.append(nb)
    voids = empty - exterior
    return sorted(body | voids)


# ══ I3: pinches ═════════════════════════════════════════════════════════════════════════
_CANON_INT: dict = {}
_CELL_EDGES: dict = {}
_CANON_TUPLES: dict = {}


def _canon_int(n, k):
    key = (n, k)
    r = _CANON_INT.get(key)
    if r is None:
        r = np.rint(canonical_vertices(n, k)).astype(int)
        _CANON_INT[key] = r
    return r


def _canon_tuples(n, k):
    key = (n, k)
    r = _CANON_TUPLES.get(key)
    if r is None:
        r = tuple(tuple(int(x) for x in v) for v in _canon_int(n, k))
        _CANON_TUPLES[key] = r
    return r


def _edges_of(n, k):
    key = (n, k)
    r = _CELL_EDGES.get(key)
    if r is None:
        r = tuple(cell_type(n, k)["edges"])
        _CELL_EDGES[key] = r
    return r


def _vkeys(n, cell):
    """Integer vertex tuples of a cell (the lattice nodes it shares with its neighbours)."""
    k, t = cell
    ct = _canon_tuples(n, int(k))
    return [tuple(t[i] + off[i] for i in range(n + 1)) for off in ct]


def _fan_components(fan, fadj):
    """Pieces of a fan (the cells around one vertex or edge) under facet adjacency within
    the fan. More than one piece is a pinch."""
    fanset = set(fan)
    seen: set = set()
    comps = []
    for c0 in fanset:
        if c0 in seen:
            continue
        grp = [c0]
        seen.add(c0)
        stack = [c0]
        while stack:
            for nb in fadj.get(stack.pop(), ()):
                if nb in fanset and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
                    grp.append(nb)
        comps.append(grp)
    return comps


def find_pinches(n, cells):
    """All pinches of the body: every lattice vertex (any d) or lattice edge (d >= 3) whose
    surrounding body cells fall into two or more facet-connected pieces. Each pinch is a dict
    ``{"kind": "vertex" | "edge", "nodes": [...], "components": [[cells], ...]}``."""
    body = _norm_body(cells)
    bodyset = set(body)
    if len(body) <= 1:
        return []
    fadj = {c: [nb for nb in cell_neighbours(n, c) if nb in bodyset] for c in body}
    vkeys = {c: _vkeys(n, c) for c in body}

    node2cells = defaultdict(list)
    for c in body:
        for v in vkeys[c]:
            node2cells[v].append(c)
    pinches = []
    for v, cs in node2cells.items():
        if len(cs) < 2:
            continue
        comps = _fan_components(cs, fadj)
        if len(comps) > 1:
            pinches.append({"kind": "vertex", "nodes": [v], "components": comps})

    if n >= 3:
        edge2cells = defaultdict(list)
        for c in body:
            ks = vkeys[c]
            for a, b in _edges_of(n, c[0]):
                e = tuple(sorted((ks[a], ks[b])))
                edge2cells[e].append(c)
        for e, cs in edge2cells.items():
            if len(cs) < 2:
                continue
            comps = _fan_components(cs, fadj)
            if len(comps) > 1:
                pinches.append({"kind": "edge", "nodes": list(e), "components": comps})
    return pinches


def pinch_free(n, cells):
    """True if the body has no pinch."""
    return len(find_pinches(n, cells)) == 0


def find_pinches_at(n, cells, touched_cells):
    """The pinches at the vertices and edges of ``touched_cells`` only. Adding or removing a
    cell can create or remove a pinch only at its own vertices and edges, so after a local
    change this equals the full search restricted to those places, at a fraction of the cost."""
    body = _norm_body(cells)
    bodyset = set(body)
    if len(bodyset) <= 1:
        return []
    touched = set(_norm_cell(c) for c in touched_cells)

    cand_nodes = []
    seen_nodes = set()
    cand_edges = []
    seen_edges = set()
    for c in touched:
        if c not in bodyset:
            continue
        ks = _vkeys(n, c)
        for v in ks:
            if v not in seen_nodes:
                seen_nodes.add(v)
                cand_nodes.append(v)
        if n >= 3:
            for a, b in _edges_of(n, c[0]):
                e = tuple(sorted((ks[a], ks[b])))
                if e not in seen_edges:
                    seen_edges.add(e)
                    cand_edges.append(e)

    _fadj_cache: dict = {}

    def fadj_of(c):
        r = _fadj_cache.get(c)
        if r is None:
            r = [nb for nb in cell_neighbours(n, c) if nb in bodyset]
            _fadj_cache[c] = r
        return r

    pinches = []
    for v in cand_nodes:
        fan = [c for c in _cells_at_node(n, v) if c in bodyset]
        if len(fan) < 2:
            continue
        fadj = {c: fadj_of(c) for c in fan}
        comps = _fan_components(fan, fadj)
        if len(comps) > 1:
            pinches.append({"kind": "vertex", "nodes": [v], "components": comps})
    for e in cand_edges:
        fan = [c for c in (_cells_at_node(n, e[0]) & _cells_at_node(n, e[1]))
               if c in bodyset]
        if len(fan) < 2:
            continue
        fadj = {c: fadj_of(c) for c in fan}
        comps = _fan_components(fan, fadj)
        if len(comps) > 1:
            pinches.append({"kind": "edge", "nodes": list(e), "components": comps})
    return pinches


_STAR_CACHE: dict = {}


def _cells_at_node(n, v):
    """Every lattice cell that has the lattice point v as a vertex (the star of v)."""
    key = (n, v)
    r = _STAR_CACHE.get(key)
    if r is not None:
        return r
    out = set()
    for k in range(1, n + 1):
        cv = _canon_int(n, k)
        for j in range(len(cv)):
            out.add((k, tuple(int(v[i] - cv[j][i]) for i in range(n + 1))))
    r = frozenset(out)
    if len(_STAR_CACHE) < 200000:
        _STAR_CACHE[key] = r
    return r


def _collar_core(n, body, nodes, max_add):
    """Brace one pinch: add empty cells around the pinched vertex or edge, one at a time,
    each the cell touching the most pieces of the fan (ties to the smallest cell), until
    the fan is one piece. Returns the set of added cells, or None if that is impossible
    within ``max_add`` cells."""
    body = set(body)
    star = None
    for v in nodes:
        s = _cells_at_node(n, v)
        star = s if star is None else (star & s)
    empties = sorted((star or set()) - body)
    if not empties:
        return None
    if max_add is None:
        max_add = len(empties)

    nodeset = list(nodes)

    def fan_of(cur):
        fan = [c for c in cur if all(v in set(_vkeys(n, c)) for v in nodeset)]
        fadj = {c: [nb for nb in cell_neighbours(n, c) if nb in cur] for c in fan}
        return fan, fadj

    added: set = set()
    while True:
        cur = body | added
        fan, fadj = fan_of(cur)
        comps = _fan_components(fan, fadj)
        if len(comps) <= 1:
            break
        if len(added) >= max_add:
            return None
        best = None
        best_key = None
        for c in empties:
            if c in added:
                continue
            nbrs = set(cell_neighbours(n, c))
            touched = sum(1 for grp in comps if any(cc in nbrs for cc in grp))
            if touched >= 1:
                key = (-touched, c)
                if best_key is None or key < best_key:
                    best_key, best = key, c
        if best is None:
            return None
        added.add(best)
    return added


def collar_repair(n, cells, pinch, max_add=None):
    """Close one pinch by bracing, then fill cavities. Returns the repaired sorted cell list,
    or None if the brace fails or the result is not one piece."""
    body = set(_norm_body(cells))
    nodes = [tuple(int(x) for x in v) for v in pinch["nodes"]]
    added = _collar_core(n, body, nodes, max_add)
    if added is None:
        return None
    result = set(fill_cavities(n, sorted(body | added)))
    if not is_connected(n, result):
        return None
    if set(fill_cavities(n, sorted(result))) != result:
        return None
    return sorted(result)


def _repair_pinches_reference(n, cells, max_rounds=256):
    """Reference repair loop: find all pinches, brace the first one that can be braced,
    repeat. ``repair_pinches`` falls back to this whenever its faster loop cannot be sure
    of giving the same answer."""
    cur = sorted(_norm_body(cells))
    for _ in range(max_rounds):
        pinches = find_pinches(n, cur)
        if not pinches:
            return cur, True
        progressed = False
        for p in pinches:
            res = collar_repair(n, cur, p)
            if res is not None and set(res) != set(cur):
                cur = res
                progressed = True
                break
        if not progressed:
            return cur, False
    return cur, pinch_free(n, cur)


def _has_local_void(n, curset, added):
    """True if an empty neighbour of an added cell is now surrounded by the body (a new
    one-cell cavity). Used only to leave the fast repair loop for the reference one."""
    for c in added:
        for e in cell_neighbours(n, c):
            if e in curset:
                continue
            if all(nb in curset for nb in cell_neighbours(n, e)):
                return True
    return False


def _repair_pinches_fast(n, cells, max_rounds=256):
    """The reference repair loop on the common path where no brace encloses a cavity, with
    pinch status re-computed only where the last brace changed the body. Returns the same
    (cells, ok) as the reference loop, or None when a cavity appears (the caller then runs
    the reference loop)."""
    curset = set(_norm_body(cells))
    if len(curset) <= 1:
        return sorted(curset), True

    vk_cache: dict = {}

    def vkeys(c):
        r = vk_cache.get(c)
        if r is None:
            r = _vkeys(n, c)
            vk_cache[c] = r
        return r

    fan_count: dict = {}
    dirty: set = set()

    def canonical_pinches():
        cur = sorted(curset)
        fadj = None

        def get_fadj():
            nonlocal fadj
            if fadj is None:
                fadj = {c: [nb for nb in cell_neighbours(n, c) if nb in curset]
                        for c in cur}
            return fadj

        node2cells = defaultdict(list)
        for c in cur:
            for v in vkeys(c):
                node2cells[v].append(c)
        out = []
        for v, cs in node2cells.items():
            if len(cs) < 2:
                continue
            key = ("v", v)
            if key in dirty or key not in fan_count:
                fa = get_fadj()
                comps = _fan_components(cs, {c: fa[c] for c in cs})
                fan_count[key] = len(comps)
                dirty.discard(key)
            if fan_count[key] > 1:
                out.append(("vertex", [v]))
        if n >= 3:
            edge2cells = defaultdict(list)
            for c in cur:
                ks = vkeys(c)
                for a, b in _edges_of(n, c[0]):
                    e = tuple(sorted((ks[a], ks[b])))
                    edge2cells[e].append(c)
            for e, cs in edge2cells.items():
                if len(cs) < 2:
                    continue
                key = ("e", e)
                if key in dirty or key not in fan_count:
                    fa = get_fadj()
                    comps = _fan_components(cs, {c: fa[c] for c in cs})
                    fan_count[key] = len(comps)
                    dirty.discard(key)
                if fan_count[key] > 1:
                    out.append(("edge", list(e)))
        return out

    def touch(added):
        for c in added:
            ks = vkeys(c)
            for v in ks:
                dirty.add(("v", v))
            if n >= 3:
                for a, b in _edges_of(n, c[0]):
                    dirty.add(("e", tuple(sorted((ks[a], ks[b])))))

    for _ in range(max_rounds):
        pinches = canonical_pinches()
        if not pinches:
            break
        progressed = False
        for kind, nodes in pinches:
            added = _collar_core(n, curset, nodes, None)
            if not added:
                continue
            newset = curset | added
            if not is_connected(n, newset):
                continue
            if _has_local_void(n, curset, added):
                return None
            curset = newset
            touch(added)
            progressed = True
            break
        if not progressed:
            return sorted(curset), False
    else:
        return None

    final_sorted = sorted(curset)
    filled = fill_cavities(n, final_sorted)
    if set(filled) != curset:
        return None
    if find_pinches(n, final_sorted):
        return None
    return final_sorted, True


def repair_pinches(n, cells, max_rounds=256):
    """Brace every pinch, adding cells only, until none is left. Returns (sorted cells, ok);
    ok is False if some pinch cannot be braced."""
    fast = _repair_pinches_fast(n, cells, max_rounds=max_rounds)
    if fast is not None:
        return fast
    return _repair_pinches_reference(n, cells, max_rounds=max_rounds)


def repair_or_reject(n, child_cells, parent_cells):
    """Brace the pinches of a mutant; if that fails, return the parent's cells (sorted)."""
    repaired, ok = repair_pinches(n, child_cells)
    if ok:
        return repaired
    return sorted(_norm_body(parent_cells))


# ══ I2 (middle dimensions): tunnels, via Betti numbers over GF(2) ════════════════════════
# Each cell is a solid polytope. All its faces (every dimension) are listed once per cell
# type and shifted to the cell's position; faces shared between cells are merged by their
# integer vertex sets; the Betti numbers of the resulting cell complex are computed over GF(2).
_FACE_CACHE: dict = {}
_TYPE_FACE_TEMPLATE: dict = {}


def _enum_faces_local(n, verts_int):
    """All faces of a convex polytope, as {frozenset(vertex indices): affine dimension}."""
    verts_int = [tuple(int(x) for x in v) for v in verts_int]
    geo = embed(np.array(verts_int, float), n)
    out: dict = {}

    def rec(idx):
        key = frozenset(idx)
        if key in out:
            return
        pts = geo[list(idx)]
        A = pts - pts[0]
        d = int(np.linalg.matrix_rank(A, tol=1e-7)) if len(idx) > 1 else 0
        out[key] = d
        if d <= 0:
            return
        if d == 1:
            for i in idx:
                rec((i,))
            return
        _, _, vt = np.linalg.svd(A)
        P = A @ vt[:d].T
        hull = ConvexHull(P)
        idl = list(idx)
        seen = set()
        for eq in hull.equations:
            on = tuple(idl[i] for i in range(len(idl))
                       if abs(P[i] @ eq[:-1] + eq[-1]) < 1e-6)
            fk = frozenset(on)
            if fk in seen:
                continue
            seen.add(fk)
            rec(on)

    rec(tuple(range(len(verts_int))))
    return out


def _type_template(n, k):
    tm = _TYPE_FACE_TEMPLATE.get((n, k))
    if tm is None:
        tm = _enum_faces_local(n, canonical_vertices(n, k))
        _TYPE_FACE_TEMPLATE[(n, k)] = tm
    return tm


def _cell_faces(n, cell):
    """All faces of one cell as {frozenset(integer vertex tuples): dimension}."""
    cached = _FACE_CACHE.get((n, cell))
    if cached is not None:
        return cached
    k, t = cell
    tm = _type_template(n, k)
    Vi = cell_vertices_int(n, k, t)
    keys = [tuple(int(x) for x in v) for v in Vi]
    out = {frozenset(keys[i] for i in fs): d for fs, d in tm.items()}
    if len(_FACE_CACHE) < 500000:
        _FACE_CACHE[(n, cell)] = out
    return out


def _gf2_rank(columns):
    """Rank over GF(2) of a list of columns given as integer bit masks."""
    piv: dict = {}
    rank = 0
    for col in columns:
        c = col
        while c:
            hb = c.bit_length() - 1
            if hb in piv:
                c ^= piv[hb]
            else:
                piv[hb] = c
                rank += 1
                break
    return rank


def betti_numbers(n, cells):
    """Betti numbers [b0, b1, ..., bn] over GF(2) of the solid cell complex of the body.
    A solid ball has b0 = 1 and all others 0; b1..b_{n-2} count tunnels and b_{n-1}
    cavities."""
    cells = _norm_body(cells)
    faces: dict = {}
    for c in cells:
        for f, d in _cell_faces(n, c).items():
            faces[f] = d
    levels = {d: {} for d in range(n + 1)}
    for f, d in faces.items():
        levels[d][f] = len(levels[d])
    counts = {d: len(levels[d]) for d in range(n + 1)}
    ranks = {0: 0}
    for d in range(1, n + 1):
        lo = levels[d - 1]
        hi = levels[d]
        by_vertex = defaultdict(list)
        for f, fi in lo.items():
            for v in f:
                by_vertex[v].append((f, fi))
        cols = []
        for g in hi:
            mask = 0
            seen_fi = set()
            # every (d-1)-face of g has all its vertices in g, so it is listed under one
            for v in g:
                for f, fi in by_vertex.get(v, ()):
                    if fi in seen_fi:
                        continue
                    seen_fi.add(fi)
                    if f <= g:
                        mask |= (1 << fi)
            cols.append(mask)
        ranks[d] = _gf2_rank(cols)
    ranks[n + 1] = 0
    return [counts[d] - ranks[d] - ranks.get(d + 1, 0) for d in range(n + 1)]


def is_solid_ball(n, cells):
    """True if the body, after filling cavities, has b0 = 1 and b1 = ... = b_{n-1} = 0."""
    b = betti_numbers(n, fill_cavities(n, cells))
    return b[0] == 1 and all(x == 0 for x in b[1:n]) if n >= 2 else b[0] == 1


def _enclosure(n, cell, bodyset):
    return sum(1 for x in cell_neighbours(n, cell) if x in bodyset)


def _cap_tunnels(n, body, max_rounds=100000, margin=2, reducer_scan=24):
    """Add empty cells until b1 = ... = b_{n-1} = 0 (may leave pinches).

    Candidates are the empty cells next to the body, ranked by how many of their facet
    neighbours are in the body. Each round first tries the ``reducer_scan`` best-ranked
    candidates one at a time and keeps the first that lowers the sum of the middle Betti
    numbers (a narrow tunnel closed by one cell). If none does, it adds every candidate of
    the highest rank at once (a layer across a wide tunnel). Cavities are filled after
    every addition."""
    body = set(_norm_body(body))
    if n < 2 or len(body) <= 1:
        return body
    b = betti_numbers(n, body)
    S = sum(b[1:n])
    if S == 0:
        return body
    LO, HI = body_vertex_bbox(n, body)
    region = set(cells_in_box(n, LO - margin, HI + margin)) | body

    for _ in range(max_rounds):
        empty = region - body
        scored = []
        best_enc = 0
        for e in empty:
            enc = _enclosure(n, e, body)
            if enc >= 1:
                scored.append((enc, e))
                if enc > best_enc:
                    best_enc = enc
        if not scored:
            margin += 2                                     # widen the box once, else stop
            wider = set(cells_in_box(n, LO - margin, HI + margin)) | body
            if wider == region:
                break
            region = wider
            continue
        scored.sort(key=lambda t: (-t[0], tuple(-x for x in t[1][1]), -t[1][0]))

        reducer = None
        for enc, e in scored[:reducer_scan]:
            trial = set(fill_cavities(n, sorted(body | {e})))
            bt = betti_numbers(n, trial)
            if sum(bt[1:n]) < S:
                reducer, S = (e, trial, sum(bt[1:n])), sum(bt[1:n])
                break
        if reducer is not None:
            body = reducer[1]
        else:
            tier = [e for enc, e in scored if enc == best_enc]
            body |= set(tier)
            body = set(fill_cavities(n, sorted(body)))
            S = sum(betti_numbers(n, body)[1:n])
        if S == 0:
            break
    return body


def fill_until_solid_ball(n, cells, max_rounds=100000, margin=2):
    """Make the body a solid ball with no pinch: fill cavities, cap tunnels, brace pinches,
    and alternate the last two (at most six rounds) until both hold. Returns sorted cells;
    a body that is already a pinch-free solid ball is returned unchanged (sorted)."""
    body = set(fill_cavities(n, cells))
    if n < 2 or len(body) <= 1:
        return sorted(body)
    scan = 24 if n <= 4 else 8                              # fewer oracle calls at high d
    for _ in range(6):
        body = _cap_tunnels(n, body, max_rounds=max_rounds, margin=margin,
                            reducer_scan=scan)
        if not find_pinches(n, sorted(body)):
            return sorted(body)
        rep, ok = repair_pinches(n, sorted(body))
        body = set(rep) if ok else body
        body = set(fill_cavities(n, sorted(body)))
    return sorted(body)


# ══ handle guard used while a newborn grows ═════════════════════════════════════════════
def _cell_vkeys(n, cell):
    k, t = cell
    return [tuple(int(x) for x in v) for v in cell_vertices_int(n, int(k), t)]


def would_close_handle(n, body, cell, vset=None):
    """True if ``cell`` would touch the body at two or more places that are not joined
    through the cell's own edges, so that adding it might close a tunnel. A cell that meets
    the body in one connected patch of its boundary cannot change the middle Betti numbers.
    ``vset`` is the set of integer vertices of the body (computed if not given)."""
    k, t = _norm_cell(cell)
    vc = _cell_vkeys(n, (k, t))
    if vset is None:
        vset = set()
        for c in body:
            for v in _cell_vkeys(n, c):
                vset.add(v)
    sidx = set(i for i, v in enumerate(vc) if v in vset)
    if len(sidx) <= 1:
        return False
    adj = {i: [] for i in range(len(vc))}
    for a, bb in cell_type(n, k)["edges"]:
        adj[a].append(bb)
        adj[bb].append(a)
    seen = set()
    comps = 0
    for s in sidx:
        if s in seen:
            continue
        comps += 1
        if comps >= 2:
            return True
        stack = [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w in sidx and w not in seen:
                    seen.add(w)
                    stack.append(w)
    return comps >= 2
