"""Tests of the body model (lihd.body) against the paper's tables and golden values.

The golden values in tests/golden/body/ come from the code that produced the paper's runs.
Tests marked ``slow`` build 4D bodies and take longer.
"""
import hashlib
import json
import os

import numpy as np
import pytest

import lihd.body as B
from lihd.body import repair as R
from lihd.body.lattice import cells_in_box, derive_facet_stencil

GOLDEN = os.path.join(os.path.dirname(__file__), "golden", "body")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha(cells):
    js = [[int(k), [int(x) for x in t]] for k, t in cells]
    return hashlib.sha256(json.dumps(js).encode()).hexdigest()


def _mesh_hash(nodes, springs, simplexes):
    q = np.array([nd.q for nd in nodes], dtype=np.float64)
    m = np.array([nd.mass for nd in nodes], dtype=np.float64)
    h = hashlib.sha256()
    h.update(q.tobytes())
    h.update(m.tobytes())
    h.update(json.dumps([list(nd.coord) for nd in nodes]).encode())
    h.update(json.dumps(springs).encode())
    h.update(json.dumps([list(s["nodes"]) for s in simplexes]).encode())
    return h.hexdigest()


def _load(name):
    with open(os.path.join(GOLDEN, name)) as fh:
        return json.load(fh)


# ── the paper's tables ───────────────────────────────────────────────────────────────────
# Supplementary Table "The cell types": d, k, name, vertices, edges, elements, volume (m^d),
# mass per cell (18 x volume x mass scale).
CELL_TABLE = [
    (2, (1, 2), "triangle", 3, 3, 1, 0.0998, 0.171),
    (3, (1, 3), "tetrahedron", 4, 6, 1, 0.0130, 0.0868),
    (3, (2,), "octahedron", 6, 12, 4, 0.0521, 0.347),
    (4, (1, 4), "5-cell", 5, 10, 1, 0.00124, 0.0223),
    (4, (2, 3), "rectified 5-cell", 10, 30, 11, 0.0136, 0.245),
    (5, (1, 5), "5-simplex", 6, 15, 1, 0.0000919, 0.00745),
    (5, (2, 4), "rectified 5-simplex", 15, 60, 26, 0.00239, 0.194),
    (5, (3,), "birectified 5-simplex", 20, 90, 66, 0.00607, 0.492),
]
MASS_SCALE = {2: 0.095, 3: 0.37, 4: 1.0, 5: 4.5}


@pytest.mark.parametrize("row", CELL_TABLE, ids=lambda r: f"{r[0]}D-{r[2]}")
def test_cell_types_match_paper_table(row):
    d, ks, name, nv, ne, nel, vol, mass = row
    for k in ks:
        ct = B.cell_type(d, k)
        assert B.CELL_NAMES[(d, k)] == name
        assert len(ct["verts_int"]) == nv
        assert len(ct["edges"]) == ne
        assert len(ct["simplices"]) == nel
        assert B.cell_volume(d, k, B.CELL_EDGE) == pytest.approx(vol, rel=5e-3)
        assert B.cell_mass(d, k, mass_scale=MASS_SCALE[d]) == pytest.approx(mass, rel=5e-3)


def test_constants():
    assert B.CELL_EDGE == 0.48
    assert B.DENSITY == 18
    assert B.MIN_CELLS == 80 and B.MAX_CELLS == 320
    assert B.CORE_CELLS == 8
    assert B.newborn_target.__defaults__ == (80, 160)        # target uniform on 90..150


def test_newborn_target_range():
    rng = np.random.default_rng(0)
    t = [B.newborn_target(rng) for _ in range(3000)]
    assert min(t) == 90 and max(t) == 150


# Supplementary Table "The six mutation operators": name, size floor, size fraction, probability.
OPERATOR_TABLE = [
    ("limb", 4, 0.10, 0.18), ("add", 3, 0.08, 0.18), ("remove", 3, 0.08, 0.18),
    ("remodel", 4, 0.13, 0.14), ("graft_prune", 3, 0.10, 0.14), ("amputate", 4, 0.10, 0.18),
]


def test_operators_match_paper_table():
    assert B.OPERATORS == tuple(r[0] for r in OPERATOR_TABLE)
    assert np.allclose(B.OPERATOR_PROBABILITIES, [r[3] for r in OPERATOR_TABLE], atol=0)
    assert B.OPERATOR_PROBABILITIES.sum() == pytest.approx(1.0, abs=1e-12)
    from lihd.body.mutation import SCATTER_P_ADD, operator_size
    for name, floor, frac, _ in OPERATOR_TABLE:
        for m in (10, 30, 80, 150, 320):
            assert operator_size(name, m) == max(floor, round(frac * m))
    assert SCATTER_P_ADD == {"add": 0.9, "remove": 0.1, "remodel": 0.5}


# ── the lattice ──────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_basis_and_unit_edges(n):
    Bm = B.lattice_basis(n)
    assert np.allclose(Bm.T @ Bm, np.eye(n), atol=1e-12)
    assert np.allclose(Bm.sum(0), 0, atol=1e-12)
    for k in range(1, n + 1):
        ct = B.cell_type(n, k)
        V = ct["verts_geo"]
        lens = [np.linalg.norm(V[a] - V[b]) for a, b in ct["edges"]]
        assert np.allclose(lens, 1.0, atol=1e-9)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_recorded_stencil_equals_geometry(n):
    derived = derive_facet_stencil(n)
    recorded = B.facet_stencil(n)
    assert {k: sorted(v) for k, v in derived.items()} == {k: sorted(v) for k, v in recorded.items()}


def test_neighbours_are_symmetric():
    for n in (2, 3, 4):
        for k in range(1, n + 1):
            c = (k, tuple([0] * (n + 1)))
            for nb in B.cell_neighbours(n, c):
                assert c in B.cell_neighbours(n, nb)


# ── seeds ────────────────────────────────────────────────────────────────────────────────
def test_derive_seed():
    tag = "newborn:42:0:3"
    want = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
    assert B.derive_seed(42, 0, 3, "newborn") == want
    assert B.derive_seed(None, 0, 3) is None


# ── golden values from the original code ─────────────────────────────────────────────────
GOLD = _load("newborn_mutation.json")


def _newborn(key):
    g = GOLD["newborn"][key]
    return B.new_genome(int(key[0]), B.seeded_rng(*g["seed_args"]))


@pytest.mark.parametrize("key", [k for k in GOLD["newborn"] if not k.startswith("4D")])
def test_newborn_golden(key):
    g = _newborn(key)
    assert len(g["cells"]) == GOLD["newborn"][key]["n_cells"]
    assert _sha(g["cells"]) == GOLD["newborn"][key]["sha256"]


@pytest.mark.slow
@pytest.mark.parametrize("key", [k for k in GOLD["newborn"] if k.startswith("4D")])
def test_newborn_golden_4d(key):
    test_newborn_golden(key)


def _chain(dim):
    g = _newborn(f"{dim}D_0")
    nodes, springs, simp = B.genome_mesh(g)
    gm = GOLD["newborn_mesh"][f"{dim}D_0"]
    assert (len(nodes), len(springs), len(simp)) == (gm["nodes"], gm["muscles"], gm["elements"])
    assert _mesh_hash(nodes, springs, simp) == gm["sha256"]
    for s, want in enumerate(GOLD["mutation_chain"][f"{dim}D"]):
        c, op = B.mutate(g, B.seeded_rng(42, s + 1, 0))
        assert op == want["op"]
        assert len(c["cells"]) == want["n_cells"]
        assert _sha(c["cells"]) == want["sha256"]
        assert R.is_connected(dim, set(c["cells"]))
        assert R.pinch_free(dim, c["cells"])
        if len(c["cells"]) <= B.MAX_CELLS:
            g = c


@pytest.mark.parametrize("dim", [2, 3])
def test_mesh_and_mutation_chain_golden(dim):
    _chain(dim)


@pytest.mark.slow
def test_mesh_and_mutation_chain_golden_4d():
    _chain(4)


def _champion(dim):
    gold = _load(f"champion_{dim}D_seed42.json")
    genome = gold["genome"]
    data = os.path.join(REPO, "data", "champions", "main", f"{dim}D_seed42", "genome.json")
    if os.path.exists(data):            # the released genome must be the one tested here
        with open(data) as fh:
            released = json.load(fh)
        cells = released.get("cells", released.get("genome", {}).get("cells"))
        assert _sha(cells) == gold["genome_sha256"]
    nodes, springs, simp = B.build_mesh(dim, list(genome["cells"]), spacing=0.48, lift=True)
    assert _mesh_hash(nodes, springs, simp) == gold["mesh_sha256"]
    s = gold["summary"]
    assert (len(nodes), len(springs), len(simp)) == (s["nodes"], s["muscles"], s["elements"])


@pytest.mark.parametrize("dim", [2, 3])
def test_champion_mesh_golden(dim):
    _champion(dim)


@pytest.mark.slow
def test_champion_mesh_golden_4d():
    _champion(4)


# ── repairs ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n", [2, 3])
def test_cavity_filled_and_notch_kept(n):
    block = set(cells_in_box(n, [-2] * (n + 1), [2] * (n + 1)))
    interior = sorted(c for c in block if all(nb in block for nb in B.cell_neighbours(n, c)))
    boundary = sorted(c for c in block if any(nb not in block for nb in B.cell_neighbours(n, c)))
    hole = interior[0]
    assert set(B.fill_cavities(n, block - {hole})) == block
    notch = boundary[0]
    assert set(B.fill_cavities(n, block - {notch})) == block - {notch}


def _betti_reference(n, cells):
    """All-pairs boundary matrices (slow, obviously correct) for comparison."""
    faces = {}
    for c in R._norm_body(cells):
        faces.update(R._cell_faces(n, c))
    levels = {d: [f for f, dd in faces.items() if dd == d] for d in range(n + 1)}
    ranks = {0: 0, n + 1: 0}
    for d in range(1, n + 1):
        lo = {f: i for i, f in enumerate(levels[d - 1])}
        cols = [sum(1 << i for f, i in lo.items() if f <= g) for g in levels[d]]
        ranks[d] = R._gf2_rank(cols)
    return [len(levels[d]) - ranks[d] - ranks[d + 1] for d in range(n + 1)]


def test_tunnel_is_found_and_capped():
    # a 3D ring of cells around an empty channel: b1 = 1 until the tunnel is capped
    n = 3
    block = set(cells_in_box(n, [-2] * 4, [2] * 4))
    axis_cells = [c for c in block if abs(B.cell_centroid(n, c)[0]) < 0.6
                  and abs(B.cell_centroid(n, c)[1]) < 0.6]
    ring = sorted(block - set(axis_cells))
    b = B.betti_numbers(n, ring)
    assert b == _betti_reference(n, ring)
    assert b[1] >= 1
    solid = B.fill_until_solid_ball(n, ring)
    assert set(ring) <= set(solid)
    assert B.betti_numbers(n, solid)[1:n] == [0] * (n - 1)
    assert B.pinch_free(n, solid) and B.is_connected(n, set(solid))


def test_pinch_is_braced():
    # two 2-cell bodies of 3D cells that share only one vertex
    n = 3
    a = (1, (0, 0, 0, 0))
    nb = B.cell_neighbours(n, a)[0]
    body = {a, nb}
    va = set(R._vkeys(n, a))
    for c in R._cells_at_node(n, next(iter(va))):
        if c not in body and all(x not in body for x in B.cell_neighbours(n, c)):
            body.add(c)
            break
    pinches = B.find_pinches(n, sorted(body))
    assert pinches
    rep, ok = B.repair_pinches(n, sorted(body))
    assert ok and set(body) <= set(rep) and B.pinch_free(n, rep)


def test_mutate_does_not_change_parent():
    g = _newborn("2D_0")
    before = json.dumps(g)
    B.mutate(g, B.seeded_rng(42, 1, 0))
    assert json.dumps(g) == before
