"""The mesh of a body: nodes, muscles and elements built from a genome.

Body model (Methods, One cell in every dimension; Supplementary S7, Supplementary Table "The
cell types"; Supplementary S8 for the repair applied at build time).

Corners that cells share become one node and shared edges one muscle. Every edge of every
cell is a muscle with rest length equal to the cell edge (0.48 m in the paper's runs). Each
cell is split into elements (simplices) for the finite-element model. Each cell's mass,
DENSITY x its volume, is shared equally among its vertices; the simulator later multiplies
node masses by the mass scale of the dimension.

Before meshing, the body is made a pinch-free solid ball (``repair.fill_until_solid_ball``):
cavities and tunnels are filled and pinches braced. These cells are not written back to the
genome, so the simulated body can have more cells than the genome lists.
"""
from __future__ import annotations

import numpy as np

from .lattice import cell_type, cell_vertices_int, cell_volume, embed, simplex_volume
from .repair import fill_until_solid_ball

CELL_EDGE = 0.48                 # m; rest length of every muscle
DENSITY = 18.0                   # mass per unit volume before the mass scale
MUSCLE_STIFFNESS = 48.0          # before the spring scale of the dimension
MUSCLE_DAMPING = 2.6             # before the spring scale of the dimension
NODE_RADIUS_FRACTION = 0.30      # node radius as a fraction of the cell edge
LIFT = 0.05                      # m; height of the lowest node above the ground at build


class Node:
    """One mesh node: rest position ``q`` (list of floats, metres), ``mass``, ``coord`` (the
    integer lattice vertex, which identifies the node across parent and child bodies) and
    ``radius``. ``latticeIndex`` and ``material`` are fixed fields read by the simulator."""
    __slots__ = ("q", "mass", "coord", "latticeIndex", "material", "radius")

    def __init__(self, q, mass, coord, radius):
        self.q = q
        self.mass = mass
        self.coord = coord
        self.latticeIndex = 0
        self.material = "tissue"
        self.radius = radius


def _mesh_cells(n, active_cells, spacing, density, lift):
    active_cells = list(active_cells)
    node_id, coords = {}, []
    for (k, t) in active_cells:
        for v in cell_vertices_int(n, k, t):
            key = tuple(int(x) for x in v)
            if key not in node_id:
                node_id[key] = len(coords)
                coords.append(key)
    N = len(coords)
    q = embed(np.array(coords, float), n) * spacing
    cts = {k: cell_type(n, k) for k in {k for k, _ in active_cells}}

    sp_rest: dict = {}
    simplexes, mass = [], np.zeros(N)
    for (k, t) in active_cells:
        ct = cts[k]
        gid = [node_id[tuple(int(x) for x in v)] for v in cell_vertices_int(n, k, t)]
        for a, b in ct["edges"]:
            ia, ib = sorted((gid[a], gid[b]))
            sp_rest[(ia, ib)] = spacing
        cvol = 0.0
        for s in ct["simplices"]:
            simplexes.append({"nodes": tuple(gid[i] for i in s)})
            cvol += simplex_volume(q[[gid[i] for i in s]])
        for i in gid:
            mass[i] += density * cvol / len(gid)

    if lift:
        up = n - 1                                          # the last axis is up
        q[:, up] += LIFT - q[:, up].min()
    radius = spacing * NODE_RADIUS_FRACTION
    nodes = [Node(q[j].tolist(), float(mass[j] or density * spacing ** n), coords[j], radius)
             for j in range(N)]
    springs = [{"a": a, "b": b, "rest": r, "stiffness": MUSCLE_STIFFNESS,
                "damping": MUSCLE_DAMPING, "actuated": True}
               for (a, b), r in sp_rest.items()]
    return nodes, springs, simplexes


def build_mesh(n, active_cells, spacing: float = CELL_EDGE, density: float = DENSITY,
               lift: bool = True):
    """Build the simulated body of a genome.

    Called as ``build_mesh(genome["dim"], list(genome["cells"]), spacing=0.48, lift=True)``.
    ``active_cells`` is the genome's list of cells ``(k, t)`` (tuples or lists).

    Returns ``(nodes, springs, simplexes)``:
      nodes      list of ``Node`` (q, mass, coord, radius, latticeIndex, material), in the
                 order the cells first reach each vertex;
      springs    list of dicts {"a", "b", "rest", "stiffness", "damping", "actuated"}: one
                 per muscle, a < b, rest = spacing, stiffness 48, damping 2.6, all actuated;
      simplexes  list of dicts {"nodes": tuple of n+1 node indices}: the elements.
    With ``lift`` the body is raised so that its lowest node is 0.05 m above the ground."""
    cells = fill_until_solid_ball(n, list(active_cells))
    return _mesh_cells(n, cells, spacing, density, lift)


def genome_mesh(genome, **kw):
    """``build_mesh`` for a genome dict ``{"dim", "cells"}``."""
    return build_mesh(genome["dim"], list(genome["cells"]), **kw)


def simulated_cells(genome):
    """The cells of the body as simulated: the genome after the build-time repair."""
    return fill_until_solid_ball(genome["dim"], list(genome["cells"]))


def cell_mass(n: int, k: int, spacing: float = CELL_EDGE, density: float = DENSITY,
              mass_scale: float = 1.0) -> float:
    """Mass of one type-k cell: density x volume x the mass scale of the dimension."""
    return density * cell_volume(n, k, spacing) * mass_scale


def body_summary(genome, spacing: float = CELL_EDGE):
    """Counts that describe a body: cells in the genome and after repair, cells of each
    type after repair, nodes, muscles (every muscle is driven by the brain), elements."""
    n = genome["dim"]
    cells = simulated_cells(genome)
    nodes, springs, simplexes = _mesh_cells(n, cells, spacing, DENSITY, True)
    types: dict = {}
    for k, _ in cells:
        types[k] = types.get(k, 0) + 1
    return {
        "dim": n,
        "genome_cells": len(genome["cells"]),
        "cells": len(cells),
        "cells_by_type": dict(sorted(types.items())),
        "nodes": len(nodes),
        "muscles": len(springs),
        "elements": len(simplexes),
    }
