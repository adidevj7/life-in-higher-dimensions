"""The six mutation operators.

Body model and outer loop (Supplementary S6, Evolution and mutation; Supplementary Table
"The six mutation operators"; Supplementary Fig. "The six mutation operators").

Each child gets exactly one operator, drawn with the probabilities in ``OPERATOR_PROBABILITIES``; m is
the parent's number of cells:

  limb          grow one limb of max(4, 0.10 m) cells from a random boundary cell, adding
                at each step the outermost free cell next to the limb;
  add           max(3, 0.08 m) single-cell steps at boundary sites: 90 % add the outermost
                free cell, 10 % remove a boundary cell whose loss keeps the body in one piece;
  remove        as add, with 10 % additions and 90 % removals;
  remodel       as add, max(4, 0.13 m) steps, half additions and half removals;
  graft_prune   grow a limb of max(3, 0.10 m) cells, then remove as many boundary cells in one
                block around the boundary cell farthest from the limb;
  amputate      remove max(4, 0.10 m) cells in one block: the removable boundary cells
                nearest a random boundary cell.

Sizes are rounded with Python's ``round`` (halves to even) and are limited by the cell range
(80 to 320 cells in the paper's runs): growth stops at the upper limit, single-cell removals
and amputation stop at the lower limit. After the operator, cavities are filled; a child that
is not in one piece reverts to the parent; pinches are braced, or the child reverts to the
parent (``repair.repair_or_reject``). Tunnels are not capped here: they are capped when the
body is built for simulation (``mesh.build_mesh``), and those cells are not written back to
the genome.

The caller also applies the cap after repair: in the paper's runs a child whose cell list
is longer than the upper limit (320) keeps its parent's genome.
"""
from __future__ import annotations

import numpy as np

from .lattice import cell_centroid, cell_neighbours
from .repair import (
    _norm_cell, add_candidates, fill_cavities, is_connected, removable, repair_or_reject,
)
from .seeds import as_generator

MIN_CELLS = 80                  # no operator removes cells below this
MAX_CELLS = 320                 # growth stops here; longer children keep the parent

# Operator names and probabilities, index-aligned (the order matters for the random draw).
OPERATORS = ("limb", "add", "remove", "remodel", "graft_prune", "amputate")
OPERATOR_PROBABILITIES = np.array([0.18, 0.18, 0.18, 0.14, 0.14, 0.18], dtype=float)
# Nominal size of each operator, (floor, fraction): max(floor, round(fraction * m)) cells.
OPERATOR_SIZES = {"limb": (4, 0.10), "add": (3, 0.08), "remove": (3, 0.08),
                  "remodel": (4, 0.13), "graft_prune": (3, 0.10), "amputate": (4, 0.10)}
# Probability that a single-cell step of add / remove / remodel is an addition.
SCATTER_P_ADD = {"add": 0.9, "remove": 0.1, "remodel": 0.5}


def operator_size(op: str, m: int) -> int:
    """Nominal number of cells (or single-cell steps) of operator ``op`` on a body of m cells,
    before the 80-320 limits."""
    floor, frac = OPERATOR_SIZES[op]
    return max(floor, round(frac * m))


# ── localised primitives ─────────────────────────────────────────────────────────────────
def scatter_steps(genome, rng, p_add, n_ops, min_cells, max_cells):
    """``n_ops`` single-cell steps at boundary sites. Each step adds, with probability
    ``p_add``, one of the free cells with the fewest body neighbours (the outermost), unless
    the body has ``max_cells`` cells; otherwise it removes, if the body has more than
    ``min_cells`` cells, a random boundary cell whose loss keeps the body in one piece.
    Cavities are filled at the end. Returns a genome dict with sorted cells."""
    n = genome["dim"]
    body = set(genome["cells"])
    # This draw once decided an optional burst of extra steps (probability 0 in the
    # paper's runs); it is kept so that the random stream is unchanged.
    rng.random()
    ops = n_ops
    for _ in range(max(1, ops)):
        if rng.random() < p_add:
            if len(body) >= max_cells:
                continue                                    # at the cap an addition is skipped
            cands = add_candidates(n, body)
            if cands:
                deg = [sum(1 for nb in cell_neighbours(n, c) if nb in body) for c in cands]
                lo = min(deg)
                cands = [c for c, d in zip(cands, deg) if d == lo]
                body.add(cands[int(rng.integers(len(cands)))])
        elif len(body) > min_cells:
            rem = removable(n, body)
            edge = {c for c in body if any(nb not in body for nb in cell_neighbours(n, c))}
            rem = [c for c in rem if c in edge]
            if rem:
                body.discard(rem[int(rng.integers(len(rem)))])
    body = set(fill_cavities(n, body))
    if not is_connected(n, body):
        raise RuntimeError("single-cell steps split the body (removable() should prevent this)")
    return {"dim": n, "cells": sorted(body)}


def grow_localized(n, body, K, rng, return_added=False):
    """Grow one limb of up to K cells from a random boundary cell: each step adds a free
    cell next to the limb with the fewest body neighbours (random among ties). Cavities are
    filled; if the result is not in one piece the body is returned unchanged."""
    body = set(body)
    edge = [c for c in body if any(nb not in body for nb in cell_neighbours(n, c))]
    if not edge:
        return (body, set()) if return_added else body
    cur = set(body)
    limb = {edge[int(rng.integers(len(edge)))]}
    for _ in range(K):
        cands = list({nb for c in limb for nb in cell_neighbours(n, c) if nb not in cur})
        if not cands:
            break
        deg = [sum(1 for nb in cell_neighbours(n, c) if nb in cur) for c in cands]
        lo = min(deg)
        out = [c for c, d in zip(cands, deg) if d == lo]
        pick = out[int(rng.integers(len(out)))]
        cur.add(pick)
        limb.add(pick)
    cur = set(fill_cavities(n, cur))
    res = cur if is_connected(n, cur) else set(body)
    return (res, (res - body)) if return_added else res


def prune_localized(n, body, K, rng, avoid_pt=None, protect=frozenset()):
    """Remove up to K boundary cells in one block: repeatedly the removable boundary cell
    nearest a base cell. The base is a random boundary cell, or, when ``avoid_pt`` is given,
    the boundary cell farthest from it (no random draw then). Cells in ``protect`` are kept,
    and the body is never cut below 8 cells. Cavities are filled; if the result is not in
    one piece the body is returned unchanged."""
    body = set(body)
    if len(body) <= 8:
        return body
    edge = [c for c in body if any(nb not in body for nb in cell_neighbours(n, c))]
    if not edge:
        return body
    base = (max(edge, key=lambda c: float(np.linalg.norm(cell_centroid(n, c) - avoid_pt)))
            if avoid_pt is not None else edge[int(rng.integers(len(edge)))])
    base_pt = cell_centroid(n, base)
    cur = set(body)
    for _ in range(K):
        if len(cur) <= 8:
            break
        rem = set(removable(n, cur))
        local = [c for c in cur if c in rem and c not in protect
                 and any(nb not in cur for nb in cell_neighbours(n, c))]
        if not local:
            break
        pick = min(local, key=lambda c: float(np.linalg.norm(cell_centroid(n, c) - base_pt)))
        cur.discard(pick)
    cur = set(fill_cavities(n, cur))
    return cur if is_connected(n, cur) else set(body)


# ── one operator ─────────────────────────────────────────────────────────────────────────
def _apply_operator(genome, rng, min_cells, max_cells):
    """Draw one operator and apply it, without the pinch repair. Returns (genome, name)."""
    n = genome["dim"]
    body = set(genome["cells"])
    m = len(body)
    op = OPERATORS[int(rng.choice(len(OPERATORS), p=OPERATOR_PROBABILITIES))]

    if op in SCATTER_P_ADD:
        return scatter_steps(genome, rng, SCATTER_P_ADD[op], operator_size(op, m),
                             min_cells, max_cells), op
    if op == "limb":
        K = min(operator_size(op, m), max(0, max_cells - m))
        body = grow_localized(n, body, K, rng)
    elif op == "amputate":
        K = min(operator_size(op, m), max(0, m - min_cells))
        if K > 0:
            body = prune_localized(n, body, K, rng)
    else:  # graft_prune
        K = operator_size(op, m)
        body, grown = grow_localized(n, body, min(K, max(0, max_cells - m)), rng,
                                     return_added=True)
        grow_pt = (np.mean([cell_centroid(n, c) for c in grown], axis=0)
                   if grown else cell_centroid(n, next(iter(body))))
        body = prune_localized(n, body, K, rng, avoid_pt=grow_pt, protect=frozenset(grown))

    body = set(fill_cavities(n, body))
    if not is_connected(n, body):
        body = set(genome["cells"])
    return {"dim": n, "cells": sorted(body)}, op


def mutate(genome, rng, min_cells: int = MIN_CELLS, max_cells: int = MAX_CELLS):
    """Mutate a genome with one of the six operators. Returns (child genome, operator name).

    ``rng`` is a ``numpy.random.Generator`` (or an integer seed); in the paper's runs it is
    ``seeded_rng(run_seed, generation, child_index)``, with min_cells 80 and max_cells 320.
    The child's pinches are braced, or the child reverts to the parent's cells. The parent
    is not modified. A child longer than ``max_cells`` after repair is returned as it is:
    the caller decides (the paper's runs keep the parent's genome for it)."""
    rng = as_generator(rng)
    genome = {"dim": genome["dim"], "cells": [_norm_cell(c) for c in genome["cells"]]}
    child, op = _apply_operator(genome, rng, min_cells, max_cells)
    cells = repair_or_reject(genome["dim"], child["cells"], genome["cells"])
    return {"dim": genome["dim"], "cells": cells}, op
