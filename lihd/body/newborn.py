"""Newborn bodies: growth from an 8-cell core to a random target of 90 to 150 cells.

Body model (Methods, A newborn; Supplementary S8 and Supplementary Fig. "Bodies, defects
and repairs" c).

A newborn grows from a compact core of 8 cells, one cell at a time, at random sites next
to the body. A site that would touch the body in two separate places (and so might close
a tunnel) is replaced by another random site when one exists; a site that makes a pinch is
braced at once, or dropped. The grown body is then made a pinch-free solid ball
(``repair.fill_until_solid_ball``), which can add many cells. All random draws come from
one ``numpy.random.Generator``.
"""
from __future__ import annotations

import numpy as np

from .lattice import cell_centroid, cell_neighbours
from .repair import (
    _cell_vkeys, _collar_core, add_candidates, fill_cavities, fill_until_solid_ball,
    find_pinches, find_pinches_at, repair_pinches, would_close_handle,
)
from .seeds import as_generator

CORE_CELLS = 8                  # size of the compact core a newborn grows from
NEWBORN_MIN_CELLS = 80          # the target is drawn from [min + 10, max - 10] = [90, 150]
NEWBORN_MAX_CELLS = 160


def compact_core(n: int, target: int):
    """A compact facet-connected set of ``target`` cells grown from the type-1 cell at the
    origin, each step adding the free neighbour nearest the centre of the current cells.
    Draws no random numbers."""
    body = {(1, tuple([0] * (n + 1)))}
    while len(body) < target:
        cands = {nb for c in body for nb in cell_neighbours(n, c) if nb not in body}
        if not cands:
            break
        cen = np.mean([cell_centroid(n, c) for c in body], axis=0)
        body.add(min(cands, key=lambda c: np.linalg.norm(cell_centroid(n, c) - cen)))
    return body


def newborn_target(rng, min_cells: int = NEWBORN_MIN_CELLS,
                   max_cells: int = NEWBORN_MAX_CELLS) -> int:
    """Target size of a newborn: a uniform integer in [min_cells + 10, max_cells - 10]."""
    lo, hi = int(min_cells) + 10, int(max_cells) - 10
    lo = max(lo, CORE_CELLS)
    hi = max(hi, lo)
    return int(rng.integers(lo, hi + 1))


def grow_newborn(n, target, rng, core=CORE_CELLS):
    """Grow a body of about ``target`` cells from a compact core (see module docstring) and
    return it, sorted, as a pinch-free solid ball."""
    target = max(int(target), 1)
    body = set(fill_cavities(n, compact_core(n, min(int(core), target))))
    if find_pinches(n, sorted(body)):
        rep, ok = repair_pinches(n, sorted(body))
        if ok:
            body = set(rep)
    vset = set()
    for c in body:
        for v in _cell_vkeys(n, c):
            vset.add(v)

    guard = 0
    max_guard = 200 * target
    while len(body) < target and guard < max_guard:
        guard += 1
        cands = add_candidates(n, body)
        if not cands:
            break
        c = cands[int(rng.integers(len(cands)))]
        if would_close_handle(n, body, c, vset):
            alt = [x for x in cands if not would_close_handle(n, body, x, vset)]
            if alt:
                c = alt[int(rng.integers(len(alt)))]
            # else keep c; the final repair caps any tunnel it makes
        trial = body | {c}
        added_now = None
        local = find_pinches_at(n, trial, [c])
        if not local:
            added_now = {c}
            body = trial
        else:
            add_all: set = set()
            ok = True
            probe = set(trial)
            for p in local:
                nodes = [tuple(int(x) for x in v) for v in p["nodes"]]
                a = _collar_core(n, probe, nodes, None)
                if a is None:
                    ok = False
                    break
                probe |= a
                add_all |= a
            if ok:
                cand_body = trial | add_all
                touched = [c] + list(add_all)
                if not find_pinches_at(n, cand_body, touched):
                    added_now = {c} | add_all
                    body = cand_body
            # otherwise the site is dropped and another is drawn
        if added_now:
            for cc in added_now:
                for v in _cell_vkeys(n, cc):
                    vset.add(v)
        if len(body) >= target:
            break

    for _ in range(3):
        body = set(fill_until_solid_ball(n, sorted(body)))
        if not find_pinches(n, sorted(body)):
            break
        rep, ok = repair_pinches(n, sorted(body))
        if ok:
            body = set(rep)
        else:
            break
    return sorted(body)


def new_genome(dim: int, rng, min_cells: int = NEWBORN_MIN_CELLS,
               max_cells: int = NEWBORN_MAX_CELLS) -> dict:
    """A newborn genome ``{"dim": dim, "cells": [(k, t), ...]}``.

    ``rng`` is a ``numpy.random.Generator`` or an integer seed. In the paper's runs it is
    ``seeded_rng(run_seed, generation, index, "newborn")`` (generation 0 for the first 36 newborns)
    and min_cells, max_cells are 80 and 160, so the target is uniform on 90..150. One draw
    sets the target, the rest drive the growth."""
    rng = as_generator(rng)
    target = newborn_target(rng, min_cells, max_cells)
    body = grow_newborn(dim, target, rng)
    return {"dim": dim, "cells": list(body)}
