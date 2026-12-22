"""Age-fitness Pareto selection: who survives a generation and who becomes a parent.

Methods, Outer loop: evolution; Supplementary S6. An organism dominates another if it is at
least as fit and no older, and strictly better in one of the two (fitness up, age down).
Age counts mutations since the lineage's newborn, so a newborn (age 1) competes only with
other present and past newborns.

Survivors (``select_next_population``), in this order:

1. Fronts are taken one after another, fittest first within a front, until the survivor
   count (18) is reached. Beyond the first front, a lineage (all descendants of one newborn)
   that already holds ``cap_slots`` places (int(lineage_cap * survivors) = 6, a third) gets
   no more; its other members are dropped and later ones fill the places.
2. The cumulative front (the non-dominated organisms, one per age, the fittest at that
   age) is always kept. A member that step 1 left out is added back, and the survivor of
   the deepest front with the lowest fitness that is not protected makes room for it.
3. The front of the organisms whose brains were trained from scratch (newborns, and
   children whose parent had no trained brain), computed among those organisms only, is
   always kept in the same way, so that the fittest organism trained from scratch survives
   and newborns need only beat each other. Members of 2 and 3 are protected from removal.

Parents (``pick_parent``): each child's parent is drawn from the survivors, with probability
0.35 uniformly from their first Pareto front, 0.25 from their second, and 0.40 uniformly
from all survivors. Selection makes no random draws; parent choice uses the run's seeded
Python random stream.

A body that could not be simulated has ``fitness`` None or the failure fitness (0, or -1e9
when the rolling penalty can make fitness negative); it sorts last.
"""
from __future__ import annotations

import logging
import random as _random

log = logging.getLogger(__name__)

PICK_PROBABILITIES = (0.35, 0.25, 0.40)   # first front, second front, all survivors


def _fit(o, fail: float) -> float:
    return fail if o.fitness is None else o.fitness


def dominates(a, b, fail: float = 0.0) -> bool:
    """a dominates b: fitness at least b's, age at most b's, and better in one of them."""
    af, bf = _fit(a, fail), _fit(b, fail)
    return af >= bf and a.age <= b.age and (af > bf or a.age < b.age)


def pareto_fronts(population: list, fail: float = 0.0) -> list[list]:
    """Pareto fronts in order (front 0 first), each in population order. Sets ``.rank``."""
    remaining = list(population)
    fronts, rank = [], 0
    while remaining:
        front = [c for c in remaining
                 if not any(dominates(o, c, fail) for o in remaining if o is not c)]
        for o in front:
            o.rank = rank
        fronts.append(front)
        ids = {id(x) for x in front}
        remaining = [x for x in remaining if id(x) not in ids]
        rank += 1
    return fronts


def cumulative_front(candidates: list, fail: float = 0.0) -> list:
    """The non-dominated candidates, one per age (the fittest), sorted by fitness."""
    nd = [c for c in candidates
          if not any(dominates(o, c, fail) for o in candidates if o is not c)]
    best_by_age: dict[int, object] = {}
    for c in nd:
        cur = best_by_age.get(c.age)
        if cur is None or _fit(c, fail) > _fit(cur, fail):
            best_by_age[c.age] = c
    return sorted(best_by_age.values(), key=lambda c: _fit(c, fail))


def take_fronts(fronts: list[list], target: int, cap_slots: int, fail: float = 0.0) -> list:
    """Step 1: survivors taken front by front, fittest first within a front (ties keep
    population order), with the lineage cap applied beyond the first front.
    ``cap_slots`` <= 0 means no cap: whole fronts are taken while they fit, and the last
    front that does not fit is cut by fitness."""
    key = lambda c: _fit(c, fail)
    survivors: list = []
    if cap_slots <= 0:
        for front in fronts:
            if len(survivors) + len(front) <= target:
                survivors.extend(front)
            else:
                front.sort(key=key, reverse=True)
                survivors.extend(front[: target - len(survivors)])
                break
        return survivors
    held: dict[int, int] = {}
    for fi, front in enumerate(fronts):
        if len(survivors) >= target:
            break
        for c in sorted(front, key=key, reverse=True):
            if len(survivors) >= target:
                break
            if fi > 0 and held.get(c.founder_id, 0) >= cap_slots:
                continue
            survivors.append(c)
            held[c.founder_id] = held.get(c.founder_id, 0) + 1
    return survivors


def _make_room(survivors: list, protected: set, fail: float):
    """Remove and return the unprotected survivor of the deepest front with the lowest
    fitness; None if every survivor is protected."""
    pool = [s for s in survivors if id(s) not in protected]
    if not pool:
        return None
    victim = max(pool, key=lambda s: (s.rank, -_fit(s, fail)))
    survivors.remove(victim)
    return victim


def scratch_front(candidates: list, fail: float = 0.0) -> list:
    """Front of the organisms whose brains were trained from scratch, computed among those
    organisms only; empty when every candidate was trained from scratch (then the global
    front, which is kept anyway, is the same set)."""
    scratch = [c for c in candidates if not c.inherited]
    if len(scratch) == len(candidates):
        return []
    return [c for c in scratch
            if not any(dominates(o, c, fail) for o in scratch if o is not c)]


def select_next_population(candidates: list, fronts: list[list], elite_front: list,
                           target: int, cap_slots: int, keep_scratch: bool,
                           fail: float = 0.0) -> list:
    """The survivors of one generation, in the order they are kept (see module docstring).
    ``fronts`` = ``pareto_fronts(candidates)``; ``elite_front`` = ``cumulative_front``."""
    population = take_fronts(fronts, target, cap_slots, fail)
    make_room = cap_slots > 0 or keep_scratch
    sfront = scratch_front(candidates, fail) if keep_scratch else []
    protected = {id(e) for e in elite_front} | {id(c) for c in sfront}
    kept = {id(s) for s in population}
    for e in elite_front:
        if id(e) not in kept:
            population.append(e)
            if (make_room and len(population) > target
                    and _make_room(population, protected, fail) is None):
                log.warning("cumulative-front member added back with every survivor "
                            "protected: %d survivors", len(population))
    if sfront:
        kept = {id(s) for s in population}
        for c in sfront:
            if id(c) not in kept:
                c.kept_as_scratch = True
                population.append(c)
                if (len(population) > target
                        and _make_room(population, protected, fail) is None):
                    log.warning("scratch-front member added back with every survivor "
                                "protected: %d survivors", len(population))
    if len(population) < target:
        log.warning("only %d survivors (< %d): the lineage cap left too few candidates",
                    len(population), target)
    return population


def cap_slots_for(lineage_cap: float, survivors: int) -> int:
    """Places one lineage may hold beyond the first front: max(1, int(cap * survivors)),
    or 0 (no cap) when ``lineage_cap`` is 0."""
    return max(1, int(lineage_cap * survivors)) if lineage_cap > 0 else 0


def pick_parent(fronts: list[list], population: list, probabilities=PICK_PROBABILITIES,
                rng=None):
    """Draw one parent. Returns (parent, source) with source "front0", "front1" or "random".
    One ``rng.random()`` chooses the pool and one ``rng.choice`` the parent. A missing
    second front falls back to the first; ``fronts`` are those of ``population``."""
    rng = rng or _random
    p0, p1, _ = probabilities
    front0 = fronts[0] if fronts else population
    front1 = fronts[1] if len(fronts) > 1 else front0
    r = rng.random()
    if r < p0:
        return rng.choice(front0), "front0"
    if r < p0 + p1:
        return rng.choice(front1), "front1"
    return rng.choice(population), "random"
