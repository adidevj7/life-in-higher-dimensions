"""Tests of age-fitness Pareto selection and parent choice (lihd.evolution.selection).

Supplementary S6. ``tests/golden/selection/selection_cases.json.gz`` holds (a) 200 random
populations with the survivors, fronts and parent draws that the code of the paper's runs
gave for them, and (b) the populations of every generation of the 32 runs of the paper as
they recorded them (organism number, age, fitness, lineage, inherited brain), with what the
runs recorded: Pareto ranks, first front, cumulative front, survivors and, where the run
kept its random state, the parents of the next generation's children. The selection rules must
reproduce all of them exactly.
"""
import gzip
import json
import os
import random

import pytest

from lihd.evolution import selection as S
from lihd.evolution.organism import Organism
from lihd.evolution.run import KEY_RANGE, inherits

GOLDEN = os.path.join(os.path.dirname(__file__), "golden", "selection", "selection_cases.json.gz")


@pytest.fixture(scope="module")
def cases():
    with gzip.open(GOLDEN, "rt") as fh:
        return json.load(fh)


def _orgs(rows):
    out = []
    for c in rows:
        o = Organism({"dim": 2, "cells": []}, uid=int(c["uid"]), key=0, age=int(c["age"]),
                     founder_id=c["founder_id"])
        o.fitness = None if c["fitness"] is None else float(c["fitness"])
        o.inherited = bool(c.get("warm", 0))
        out.append(o)
    return out


def _rows(recorded):
    return [{"uid": r[0], "age": r[1], "fitness": r[2], "founder_id": r[3], "warm": r[4]}
            for r in recorded]


def _select(rows, st):
    fail = -1.0e9 if st.get("rolling_penalty") else 0.0
    orgs = _orgs(rows)
    target = int(st["survivors"])
    fronts = S.pareto_fronts(orgs, fail)
    elite = S.cumulative_front(orgs, fail)
    surv = S.select_next_population(orgs, fronts, elite, target,
                                    S.cap_slots_for(float(st["lineage_cap"]), target),
                                    bool(st["cold_front_guarantee"]), fail)
    return {"ranks": [o.rank for o in orgs], "fronts": [[o.uid for o in f] for f in fronts],
            "cum_front": [e.uid for e in elite], "survivors": [s.uid for s in surv]}, surv, fail


def _picks(population, st, n, fail):
    """Parents of n children, with the draws the generation loop makes per child."""
    rng = random.Random()
    if st.get("rng_state") is not None:
        s = st["rng_state"]
        rng.setstate((int(s[0]), tuple(int(x) for x in s[1]),
                      None if s[2] is None else float(s[2])))
    else:
        rng.seed(int(st["pick_seed"]))
    fronts = S.pareto_fronts(population, fail)
    out = []
    for _ in range(n):
        p, src = S.pick_parent(fronts, population, tuple(st["pick"]), rng)
        if src != "random":
            rng.random()          # crossover coin
        rng.random()              # extra-mutation coin
        rng.randrange(KEY_RANGE)  # organism key
        out.append([p.uid, src])
    return out


def test_synthetic_populations(cases):
    for c in cases["synthetic"]:
        st, exp = c["settings"], c["expected"]
        got, surv, fail = _select(c["population"]["candidates"], st)
        for k in ("ranks", "fronts", "cum_front", "survivors"):
            assert got[k] == exp[k], k
        assert _picks(surv, st, int(st["n_parent_picks"]), fail) == exp["parent_picks"]


def test_recorded_generations_of_the_32_runs(cases):
    n_surv = n_manifest = n_picks = 0
    for run in cases["recorded_runs"]:
        st = run["settings"]
        for g in run["generations"]:
            got, _, fail = _select(_rows(g["candidates"]), st)
            assert got["ranks"] == g["ranks"]
            if g["front0"] is not None:
                assert got["fronts"][0] == g["front0"]
            if g["cum_front"] is not None:
                assert got["cum_front"] == g["cum_front"]
            if g["survivors"] is not None:
                assert got["survivors"] == g["survivors"], (run["campaign"], run["dim"],
                                                           run["seed"], g["gen"])
                n_surv += 1
                n_manifest += g["survivors_source"] == "manifest"
            if "rng_state" in g and g["survivors"] is not None:
                by = {r["uid"]: r for r in _rows(g["candidates"])}
                pop = _orgs([by[u] for u in g["survivors"]])
                st2 = dict(st, rng_state=g["rng_state"])
                picks = _picks(pop, st2, len(g["next_brood_parents"]), fail)
                assert [p[0] for p in picks] == g["next_brood_parents"]
                n_picks += 1
        if run.get("gen0"):
            g0 = run["gen0"]
            fail = -1.0e9 if st["rolling_penalty"] else 0.0
            pop = _orgs(_rows(g0["population"]))
            picks = _picks(pop, dict(st, rng_state=g0["rng_state"]),
                           len(g0["next_brood_parents"]), fail)
            assert [p[0] for p in picks] == g0["next_brood_parents"]
            n_picks += 1
    # every recorded survivor list that can be checked (all but the last generation of a
    # run without survivor records) and every recorded parent draw
    assert (n_surv, n_manifest, n_picks) == (952, 720, 720)


def _o(uid, age, fit, founder=None, inherited=True):
    o = Organism({"dim": 2, "cells": []}, uid=uid, key=0, age=age, founder_id=founder)
    o.fitness, o.inherited = fit, inherited
    return o


def test_domination_and_fronts():
    a, b, c, d = _o(1, 1, 10.0), _o(2, 2, 10.0), _o(3, 1, 5.0), _o(4, 3, 20.0)
    assert S.dominates(a, b) and S.dominates(a, c) and not S.dominates(a, d)
    assert not S.dominates(a, a)
    fronts = S.pareto_fronts([a, b, c, d])
    assert [[o.uid for o in f] for f in fronts] == [[1, 4], [2, 3]]
    # a failed organism (fitness None) counts as the failure fitness and sorts last
    e = _o(5, 1, None)
    assert S.dominates(c, e) and S.pareto_fronts([c, e])[1] == [e]


def test_lineage_cap_beyond_first_front():
    # lineage 1 holds the whole first front (a staircase of age and fitness) and has more
    # organisms behind it; lineage 2 only behind
    front0 = [_o(i, i, 10.0 * i, founder=1) for i in range(1, 4)]
    rest1 = [_o(10 + i, 5, 25.0 - i, founder=1) for i in range(6)]
    rest2 = [_o(20 + i, 6, 24.5 - i, founder=2) for i in range(6)]
    cands = front0 + rest1 + rest2
    fronts = S.pareto_fronts(cands)
    assert [o.uid for o in fronts[0]] == [1, 2, 3]
    surv = S.take_fronts(fronts, 9, cap_slots=4)
    # the first front counts toward the cap, so lineage 1 gets only one more place; lineage
    # 2 is capped at 4 as well, which leaves the 9 places one short
    assert sum(s.founder_id == 1 for s in surv) == 4
    assert sum(s.founder_id == 2 for s in surv) == 4 and len(surv) == 8
    assert S.cap_slots_for(0.34, 18) == 6 and S.cap_slots_for(0.0, 18) == 0
    assert S.cap_slots_for(0.34, 2) == 1


def test_scratch_front_is_kept():
    best = _o(1, 2, 100.0, founder=1)                                   # inherited brain
    behind = [_o(2 + i, 4, 90.0 - i, founder=2 + i) for i in range(5)]  # inherited brains
    newborn = _o(9, 1, 1.0, founder=9, inherited=False)
    # trained from scratch because its parent had no weights; dominated by `best`
    scratch_child = _o(10, 3, 50.0, founder=10, inherited=False)
    cands = [best] + behind + [newborn, scratch_child]
    assert S.scratch_front(cands) == [newborn, scratch_child]
    elite = S.cumulative_front(cands)
    assert elite == [newborn, best]
    surv = S.select_next_population(cands, S.pareto_fronts(cands), elite, 3, 1, True)
    assert surv == [best, newborn, scratch_child] and scratch_child.kept_as_scratch
    surv2 = S.select_next_population(cands, S.pareto_fronts(cands), elite, 3, 1, False)
    assert surv2 == [best, newborn, behind[0]]


def test_parent_pick_shares():
    pop = [_o(i, i, float(10 - i)) for i in range(1, 10)]  # one organism per front
    fronts = S.pareto_fronts(pop)
    rng = random.Random(1)
    n = 20000
    src = [S.pick_parent(fronts, pop, S.PICK_PROBABILITIES, rng)[1] for _ in range(n)]
    for name, p in zip(("front0", "front1", "random"), S.PICK_PROBABILITIES):
        assert abs(src.count(name) / n - p) < 0.015


def test_every_child_inherits_at_fraction_one():
    assert all(inherits(i, 1.0) for i in range(36))
    assert [inherits(i, 0.5) for i in range(4)] == [True, False, True, False]
    assert not any(inherits(i, 0.0) for i in range(5))
