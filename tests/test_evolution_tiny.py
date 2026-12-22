"""Tests of the outer loop (lihd.evolution): settings, the generation loop, resume.

Supplementary S6. The fast tests replace the inner loop by a deterministic stand-in (fitness
from a hash of the genome, plus 0.6 times the parent's fitness for an inherited brain, and
about one body in twenty failing), so that whole evolutions run in seconds without
simulation. ``tests/golden/evolution/standin_*.json`` were written by the training script of the
paper's runs driven by the same stand-in; the loop here must reproduce every organism (body,
parent, lineage, operator, age, inherited brain, fitness) and every generation's
candidates, Pareto ranks, cumulative front and survivors exactly.

The slow test runs a tiny real evolution on the CPU (simulation and learning included),
stops it after generation 1, resumes it, and checks that the result equals an uninterrupted
run.
"""
import glob
import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from lihd.evolution.config import (Placement, RECORDED_FLAGS, RunConfig, from_recorded, load,
                                   parse_recorded_argv)
from lihd.evolution.run import run

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests" / "golden" / "evolution"


# ----------------------------------------------------------------------------- stand-in

def _u(genome):
    cells = sorted([int(c[0]), [int(x) for x in c[1]]] for c in genome["cells"])
    h = hashlib.sha256(json.dumps(cells).encode()).digest()
    return int.from_bytes(h[:8], "little") / 2.0 ** 64


class StandIn:
    """Deterministic replacement of the inner loop (no simulation)."""

    def __init__(self, cfg):
        self.fail = cfg.failure_fitness
        self.rolling = cfg.rolling_penalty == "subtract"

    def evaluate(self, organisms):
        for o in organisms:
            u = _u(o.genome)
            if u < 0.05:
                o.fitness, o.brain, o.curve, o.body_nodes = self.fail, None, None, 0
            else:
                f = 20.0 * u + (0.6 * o.parent_fitness
                                if o.inherited and o.parent_fitness is not None else 0.0)
                if self.rolling:
                    f -= 15.0
                o.fitness = f
                o.brain = hashlib.sha256(repr(f).encode()).digest()
                o.curve = [round(f / 2, 5), round(f, 5)]
                o.body_nodes = len(o.genome["cells"])
            o.cautious = o.coverage = o.scoring = None

    def shutdown(self):
        pass


def _config(st):
    """The paper's settings of one condition and dimension, made small."""
    rec = json.loads((REPO / "configs" / "recorded" /
                      f"{'main' if st['cond'] == 'main' else 'rolling_penalised'}_{st['dim']}D_"
                      f"seed42.json").read_text())["config"]
    cfg = from_recorded(rec)
    return cfg.replace(generations=st["gens"], population=st["pop"], survivors=st["survivors"],
                       newborns_per_generation=st["newborns"], seed=st["seed"])


def _records(run_dir):
    """Organisms and generations as stored in a run folder (fitness at full precision for
    survivors, else six decimals, as in the archive)."""
    run_dir = Path(run_dir)
    orgs = {}
    for p in (run_dir / "archive" / "individuals").glob("*.json.gz"):
        with gzip.open(p, "rt") as fh:
            r = json.load(fh)
        cells = sorted([int(c[0]), [int(x) for x in c[1]]] for c in r["genome"]["cells"])
        orgs[str(r["uid"])] = [r["gen_born"], r["parent_id"], r["founder_id"], r["op"],
                               r["age"], r["warm"],
                               hashlib.sha256(json.dumps(cells).encode()).hexdigest()[:16],
                               r["fitness"]]
    surv = {}
    for p in (run_dir / "archive" / "survivors").glob("gen_*.json"):
        m = json.loads(p.read_text())
        surv[m["gen"]] = [s["uid"] for s in m["survivors"]]
        for s in m["survivors"]:
            if s["fitness"] is not None:
                orgs[str(s["uid"])][7] = float(s["fitness"])
    fronts = {}
    # a resumed run renamed the earlier segment's log to fronts.jsonl.prev-<time>
    paths = sorted((run_dir / "archive").glob("fronts.jsonl.prev-*"))
    for path in paths + [run_dir / "archive" / "fronts.jsonl"]:
        for line in path.read_text().splitlines():
            f = json.loads(line)
            fronts[f["gen"]] = f
    rj = json.loads((run_dir / "run.json").read_text())
    gens = [[ph["generation"], [i["id"] for i in ph["individuals"]],
             [i["rank"] for i in ph["individuals"]], fronts[ph["generation"]]["cum_front"],
             surv.get(ph["generation"])] for ph in rj["pareto_history"]]
    best_cells = sorted([int(c[0]), [int(x) for x in c[1]]] for c in rj["best_genome"]["cells"])
    best = [rj["best_fitness"], hashlib.sha256(json.dumps(best_cells).encode()).hexdigest()[:16]]
    return orgs, gens, best


CASES = ["standin_2D_main", "standin_2D_rolling", "standin_3D_main"]


@pytest.mark.parametrize("name", CASES)
def test_outer_loop_matches_original(name, tmp_path):
    gold = json.loads((GOLDEN / f"{name}.json").read_text())
    cfg = _config(gold["settings"])
    run(cfg, Placement(), tmp_path / "run", evaluator=StandIn(cfg))
    orgs, gens, best = _records(tmp_path / "run")
    assert sorted(orgs, key=int) == sorted(gold["organisms"], key=int)
    for uid, row in gold["organisms"].items():
        assert orgs[uid] == row, (uid, gold["organism_fields"])
    assert gens == gold["generations"]
    assert best == gold["best"]


def test_resume_equals_uninterrupted(tmp_path):
    gold = json.loads((GOLDEN / "standin_2D_main.json").read_text())
    cfg = _config(gold["settings"])
    out = tmp_path / "run"
    run(cfg.replace(generations=2), Placement(), out, evaluator=StandIn(cfg))
    run(cfg, Placement(), out, resume_from=out, evaluator=StandIn(cfg))
    orgs, gens, best = _records(out)
    # every organism and generation of the uninterrupted original run
    assert orgs == gold["organisms"]
    assert gens == gold["generations"] and best == gold["best"]


def test_stop_file_stops_at_a_generation_boundary(tmp_path):
    gold = json.loads((GOLDEN / "standin_2D_main.json").read_text())
    cfg = _config(gold["settings"])
    out = tmp_path / "run"
    out.mkdir()
    (out / "STOP").write_text("")
    run(cfg, Placement(), out, evaluator=StandIn(cfg))
    assert (out / "RESUMABLE").read_text().strip() == "gen=0"
    assert json.loads((out / "run.json").read_text())["generation"] == 0


# ----------------------------------------------------------------------------- settings

def test_config_files_and_recorded_settings():
    for cond in ("main", "rolling_penalised"):
        for d, (ss, ms) in zip((2, 3, 4, 5), ((20, 0.095), (10, 0.37), (5, 1.0), (2.5, 4.5))):
            c = load(REPO / "configs" / cond / f"{d}D.json")
            assert (c.dim, c.spring_scale, c.mass_scale) == (d, ss, ms)
            assert c.rolling_penalty == ("off" if cond == "main" else "subtract")
            assert (c.population, c.survivors, c.newborns_per_generation, c.generations) == \
                (36, 18, 12, 30)
    champs = glob.glob(str(REPO / "data" / "champions" / "*" / "*" / "settings.json"))
    for p in champs:
        c = from_recorded(json.loads(Path(p).read_text()))
        assert c.learning_steps == 400 and c.command_change_penalty == 10000.0
    recorded = glob.glob(str(REPO / "configs" / "recorded" / "*_seed*.json"))
    assert len(recorded) == 32
    for p in recorded:
        r = json.loads(Path(p).read_text())
        # the command line of the first segment and the configuration of the last differ
        # at most in batching (changed by some resumes)
        a = from_recorded(r["config"])
        b = from_recorded(parse_recorded_argv(r["argv"][1:]), strict=False)
        assert a.replace(bodies_per_batch=0).to_dict() == b.replace(bodies_per_batch=0).to_dict()


def test_flag_map_file_is_the_package_map():
    fmap = json.loads((REPO / "configs" / "recorded" / "flag_map.json").read_text())
    for old, e in RECORDED_FLAGS.items():
        assert fmap[old]["kind"] == e[0]
        if e[0] == "setting":
            assert fmap[old]["key"] == e[1]
        elif e[0] == "fixed":
            assert fmap[old]["value"] == e[1]
    assert set(fmap) - {"_not_recorded"} == set(RECORDED_FLAGS)


def test_refuses_what_is_not_implemented():
    # the recorded files carry the label age_fitness_pareto for the selection mode; no other label is read
    assert from_recorded({"dim": 2, "select_mode": "age_fitness_pareto"}).dim == 2
    for label in ("random", "tiered", "spectrum", "age-fitness Pareto"):
        with pytest.raises(ValueError):
            from_recorded({"dim": 2, "select_mode": label})
    with pytest.raises(ValueError):
        from_recorded({"dim": 2, "crossover_prob": 0.3})
    with pytest.raises(ValueError):
        RunConfig(dim=2, pick_front0=0.5)


# ----------------------------------------------------------------------------- real run

@pytest.mark.slow
def test_real_tiny_evolution_resumes_exactly(tmp_path):
    """Simulation and learning included, one CPU thread (the only setting at which runs
    are bit-repeatable): 2D, 3 newborns, then 3 children and 1 newborn per generation,
    2 learning steps of 0.5 s."""
    cfg = load(REPO / "configs" / "main" / "2D.json").replace(
        seed=3, generations=2, population=3, survivors=2, newborns_per_generation=1,
        learning_steps=2, episode_seconds=0.5, cautious_steps=1)
    cache = os.environ.get("LIHD_TAICHI_CACHE") or str(tmp_path / "taichi_cache")
    place = Placement(threads=1, taichi_cache=cache)
    run(cfg, place, tmp_path / "a")
    run(cfg.replace(generations=1), place, tmp_path / "b")
    run(cfg, place, tmp_path / "b", resume_from=tmp_path / "b")
    oa, ga, ba = _records(tmp_path / "a")
    ob, gb, bb = _records(tmp_path / "b")
    assert ga == gb and ba == bb and oa == ob
    fits = [r[7] for r in oa.values()]
    assert all(isinstance(f, float) and abs(f) < 100 for f in fits)
    assert (tmp_path / "a" / "best_brain.pt").exists()
