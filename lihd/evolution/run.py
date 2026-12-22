"""The outer loop: evolution of bodies whose brains learn.

Methods, Outer loop: evolution; Supplementary S6. Generation 0 trains ``population`` (36)
newborns. Every later generation (30 in the paper's runs):

1. each of ``population`` (36) children gets a parent drawn from the survivors
   (``selection.pick_parent``); the child is a copy of the parent's body with one mutation
   (``lihd.body.mutate``) and age parent + 1, and it inherits the parent's trained brain
   (``inheritance``). A child whose cell list exceeds ``max_cells`` (320) keeps its
   parent's body unchanged and is trained again on it;
2. ``newborns_per_generation`` (12) new random bodies (age 1) are added;
3. all children and newborns are trained (``evaluate``) and scored;
4. survivors (18) are chosen from the previous survivors and the new organisms
   (``selection.select_next_population``). Survivors keep their age and fitness and are not
   trained again. Generation 0 has no selection: all 36 newborns compete in generation 1.

Random streams. The run seed drives everything that shapes bodies and lineages: the
Python stream ``random.Random(seed)`` makes, for each child in order, the parent draw (one
``random()``, one ``choice``), a crossover coin when the parent came from a front, an
extra-mutation coin, and the organism's ``key`` (``randrange(10**9)``). The crossover and
extra-mutation coins have probability 0 in the paper's runs and their branches are not
part of this package, but the draws are made, because they are part of the stream that
picks later parents. Newborn bodies and mutations draw from their own NumPy generators
seeded by sha256 of (seed, generation, index) (``lihd.body.seeded_rng``), so they do not
depend on the order in which they are computed. The starting weights of a new brain do not
follow the run seed (``evaluate``).
"""
from __future__ import annotations

import copy
import logging
import multiprocessing as mp
import random
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from lihd.body import derive_seed, mutate, new_genome

from . import archive as A
from .config import Placement, RunConfig
from .evaluate import apply_scored_fitness, make_evaluator
from .organism import Organism, UidCounter
from .resume import check_settings, read_resume_point, restore
from .selection import (cap_slots_for, cumulative_front, pareto_fronts, pick_parent,
                        select_next_population)

log = logging.getLogger(__name__)

KEY_RANGE = 1_000_000_000


def inherits(child_index: int, fraction: float) -> bool:
    """Does mutant ``child_index`` start from its parent's brain? A fixed, evenly spread
    share ``fraction`` of the brood (all children at 1.0, the paper's value); no random
    draw."""
    if fraction <= 0.0:
        return False
    return (child_index * fraction) % 1.0 < fraction - 1e-9


def champion_key(o, fail: float):
    """Sort key for the best organism: fitness (an unscored organism counts as failed).
    When fitness can be negative (rolling penalty on), an organism without trained weights
    never ranks above one with weights."""
    f = fail if o.fitness is None else float(o.fitness)
    if fail == 0.0:
        return f
    return (1 if o.brain is not None else 0, f)


def _newborn_task(t):
    dim, seed_int, min_cells, max_cells = t
    return new_genome(dim, seed_int, min_cells, max_cells)


def _mutation_task(t):
    genome, seed_int, min_cells, max_cells = t
    return mutate(genome, seed_int, min_cells, max_cells)


class _Pool:
    """Process pool for newborns and mutations (fork, so no Taichi state is copied in a
    broken way: the pool is used only for pure NumPy body code)."""

    def __init__(self, n: int):
        self.n = int(n)
        self.pool = None

    def map(self, fn, tasks):
        if self.n <= 0 or len(tasks) <= 1:
            return [fn(t) for t in tasks]
        if self.pool is None:
            self.pool = mp.get_context("fork").Pool(processes=self.n)
        return self.pool.map(fn, tasks)

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def placement_record(place: Placement) -> dict:
    """What is recorded about placement."""
    return {"device": place.device, "n_gpus": len(place.gpus), "threads": place.threads,
            "mesh_workers": place.mesh_workers, "mutation_workers": place.mutation_workers}


def run(cfg: RunConfig, place: Placement, output, resume_from=None, stop_file=None,
        allow_changes=(), evaluator=None) -> object:
    """Run (or resume) an evolution; returns the best organism. ``output`` is the run
    folder; ``resume_from`` a run folder to continue (may be ``output`` itself).
    ``evaluator`` replaces the inner loop (an object with ``evaluate(organisms)`` and
    ``shutdown()``; used by the tests to run the outer loop without simulation)."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = cfg.to_dict()
    placement = placement_record(place)
    point = read_resume_point(resume_from) if resume_from else None
    if point is not None:
        diff = check_settings(point, settings, allow_changes)
        if diff:
            raise SystemExit(f"settings differ from the run being resumed: {diff} "
                             f"(pass them to allow_changes to accept)")
        old_v = point["run"].get("versions", {}).get("lihd")
        new_v = A.versions().get("lihd")
        if old_v != new_v:
            log.warning("resuming a run written by lihd %s with lihd %s", old_v, new_v)

    stop = {"requested": False}

    def _on_stop(signum, frame):
        stop["requested"] = True
    try:
        signal.signal(signal.SIGUSR1, _on_stop)
    except Exception:
        pass
    stop_path = Path(stop_file) if stop_file else output / "STOP"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for p in (output / "run.json", output / "history.csv"):
        A.move_aside(p, stamp)
    in_place = point is not None and Path(resume_from).resolve() == output.resolve()
    arch = A.ArchiveWriter(output, settings, placement, stamp, cfg.archive_top_lineages,
                           resuming=in_place)

    fail = cfg.failure_fitness
    rng = random.Random(cfg.seed)
    probs = (cfg.pick_front0, cfg.pick_front1, cfg.pick_uniform)
    pool = _Pool(place.mutation_workers)
    if evaluator is None:
        evaluator = make_evaluator(cfg, place)
    resumed_from = None
    try:
        if point is not None:
            (population, best, history, pareto_history, start_gen, uids,
             resumed_from) = restore(point, rng)
            if best is None:
                best = max(population, key=lambda o: champion_key(o, fail))
            A.save_run(output, best, history, pareto_history, settings, placement, resumed_from)
            A.write_fitness_curve(output, history)
        else:
            start_gen = 1
            uids = UidCounter(1)
            tasks = [(cfg.dim, derive_seed(cfg.seed, 0, i, "newborn"), cfg.min_cells,
                      cfg.newborn_max_cells) for i in range(cfg.population)]
            genomes = pool.map(_newborn_task, tasks)
            population = [Organism(g, uid=uids(), key=rng.randrange(KEY_RANGE))
                          for g in genomes]
            log.info("generation 0: training %d newborns", len(population))
            t0 = time.time()
            evaluator.evaluate(population)
            apply_scored_fitness(population)
            best = max(population, key=lambda o: champion_key(o, fail))
            fronts = pareto_fronts(population, fail)
            elite = cumulative_front(population, fail)
            for o in population:
                o.elite = False
            for e in elite:
                e.elite = True
            pareto_history = [A.pareto_entry(0, population, elite, cfg.cautious_steps > 0)]
            arch.record(population, elite, 0, time.time() - t0)
            arch.snapshot_rng(0, rng)
            row = A.history_row(0, best, best, len(fronts[0]) if fronts else 0,
                                time.time() - t0)
            history = [row]
            log.info("gen   0 | best %.4f | nodes %d | first front %d", row["best_fitness"],
                     row["cells"], row["pareto_front"])
            A.save_run(output, best, history, pareto_history, settings, placement)
            A.write_fitness_curve(output, history)

        for gen in range(start_gen, cfg.generations + 1):
            if stop["requested"] or stop_path.exists():
                log.info("stop requested before generation %d; generation %d is the resume "
                         "point", gen, gen - 1)
                A.save_run(output, best, history, pareto_history, settings, placement,
                           resumed_from)
                (output / "RESUMABLE").write_text(f"gen={gen - 1}\n", encoding="utf-8")
                break
            t0 = time.time()
            fronts = pareto_fronts(population, fail)

            # children: parent draws and coins on the seeded stream, in this exact order
            children, tasks = [], []
            while len(children) < cfg.population:
                idx = len(children)
                parent, source = pick_parent(fronts, population, probs, rng)
                if source != "random":
                    rng.random()        # crossover coin (probability 0, see above)
                rng.random()            # extra-mutation coin (probability 0)
                child = Organism(copy.deepcopy(parent.genome), uid=uids(),
                                 key=rng.randrange(KEY_RANGE), age=parent.age + 1,
                                 parent_id=parent.uid, founder_id=parent.founder_id)
                if inherits(idx, cfg.inherit_fraction) and parent.brain is not None:
                    child.inherited = True
                    child.parent_genome = parent.genome
                    child.parent_brain = parent.brain
                    child.parent_fitness = parent.fitness
                children.append(child)
                tasks.append((child.genome, derive_seed(cfg.seed, gen, idx), cfg.min_cells,
                              cfg.max_cells))
            over_cap = 0
            for child, (g, op) in zip(children, pool.map(_mutation_task, tasks)):
                child.op = op
                if len(g["cells"]) > cfg.max_cells:
                    over_cap += 1           # keeps the parent's body
                    continue
                child.genome = g
            nb = [(cfg.dim, derive_seed(cfg.seed, gen, i, "newborn"), cfg.min_cells,
                   cfg.newborn_max_cells) for i in range(cfg.newborns_per_generation)]
            for g in pool.map(_newborn_task, nb):
                children.append(Organism(g, uid=uids(), key=rng.randrange(KEY_RANGE), age=1))
            log.info("generation %d: %d children (%d over %d cells keep the parent's body), "
                     "%d newborns", gen, cfg.population, over_cap, cfg.max_cells, len(nb))

            evaluator.evaluate(children)
            apply_scored_fitness(children)

            candidates = population + children
            fronts = pareto_fronts(candidates, fail)
            for c in candidates:
                c.elite = False
            elite = cumulative_front(candidates, fail)
            for e in elite:
                e.elite = True
            pareto_history.append(A.pareto_entry(gen, candidates, elite, cfg.cautious_steps > 0))
            arch.record(candidates, elite, gen, time.time() - t0)
            arch.snapshot_rng(gen, rng)

            target = cfg.survivors or cfg.population
            population = select_next_population(
                candidates, fronts, elite, target, cap_slots_for(cfg.lineage_cap, target),
                bool(cfg.keep_scratch_front), fail)
            gen_best = max(population, key=lambda o: champion_key(o, fail))
            if champion_key(gen_best, fail) > champion_key(best, fail):
                best = gen_best
            arch.record_survivors(population, gen, best, max(c.uid for c in candidates) + 1)

            row = A.history_row(gen, best, gen_best, len(fronts[0]) if fronts else 0,
                                time.time() - t0, children, cfg.population)
            history.append(row)
            log.info("gen %3d | best %.4f | generation best %.4f | nodes %d | first front %d "
                     "| %.1f s", gen, row["best_fitness"], row["gen_best"], row["cells"],
                     row["pareto_front"], row["elapsed_s"])
            A.save_run(output, best, history, pareto_history, settings, placement, resumed_from)
            A.write_fitness_curve(output, history)
        else:
            A.save_run(output, best, history, pareto_history, settings, placement, resumed_from)
        log.info("done: best fitness %.4f, run folder %s", best.fitness or 0.0, output.name)
        return best
    finally:
        evaluator.shutdown()
        pool.close()
