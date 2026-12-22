"""Training a generation in the inner loop: every new organism's brain learns to walk.

Methods, Inner loop: learning; Supplementary S5. The organisms of a generation are trained
together in batches (one ``Simulator`` per batch, one brain per body). For each batch:

1. the bodies are meshed (in a process pool if one was started) and checked: a genome that
   makes no valid body gets the failure fitness without being simulated;
2. Taichi is restarted and a ``Simulator`` is built for the batch's bodies;
3. every body gets fresh starting weights from ``init_weights(seed=0)``. These depend on the
   body's slot in the batch and on the sizes of the bodies before it, not on the run seed
   (Supplementary S5), so the batch size and the split of a generation into batches are
   part of a run's settings (``bodies_per_batch``, ``balanced_batches``, number of GPUs);
4. children that inherit their parent's brain get the parent's weights (``inheritance``);
5. learning: ``learning_steps`` episodes and normalised steps; an inherited brain whose
   first episode already reaches half its parent's fitness takes its first 25 steps at a
   tenth of the step length (cautious first steps);
6. the best weights are scored in one extra episode, whose distance (minus the rolling
   penalty) becomes the organism's fitness (``apply_scored_fitness``).

Failure path: if a batch fails (out of memory or any other error), Taichi is reset and the
batch is split in two and retried, recursively; a single body that still fails gets the
failure fitness, so one bad body never costs a whole generation.

``BatchEvaluator`` trains on one device (the CPU or one GPU). ``ShardedEvaluator`` splits a
generation round-robin over several GPUs, one worker process per GPU; it was used for the
5D runs and some 2D and 4D runs.
"""
from __future__ import annotations

import gc
import logging
import multiprocessing as mp
import os
import traceback
from pathlib import Path

from .config import Placement, RunConfig

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- Taichi

def usable_cores() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 1)


def init_taichi(cfg: RunConfig, place: Placement) -> None:
    """(Re)start Taichi. Each batch allocates new fields, so Taichi is restarted before
    every batch; compiled kernels are reloaded from the offline cache. The cache folder is
    ``place.taichi_cache/d<dim>`` (never inside the package); without a folder, Taichi uses
    ``lihd.user_cache_dir("taichi")``."""
    import taichi as ti
    from lihd import user_cache_dir
    kw = dict(arch=ti.cuda if place.device == "gpu" else ti.cpu, log_level=ti.WARN,
              offline_cache=True, offline_cache_file_path=user_cache_dir("taichi"))
    if place.taichi_cache:
        path = Path(place.taichi_cache) / f"d{int(cfg.dim)}"
        path.mkdir(parents=True, exist_ok=True)
        kw.update(offline_cache_file_path=str(path), offline_cache_cleaning_policy="never",
                  offline_cache_max_size_of_files=2_000_000_000)
        ct = int(place.compile_threads)
        if ct < 0:
            ct = max(4, min(16, usable_cores()))
        if ct > 0:
            kw["num_compile_threads"] = ct
    if place.device != "gpu" and place.threads:
        kw["cpu_max_num_threads"] = int(place.threads)
    ti.init(**kw)


def kernel_cache_dir(place: Placement):
    """Folder for the generated kernel source of dimensions 5 and up."""
    return str(Path(place.taichi_cache) / "generated") if place.taichi_cache else None


# ----------------------------------------------------------------------------- batches

def split_batches(valid: list, size: int, balanced: bool) -> list[list]:
    """Split ``valid`` into batches of at most ``size``: consecutive slices of ``size``, or,
    with ``balanced``, ceil(n / size) consecutive slices whose sizes differ by at most one."""
    n = len(valid)
    if not balanced or n <= size:
        return [valid[s:s + size] for s in range(0, n, size)]
    k = -(-n // size)
    base, extra = divmod(n, k)
    out, s = [], 0
    for i in range(k):
        m = base + (1 if i < extra else 0)
        out.append(valid[s:s + m])
        s += m
    return out


def _train_batch_safe(batch, cfg: RunConfig, place: Placement, results, inherit, scoring_out,
                      log_every=0):
    """Build and train one batch of (index, genome); write (learning fitness, brain,
    curve, nodes, cautious flag, coverage) into ``results`` and the scoring measures into
    ``scoring_out``. On failure, halve and retry (module docstring)."""
    from lihd.simulator import Simulator
    from .inheritance import apply_inherited_brains
    if not batch:
        return
    fail = cfg.failure_fitness
    try:
        init_taichi(cfg, place)
        sim = Simulator([g for _, g in batch], cfg.dim, kernel_cache_dir=kernel_cache_dir(place),
                        **cfg.simulator_kwargs())
        sim.init_weights(seed=0)
        done, coverage = ([], {})
        if inherit:
            done, coverage = apply_inherited_brains(sim, batch, inherit)
        kw = {}
        if cfg.cautious_steps > 0 and done:
            mask = [False] * len(batch)
            pfit = [0.0] * len(batch)
            for j in done:
                pay = inherit[batch[j][0]]
                pfit[j] = float(pay[2]) if pay[2] is not None else 0.0
                mask[j] = True
            kw = dict(inherited=mask, parent_fitness=pfit, cautious_steps=cfg.cautious_steps,
                      cautious_factor=cfg.cautious_factor, cautious_gate=cfg.cautious_gate)
        out = sim.train(cfg.learning_steps, cfg.step_length, cfg.momentum,
                        extra_scoring_episode=True, log_every=log_every, **kw)
        cautious = sim.last_cautious
        scoring = sim.last_scoring
        for j, (i, _) in enumerate(batch):
            fit, blob, curve = out[j]
            results[i] = (fit, blob, curve, sim.n_nodes[j],
                          cautious[j] if cautious is not None else None, coverage.get(j))
            if scoring is not None and scoring.get(j) is not None:
                scoring_out[i] = scoring[j]
        del sim
        return
    except Exception as exc:
        gc.collect()
        oom = "out of memory" in str(exc).lower() or "OUT_OF_MEMORY" in str(exc).upper()
        try:
            import taichi as ti
            ti.reset()           # frees the failed batch's fields before the retry
        except Exception as rexc:
            log.warning("ti.reset() after a failed batch failed: %s", rexc)
        gc.collect()
        if len(batch) > 1:
            mid = len(batch) // 2
            log.warning("batch of %d failed (%s); retrying as %d + %d", len(batch),
                        "out of memory" if oom else f"error: {exc}", mid, len(batch) - mid)
            _train_batch_safe(batch[:mid], cfg, place, results, inherit, scoring_out, log_every)
            _train_batch_safe(batch[mid:], cfg, place, results, inherit, scoring_out, log_every)
        else:
            log.warning("body %d failed (%s): failure fitness", batch[0][0],
                        "out of memory" if oom else f"error: {exc}")
            results[batch[0][0]] = (fail, None, None, 0, None, None)


def train_generation(genomes: list, cfg: RunConfig, place: Placement, inherit=None,
                     log_every=0):
    """Train a list of genomes. ``inherit`` = list parallel to ``genomes`` of None or
    (parent genome, parent brain bytes, parent fitness). Returns (results, scoring):
    results[i] = (learning fitness, brain bytes, curve, nodes, cautious, coverage), and
    scoring = {i: measures of the extra scoring episode}."""
    from lihd.simulator import validate_bodies
    fail = cfg.failure_fitness
    results = [(fail, None, None, 0, None, None)] * len(genomes)
    scoring: dict = {}
    ok = validate_bodies(genomes, cfg.dim)
    valid = [(i, g) for i, g in enumerate(genomes) if ok[i]]
    if not valid:
        return results, scoring
    inherit_map = {i: w for i, w in enumerate(inherit) if w is not None} if inherit else {}
    size = int(cfg.bodies_per_batch or 0) or len(valid)
    for batch in split_batches(valid, size, bool(cfg.balanced_batches)):
        _train_batch_safe(batch, cfg, place, results, inherit_map, scoring, log_every)
    return results, scoring


def _inherit_payload(o):
    return (o.parent_genome, o.parent_brain, o.parent_fitness) if o.inherited else None


def _store(o, res, scoring):
    fit, blob, curve, nodes, cautious, cov = res
    o.fitness = fit
    o.brain = blob
    o.curve = curve
    o.body_nodes = nodes
    o.cautious = cautious
    o.coverage = cov
    o.scoring = scoring


def start_mesh_pool(place: Placement) -> None:
    """Start the meshing pool (before Taichi or CUDA start in this process)."""
    if int(place.mesh_workers) > 1:
        from lihd.simulator import init_mesh_pool
        init_mesh_pool(int(place.mesh_workers))


class BatchEvaluator:
    """Trains every generation on one device."""

    def __init__(self, cfg: RunConfig, place: Placement):
        self.cfg, self.place = cfg, place
        start_mesh_pool(place)

    def evaluate(self, organisms: list) -> None:
        genomes = [o.genome for o in organisms]
        inherit = [_inherit_payload(o) for o in organisms]
        if not any(w is not None for w in inherit):
            inherit = None
        try:
            results, scoring = train_generation(genomes, self.cfg, self.place, inherit,
                                                log_every=25)
            for i, (o, r) in enumerate(zip(organisms, results)):
                _store(o, r, scoring.get(i))
        except Exception as exc:
            traceback.print_exc()
            log.error("evaluation failed (%s): failure fitness for the whole generation", exc)
            for o in organisms:
                o.fitness = self.cfg.failure_fitness
                o.brain = None
                o.curve = None

    def shutdown(self) -> None:
        pass


# ----------------------------------------------------------------------------- several GPUs

def _shard_worker(gpu_id: int, work_q, result_q, cfg: RunConfig, place: Placement,
                  log_shard: bool) -> None:
    """Worker process bound to one GPU: trains the share of each generation it receives."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if int(place.mesh_workers) > 1:
        from lihd.simulator import init_mesh_pool
        init_mesh_pool(max(1, int(place.mesh_workers)))
    while True:
        item = work_q.get()
        if item is None:
            break
        keys = [t[0] for t in item]
        genomes = [t[1] for t in item]
        inherit = [t[2] for t in item]
        if not any(w is not None for w in inherit):
            inherit = None
        try:
            results, scoring = train_generation(genomes, cfg, place, inherit,
                                                log_every=25 if log_shard else 0)
            out = [(keys[b], r, scoring.get(b)) for b, r in enumerate(results)]
        except Exception as exc:
            traceback.print_exc()
            log.error("GPU %s: evaluation failed (%s)", gpu_id, exc)
            out = [(k, (cfg.failure_fitness, None, None, 0, None, None), None) for k in keys]
        result_q.put(out)


class ShardedEvaluator:
    """Splits each generation round-robin over several GPUs (organism i goes to GPU
    i mod n), one long-lived worker process per GPU. Each share is then trained exactly as
    on one device, so the batches, and with them the starting weights of new brains, depend
    on the number of GPUs."""

    def __init__(self, cfg: RunConfig, place: Placement):
        self.cfg, self.place = cfg, place
        self.gpus = list(place.gpus)
        self.work_q = mp.Queue()
        self.result_q = mp.Queue()
        self.workers = []
        for n, gid in enumerate(self.gpus):
            # not a daemon: a worker starts its own meshing pool
            p = mp.Process(target=_shard_worker,
                           args=(gid, self.work_q, self.result_q, cfg, place, n == 0),
                           daemon=False)
            p.start()
            self.workers.append(p)

    def evaluate(self, organisms: list) -> None:
        n = len(self.gpus)
        items = [(o.key, o.genome, _inherit_payload(o)) for o in organisms]
        shards = [items[i::n] for i in range(n)]
        for s in shards:
            if s:
                self.work_q.put(s)
        by_key = {o.key: o for o in organisms}
        for _ in range(sum(1 for s in shards if s)):
            for key, r, scoring in self.result_q.get():
                o = by_key.get(key)
                if o is not None:
                    _store(o, r, scoring)

    def shutdown(self) -> None:
        for _ in self.workers:
            self.work_q.put(None)
        for p in self.workers:
            p.join(timeout=30)


def make_evaluator(cfg: RunConfig, place: Placement):
    if place.device == "gpu" and len(place.gpus) > 1:
        return ShardedEvaluator(cfg, place)
    if place.device == "gpu" and len(place.gpus) == 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(place.gpus[0])
    return BatchEvaluator(cfg, place)


def apply_scored_fitness(organisms: list) -> int:
    """Fitness := the extra scoring episode's fitness (distance minus the rolling penalty)
    for every organism that has one; the best learning fitness is kept as
    ``fitness_learning``. An organism without a scoring record (its scoring failed) keeps
    its best learning fitness. Returns the number scored."""
    n = 0
    for o in organisms:
        s = o.scoring
        if s is not None and s.get("distance") is not None:
            o.fitness_learning = o.fitness
            o.fitness = float(s["fitness"])
            n += 1
    if organisms and n < len(organisms):
        log.warning("%d of %d organisms have no extra scoring episode; they keep their best "
                    "learning fitness", len(organisms) - n, len(organisms))
    return n
