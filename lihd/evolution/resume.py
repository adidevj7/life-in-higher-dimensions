"""Continuing a run from the end of its last completed generation.

Several of the paper's runs were stopped and resumed. A run writes, after every
generation g, the survivors (``archive/survivors/gen_<g>.json``: genome, age, lineage,
full-precision fitness), every survivor's trained weights (``archive/brains/``) and the
state of its Python random stream (``archive/rng/gen_<g>.json.gz``). Resuming restores
exactly these, so a resumed run makes the same bodies, parents and survivors as one that
was never interrupted (tested in ``tests/test_evolution_tiny.py``). Newborn and mutation
streams need nothing restored: they are derived from the run seed, the generation and the
organism's index (``lihd.body.seeded_rng``).

A run stops cleanly at the next generation boundary when the file ``STOP`` appears in its
folder (or the one given by ``--stop-file``) or when it receives SIGUSR1; the last
completed generation is then the resume point.
"""
from __future__ import annotations

import gzip
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

from .organism import Organism, UidCounter

log = logging.getLogger(__name__)


def normalise_genome(g: dict) -> dict:
    """Cells read from JSON are lists; the body model uses (type, (coordinates)) tuples."""
    return {"dim": int(g["dim"]),
            "cells": [(int(c[0]), tuple(int(x) for x in c[1])) for c in g["cells"]]}


def read_resume_point(src) -> dict:
    """Everything a resume needs from run folder ``src`` (read before anything is written,
    so a run can be resumed into its own folder)."""
    src = Path(src)
    sdir = src / "archive" / "survivors"
    manifests = sorted(sdir.glob("gen_*.json"), key=lambda p: int(p.stem.split("_")[1])) \
        if sdir.exists() else []
    if not manifests:
        raise SystemExit(f"no survivor records in {sdir}: nothing to resume from")
    manifest = json.loads(manifests[-1].read_text(encoding="utf-8"))
    gen = int(manifest["gen"])
    run = json.loads((src / "run.json").read_text(encoding="utf-8"))
    survivors, missing = [], []
    for s in manifest["survivors"]:
        uid = int(s["uid"])
        ipath = src / "archive" / "individuals" / f"{uid}.json.gz"
        if not ipath.exists():
            raise SystemExit(f"genome of survivor {uid} missing: {ipath}")
        with gzip.open(ipath, "rt", encoding="utf-8") as f:
            genome = json.load(f)["genome"]
        bpath = src / "archive" / "brains" / f"{uid}.pt"
        brain = bpath.read_bytes() if bpath.exists() else None
        if brain is None:
            missing.append(uid)
        survivors.append({"meta": s, "genome": genome, "brain": brain})
    if missing:
        raise SystemExit(f"trained weights of {len(missing)} survivors missing "
                         f"({missing[:8]}): cannot resume")
    rpath = src / "archive" / "rng" / f"gen_{gen}.json.gz"
    if not rpath.exists():
        raise SystemExit(f"random-state snapshot missing: {rpath}")
    with gzip.open(rpath, "rt", encoding="utf-8") as f:
        rng_state = json.load(f)["python"]
    best_brain = src / "best_brain.pt"
    return {"src": str(src), "gen": gen, "manifest": manifest, "run": run,
            "survivors": survivors, "rng_state": rng_state,
            "best_brain": best_brain.read_bytes() if best_brain.exists() else None}


def check_settings(point: dict, settings: dict, allow_changes=()) -> list:
    """Settings that differ between the run being resumed and this one (besides the
    number of generations and those in ``allow_changes``)."""
    old = point["run"].get("settings", {})
    skip = {"generations", *allow_changes}
    return sorted(k for k in set(old) | set(settings)
                  if k not in skip and old.get(k) != settings.get(k))


def restore(point: dict, rng: random.Random):
    """Rebuild the survivors and the best organism, and restore the random stream.
    Returns (population, best, history, pareto_history, next generation, uid counter,
    provenance)."""
    m = point["manifest"]
    population = []
    for entry in point["survivors"]:
        s = entry["meta"]
        o = Organism(normalise_genome(entry["genome"]), uid=int(s["uid"]), key=0,
                     age=int(s["age"]), founder_id=s.get("founder_id"))
        o.parent_id = s.get("parent_id")
        o.op = s.get("op")
        o.fitness = s.get("fitness")
        o.body_nodes = int(s.get("body_nodes", 0) or 0)
        o.kept_as_scratch = bool(s.get("cold_guard", 0))
        o.inherited = bool(s.get("warm_started", 0))
        o.brain = entry["brain"]
        population.append(o)
    run = point["run"]
    best = None
    bg = run.get("best_genome")
    if isinstance(bg, dict) and "cells" in bg:
        best = Organism(normalise_genome(bg), uid=int(m.get("best_uid") or 0), key=0)
        best.fitness = run.get("best_fitness")
        best.brain = point["best_brain"]
    # the random stream continues exactly where the interrupted run left it
    st = point["rng_state"]
    rng.setstate((int(st[0]), tuple(int(x) for x in st[1]),
                  None if st[2] is None else float(st[2])))
    counter = UidCounter(int(m["next_uid"]))
    prov = {"source": Path(point["src"]).name, "resume_gen": point["gen"],
            "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_survivors": len(population), "next_uid": int(m["next_uid"])}
    log.info("resumed %d survivors after generation %d; next organism number %d",
             len(population), point["gen"], int(m["next_uid"]))
    return (population, best, list(run.get("history", [])),
            list(run.get("pareto_history", [])), point["gen"] + 1, counter, prov)
