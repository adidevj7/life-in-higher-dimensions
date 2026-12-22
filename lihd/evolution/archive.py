"""What a run writes to disk.

Supplementary S6 and the data records of the paper's runs (``data/runs/README.md``). The
field names of the per-organism, lineage, front and survivor records are those of the
published run records, so the same analysis code reads both; in them ``warm`` means the
organism inherited its parent's brain, ``polished`` that it took cautious first steps,
``cold_guard`` that it once survived through the scratch-front guarantee, and ``warm_cov``
the share of its brain's weights copied from the parent. ``mate_id`` and ``init_from`` are
always null and 0 (there is no crossover and no seeding from another run). Operator names
are the paper's: limb, add, remove, remodel, graft_prune, amputate (the published records of
the paper's runs use strong_add, strong_remove and strong_remodel for the middle three).

Run folder::

    run.json                  settings, history, Pareto history of every generation, best
                              organism (genome and fitness), package and library versions
    history.csv               one row per generation (see ``history_row``)
    best_brain.pt             trained weights of the best organism so far
    fitness_curve.png         best fitness per generation
    archive/
      meta.json               settings, versions and what the archive holds
      individuals/<uid>.json.gz   every organism: genome, fitness, age, lineage, learning curve
      lineage.jsonl           one line per organism (parent, lineage, operator, inheritance)
      fronts.jsonl            one line per generation (fronts, best five, cumulative front)
      brains/<uid>.pt         trained weights of every organism that entered the first or
                              second front or the best five of a generation, and of the
                              parents whose weights such an organism inherited; every
                              survivor's weights (needed to resume)
      lineage_best/           weights of the best organism of the five best lineages
      inherited_start/gen_<g>_<uid>.pt   the parent's weights a child with cautious first
                              steps started from
      scoring/<uid>.json.gz   measures of the extra scoring episode of every organism
      rng/gen_<g>.json.gz     state of the run's Python random stream after generation g
      survivors/gen_<g>.json  the survivors of generation g (full-precision fitness): the
                              resume point

A run resumed in its own folder renames ``fronts.jsonl``, ``lineage.jsonl`` and
``meta.json`` to ``<name>.prev-<time>`` and starts new ones; the records of organisms made
before the resume point are kept as they are.

Archive writes never stop a run: a failed write is logged and the run continues. Nothing
here draws random numbers.
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import logging
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
TOP_K = 5


def versions() -> dict:
    """Package and library versions."""
    import lihd
    v = {"lihd": getattr(lihd, "__version__", None), "python": platform.python_version()}
    for name in ("taichi", "torch", "numpy", "scipy"):
        try:
            v[name] = getattr(__import__(name), "__version__", None)
        except Exception:
            v[name] = None
    return v


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _gz_json(path, obj):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"), default=_json_default)


def atomic_write_json(path, obj, indent=2):
    """Write JSON to a temporary file in the same folder, then rename it into place, so a
    reader never sees a half-written file."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=indent, default=_json_default)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def move_aside(path: Path, stamp: str) -> None:
    """Rename an existing file to ``<name>.prev-<stamp>`` (never overwrite or delete)."""
    if path.exists():
        dst = path.with_name(f"{path.name}.prev-{stamp}")
        k = 1
        while dst.exists():
            dst = path.with_name(f"{path.name}.prev-{stamp}-{k}")
            k += 1
        path.rename(dst)
        log.info("previous %s renamed to %s", path.name, dst.name)


def curve_stats(curve):
    """(first learning fitness, index of the best step, last learning fitness)."""
    if not curve:
        return None, None, None
    best = max(range(len(curve)), key=lambda i: curve[i])
    return curve[0], best, curve[-1]


class ArchiveWriter:
    """Writes the ``archive/`` folder of a run, generation by generation."""

    def __init__(self, run_dir: Path, settings: dict, placement: dict, stamp: str,
                 top_lineages: int = TOP_K, resuming: bool = False):
        self.ok = True
        self.dir = Path(run_dir) / "archive"
        self.ind_dir = self.dir / "individuals"
        self.brain_dir = self.dir / "brains"
        self.lineage_best_dir = self.dir / "lineage_best"
        self.rng_dir = self.dir / "rng"
        self.start_dir = self.dir / "inherited_start"
        self.scoring_dir = self.dir / "scoring"
        self.survivors_dir = self.dir / "survivors"
        self.fronts_path = self.dir / "fronts.jsonl"
        self.lineage_path = self.dir / "lineage.jsonl"
        self.meta_path = self.dir / "meta.json"
        self.archived_inds: set = set()
        self.archived_brains: set = set()
        self.lineage_best: dict = {}
        self.lineage_best_on_disk: set = set()
        self.top_lineages = int(top_lineages)
        self.start_saved: set = set()
        self.seed = settings.get("seed")
        self.counts = collections.Counter()
        try:
            for d in (self.ind_dir, self.brain_dir, self.lineage_best_dir, self.rng_dir,
                      self.start_dir, self.scoring_dir, self.survivors_dir):
                d.mkdir(parents=True, exist_ok=True)
            # a relaunch into the same folder (for example a resume) starts new append-only
            # logs; the old ones are renamed, never overwritten
            for p in (self.fronts_path, self.lineage_path, self.meta_path):
                move_aside(p, stamp)
            if resuming:
                # organisms recorded before the resume point keep their records (with their
                # birth generation and learning curve); they are not recorded again
                self.archived_inds = {int(p.name.split(".")[0])
                                      for p in self.ind_dir.glob("*.json.gz")}
            meta = {
                "schema_version": SCHEMA_VERSION,
                "dim": settings.get("dim"),
                "start_time_utc": datetime.now(timezone.utc).isoformat(),
                "versions": versions(),
                "settings": settings,
                "placement": placement,
                "brains_kept": "first and second fronts, best five of each generation, "
                               "parents of inherited brains in those, every survivor",
                "top_lineages": self.top_lineages,
            }
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, default=_json_default)
        except Exception as exc:
            self.ok = False
            log.error("archive disabled (could not be created: %s)", exc)

    # ------------------------------------------------------------------ helpers
    def _write_brain(self, uid, blob) -> bool:
        if uid in self.archived_brains or not blob:
            return False
        (self.brain_dir / f"{uid}.pt").write_bytes(blob)
        self.archived_brains.add(uid)
        self.counts["brains"] += 1
        return True

    def _ind_record(self, o, gen):
        i0, bi, fin = curve_stats(o.curve)
        return {
            "uid": o.uid, "gen_born": gen, "genome": o.genome,
            "fitness": round(o.fitness, 6) if o.fitness is not None else None,
            "age": o.age, "rank": o.rank, "body_nodes": o.body_nodes,
            "parent_id": o.parent_id, "mate_id": None, "op": o.op,
            "founder_id": o.founder_id, "warm": int(bool(o.inherited)),
            "polished": int(o.cautious) if o.cautious is not None else None,
            "cold_guard": int(bool(o.kept_as_scratch)), "init_from": 0,
            "warm_parent_fit": o.parent_fitness,
            "warm_cov": round(o.coverage, 4) if o.coverage is not None else None,
            "curve": o.curve, "iter0_fitness": i0, "best_iter": bi, "final_fitness": fin,
            "has_blob": o.uid in self.archived_brains,
        }

    @staticmethod
    def _lineage_record(o, gen):
        return {"uid": o.uid, "gen_born": gen, "parent_id": o.parent_id, "mate_id": None,
                "founder_id": o.founder_id, "op": o.op, "warm": int(bool(o.inherited)),
                "polished": int(o.cautious) if o.cautious is not None else None,
                "init_from": 0}

    # ------------------------------------------------------------------ per generation
    def record(self, candidates, elite_front, gen, gen_wall_s):
        """Record a generation's candidates after evaluation and before selection."""
        if not self.ok:
            return
        try:
            self._record(candidates, elite_front, gen, gen_wall_s)
        except Exception as exc:
            log.error("archive of generation %d failed: %s", gen, exc)
        for name, fn in (("lineage_best", lambda: self._update_lineage_best(candidates, gen)),
                         ("inherited_start", lambda: self._write_inherited_start(candidates, gen)),
                         ("scoring", lambda: self._write_scoring(candidates, gen))):
            try:
                fn()
            except Exception as exc:
                log.error("archive (%s) of generation %d failed: %s", name, gen, exc)

    def _record(self, candidates, elite_front, gen, gen_wall_s):
        new = [c for c in candidates if c.uid not in self.archived_inds]
        front01 = [c for c in candidates if c.rank in (0, 1)]
        top5 = sorted(candidates, key=lambda c: c.fitness if c.fitness is not None else -1e30,
                      reverse=True)[:TOP_K]
        keep = {}
        for c in front01 + top5:
            keep.setdefault(c.uid, c)
        written = [uid for uid, c in keep.items() if self._write_brain(uid, c.brain)]
        # parents whose weights a first- or second-front organism inherited
        parents = []
        for c in front01:
            if not c.inherited:
                continue
            pid, pblob = c.parent_id, c.parent_brain
            if pid is None or pblob is None or pid in self.archived_brains:
                continue
            if self._write_brain(pid, pblob):
                written.append(pid)
                parents.append({"child": c.uid, "parent": pid})
                if pid not in self.archived_inds and c.parent_genome:
                    _gz_json(self.ind_dir / f"{pid}.json.gz", {
                        "uid": pid, "gen_born": None, "genome": c.parent_genome,
                        "fitness": c.parent_fitness, "has_blob": True,
                        "note": "reconstructed from an inheriting child"})
                    self.archived_inds.add(pid)
        with open(self.lineage_path, "a", encoding="utf-8") as lf:
            for c in new:
                _gz_json(self.ind_dir / f"{c.uid}.json.gz", self._ind_record(c, gen))
                self.archived_inds.add(c.uid)
                self.counts["individuals"] += 1
                lf.write(json.dumps(self._lineage_record(c, gen), default=_json_default) + "\n")
        ops = collections.Counter(c.op for c in new if c.op)
        inh = [c for c in new if c.inherited]
        covs = [c.coverage for c in inh if c.coverage is not None]
        line = {
            "gen": gen,
            "front0": [c.uid for c in candidates if c.rank == 0],
            "front1": [c.uid for c in candidates if c.rank == 1],
            "top5": [c.uid for c in top5],
            "champion": top5[0].uid if top5 else None,
            "cum_front": [e.uid for e in elite_front],
            "blobs_written": written,
            "warm_parent_blobs": parents,
            "n_candidates": len(candidates),
            "n_new": len(new),
            "ops": dict(ops),
            "polish": {"yes": sum(1 for c in inh if c.cautious == 1),
                       "no": sum(1 for c in inh if c.cautious == 0), "n_warm": len(inh)},
            "warm_cov_mean": round(sum(covs) / len(covs), 4) if covs else None,
            "gen_wall_s": round(gen_wall_s, 3),
        }
        with open(self.fronts_path, "a", encoding="utf-8") as ff:
            ff.write(json.dumps(line, default=_json_default) + "\n")

    def _update_lineage_best(self, candidates, gen):
        """Keep the weights of the best organism of each of the ``top_lineages`` best
        lineages (ranked by their best fitness so far) in ``lineage_best/<founder>.pt``."""
        gen_best = {}
        for c in candidates:
            if c.founder_id is None or c.fitness is None or not c.brain:
                continue
            cur = gen_best.get(c.founder_id)
            if cur is None or c.fitness > cur.fitness:
                gen_best[c.founder_id] = c
        improved = {}
        for fid, c in gen_best.items():
            prev = self.lineage_best.get(fid)
            if prev is None or c.fitness > prev["fitness"]:
                self.lineage_best[fid] = {
                    "founder_id": fid, "uid": c.uid, "fitness": round(float(c.fitness), 6),
                    "gen": gen, "cells": len(c.genome["cells"]), "body_nodes": c.body_nodes}
                improved[fid] = c
        if not self.lineage_best:
            return
        top = sorted(self.lineage_best.values(), key=lambda m: m["fitness"],
                     reverse=True)[:self.top_lineages]
        top_ids = {m["founder_id"] for m in top}
        for m in top:
            fid = m["founder_id"]
            c = improved.get(fid) or (gen_best.get(fid) if fid not in self.lineage_best_on_disk
                                      else None)
            if c is None:
                continue
            (self.lineage_best_dir / f"{fid}.pt").write_bytes(c.brain)
            side = dict(m)
            side["is_champion_or_front"] = c.rank in (0, 1)
            with open(self.lineage_best_dir / f"{fid}.json", "w", encoding="utf-8") as f:
                json.dump(side, f, indent=2, default=_json_default)
            self.lineage_best_on_disk.add(fid)
        for fid in list(self.lineage_best_on_disk):
            if fid in top_ids:
                continue
            for suf in (".pt", ".json"):
                p = self.lineage_best_dir / f"{fid}{suf}"
                if p.exists():
                    p.unlink()
            self.lineage_best_on_disk.discard(fid)
        atomic_write_json(self.lineage_best_dir / "index.json", {
            "top_k": self.top_lineages, "updated_gen": gen,
            "lineages": [{**m, "file": f"{m['founder_id']}.pt",
                          "has_blob": m["founder_id"] in self.lineage_best_on_disk}
                         for m in top]})

    def snapshot_rng(self, gen, rng: random.Random):
        """State of the run's Python random stream after the children of ``gen`` were made
        (selection draws nothing, so this is also the state at the start of gen + 1)."""
        if not self.ok:
            return
        try:
            _gz_json(self.rng_dir / f"gen_{gen}.json.gz", {"gen": gen, "python": rng.getstate()})
        except Exception as exc:
            log.error("random-state snapshot of generation %d failed: %s", gen, exc)

    def _write_inherited_start(self, candidates, gen):
        for c in candidates:
            if c.cautious != 1 or not c.parent_brain:
                continue
            key = (gen, c.uid)
            if key in self.start_saved:
                continue
            (self.start_dir / f"gen_{gen}_{c.uid}.pt").write_bytes(c.parent_brain)
            self.start_saved.add(key)

    def _write_scoring(self, candidates, gen):
        for c in candidates:
            if c.scoring is None:
                continue
            _gz_json(self.scoring_dir / f"{c.uid}.json.gz",
                     {"uid": c.uid, "gen": gen, "measures": c.scoring})

    # ------------------------------------------------------------------ after selection
    def record_survivors(self, population, gen, best, next_uid):
        """Write every survivor's weights (if not yet written) and the survivor list."""
        if not self.ok:
            return
        try:
            for s in population:
                if s.uid not in self.archived_brains and s.brain:
                    self._write_brain(s.uid, s.brain)
            manifest = {
                "gen": gen, "next_uid": int(next_uid),
                "best_uid": best.uid if best is not None else None, "seed": self.seed,
                "survivors": [{
                    "uid": s.uid, "age": s.age, "founder_id": s.founder_id,
                    "parent_id": s.parent_id, "mate_id": None, "op": s.op,
                    "fitness": float(s.fitness) if s.fitness is not None else None,
                    "body_nodes": int(s.body_nodes or 0),
                    "cold_guard": int(bool(s.kept_as_scratch)), "init_from": 0,
                    "warm_started": int(bool(s.inherited)),
                    "has_blob": s.uid in self.archived_brains} for s in population],
            }
            atomic_write_json(self.survivors_dir / f"gen_{gen}.json", manifest)
        except Exception as exc:
            log.error("survivor record of generation %d failed: %s", gen, exc)


# ---------------------------------------------------------------------- run summary

def pareto_row(o, with_cautious: bool) -> dict:
    row = {"fitness": round(o.fitness or 0.0, 6), "age": o.age, "rank": o.rank,
           "warm": int(bool(o.inherited)), "id": o.uid, "parent_id": o.parent_id,
           "mate_id": None, "op": o.op, "founder_id": o.founder_id,
           "cold_guard": int(bool(o.kept_as_scratch))}
    if with_cautious:
        row["polished"] = int(bool(o.cautious))
    return row


def pareto_entry(gen, candidates, elite_front, with_cautious: bool) -> dict:
    """One generation of the Pareto history in run.json (rows before selection)."""
    return {"generation": gen,
            "individuals": [pareto_row(c, with_cautious) for c in candidates],
            "cum_front": [{"fitness": round(e.fitness or 0.0, 6), "age": e.age}
                          for e in elite_front]}


def history_row(gen, best, gen_best, n_front, elapsed, children=None, n_mutants=0) -> dict:
    """One row of history.csv. ``cells`` is the number of mesh nodes of the best body (the
    column name is that of the paper's run records). ``warm_n``: children with an inherited
    brain; ``warm_gen_best`` / ``fresh_gen_best``: best fitness among children with an
    inherited brain / with a brain trained from scratch (newborns included)."""
    row = {"generation": gen, "best_fitness": round(best.fitness or 0.0, 6),
           "gen_best": round(gen_best.fitness or 0.0, 6), "cells": best.body_nodes,
           "pareto_front": n_front, "elapsed_s": round(elapsed, 1)}
    if children is None:
        row.update(warm_n=0, warm_gen_best=0.0, fresh_gen_best=round(best.fitness or 0.0, 6))
    else:
        mut = children[:n_mutants]
        wc = [c for c in mut if c.inherited]
        fc = [c for c in mut if not c.inherited] + list(children[n_mutants:])
        row["warm_n"] = len(wc)
        row["warm_gen_best"] = round(max(((c.fitness or 0.0) for c in wc), default=0.0), 6)
        row["fresh_gen_best"] = round(max(((c.fitness or 0.0) for c in fc), default=0.0), 6)
    return row


def save_run(output: Path, best, history, pareto_history, settings: dict, placement: dict,
             resumed_from: dict | None = None) -> None:
    """Write run.json, history.csv and best_brain.pt."""
    payload = {
        "description": "age-fitness Pareto evolution with learning (Life in Higher Dimensions)",
        "dimensions": settings.get("dim"),
        "settings": settings,
        "placement": placement,
        "versions": versions(),
        "generation": history[-1]["generation"] if history else 0,
        "best_fitness": best.fitness,
        "best_uid": best.uid,
        "best_genome": best.genome,
        "history": history,
        "pareto_history": pareto_history or [],
    }
    if resumed_from:
        payload["resumed_from"] = resumed_from
    (output / "run.json").write_text(json.dumps(payload, indent=2, default=_json_default),
                                     encoding="utf-8")
    if best.brain:
        (output / "best_brain.pt").write_bytes(best.brain)
    if history:
        with open(output / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)


def write_fitness_curve(output: Path, history: list) -> None:
    """fitness_curve.png: best fitness so far and best of each generation."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    gens = [r["generation"] for r in history]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(gens, [r["gen_best"] for r in history], color="#d55f42", lw=1,
            label="best of generation")
    ax.plot(gens, [r["best_fitness"] for r in history], color="#2b8a78", lw=2.5,
            label="best so far")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (m)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "fitness_curve.png", dpi=100)
    plt.close(fig)
