"""Quick start: a tiny evolution on a CPU, then a replay of the paper's 2D champion.

Methods (Outer loop: evolution; Inner loop: learning); Supplementary S5-S6, S12.

    python scripts/quickstart.py [--output outputs/quickstart] [--threads 4] [--no-replay]

Part 1 runs the paper's 2D settings made very small: 4 newborns, then 2 generations of
4 children and 1 newborn, 2 survivors, 3 learning steps of a 1-s episode (the paper: 36
newborns, 30 generations of 36 children and 12 newborns, 18 survivors, 400 learning steps
of 10 s). The bodies cannot learn to walk in 3 steps; the point is to see every part of
the loop run. Part 2 replays the stored 2D champion (seed 42, main runs) for 10 s and
compares its distance with the stored fitness.

It takes about 5 minutes on four CPU threads, most of it compiling the simulator's kernels
the first time; they are cached in <output>/taichi_cache.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.version_info < (3, 13):
    sys.exit(f"Python 3.13 or later is needed (this is {sys.version.split()[0]}); see docs/reproduce.md")


def tell(text=""):
    print(text, flush=True)


def describe_run(folder: Path):
    """Print what happened, generation by generation, from the run folder."""
    run = json.loads((folder / "run.json").read_text())
    arch = folder / "archive"
    orgs = {}
    cautious_told = False
    for p in (arch / "individuals").glob("*.json.gz"):
        with gzip.open(p, "rt") as fh:
            r = json.load(fh)
        orgs.setdefault(r["uid"], r)
    for ph in run["pareto_history"]:
        g = ph["generation"]
        new = [i for i in ph["individuals"] if orgs.get(i["id"], {}).get("gen_born") == g]
        tell(f"Generation {g}")
        for i in new:
            o = orgs[i["id"]]
            n = len(o["genome"]["cells"])
            if o["parent_id"] is None:
                what = f"newborn {i['id']}: a random body of {n} cells, brain trained from scratch"
            else:
                inh = "inherits its parent's brain" if o["warm"] else "brain trained from scratch"
                cau = ", cautious first steps" if o.get("polished") == 1 else ""
                what = (f"child {i['id']} of parent {o['parent_id']}: mutation '{o['op']}', "
                        f"{n} cells, age {o['age']}, {inh}{cau}")
            tell(f"  {what}; fitness {i['fitness']:+.3f} m")
            if o["parent_id"] is not None and o.get("polished") == 1 and not cautious_told:
                tell("    (cautious first steps: a child whose first score is at least half its parent's "
                     "fitness takes smaller learning steps at first)")
                cautious_told = True
        surv = arch / "survivors" / f"gen_{g}.json"
        if surv.exists():
            ids = [s["uid"] for s in json.loads(surv.read_text())["survivors"]]
            tell(f"  age-fitness Pareto selection keeps {ids}"
                 " (beyond the first front, one lineage may hold at most a third of the places)")
        elif g == 0:
            tell("  (no selection after generation 0: all newborns compete in generation 1)")
    tell(f"Best organism: fitness {run['best_fitness']:+.3f} m "
         f"({len(run['best_genome']['cells'])} cells)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "quickstart",
                    help="folder for the run and the kernel cache (default: outputs/quickstart)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads of Taichi (default: 4)")
    ap.add_argument("--no-replay", action="store_true",
                    help="skip part 2, the replay of the stored 2D champion")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    from lihd.evolution.config import Placement, load
    from lihd.evolution.run import run

    t0 = time.time()
    cfg = load(ROOT / "configs" / "main" / "2D.json").replace(
        seed=42, generations=2, population=4, survivors=2, newborns_per_generation=1,
        learning_steps=3, episode_seconds=1.0, cautious_steps=2)
    out = a.output
    place = Placement(device="cpu", threads=a.threads, taichi_cache=str(out / "taichi_cache"))
    tell("Part 1: a tiny evolution in 2D")
    tell(f"  {cfg.population} newborns, then {cfg.generations} generations of "
         f"{cfg.population} children and {cfg.newborns_per_generation} newborn; "
         f"{cfg.survivors} survivors; each brain learns for {cfg.learning_steps} steps of a "
         f"{cfg.episode_seconds:g}-s episode; fitness = distance walked along x in that time")
    tell("  Three learning steps are far too few to learn to walk, so the distances below are small "
         "and can be negative (backwards).")
    tell("  (compiling the simulator's kernels takes a minute or two the first time; each "
         "'[Taichi] Starting on arch=x64' line is Taichi starting again for a new batch of bodies)")
    run(cfg, place, out / "run")
    describe_run(out / "run")
    t1 = time.time()
    tell(f"Part 1 took {t1 - t0:.0f} s; run folder: {out / 'run'}")

    if not a.no_replay:
        import lihd.replay as R
        champ = ROOT / "data" / "champions" / "main" / "2D_seed42"
        tell()
        tell("Part 2: replay of the 2D champion of the main runs (seed 42), 10 s")
        genome = R.normalise_genome(json.loads((champ / "genome.json").read_text()))
        settings = json.loads((champ / "settings.json").read_text())
        brain, meta = R.load_brain(champ / "brain.npz")
        R.init_taichi(threads=a.threads, cache_dir=out / "taichi_cache" / "replay")
        res = R.replay(genome, settings, brain, meta=meta)
        stored = json.loads((champ / "summary.json").read_text()).get("fitness")
        line = (f"  distance {res['distance']:.2f} m in 10 s ({res['n_nodes']} nodes, "
                f"{a.threads} CPU threads)")
        if stored is not None:
            line += (f"; stored fitness {float(stored):.2f} m "
                     f"({100 * (res['distance'] - float(stored)) / float(stored):+.1f} %)")
        tell(line)
        tell("  (a CPU replay differs a little from the GPU run that stored the fitness: the "
             "10-s rollout amplifies differences in rounding)")
        tell(f"Part 2 took {time.time() - t1:.0f} s")
    tell(f"Total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("fork", force=True)
    main()
