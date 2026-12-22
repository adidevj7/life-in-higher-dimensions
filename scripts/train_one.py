"""Train one newborn: grow a random body, then let its brain learn to walk for a few steps on a CPU.

Methods (A newborn; Inner loop: learning); Supplementary S5 and S7. This is the inner loop on its
own, without evolution:

    python scripts/train_one.py --dim 2 --seed 0 [--steps 20] [--episode 2] [--threads 4]

1. A newborn body grows from the run seed exactly as newborn 0 of generation 0 of a run with that
   seed (``lihd.body.new_genome`` with ``seeded_rng(seed, 0, 0, "newborn")``; 90 to 150 cells).
2. Its brain gets the starting weights of a new brain (``Simulator.init_weights``).
3. The distance walked along x in one episode is measured with those weights (before), the brain
   learns for ``--steps`` steps of gradient descent through the simulation, and the distance of the
   best weights is measured again (after).

Everything else is the paper's setting for that dimension (``configs/main/<d>D.json``), except the
episode (``--episode`` seconds instead of 10) and the number of learning steps (``--steps`` instead
of 400). With the defaults (2D, 20 steps of a 2-s episode) it takes about 6 minutes. Compiled kernels
are cached in ``--cache`` (default ``outputs/train_one/taichi_cache``), so a second run starts faster.
Twenty steps of a short episode are far from a gait: with 2D and seed 0 the distance in 2 s goes from
-1.01 m to +0.69 m.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.version_info < (3, 13):
    sys.exit(f"Python 3.13 or later is needed (this is {sys.version.split()[0]}); see docs/reproduce.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dim", type=int, choices=(2, 3, 4, 5), default=2, help="number of dimensions (default 2)")
    ap.add_argument("--seed", type=int, default=0, help="run seed that grows the newborn (default 0)")
    ap.add_argument("--steps", type=int, default=20, help="learning steps (default 20; the paper: 400)")
    ap.add_argument("--episode", type=float, default=2.0, help="episode length in seconds (default 2; the paper: 10)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads of Taichi (default 4)")
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs" / "train_one" / "taichi_cache",
                    help="Taichi kernel cache folder (default outputs/train_one/taichi_cache)")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import taichi as ti

    from lihd.body import new_genome, seeded_rng
    from lihd.evolution.config import load
    from lihd.simulator import Simulator, validate_bodies

    cfg = load(ROOT / "configs" / "main" / f"{a.dim}D.json").replace(
        seed=a.seed, episode_seconds=a.episode, learning_steps=a.steps)
    t0 = time.time()
    genome = new_genome(a.dim, seeded_rng(a.seed, 0, 0, "newborn"), cfg.min_cells, cfg.newborn_max_cells)
    print(f"Newborn of seed {a.seed} in {a.dim}D: {len(genome['cells'])} cells", flush=True)
    if not validate_bodies([genome], a.dim)[0]:
        sys.exit("the newborn could not be simulated; try another --seed")

    a.cache.mkdir(parents=True, exist_ok=True)
    ti.init(arch=ti.cpu, cpu_max_num_threads=a.threads, offline_cache=True,
            offline_cache_file_path=str(a.cache), log_level=ti.WARN)
    sim = Simulator([genome], a.dim, kernel_cache_dir=str(a.cache / "kernels"), **cfg.simulator_kwargs())
    sim.init_weights(seed=0)
    print(f"  {sim.n_nodes[0]} nodes; the brain drives its muscles through hidden layers {list(cfg.hidden_sizes)}",
          flush=True)
    print("  (compiling the simulator's kernels takes a minute or two the first time)", flush=True)

    # 0 learning steps: the extra scoring episode measures the starting weights
    sim.train(0, cfg.step_length, cfg.momentum, cautious_steps=0, extra_scoring_episode=True)
    before = sim.last_scoring[0]["distance"]
    t1 = time.time()
    print(f"Before learning: distance walked {before:+.4f} m in {a.episode:g} s (centre of mass x at the end "
          f"minus x at the start)  ({t1 - t0:.0f} s so far)", flush=True)

    out = sim.train(a.steps, cfg.step_length, cfg.momentum, cautious_steps=0, extra_scoring_episode=True)
    after = sim.last_scoring[0]["distance"]
    curve = out[0][2]
    print(f"Learning: {a.steps} steps of step length {cfg.step_length} (momentum {cfg.momentum}); "
          f"{time.time() - t1:.0f} s", flush=True)
    if curve:
        every = max(1, len(curve) // 10)
        shown = ", ".join(f"{v:+.3f}" for v in curve[::every])
        print(f"  learning curve, one step in {every}: centre of mass x at the end of each episode, measured from "
              f"the origin, so it includes the start position and is not the distance walked: {shown}", flush=True)
    print(f"After learning: distance walked {after:+.4f} m in {a.episode:g} s (end minus start, best weights of "
          f"{a.steps} steps; change {after - before:+.4f} m)", flush=True)
    print(f"Total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
