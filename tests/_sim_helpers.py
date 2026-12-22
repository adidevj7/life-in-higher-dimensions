"""Shared set-up for the simulator and learning tests: a small 2D body, a small brain and a
CPU Taichi with one thread (one thread makes runs bit-repeatable on a given machine)."""
import json
import os
from pathlib import Path

GOLDEN = Path(__file__).resolve().parent / "golden" / "simulator"
GENOME_2D = json.loads((GOLDEN / "genome_2d_small.json").read_text())
SMALL = dict(spring_scale=20.0, mass_scale=0.095, hidden_sizes=(32, 32),
             padding={"node": 32, "spring": 128})


def fresh_taichi(cache_dir):
    """(Re)start Taichi on one CPU thread; every new simulator shape needs a fresh start."""
    import taichi as ti
    os.environ["LIHD_KERNEL_CACHE"] = str(cache_dir)
    os.environ.setdefault("TI_SKIP_VERSION_CHECK", "ON")     # no network access (see lihd/__init__.py)
    ti.reset()
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True,
            offline_cache_file_path=str(cache_dir), log_level=ti.WARN)
    return ti


def small_simulator(cache_dir, episode_seconds=1.0, **kw):
    from lihd.simulator import Simulator
    fresh_taichi(cache_dir)
    args = dict(SMALL)
    args.update(kw)
    return Simulator([GENOME_2D], 2, episode_seconds=episode_seconds, **args)


def zero_brain(sim, b=0):
    import numpy as np
    arr = sim.get_brain(b)
    sim.set_brain(b, {k: ([np.zeros_like(w) for w in v] if isinstance(v, list)
                          else np.zeros_like(v)) for k, v in arr.items()})
