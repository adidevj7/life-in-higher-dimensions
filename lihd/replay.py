"""Replay a stored champion: one 10-s episode of its body and trained brain, on a CPU.

Supplementary S12 (CPU replay of the champions). The replay builds a ``Simulator`` with the
champion's recorded settings, loads its brain, and runs ``render_rollout``: the separate
(unfused) kernels, without gradients. Its distance agrees with the stored fitness (which came
from the fused learning kernels on a GPU) to within about 2 %; summation order differs
between the two paths, and with more than one CPU thread Taichi's parallel atomic additions
make the result vary from run to run. With one thread (the default) a replay is
bit-repeatable.

Command line::

    python -m lihd.replay data/champions/main/3D_seed42 [--threads 1] [--record-every 57]
                          [--out frames.json.gz] [--device cpu] [--brain PATH]

The folder must hold ``genome.json`` (the genome: ``{"dim" or "dimension": d, "cells":
[...]}``) and ``settings.json`` (the recorded configuration, original key names, see
``SETTINGS_KEYS``). The brain, ``brain.npz`` (arrays ``W1, b1, W1x_0, b1x_0, ..., W2, b2`` and a
JSON string ``meta`` with ``hidden_sizes, act_fn, act_omega0, omega_scale, amplitude,
slow_clock_mult, dim``), is taken from ``--brain``, else from the folder, else from the large
files: ``large_data/champion_brains/<campaign>/<run>/brain.npz`` under the repository root,
with campaign and run the folder's last two path parts (only the four seed-42 main champions
carry their brain in ``data/``). ``--device gpu`` selects Taichi's CUDA back end.
"""
import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from lihd.evolution.config import PHYSICS_SETTINGS, RunConfig, fixed_values, recorded_names

REPO = Path(__file__).resolve().parents[1]
# A clone made without git-lfs holds a pointer file of about 130 bytes in place of each large file.
# The same check and message as analysis/common/paths.py (lihd does not import from analysis).
LFS_POINTER_PREFIX = b"version https://git-lfs"

# Recorded configuration key (as written by the training runs) -> Simulator argument. The
# one map of recorded names is ``lihd.evolution.config.RECORDED_FLAGS``.
SETTINGS_KEYS = recorded_names(PHYSICS_SETTINGS)
# Recorded switches that must have these values (the only ones the simulator implements).
REQUIRED_SETTINGS = fixed_values(("megakernel", "coll_grid", "self_collision",
                                  "collide_k_scale", "slow_clock_mult", "inv_kbar"))
# Values used when a key is absent: the reported runs' values (spring and mass scale have
# no default: they depend on the dimension and are always recorded).
_DEFAULT_RUN = RunConfig(dim=3)
DEFAULTS = {old: getattr(_DEFAULT_RUN, new) for old, new in SETTINGS_KEYS.items()
            if new not in ("spring_scale", "mass_scale")}


def simulator_kwargs(settings):
    """Map a recorded configuration (original key names) to ``Simulator`` arguments."""
    for key, want in REQUIRED_SETTINGS.items():
        if key in settings and settings[key] is not None and settings[key] != want:
            raise ValueError(f"setting {key}={settings[key]!r} is not supported "
                             f"(the simulator implements {key}={want!r})")
    kw = {}
    for old, new in SETTINGS_KEYS.items():
        val = settings.get(old, DEFAULTS.get(old))
        if val is None:
            raise ValueError(f"settings lack {old!r}")
        kw[new] = float(val) if old != "diff_substeps" else int(val)
    return kw


def load_brain(path):
    """Read ``brain.npz``: returns (arrays, meta). Further hidden layers are stored either
    as ``W1x_0, b1x_0, W1x_1, ...`` or as stacked arrays ``W1x``, ``b1x``."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: np.asarray(z[k]) for k in ("W1", "b1", "W2", "b2")}
        if "W1x" in z:
            arrays["W1x"] = list(np.asarray(z["W1x"]))
            arrays["b1x"] = list(np.asarray(z["b1x"]))
        else:
            n = sum(1 for k in z.files if k.startswith("W1x_"))
            arrays["W1x"] = [np.asarray(z[f"W1x_{i}"]) for i in range(n)]
            arrays["b1x"] = [np.asarray(z[f"b1x_{i}"]) for i in range(n)]
    return arrays, meta


def normalise_genome(g):
    """Accept ``{"dim", "cells"}``, ``{"dimension", "cells"}`` or ``{"genome": ...}``."""
    g = g.get("genome", g)
    dim = g["dim"] if "dim" in g else g["dimension"]
    return {"dim": int(dim), "cells": [[int(k), [int(v) for v in t]] for k, t in g["cells"]]}


def init_taichi(threads=1, device="cpu", cache_dir=None):
    """Initialise Taichi for a replay (CPU with ``threads`` threads by default). Compiled kernels
    are cached in ``cache_dir``, by default ``lihd.user_cache_dir("taichi")``."""
    import taichi as ti
    from lihd import user_cache_dir
    kw = dict(offline_cache=True, log_level=ti.WARN,
              offline_cache_file_path=str(cache_dir if cache_dir is not None else user_cache_dir("taichi")))
    if device == "cpu":
        ti.init(arch=ti.cpu, cpu_max_num_threads=int(threads), **kw)
    else:
        ti.init(arch=ti.cuda, **kw)


def replay(genome, settings, brain, record_every=57, *, meta=None, padding=None,
           keep_history=False):
    """Replay one champion. Taichi must already be initialised (see ``init_taichi``).

    genome        genome dict ``{"dim": d, "cells": [...]}`` (see ``normalise_genome``)
    settings      recorded configuration (original key names)
    brain         dict of arrays ``W1, b1, W2, b2, W1x, b1x``
    meta          brain architecture (``hidden_sizes, act_fn, act_omega0, omega_scale,
                  amplitude, slow_clock_mult, dim``); defaults to the reported runs' values
    record_every  record a frame every this many physics steps
    padding       padding granularities (default: ``DEFAULT_PADDING``, as in the paper's
                  replays)
    keep_history  also return the node positions at every physics step

    Returns a dict: ``distance`` (m, mass-centre travel along axis 0), ``com_trace`` (mass
    centre at every control step, (T_ctrl + 1, D)), ``frames``, ``com_start``, ``com_end``,
    ``dim``, ``n_nodes``, ``muscles`` and ``elements``; and ``x`` (T_phys + 1, N, D) if
    ``keep_history``."""
    from lihd.simulator import Simulator

    meta = dict(meta or {})
    if meta.get("act_fn", "sin") != "sin":
        raise ValueError("only sine brains are supported")
    if float(meta.get("slow_clock_mult", 0.0) or 0.0) != 0.0:
        raise ValueError("slow_clock_mult must be 0")
    genome = normalise_genome(genome)
    dim = genome["dim"]
    kw = simulator_kwargs(settings)
    sim = Simulator([genome], dim,
                    hidden_sizes=[int(v) for v in meta.get("hidden_sizes", (512, 512, 512))],
                    amplitude=float(meta.get("amplitude", 0.4)),
                    activation_omega0=float(meta.get("act_omega0", 0.5)),
                    clock_scale=float(meta.get("omega_scale", 0.25)),
                    command_change_penalty=0.0, jerk_penalty=0.0, rolling_penalty="off",
                    padding=padding, **kw)
    sim.set_brain(0, brain)
    frames, com0, comT, dist = sim.render_rollout(0, record_every=record_every)

    n = sim.n_nodes[0]
    x = sim.x.to_numpy()[0][:, :n, :]
    m = sim.mass_f.to_numpy()[0][:n].astype(np.float64)
    ctrl = x[::sim.substeps].astype(np.float64)
    com_trace = (m[None, :, None] * ctrl).sum(axis=1) / m.sum()
    body = sim.bodies[0]
    out = {
        "distance": float(dist),
        "com_trace": com_trace,
        "frames": frames,
        "com_start": [float(v) for v in com0],
        "com_end": [float(v) for v in comT],
        "dim": dim,
        "n_nodes": int(n),
        "muscles": [[int(s["a"]), int(s["b"]), bool(s.get("actuated", False))]
                    for s in body.spring_meta],
        "elements": [[int(i) for i in row] for row in np.asarray(body.tn)[:body.n_simplexes]],
    }
    if keep_history:
        out["x"] = x
    return out


def large_status(path):
    """'ok', 'missing' or 'pointer' (a Git LFS pointer file that has not been fetched)."""
    path = Path(path)
    if not path.is_file():
        return "missing"
    with open(path, "rb") as fh:
        return "pointer" if fh.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX else "ok"


def _shown(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def missing_brain_message(bad):
    """What to fetch and how, for brains that are missing or still Git LFS pointers."""
    words = {"missing": "missing", "pointer": "a Git LFS pointer, not fetched"}
    lines = ["This replay needs a brain that is not available here:"]
    lines += [f"  {_shown(p)}: {words[s]}" for p, s in bad]
    lines += ["The champions' brains are the part 'champions' of the large files (large_data/champion_brains/, "
              "tracked with Git LFS; see large_data/README.md). Fetch them with",
              "    python scripts/fetch_large_data.py champions",
              "or, with git-lfs installed (https://git-lfs.com),",
              "    git lfs pull --include \"large_data/champion_brains/**\"",
              "or give the brain file with --brain PATH."]
    return "\n".join(lines)


def find_brain(folder, brain=None):
    """(path, []) of the brain to use, or (None, [(path, status), ...]) if none is available.

    ``brain`` (from ``--brain``) wins; else ``<folder>/brain.npz``; else the large file
    ``large_data/champion_brains/<campaign>/<run>/brain.npz``, with campaign and run the last
    two parts of ``folder``."""
    if brain is not None:
        s = large_status(brain)
        return (Path(brain), []) if s == "ok" else (None, [(Path(brain), s)])
    folder = Path(folder).resolve()
    candidates = [folder / "brain.npz",
                  REPO / "large_data" / "champion_brains" / folder.parent.name / folder.name / "brain.npz"]
    bad = []
    for c in candidates:
        s = large_status(c)
        if s == "ok":
            return c, []
        if c.exists() or c == candidates[-1]:
            bad.append((c, s))
    return None, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay a stored champion on a CPU.")
    ap.add_argument("folder", type=Path, help="folder with genome.json and settings.json (and brain.npz, "
                                              "else see --brain)")
    ap.add_argument("--brain", type=Path, default=None,
                    help="the brain file (default: <folder>/brain.npz, else "
                         "large_data/champion_brains/<campaign>/<run>/brain.npz)")
    ap.add_argument("--threads", type=int, default=1,
                    help="CPU threads (1 gives bit-repeatable results)")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--record-every", type=int, default=57,
                    help="physics steps between recorded frames")
    ap.add_argument("--out", type=Path, default=None, help="write frames to this .json.gz")
    ap.add_argument("--cache", type=Path, default=None,
                    help="Taichi kernel cache folder (default: ~/.cache/lihd/taichi or $XDG_CACHE_HOME/lihd/taichi)")
    a = ap.parse_args(argv)
    if a.device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    for name in ("genome.json", "settings.json"):
        f = a.folder / name
        if not f.is_file():
            print(f"{f} is missing (a champion folder holds genome.json and settings.json; "
                  f"see data/champions/README.md)", file=sys.stderr)
            raise SystemExit(2)
    brain_path, bad = find_brain(a.folder, a.brain)
    if brain_path is None:
        print(missing_brain_message(bad), file=sys.stderr, flush=True)
        raise SystemExit(2)
    if brain_path != a.folder.resolve() / "brain.npz":
        print(f"brain: {_shown(brain_path)}", flush=True)
    genome = normalise_genome(json.loads((a.folder / "genome.json").read_text()))
    settings = json.loads((a.folder / "settings.json").read_text())
    brain, meta = load_brain(brain_path)
    init_taichi(a.threads, a.device, a.cache)
    t0 = time.time()
    res = replay(genome, settings, brain, record_every=a.record_every, meta=meta)
    print(f"{a.folder.name}: distance {res['distance']:.3f} m in the 10-s episode "
          f"({res['dim']}D, {res['n_nodes']} nodes; computed in {time.time() - t0:.0f} s)")
    stored = settings.get("best_fitness")
    summary = a.folder / "summary.json"
    if stored is None and summary.exists():
        stored = json.loads(summary.read_text()).get("fitness")
    if stored is not None:
        print(f"stored fitness {float(stored):.3f} m, difference "
              f"{100 * (res['distance'] - float(stored)) / float(stored):+.2f} %")
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        rec = {k: res[k] for k in ("frames", "com_start", "com_end", "distance", "dim",
                                   "muscles", "elements", "n_nodes")}
        with gzip.open(a.out, "wt") as fh:
            json.dump(rec, fh)


if __name__ == "__main__":
    main()
