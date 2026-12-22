"""Run an evolution: bodies evolve over generations while their brains learn to walk.

Methods (Outer loop: evolution; Inner loop: learning); Supplementary S5-S6.

    python scripts/train.py --config configs/main/3D.json --seed 42 --output runs/3D_seed42
    python scripts/train.py --config configs/main/2D.json --seed 7 --output runs/2D_seed7 \\
        --set generations=5 --set bodies_per_batch=24 --device cpu --threads 4
    python scripts/train.py --resume runs/3D_seed42            # continue a stopped run
    python scripts/train.py --recorded data/champions/main/2D_seed42/settings.json ...

    python scripts/train.py --config configs/main/2D.json --tiny --output outputs/tiny_2D
    python scripts/train.py --config configs/main/3D.json --seed 42 --output runs/3D_seed42 --dry-run

The plan of the run (every setting, its cost and the device) is printed first. ``--dry-run``
prints it and exits without simulating. A full run of the paper (30 generations of 48 organisms
with 400 learning steps of 10 s each) needs a GPU: on a CPU, a run whose plan simulates more
than ``CPU_LIMIT_SECONDS`` of episodes refuses to start unless ``--i-know-this-is-long`` is
given. ``--tiny`` shrinks the settings so that a 2D or 3D run finishes in minutes on a CPU
(``TINY``; ``--set`` still overrides them). In 4D and 5D compiling the kernels of the first batch
alone takes 15 to 20 minutes.

A run stops cleanly before its next generation when a file named STOP appears in its
folder (delete it before resuming). Settings: ``configs/README.md``.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.version_info < (3, 13):
    sys.exit(f"Python 3.13 or later is needed (this is {sys.version.split()[0]}); see docs/reproduce.md")

# --tiny: the paper's settings made very small (as in scripts/quickstart.py): 4 newborns, then 2
# generations of 4 children and 1 newborn, 2 survivors, 3 learning steps of a 1-s episode.
TINY = {"generations": 2, "population": 4, "newborns_per_generation": 1, "survivors": 2,
        "learning_steps": 3, "episode_seconds": 1.0, "cautious_steps": 2}
# A run on a CPU whose plan simulates more episode time than this refuses to start without
# --i-know-this-is-long (the quick start simulates 56 s; a paper run about 5.9 million s).
CPU_LIMIT_SECONDS = 2000.0
# What the paper's main runs cost per run (README and Supplementary Table "Compute"), quoted by the
# plan of a long run on a CPU instead of a CPU estimate.
PAPER_COST = {2: "34-42 hours per run on 1 RTX 2080 Ti", 3: "45-97 hours per run on 1 RTX 2080 Ti",
              4: "118-136 hours per run on 1 RTX PRO 6000 Blackwell", 5: "199-287 hours per run on 2 H200"}

# The settings in the paper's words, in the order of the plan (Supplementary Tables of settings).
LABELS = {
    "dim": "number of dimensions",
    "seed": "run seed",
    "generations": "generations bred after generation 0",
    "population": "newborns of generation 0; children per generation",
    "newborns_per_generation": "new newborns per generation",
    "survivors": "survivors per generation",
    "lineage_cap": "largest share of survivors from one lineage (beyond the first front)",
    "keep_scratch_front": "always keep the front of brains trained from scratch",
    "pick_front0": "parent drawn from the first front",
    "pick_front1": "parent drawn from the second front",
    "pick_uniform": "parent drawn from all survivors",
    "inherit_fraction": "share of children that inherit the parent's brain",
    "min_cells": "smallest body under mutation (cells)",
    "newborn_max_cells": "newborn size: uniform on [min_cells + 10, this - 10] cells",
    "max_cells": "largest body under mutation (cells)",
    "spring_scale": "spring scale",
    "mass_scale": "mass scale",
    "mu": "elastic material, Lame mu",
    "lam": "elastic material, Lame lambda",
    "drag": "drag (per unit mass)",
    "friction": "friction coefficient",
    "ground_stiffness": "ground stiffness (per unit mass)",
    "ground_damping": "ground damping (per unit mass)",
    "self_contact_radius": "self-contact radius (m)",
    "self_contact_stiffness": "self-contact stiffness",
    "mass_floor": "mass floor (share of the mean node mass)",
    "damping_cap": "damping cap (gamma dt)",
    "episode_seconds": "episode (s)",
    "substeps": "physics steps per control step (control at 120 Hz)",
    "hidden_sizes": "brain: hidden layers (sine units)",
    "amplitude": "muscle command range (share of rest length)",
    "activation_omega0": "brain: sine unit frequency",
    "clock_scale": "internal clock scale",
    "learning_steps": "learning steps per organism",
    "step_length": "step length",
    "momentum": "momentum",
    "jerk_penalty": "penalty on jerky motion",
    "command_change_penalty": "penalty on fast command changes",
    "rolling_penalty": "rolling penalty (off, or subtract 6 Theta^2 from distance)",
    "rolling_coefficient": "rolling penalty coefficient",
    "rolling_dead_zone": "rolling penalty dead zone",
    "cautious_steps": "cautious first steps of an inherited brain",
    "cautious_factor": "step length factor of the cautious steps",
    "cautious_gate": "share of the parent's fitness that triggers cautious steps",
    "bodies_per_batch": "bodies trained together (0: the whole generation)",
    "balanced_batches": "near-equal batches",
    "padding_nodes": "padding of nodes (memory)",
    "padding_muscles": "padding of muscles (memory)",
    "padding_elements": "padding of elements (memory)",
    "padding_msd": "padding of the muscles-per-node list (memory)",
    "padding_contact_samples": "padding of self-contact samples",
    "archive_top_lineages": "lineages whose best weights are archived",
}


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_argument_group("settings")
    src.add_argument("--config", type=Path, help="a config file (configs/main/3D.json ...)")
    src.add_argument("--recorded", type=Path,
                     help="a recorded configuration with the original names "
                          "(data/champions/*/settings.json, configs/recorded/*.json)")
    src.add_argument("--seed", type=int, default=None, help="run seed (overrides the file)")
    src.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="override one setting, e.g. --set generations=5 (repeatable)")
    src.add_argument("--tiny", action="store_true",
                     help="shrink the run to minutes on a CPU: " + ", ".join(f"{k}={v}" for k, v in TINY.items())
                          + " (--set overrides these)")
    chk = ap.add_argument_group("plan")
    chk.add_argument("--dry-run", action="store_true",
                     help="print every setting, the planned cost and the device, then exit without simulating")
    chk.add_argument("--i-know-this-is-long", action="store_true",
                     help=f"allow a run on a CPU whose plan simulates more than {CPU_LIMIT_SECONDS:g} s of episodes")
    out = ap.add_argument_group("run folder")
    out.add_argument("--output", type=Path, help="run folder (created)")
    out.add_argument("--resume", type=Path,
                     help="continue the run in this folder (its own settings are used; "
                          "--set generations=N extends it)")
    out.add_argument("--stop-file", type=Path, default=None,
                     help="stop cleanly when this file exists (default: <output>/STOP)")
    pl = ap.add_argument_group("placement (changes speed; the number of GPUs and "
                               "bodies_per_batch also change new brains' starting weights)")
    pl.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                    help="where the simulation runs (default: cpu)")
    pl.add_argument("--gpus", default="", help="GPU ids, e.g. 0,1 (two or more split each "
                                               "generation over the GPUs)")
    pl.add_argument("--threads", type=int, default=None, help="CPU threads of Taichi")
    pl.add_argument("--bodies-per-batch", type=int, default=None,
                    help="organisms trained together (0: the whole generation)")
    pl.add_argument("--mesh-workers", type=int, default=0,
                    help="processes that mesh bodies (0: in the main process)")
    pl.add_argument("--mutation-workers", type=int, default=0,
                    help="processes that mutate children and grow newborns "
                         "(0: in the main process)")
    pl.add_argument("--compile-threads", type=int, default=-1,
                    help="Taichi compile threads (-1: 4 to 16 by core count)")
    pl.add_argument("--taichi-cache", type=Path, default=None,
                    help="Taichi kernel cache folder (default: $LIHD_TAICHI_CACHE, else "
                         "<output>/taichi_cache)")
    ap.add_argument("--quiet", action="store_true", help="log warnings only")
    return ap


def settings_from_args(a):
    from lihd.evolution.config import RunConfig, from_recorded, load
    if a.resume is not None:
        run = json.loads((a.resume / "run.json").read_text())
        base = dict(run["settings"])
    elif a.recorded is not None:
        base = from_recorded(json.loads(a.recorded.read_text())).to_dict()
    elif a.config is not None:
        base = load(a.config).to_dict()
    else:
        raise SystemExit("give --config, --recorded or --resume")
    changes = {}
    if getattr(a, "tiny", False):
        changes.update(TINY)
    for item in a.set:
        key, _, val = item.partition("=")
        changes[key.strip()] = _parse_value(val)
    if a.seed is not None and a.seed != base.get("seed"):
        changes["seed"] = a.seed
    if a.bodies_per_batch is not None:
        changes["bodies_per_batch"] = a.bodies_per_batch
    unknown = set(changes) - set(base)
    if unknown:
        raise SystemExit(f"unknown settings: {sorted(unknown)}")
    if a.resume is None and "dim" in changes:
        # dimension-dependent settings follow the new dimension unless also given
        for k in ("spring_scale", "mass_scale", "padding_nodes", "padding_muscles"):
            changes.setdefault(k, None)
    base.update(changes)
    return RunConfig(**base), sorted(changes)


def plan(cfg, changed, a, output, gpus):
    """The plan of a run: every setting in the paper's words, the cost and the device."""
    d = cfg.to_dict()
    lines = [f"Plan of the run ({'resume of ' + str(a.resume) if a.resume else output})"]
    src = a.resume and "its run.json" or a.recorded or a.config
    lines.append(f"  settings from {src}" + (f"; changed: {', '.join(changed)}" if changed else ""))
    lines.append(f"  {'setting':26s} {'value':>22s}  meaning")
    for key in LABELS:
        mark = " *" if key in changed else "  "
        lines.append(f"  {key:26s} {json.dumps(d[key]):>22s}{mark}{LABELS[key]}")
    missing = sorted(set(d) - set(LABELS))
    for key in missing:
        lines.append(f"  {key:26s} {json.dumps(d[key]):>22s}")
    first = cfg.population
    per_gen = cfg.population + cfg.newborns_per_generation
    organisms = first + cfg.generations * per_gen
    episodes = organisms * (cfg.learning_steps + 1)          # learning episodes + the extra scoring episode
    seconds = episodes * cfg.episode_seconds
    steps = seconds * 120 * cfg.substeps
    lines.append("  cost: generation 0 trains {} newborns; each of {} generations trains {} bodies ({} children and "
                 "{} newborns)".format(first, cfg.generations, per_gen, cfg.population, cfg.newborns_per_generation))
    lines.append(f"        {organisms} organisms x ({cfg.learning_steps} learning steps + 1 scoring episode) = "
                 f"{episodes:,} episodes of {cfg.episode_seconds:g} s = {seconds:,.0f} s simulated "
                 f"({steps:,.0f} physics steps in all)")
    if a.device == "gpu":
        dev = f"GPU {','.join(map(str, gpus))}" + (" (each generation split over the GPUs)" if len(gpus) > 1 else "")
    else:
        dev = f"CPU, {a.threads or 'all'} Taichi threads"
    lines.append(f"  device: {dev}; bodies per batch {cfg.bodies_per_batch or 'all'}")
    return "\n".join(lines), seconds


def _recorded_path(campaign: str, dim: int, seed: int) -> Path:
    return ROOT / "configs" / "recorded" / f"{campaign}_{dim}D_seed{seed}.json"


def placement_note(cfg, a, gpus):
    """A note when the paper's run of this seed was placed differently from this plan.

    The number of GPUs and the bodies per batch change the starting weights of new brains, so a
    run with another placement does not repeat the paper's run of the same seed."""
    import re
    n_now = len(gpus) if a.device == "gpu" else None
    if a.config is not None and a.resume is None:
        raw = json.loads(a.config.read_text())
        rec = raw.get("recorded_runs", {}).get(f"seed {cfg.seed}")
        if not rec:
            return ""
        if n_now is None:
            n_now = int(raw.get("placement", {}).get("gpus", 1))
        segs = [(int(b), int(g)) for b, g in re.findall(r"(\d+) bodies per batch on (\d+) GPU", rec)]
        if all(seg == (cfg.bodies_per_batch, n_now) for seg in segs):
            return ""
        campaign = a.config.resolve().parent.name
        rec_file = _recorded_path(campaign, cfg.dim, cfg.seed)
        hint = (f" To repeat that run, use its recorded configuration: --recorded "
                f"{rec_file.relative_to(ROOT).as_posix()}." if rec_file.exists() else "")
        return (f"note: the paper's run of seed {cfg.seed} used {rec}; this plan uses "
                f"{cfg.bodies_per_batch} bodies per batch on {n_now} GPU{'s' if n_now != 1 else ''}. "
                f"Both change the starting weights of new brains, so this run will not repeat the "
                f"paper's.{hint}")
    if a.recorded is not None and a.resume is None:
        raw = json.loads(a.recorded.read_text())
        ids = str(raw.get("config", raw).get("diff_gpus") or "")
        n_rec = len([x for x in ids.split(",") if x.strip()]) or 1
        n_now = n_now if n_now is not None else 1
        if n_rec != n_now:
            return (f"note: this recorded configuration ran on {n_rec} GPUs; this plan uses "
                    f"{n_now} {'GPU' if a.device == 'gpu' else 'process (CPU)'}. The number of GPUs "
                    f"changes the starting weights of new brains (give --device gpu --gpus with "
                    f"{n_rec} ids to match).")
    return ""


def main(argv=None):
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from lihd.evolution.config import Placement
    from lihd.evolution.run import run

    cfg, changed = settings_from_args(a)
    output = a.resume if a.resume is not None else a.output
    if output is None and not a.dry_run:
        raise SystemExit("give --output")
    gpus = [int(x) for x in a.gpus.split(",") if x.strip()]
    if a.device == "gpu" and not gpus:
        gpus = [0]
    text, seconds = plan(cfg, changed, a, output, gpus)
    print(text, flush=True)
    note = placement_note(cfg, a, gpus)
    if note:
        print(note, flush=True)
    too_long = a.device == "cpu" and seconds > CPU_LIMIT_SECONDS and not a.i_know_this_is_long
    if a.dry_run:
        print("dry run: nothing was simulated", flush=True)
        if too_long:
            print(f"On a CPU this run would refuse to start without --i-know-this-is-long: it simulates "
                  f"{seconds:,.0f} s of episodes (the limit is {CPU_LIMIT_SECONDS:g} s). The paper's main "
                  f"runs in {cfg.dim}D took {PAPER_COST.get(cfg.dim, 'days on GPUs')} (README, table "
                  f"'Compute'); use --device gpu.", flush=True)
        return
    if too_long:
        raise SystemExit(
            f"This run would simulate {seconds:,.0f} s of episodes on a CPU (the limit without "
            f"--i-know-this-is-long is {CPU_LIMIT_SECONDS:g} s): a run of the paper's size needs a GPU "
            "(--device gpu) and days. For a short run on a CPU use --tiny or smaller --set values; "
            "to start it anyway add --i-know-this-is-long.")
    cache = a.taichi_cache or os.environ.get("LIHD_TAICHI_CACHE") or (output / "taichi_cache")
    place = Placement(device=a.device, gpus=gpus, threads=a.threads,
                      mesh_workers=a.mesh_workers, mutation_workers=a.mutation_workers,
                      compile_threads=a.compile_threads, taichi_cache=str(cache))
    run(cfg, place, output, resume_from=a.resume, stop_file=a.stop_file,
        allow_changes=changed if a.resume is not None else ())


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("fork", force=True)
    main()
