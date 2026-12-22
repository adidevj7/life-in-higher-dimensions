"""Replay champions on a CPU and compare with the stored fitness and the paper's replay.

Supplementary S12 (CPU replay of the champions). For each champion it builds the simulator with the
champion's recorded settings and trained brain (`lihd.replay`), runs one 10-s episode without
gradients, and prints the distance walked beside the stored fitness (full precision, from the
training run's GPU kernels) and the paper's replay column, both read from data/champions/champions.csv,
with the relative difference to each.

By default it replays the four main-run champions of seed 42, whose brains are in the repository.
`--all` replays all 32 champions; their brains are read from `--brains` (default large_data/champion_brains,
large files tracked with Git LFS: `python scripts/fetch_large_data.py champions`), laid out as
    <brains>/<campaign>/<d>D_seed<seed>/brain.npz        (campaign: main or rolling_penalised)
and the genome and settings of each come from data/champions/<campaign>/<d>D_seed<seed>/.

A CPU replay is repeatable bit for bit only with one thread (the default). With several threads
Taichi's parallel atomic additions change the summation order, so the distance varies from run to
run (two 4-thread replays of the same 2D champion gave 78.781 and 78.593 m).

Run:  python validation/replay_champions.py [--only 2D,3D] [--threads 4] [--all [--brains DIR]]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CHAMPIONS = REPO / "data" / "champions"
LARGE_BRAINS = REPO / "large_data" / "champion_brains"


def read_table():
    """Rows of champions.csv keyed by (campaign, dimension, seed)."""
    with open(CHAMPIONS / "champions.csv", newline="") as fh:
        return {(r["campaign"], int(r["dimension"]), int(r["seed"])): r for r in csv.DictReader(fh)}


def relative(value, reference):
    return 100.0 * (value - reference) / reference


def main():
    ap = argparse.ArgumentParser(description="Replay champions on a CPU and compare with the stored values.")
    ap.add_argument("--all", action="store_true", help="all 32 champions (brains from --brains)")
    ap.add_argument("--brains", type=Path, default=LARGE_BRAINS,
                    help="folder <campaign>/<d>D_seed<seed>/brain.npz for --all (default: large_data/champion_brains)")
    ap.add_argument("--only", default="", help="comma-separated dimensions, for example 2D,3D")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (1 is repeatable bit for bit)")
    ap.add_argument("--cache", type=Path, help="Taichi kernel cache folder")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    dims = {int(s.strip().rstrip("Dd")) for s in a.only.split(",") if s.strip()} or {2, 3, 4, 5}

    from analysis.common import paths
    from lihd import replay as rp
    table = read_table()
    if a.all:
        wanted = sorted(k for k in table if k[1] in dims)
        # stop with one message, before any replay, if a brain is missing or still a Git LFS pointer
        paths.require_large([a.brains / c / f"{d}D_seed{s}" / "brain.npz" for c, d, s in wanted], "champion_brains")
    else:
        wanted = [("main", d, 42) for d in sorted(dims)]

    print(f"{'champion':26s}{'replay m':>10s}{'stored m':>10s}{'diff %':>8s}{'paper replay m':>16s}{'diff %':>8s}"
          f"{'time s':>8s}", flush=True)
    for campaign, d, seed in wanted:
        name = f"{d}D_seed{seed}"
        folder = CHAMPIONS / campaign / name
        brain_file = (a.brains / campaign / name / "brain.npz") if a.all else folder / "brain.npz"
        if paths.large_status(brain_file) != "ok":
            print(f"{campaign + '/' + name:26s}  no brain at {brain_file}", flush=True)
            continue
        row = table[(campaign, d, seed)]
        genome = rp.normalise_genome(json.loads((folder / "genome.json").read_text()))
        settings = json.loads((folder / "settings.json").read_text())
        brain, meta = rp.load_brain(brain_file)
        rp.init_taichi(a.threads, "cpu", a.cache)
        t0 = time.time()
        dist = rp.replay(genome, settings, brain, meta=meta)["distance"]
        stored = float(row["fitness_full_precision"])
        paper = float(row["cpu_replay_m"])
        print(f"{campaign + '/' + name:26s}{dist:10.3f}{stored:10.3f}{relative(dist, stored):+8.2f}"
              f"{paper:16.1f}{relative(dist, paper):+8.2f}{time.time() - t0:8.0f}", flush=True)


if __name__ == "__main__":
    main()
