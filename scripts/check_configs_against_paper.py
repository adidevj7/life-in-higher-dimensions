"""Check the settings a run would use against the paper's two settings tables.

Supplementary Tables "Settings shared by all dimensions" and "What differs between dimensions". For
each of the 8 config files (``configs/main/<d>D.json``, ``configs/rolling_penalised/<d>D.json``) and each
of the 32 recorded configurations of the paper's runs (``configs/recorded/*_seed*.json``) it runs
``scripts/train.py ... --dry-run``, reads every setting from the printed plan, and compares it with the
paper's value typed below. Settings that are not in the paper's tables (batching, padding, archive) are
not compared. The rows that are properties of the code rather than of a configuration (cell edge,
density, muscle stiffness, gravity, self-contact sampling) are checked by ``analysis/table_settings.py``.

    python scripts/check_configs_against_paper.py        # about 10 s; imports Taichi, runs nothing

Exit code 0 if every value agrees, 1 otherwise.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import train  # noqa: E402

# The paper's values (Supplementary Table "Settings shared by all dimensions"), as RunConfig settings.
SHARED = {
    "generations": 30,                 # 30 generations
    "population": 36,                  # 36 start newborns; 36 mutants per generation
    "newborns_per_generation": 12,     # 12 new newborns per generation
    "survivors": 18,                   # 18 survivors
    "lineage_cap": 0.34,               # one third: int(0.34 x 18) = 6 places
    "min_cells": 80,                   # size limits under mutation 80-320 cells
    "max_cells": 320,
    "newborn_max_cells": 160,          # newborns 90-150 cells: uniform on [80 + 10, 160 - 10]
    "mu": 1200.0, "lam": 4800.0,       # Lame mu, lambda
    "amplitude": 0.4,                  # muscle command range +-40 % of rest length
    "ground_stiffness": 24000.0, "ground_damping": 240.0,
    "friction": 1.5,
    "drag": 1.0,
    "self_contact_radius": 0.12, "self_contact_stiffness": 400.0,
    "damping_cap": 1.5, "mass_floor": 0.08,
    "episode_seconds": 10.0,           # 10 s
    "substeps": 12,                    # 1,440 Hz physics at 120 Hz control
    "hidden_sizes": [512, 512, 512],   # 3 x 512 sine units
    "clock_scale": 0.25,               # internal clock 1.2 Hz = 0.08 pi x 0.25 rad per step x 120 Hz / 2 pi
    "learning_steps": 400,
    "step_length": 0.025, "momentum": 0.9,
    "jerk_penalty": 16000.0, "command_change_penalty": 10000.0,
    "rolling_coefficient": 6.0,        # 6 Theta^2
}
# Supplementary Table "What differs between dimensions"
BY_DIM = {2: {"spring_scale": 20.0, "mass_scale": 0.095}, 3: {"spring_scale": 10.0, "mass_scale": 0.37},
          4: {"spring_scale": 5.0, "mass_scale": 1.0}, 5: {"spring_scale": 2.5, "mass_scale": 4.5}}
# Penalty on rolling: off in the main runs; 6 Theta^2 subtracted from distance in the rolling-penalised runs
ROLLING = {"main": "off", "rolling_penalised": "subtract"}


def expected(campaign, dim):
    return {**SHARED, **BY_DIM[dim], "dim": dim, "rolling_penalty": ROLLING[campaign]}


def dry_run_settings(args):
    """Run train.py with --dry-run and read the settings back from the printed plan."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        train.main(list(args) + ["--dry-run"])
    found = {}
    for line in buf.getvalue().splitlines():
        key = line[2:28].strip()           # plan rows: key (26 columns), value (22 columns, right-aligned)
        if line.startswith("  ") and key in train.LABELS:
            found[key] = json.loads(line[29:51].strip())
    return found


def compare(name, found, want):
    bad = []
    for key, value in want.items():
        got = found.get(key)
        same = (got == value) if not isinstance(value, float) else (got is not None and float(got) == value)
        if not same:
            bad.append(f"{name}: {key} = {got!r}, the paper: {value!r}")
    return bad


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    problems, n_files, n_values = [], 0, 0
    for campaign in ("main", "rolling_penalised"):
        for d in (2, 3, 4, 5):
            f = ROOT / "configs" / campaign / f"{d}D.json"
            want = expected(campaign, d)
            problems += compare(f.relative_to(ROOT).as_posix(), dry_run_settings(["--config", str(f)]), want)
            n_files += 1
            n_values += len(want)
    for f in sorted((ROOT / "configs" / "recorded").glob("*_seed*.json")):
        campaign, d = re.match(r"(main|rolling_penalised)_(\d)D_seed\d+\.json", f.name).groups()
        want = expected(campaign, int(d))
        problems += compare(f.relative_to(ROOT).as_posix(), dry_run_settings(["--recorded", str(f)]), want)
        n_files += 1
        n_values += len(want)
    print(f"{n_files} configurations (8 config files, {n_files - 8} recorded), {n_values} values compared with the "
          f"paper's settings tables: {len(problems)} differ")
    for p in problems:
        print("  DIFFERS", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
