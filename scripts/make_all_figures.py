"""Run every analysis script of the paper, in order, and report which ones pass and how long each takes.

Every figure, table and in-text number of the paper; analysis/README.md maps each item to its
script and its data.

    python scripts/make_all_figures.py [--skip-slow] [--only NAME ...]

Each script runs in its own Python process from the repository root, on a CPU (no simulator
kernel is run by any of them), and writes into outputs/. A script passes if it exits with code 0;
most of them also stop with an error when a value differs from the paper's. The report, one line
per script with PASS or FAIL and its time, is printed and written to
outputs/make_all_figures_report.txt; the output of each script goes to outputs/logs/<name>.log.
A failure does not stop the others.

table_tests_pooled runs before fig1_speed_and_creatures, which prints the p value that the
pooled test writes. --skip-slow leaves out the slow scripts, those marked True below (each takes
from about 4 to 20 minutes on a CPU: supp_fig_every_champion 8-20, supp_fig_physics_check 9-15,
supp_fig_four_and_five_sides 10-20, supp_fig_dropping_dimensions about 8, supp_fig_cross_sections
about 6, table_tests_pooled about 4); fig1 then uses the p value of an earlier run of the pooled
test if outputs/ has one, else the paper's value.

The scripts in analysis/build/ are not run: they rebuild the inputs in data/ from the large
files (see analysis/README.md).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

# (script name in analysis/, slow?) in the order they are run.
SCRIPTS = [
    ("table_tests_pooled", True),          # before fig1: writes the p value fig1 prints
    ("fig1_speed_and_creatures", False),
    ("fig2_evolution", False),
    ("fig3_slicing", False),
    ("fig4_speed_by_dimension", False),
    ("methods_fig_learning_and_evolution", False),
    ("methods_fig_dimensions", False),
    ("supp_fig_every_champion", True),
    ("supp_fig_physics_check", True),
    ("supp_fig_four_and_five_sides", True),
    ("supp_fig_dropping_dimensions", True),
    ("supp_fig_cross_sections", True),
    ("supp_fig_brain", False),
    ("supp_fig_inheritance", False),
    ("table_mutation_operators", False),
    ("supp_fig_mutation_operators", False),
    ("table_cell_types", False),
    ("supp_fig_defects_and_repairs", False),
    ("supp_fig_bodies", False),
    ("table_settings", False),
    ("supp_fig_length_speed_froude", False),
    ("supp_fig_mobile_newborns", False),
    ("supp_fig_mobility_dof", False),
    ("table_champions", False),
    ("supp_fig_rolling_ralking", False),
    ("table_tests_main", False),
    ("table_compute", False),
    ("text_numbers_main", False),
    ("text_numbers_physics", False),
    ("text_numbers_rolling", False),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-slow", action="store_true",
                    help="leave out the slow scripts (marked True in SCRIPTS)")
    ap.add_argument("--only", nargs="*", metavar="NAME", help="run only these scripts (names as above)")
    a = ap.parse_args(argv)

    names = [n for n, _ in SCRIPTS]
    if a.only:
        unknown = sorted(set(a.only) - set(names))
        if unknown:
            raise SystemExit(f"unknown scripts: {unknown}; known: {names}")
    todo = [(n, slow) for n, slow in SCRIPTS
            if (not a.only or n in a.only) and not (a.skip_slow and slow)]
    skipped = [n for n, slow in SCRIPTS if a.skip_slow and slow and (not a.only or n in a.only)]

    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    logs = OUTPUTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    rows = []
    t_all = time.time()
    for name, _ in todo:
        script = ROOT / "analysis" / f"{name}.py"
        t0 = time.time()
        with open(logs / f"{name}.log", "w") as log:
            code = subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        dt = time.time() - t0
        status = "PASS" if code == 0 else f"FAIL (exit {code})"
        rows.append((name, status, dt))
        print(f"{status:<14} {dt:7.1f} s  {name}", flush=True)

    lines = [f"make_all_figures: {len(rows)} scripts run, "
             f"{sum(r[1] == 'PASS' for r in rows)} passed, "
             f"{sum(r[1] != 'PASS' for r in rows)} failed, in {time.time() - t_all:.0f} s",
             f"python {sys.version.split()[0]}; threads OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', 'unset')}",
             ""]
    lines += [f"{status:<14} {dt:7.1f} s  analysis/{name}.py" for name, status, dt in rows]
    lines += [f"{'SKIPPED (slow)':<14} {'':>9}  analysis/{n}.py" for n in skipped]
    lines += ["", "Logs: outputs/logs/<name>.log"]
    report = OUTPUTS / "make_all_figures_report.txt"
    report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:2]))
    print(f"Report: {report.relative_to(ROOT)}")
    return 0 if all(r[1] == "PASS" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
