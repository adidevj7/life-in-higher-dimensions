"""Supplementary Tables "What differs between dimensions" and "Settings shared by all dimensions" (Supplementary S9).

Checks every row of the two settings tables against what the runs actually used: the 32
recorded configurations in configs/recorded/ and the constants of the code in lihd/ (body model, simulator,
brain, learning). For each row it prints the paper's value, the value found, where it was found
(configuration key or module constant) and OK or MISMATCH, and writes the two tables as LaTeX
bodies and one CSV of all checks. It stops with an error if any row disagrees.

A value set by a configuration key must be the same in every run the row covers (all 32 runs,
or every run of one dimension). The rows of the outer loop (population, survivors, lineage
share, generations, selection) are checked against the recorded configuration keys only; the
defaults of lihd.evolution.config are not compared here. Two rows are qualitative and are checked by
running the code: "one solid piece, no cavities or tunnels" (a body with a tunnel is made a
solid ball when it is built) and "age-fitness Pareto" (one selection setting in all runs).

The paper's values are typed below as the expected values.

Inputs: configs/recorded/*.json; lihd (no simulation is run; the simulator modules are imported
for their constants and their self-contact sampling routine).
Outputs: outputs/table_settings_dims.tex, outputs/table_settings_shared.tex (table bodies),
outputs/table_settings.csv (every check), outputs/table_settings_values.json.
Run: python analysis/table_settings.py   (about 10 s on a CPU; imports Taichi, runs no kernel)
"""
import csv
import inspect
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import paths  # noqa: E402
from lihd.body import lattice as L  # noqa: E402
from lihd.body import mesh as M  # noqa: E402
from lihd.body import mutation as MU  # noqa: E402
from lihd.body import newborn as NB  # noqa: E402
from lihd.body import repair as RP  # noqa: E402
from lihd.learning import brain as BR  # noqa: E402
from lihd.learning import train as TR  # noqa: E402
from lihd.simulator import contact_self as CS  # noqa: E402
from lihd.simulator import integrate as IG  # noqa: E402
from lihd.simulator import simulator as SM  # noqa: E402

NAME = "table_settings"
RECORDED = paths.REPO / "configs" / "recorded"
DIMS = paths.DIMENSIONS

# Keys that may differ between runs without being a setting of the model or the method:
# the seed, the GPU placement (number of GPUs, bodies per batch) and the memory padding.
PLACEMENT_KEYS = {"seed", "diff_gpus", "diff_max_batch", "placement", "pad_node_bucket", "pad_spring_bucket"}


# ---------------------------------------------------------------- recorded configurations
def load_runs():
    runs = {}
    for f in sorted(RECORDED.glob("*D_seed*.json")):
        campaign, dim, seed = re.match(r"(main|rolling_penalised)_(\d)D_seed(\d+)\.json", f.name).groups()
        runs[(campaign, int(dim), int(seed))] = json.loads(f.read_text())["config"]
    return runs


RUNS = load_runs()


def same(key, dim=None, campaign=None):
    """The value of a configuration key, which must be the same in every selected run."""
    vals = {json.dumps(c.get(key), sort_keys=True) for (cp, d, _), c in RUNS.items()
            if (dim is None or d == dim) and (campaign is None or cp == campaign)}
    if len(vals) != 1:
        raise ValueError(f"key {key} differs between runs: {sorted(vals)}")
    return json.loads(vals.pop())


def where_cfg(*keys, dim=None):
    scope = "all 32 runs" if dim is None else f"all {dim}D runs"
    return "config " + ", ".join(keys) + f" ({scope})"


def source_number(module_or_obj, pattern):
    """A number written in the code: the first group of `pattern` in the object's source."""
    m = re.search(pattern, inspect.getsource(module_or_obj))
    if not m:
        raise ValueError(f"pattern {pattern!r} not found in {module_or_obj}")
    return float(m.group(1))


SIM_DEFAULTS = {k: v.default for k, v in inspect.signature(SM.Simulator.__init__).parameters.items()
                if v.default is not inspect.Parameter.empty}
TRAIN_DEFAULTS = {k: v.default for k, v in inspect.signature(TR.Training.train).parameters.items()
                  if v.default is not inspect.Parameter.empty}


# ---------------------------------------------------------------- code-derived values
class _ContactStub:
    """Just enough of a Simulator to run its self-contact sampling on one facet."""
    def __init__(self, D, substeps):
        self.D, self.substeps = D, substeps
        self._padg = dict(SM.DEFAULT_PADDING)
        self.contact_band = 2.0 * float(same("collide_r"))


def contact_sampling(D):
    """(samples on one boundary facet, steps between pair-list rebuilds) from the simulator's own routine."""
    stub = _ContactStub(D, int(same("diff_substeps", dim=D)))
    saved = CS.body_arrays, CS.boundary_facets
    CS.body_arrays = lambda body: {"tn": None}
    CS.boundary_facets = lambda tn, d: [tuple(range(d))]          # one facet of D nodes
    try:
        CS.SelfContact._prepare_contact_samples(stub, [None])
    finally:
        CS.body_arrays, CS.boundary_facets = saved
    return len(stub._samples[0]), int(stub.contact_rebuild_every)


def newborn_range():
    """Smallest and largest newborn target, from newborn_target with the recorded cell limits."""
    class Capture:
        def integers(self, lo, hi):
            self.lo, self.hi = lo, hi - 1                          # numpy's upper bound is exclusive
            return lo
    cap = Capture()
    NB.newborn_target(cap, int(same("min_cells")), int(same("max_cells")))
    return cap.lo, cap.hi


def torus_is_repaired():
    """A solid torus (b1 = 1) built for simulation becomes a solid ball with no pinch."""
    cs = L.enumerate_cells(3, 6)
    C = [L.cell_centroid(3, c) for c in cs]
    torus = [c for c, x in zip(cs, C) if math.hypot(math.hypot(x[0], x[1]) - 2.0, x[2]) < 0.8]
    before = RP.betti_numbers(3, torus)
    built = M.simulated_cells({"dim": 3, "cells": torus})
    return before[1] == 1 and RP.is_solid_ball(3, built) and RP.pinch_free(3, built)


def clock_hz():
    """Internal clock frequency: 0.08 pi x clock scale radians per control step, at the control rate."""
    per_step = source_number(SM.Simulator.__init__, r"clock_omega = ([0-9.]+) \* math\.pi")
    rate = source_number(SM.Simulator.__init__, r"episode_seconds \* (\d+)")
    scale = float(same("omega_scale"))
    return per_step * math.pi * scale * rate / (2 * math.pi), per_step, scale, rate


def runs_differ_only_in(allowed, pairs):
    """Keys that differ between two runs of each pair, beyond `allowed`."""
    extra = set()
    for a, b in pairs:
        ca, cb = RUNS[a], RUNS[b]
        extra |= {k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k)} - allowed
    return sorted(extra)


def fmt(x):
    if isinstance(x, float) and x.is_integer():
        return f"{int(x):,}"
    return f"{x:,}" if isinstance(x, int) else str(x)


# ---------------------------------------------------------------- the rows
CHECKS = []


def row(table, setting, paper, found, where, ok=None):
    ok = (str(paper) == str(found)) if ok is None else ok
    CHECKS.append(dict(table=table, setting=setting, paper=str(paper), found=str(found), where=where,
                       status="OK" if ok else "MISMATCH"))


def dims_table():
    """Supplementary Table "What differs between dimensions"."""
    T = "What differs between dimensions"
    paper = {"Spring scale": [20, 10, 5, 2.5], "Mass scale": [0.095, 0.37, 1.0, 4.5],
             "Self-contact samples per facet": [7, 10, 15, 15],
             "Self-contact pairs rebuilt every (steps)": [1, 12, 12, 12]}
    for i, d in enumerate(DIMS):
        row(T, f"Spring scale, {d}D", float(paper["Spring scale"][i]), float(same("spring_scale", dim=d)),
            where_cfg("spring_scale", dim=d))
        row(T, f"Mass scale, {d}D", float(paper["Mass scale"][i]), float(same("mass_scale", dim=d)),
            where_cfg("mass_scale", dim=d))
        n, every = contact_sampling(d)
        where = (f"lihd.simulator.contact_self.SelfContact._prepare_contact_samples (D={d}, "
                 f"substeps={same('diff_substeps', dim=d)} from config diff_substeps)")
        row(T, f"Self-contact samples per facet, {d}D", paper["Self-contact samples per facet"][i], n, where)
        row(T, f"Self-contact pairs rebuilt every (steps), {d}D", paper["Self-contact pairs rebuilt every (steps)"][i],
            every, where)
    # caption: "Every other setting is the same in all runs"
    differing = sorted({k for k in set().union(*[set(c) for c in RUNS.values()])
                        if len({json.dumps(c.get(k), sort_keys=True) for c in RUNS.values()}) > 1})
    model = sorted(set(differing) - PLACEMENT_KEYS - {"dim", "spring_scale", "mass_scale", "tumble_mode"})
    row(T, "Keys that differ between the 32 runs beyond dimension, spring and mass scale, rolling penalty, "
           "seed, GPU placement and memory padding", "none", ", ".join(model) or "none",
        "configs/recorded (all keys); differing: " + ", ".join(differing))
    return paper


def shared_table():
    """Supplementary Table "Settings shared by all dimensions"."""
    T = "Settings shared by all dimensions"
    out = []

    def add(group, setting, paper, found, where, ok=None):
        row(T, setting, paper, found, where, ok)
        out.append((group, setting, paper))

    # Body
    add("Body", "Cell edge (rest length of every muscle)", "0.48 m", f"{M.CELL_EDGE} m", "lihd.body.mesh.CELL_EDGE")
    add("Body", "Density of the material, before the mass scale", "18", fmt(M.DENSITY), "lihd.body.mesh.DENSITY")
    lo, hi = newborn_range()
    same("init_shape")                        # one newborn shape rule in all runs (raises otherwise)
    add("Body", "Size of a new random body", "90-150 cells", f"{lo}-{hi} cells",
        "lihd.body.newborn.newborn_target with config min_cells, max_cells (one init_shape in all runs: growth from a core)")
    mn, mx = int(same("min_cells")), int(same("evo_max_cells"))
    add("Body", "Size limits under mutation", "80-320 cells", f"{mn}-{mx} cells",
        f"config min_cells, evo_max_cells; lihd.body.mutation.MIN_CELLS, MAX_CELLS = {MU.MIN_CELLS}, {MU.MAX_CELLS}",
        ok=(mn, mx) == (80, 320) == (MU.MIN_CELLS, MU.MAX_CELLS))
    solid = torus_is_repaired()
    add("Body", "Body shape", "one solid piece, no cavities or tunnels",
        "one solid piece, no cavities or tunnels" if solid else "a tunnel survives the build",
        "lihd.body.mesh.simulated_cells (fill_until_solid_ball) on a solid torus; lihd.body.repair.is_solid_ball")
    # Material, muscles and world
    add("Material, muscles and world", "Elastic material (stable neo-Hookean), Lame mu, lambda", "1,200, 4,800",
        f"{fmt(same('mu'))}, {fmt(same('lam'))}", where_cfg("mu", "lam"))
    add("Material, muscles and world", "Muscle stiffness k, damping c (times spring scale)", "48, 2.6",
        f"{fmt(M.MUSCLE_STIFFNESS)}, {M.MUSCLE_DAMPING}", "lihd.body.mesh.MUSCLE_STIFFNESS, MUSCLE_DAMPING")
    add("Material, muscles and world", "Muscle command range", "+-40% of rest length",
        f"+-{round(100 * float(same('diff_amplitude')))}% of rest length", where_cfg("diff_amplitude"))
    g = source_number(IG, r"- ([0-9.]+)\*m\b")
    add("Material, muscles and world", "Gravity (on the last axis)", "9.8 m s^-2", f"{g} m s^-2",
        "lihd.simulator.integrate (kernel source, force on the last axis)")
    add("Material, muscles and world", "Ground stiffness, damping (per unit mass)", "24,000, 240",
        f"{fmt(same('ground_k'))}, {fmt(same('ground_c'))}", where_cfg("ground_k", "ground_c"))
    add("Material, muscles and world", "Friction coefficient (static, per horizontal axis)", "1.5",
        str(same("friction")), where_cfg("friction"))
    add("Material, muscles and world", "Drag (per unit mass)", "1", fmt(same("mass_damping")), where_cfg("mass_damping"))
    add("Material, muscles and world", "Self-contact radius, stiffness", "0.12, 400",
        f"{same('collide_r')}, {fmt(same('collide_k'))}", where_cfg("collide_r", "collide_k"))
    cap = SIM_DEFAULTS["damping_cap"]
    add("Material, muscles and world", "Damping cap; minimum node mass", "gamma dt <= 1.5; 8% of mean",
        f"gamma dt <= {cap}; {round(100 * float(same('mass_floor')))}% of mean",
        "lihd.simulator.Simulator(damping_cap) default (not a recorded key: set inside the trainer); "
        + where_cfg("mass_floor"))
    # Time
    rate = source_number(SM.Simulator.__init__, r"episode_seconds \* (\d+)")
    sub = int(same("diff_substeps"))
    add("Time", "Episode; control rate; physics rate", "10 s; 120 Hz; 1,440 Hz",
        f"{fmt(same('diff_episode'))} s; {fmt(rate)} Hz; {fmt(rate * sub)} Hz",
        "config diff_episode, diff_substeps; control rate from lihd.simulator.Simulator (episode_seconds * 120)")
    # Brain and learning
    hs = [int(x) for x in str(same("hidden_sizes")).split(",")]
    act = same("act_fn")
    add("Brain and learning", "Network hidden layers", "3 x 512, sine units",
        f"{len(hs)} x {hs[0]}, {'sine' if act == 'sin' else act} units", where_cfg("hidden_sizes", "act_fn"),
        ok=hs == [512, 512, 512] and act == "sin")
    hz, per_step, scale, crate = clock_hz()
    add("Brain and learning", "Internal clock", "10 sine signals, 1.2 Hz", f"{BR.N_CLOCK} sine signals, {hz:.3g} Hz",
        f"lihd.learning.brain.N_CLOCK; frequency {per_step} pi x config omega_scale {scale} rad per control step "
        f"x {fmt(crate)} Hz (lihd.simulator.Simulator)")
    add("Brain and learning", "Inputs normalised per body", "yes", "yes" if same("obsnorm_env") is True else "no",
        where_cfg("obsnorm_env"))
    add("Brain and learning", "Learning steps per organism", "400", str(same("diff_iters")), where_cfg("diff_iters"))
    add("Brain and learning", "Step length; momentum", "0.025; 0.9", f"{same('diff_lr')}; {same('momentum')}",
        where_cfg("diff_lr", "momentum"))
    jb, jp = float(same("jerk_base")), float(same("jerk_dimpow"))
    per_dim = {d: jb * d ** jp for d in DIMS}
    add("Brain and learning", "Penalty on jerky motion; on fast command changes", "16,000; 10,000",
        f"{fmt(same('node_jerk_coef'))}; {fmt(jb) if len(set(per_dim.values())) == 1 else per_dim}",
        "config node_jerk_coef (form " + str(same("node_jerk_form")) + "); jerk_base x dim^jerk_dimpow with jerk_dimpow "
        + fmt(jp))
    main_mode, pen_mode = same("tumble_mode", campaign="main"), same("tumble_mode", campaign="rolling_penalised")
    coef, theta0 = same("tumble_coef"), same("tumble_theta0")
    verb = {"subtract": "subtracted from distance"}.get(pen_mode, f"applied as {pen_mode!r}")
    found = (f"{main_mode}; {fmt(coef)} Theta^2 {verb} in the rolling-penalised runs"
             + ("" if theta0 == 0 else f" (dead zone {theta0})"))
    add("Brain and learning", "Penalty on rolling",
        "off; 6 Theta^2 subtracted from distance in the rolling-penalised runs", found,
        "config tumble_mode (main / rolling-penalised), tumble_coef, tumble_theta0")
    # Evolution
    add("Evolution", "Start newborns; per generation: mutants, new newborns", "36; 36 and 12",
        f"{same('pop')}; {same('pop')} and {same('newborns')}",
        "config pop (newborns of generation 0 and children per generation), newborns")
    add("Evolution", "Survivors per generation; generations", "18; 30",
        f"{same('survivors')}; {same('generations')}", where_cfg("survivors", "generations"))
    sel = {json.dumps(c.get("select_mode")) for c in RUNS.values()}
    pick = (same("pick_front0"), same("pick_front1"), same("pick_uniform"))
    add("Evolution", "Selection", "age-fitness Pareto",
        "age-fitness Pareto" if len(sel) == 1 else "differs between runs",
        f"config select_mode (one value in all 32 runs; the trainer's name for age-fitness Pareto selection), "
        f"parent picks front 0 / front 1 / uniform = {pick}")
    cap_share = float(same("lineage_cap")); slots = max(1, int(cap_share * int(same("survivors"))))
    add("Evolution", "Largest share of survivors from one lineage", "one third",
        "one third" if slots * 3 == int(same("survivors")) else f"{slots} of {same('survivors')}",
        f"config lineage_cap {cap_share}: int({cap_share} x survivors) = {slots} places")
    n_main = {d: sorted(s for (cp, dd, s) in RUNS if cp == "main" and dd == d) for d in DIMS}
    n_pen = {d: sorted(s for (cp, dd, s) in RUNS if cp == "rolling_penalised" and dd == d) for d in DIMS}
    nm, npn = {len(v) for v in n_main.values()}, {len(v) for v in n_pen.values()}
    add("Evolution", "Seeds per dimension", "5 main; 3 rolling-penalised",
        f"{'/'.join(map(str, sorted(nm)))} main; {'/'.join(map(str, sorted(npn)))} rolling-penalised",
        "configs/recorded file names and config seed")
    # caption: "the rolling-penalised runs differ only in the rolling penalty"
    pairs = [(("main", d, s), ("rolling_penalised", d, s)) for d in DIMS for s in paths.ROLLING_PENALISED_SEEDS]
    extra = runs_differ_only_in(PLACEMENT_KEYS - {"seed"} | {"tumble_mode"}, pairs)
    placement = runs_differ_only_in({"tumble_mode"}, pairs)
    row(T, "Rolling-penalised runs differ from the main runs of the same seed only in the rolling penalty",
        "only the rolling penalty", "only the rolling penalty" if not extra else ", ".join(extra),
        "configs/recorded, 12 pairs; also differing (GPU placement, not a model setting): " + ", ".join(
            k for k in placement if k != "tumble_mode"))
    return out


# ---------------------------------------------------------------- output
def latex(text):
    """The plain-text values above in LaTeX."""
    for a, b in (("%", r"\%"), ("+-", r"$\pm$"), ("gamma dt <=", r"$\gamma\Delta t \le$"),
                 ("Theta^2", r"$\Theta^2$"), ("m s^-2", r"m\,s$^{-2}$"), ("Lame mu, lambda", r"Lam\'e $\mu$, $\lambda$"),
                 ("k, damping c", r"$k$, damping $c$"), (" x 512", r" $\times$ 512"), ("0.48 m", r"0.48\,m"),
                 ("10 s;", r"10\,s;"), ("120 Hz", r"120\,Hz"), ("1,440 Hz", r"1,440\,Hz"), ("1.2 Hz", r"1.2\,Hz"),
                 ("90-150", "90--150"), ("80-320", "80--320"), ("age-fitness", "age--fitness")):
        text = text.replace(a, b)
    return text


def write(shared_rows):
    # rebuild the rows from the values found, so that a change in the code shows in the table
    got = {c["setting"]: c["found"] for c in CHECKS}
    def vals(prefix):
        def one(v):                           # as the paper prints them: 20, 0.095, 1.0, 2.5
            return f"{float(v):g}" if "." in v and float(v) >= 2 else v
        return " & ".join(one(got[f"{prefix}, {d}D"]) for d in DIMS)
    why = ["keeps muscle stiffness per cell level", "keeps muscle force over weight level",
           "search detail; same contact law", "search detail; same contact law"]
    names = [("Spring scale", r"Spring scale $s_d$"), ("Mass scale", "Mass scale"),
             ("Self-contact samples per facet", "Self-contact samples per facet"),
             ("Self-contact pairs rebuilt every (steps)", "Self-contact pairs rebuilt every (steps)")]
    lines = [f"{tex} & {vals(key)} & {w} \\\\" for (key, tex), w in zip(names, why)]
    paths.output_path(f"{NAME}_dims.tex").write_text("\n".join(lines) + "\n")
    out, group = [], None
    for g, setting, _ in shared_rows:
        if g != group:
            out.append(r"\multicolumn{2}{@{}l}{\emph{" + g + r"}}\\")
            group = g
        out.append(r"\hspace{1em}" + latex(setting) + " & " + latex(got[setting]) + r" \\")
    paths.output_path(f"{NAME}_shared.tex").write_text("\n".join(out) + "\n")
    with open(paths.output_path(f"{NAME}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["table", "setting", "paper", "found", "where", "status"])
        w.writeheader(); w.writerows(CHECKS)
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(
        dict(tables=["Supplementary Table What differs between dimensions",
                     "Supplementary Table Settings shared by all dimensions"], checks=CHECKS), indent=1))


def main():
    dims_table()
    shared_rows = shared_table()
    for c in CHECKS:
        print(f"{c['status']:8s} {c['setting']}\n         paper: {c['paper']}\n         found: {c['found']}\n"
              f"         where: {c['where']}")
    write(shared_rows)
    for suffix in ("_dims.tex", "_shared.tex", ".csv", "_values.json"):
        print("wrote", paths.output_path(f"{NAME}{suffix}"))
    bad = [c for c in CHECKS if c["status"] != "OK"]
    print(f"\n{len(CHECKS) - len(bad)} of {len(CHECKS)} rows agree")
    if bad:
        raise SystemExit("MISMATCH between the code or the recorded configurations and the paper's tables:\n  "
                         + "\n  ".join(f"{c['setting']}: paper {c['paper']}, found {c['found']} ({c['where']})" for c in bad))


if __name__ == "__main__":
    main()
