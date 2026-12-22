"""The settings of a run, in the paper's words.

Supplementary Tables "Settings shared by all dimensions" and "What differs between
dimensions" (S9). ``RunConfig`` holds every setting that changes what a run computes; its
defaults are the paper's shared settings, and the two settings that change with dimension
(spring scale and mass scale) and the memory padding are filled in from ``BY_DIMENSION``
when left at ``None``.

The training runs recorded their settings under the names of the original command line
(``data/champions/*/settings.json``, ``configs/recorded/*.json``; in them the selection mode is
recorded as ``age_fitness_pareto``). ``RECORDED_FLAGS`` is the
one table that maps those names to the names used here; ``from_recorded`` reads a recorded
configuration through it, and ``lihd.replay`` uses the same table. Every recorded name is
listed with what became of it:

  setting   a ``RunConfig`` field (with a conversion where noted)
  fixed     the package implements only the value the paper's runs used; a different
            recorded value is refused
  inert     had no effect on the paper's runs (options of removed code paths)
  placement where and how fast the work ran (devices, worker counts, caches); see
            ``Placement``
  archive   what a run writes to disk; always on in this package
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

# Settings that change with dimension (Supplementary Table "What differs between
# dimensions"), and the padding granularities of the paper's runs (memory only, except that
# padding changes the order of a few floating-point sums).
BY_DIMENSION = {
    2: {"spring_scale": 20.0, "mass_scale": 0.095, "padding_nodes": 32, "padding_muscles": 128},
    3: {"spring_scale": 10.0, "mass_scale": 0.37, "padding_nodes": 64, "padding_muscles": 1536},
    4: {"spring_scale": 5.0, "mass_scale": 1.0, "padding_nodes": 64, "padding_muscles": 1536},
    5: {"spring_scale": 2.5, "mass_scale": 4.5, "padding_nodes": 64, "padding_muscles": 1536},
}


@dataclass
class RunConfig:
    """Every setting of a run that changes what it computes. Defaults: the paper's runs."""

    dim: int = 3
    seed: int | None = 42

    # Evolution (Methods, Outer loop: evolution; Supplementary S6)
    generations: int = 30             # bred generations after generation 0
    population: int = 36              # newborns of generation 0, and mutants per generation
    newborns_per_generation: int = 12
    survivors: int = 18
    lineage_cap: float = 0.34         # beyond the first front, at most int(0.34 * 18) = 6
    keep_scratch_front: bool = True   # always keep the front of brains trained from scratch
    pick_front0: float = 0.35         # parent drawn from the first front of the survivors
    pick_front1: float = 0.25         # ... from the second front
    pick_uniform: float = 0.40        # ... from all survivors
    inherit_fraction: float = 1.0     # share of children that start from the parent's brain

    # Body (Methods, One cell in every dimension; Supplementary S7-S9)
    min_cells: int = 80               # lower size limit under mutation
    newborn_max_cells: int = 160      # a newborn grows to uniform [min_cells+10, this-10]
    max_cells: int = 320              # a child with more cells keeps its parent's body

    # Material, muscles and world (Supplementary S9-S11)
    spring_scale: float | None = None
    mass_scale: float | None = None
    mu: float = 1200.0
    lam: float = 4800.0
    drag: float = 1.0
    friction: float = 1.5
    ground_stiffness: float = 24000.0
    ground_damping: float = 240.0
    self_contact_radius: float = 0.12
    self_contact_stiffness: float = 400.0
    mass_floor: float = 0.08
    damping_cap: float = 1.5

    # Time
    episode_seconds: float = 10.0
    substeps: int = 12                # physics steps per control step (control at 120 Hz)

    # Brain and learning (Methods, Inner loop: learning; Supplementary S4-S5)
    hidden_sizes: tuple = (512, 512, 512)
    amplitude: float = 0.4
    activation_omega0: float = 0.5
    clock_scale: float = 0.25
    learning_steps: int = 400
    step_length: float = 0.025
    momentum: float = 0.9
    jerk_penalty: float = 16000.0
    command_change_penalty: float = 10000.0
    rolling_penalty: str = "off"      # "off" (main runs) or "subtract" (rolling-penalised)
    rolling_coefficient: float = 6.0
    rolling_dead_zone: float = 0.0
    cautious_steps: int = 25
    cautious_factor: float = 0.1
    cautious_gate: float = 0.5

    # Batching. These change results: a new brain's starting weights depend on its slot in
    # the batch (Supplementary S5), so the batch size and the number of devices matter.
    bodies_per_batch: int = 48        # 0 = the whole generation in one batch
    balanced_batches: bool = True     # split a generation into near-equal batches
    padding_nodes: int | None = None
    padding_muscles: int | None = None
    padding_elements: int = 256
    padding_msd: int = 4
    padding_contact_samples: int = 256   # sizes the self-contact hash: part of the physics

    # Archive
    archive_top_lineages: int = 5

    def __post_init__(self):
        self.hidden_sizes = tuple(int(v) for v in self.hidden_sizes)
        d = BY_DIMENSION.get(int(self.dim), BY_DIMENSION[5])
        for key in ("spring_scale", "mass_scale", "padding_nodes", "padding_muscles"):
            if getattr(self, key) is None:
                if int(self.dim) not in BY_DIMENSION and key in ("spring_scale", "mass_scale"):
                    raise ValueError(f"{key} must be given for dim {self.dim}")
                setattr(self, key, d[key])
        self.validate()

    def validate(self):
        mix = (self.pick_front0, self.pick_front1, self.pick_uniform)
        if any(p < 0.0 or p > 1.0 for p in mix) or abs(sum(mix) - 1.0) > 1e-9:
            raise ValueError(f"parent-pick probabilities must lie in [0, 1] and sum to 1: {mix}")
        if not 0.0 <= self.lineage_cap <= 1.0:
            raise ValueError(f"lineage_cap must lie in [0, 1]: {self.lineage_cap}")
        if self.rolling_penalty not in ("off", "subtract"):
            raise ValueError(f"rolling_penalty must be 'off' or 'subtract': {self.rolling_penalty}")
        if self.rolling_penalty == "subtract" and self.rolling_coefficient <= 0:
            raise ValueError("the rolling penalty needs rolling_coefficient > 0")
        if self.padding_contact_samples != 256:
            raise ValueError("padding_contact_samples sizes the self-contact search; the "
                             "paper's runs used 256")
        if self.cautious_steps > 0 and self.inherit_fraction <= 0:
            raise ValueError("cautious first steps need inherited brains (inherit_fraction > 0)")
        if self.momentum <= 0:
            raise ValueError("momentum must be > 0")

    @property
    def padding(self) -> dict:
        """Padding granularities as the simulator takes them."""
        return {"node": self.padding_nodes, "spring": self.padding_muscles,
                "simplex": self.padding_elements, "msd": self.padding_msd,
                "sp": self.padding_contact_samples}

    @property
    def failure_fitness(self) -> float:
        """Fitness of a body that could not be simulated: 0, or -1e9 when the rolling
        penalty can make real fitness negative (so a failure can never rank first)."""
        return -1.0e9 if self.rolling_penalty == "subtract" else 0.0

    def simulator_kwargs(self) -> dict:
        """Keyword arguments of ``lihd.simulator.Simulator`` (besides genomes and dim)."""
        return dict(
            spring_scale=float(self.spring_scale), mass_scale=float(self.mass_scale),
            episode_seconds=float(self.episode_seconds), substeps=int(self.substeps),
            hidden_sizes=list(self.hidden_sizes), amplitude=float(self.amplitude),
            activation_omega0=float(self.activation_omega0),
            clock_scale=float(self.clock_scale), mu=float(self.mu), lam=float(self.lam),
            drag=float(self.drag), friction=float(self.friction),
            ground_stiffness=float(self.ground_stiffness),
            ground_damping=float(self.ground_damping),
            self_contact_radius=float(self.self_contact_radius),
            self_contact_stiffness=float(self.self_contact_stiffness),
            mass_floor=float(self.mass_floor), damping_cap=float(self.damping_cap),
            command_change_penalty=float(self.command_change_penalty),
            jerk_penalty=float(self.jerk_penalty),
            rolling_penalty=self.rolling_penalty,
            rolling_coefficient=float(self.rolling_coefficient),
            rolling_dead_zone=float(self.rolling_dead_zone),
            padding=self.padding, count_stick=True)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    def replace(self, **changes) -> "RunConfig":
        d = self.to_dict()
        unknown = set(changes) - set(d)
        if unknown:
            raise KeyError(f"unknown settings: {sorted(unknown)}")
        d.update(changes)
        return RunConfig(**d)


@dataclass
class Placement:
    """Where and how the work runs. None of these change results, except the number of
    devices, which (like ``bodies_per_batch``) changes the batches and therefore the
    starting weights of new brains."""

    device: str = "cpu"               # "cpu" or "gpu"
    gpus: list = field(default_factory=list)   # GPU ids; two or more split each generation
    threads: int | None = None        # CPU threads of Taichi (None: Taichi's default)
    mesh_workers: int = 0             # processes that mesh bodies (0: in the main process)
    mutation_workers: int = 0         # processes that mutate children and grow newborns
    compile_threads: int = -1         # Taichi compile threads (-1: 4 to 16 by core count)
    taichi_cache: str | None = None   # Taichi's offline kernel cache folder


# --------------------------------------------------------------------------------------
# The recorded command-line flags of the paper's runs and what became of each.
# kind "setting": (kind, new key[, conversion]); the others: (kind, required value or None).
# Conversions are applied in ``from_recorded``.

_FIXED = "fixed"
_INERT = "inert"
_PLACE = "placement"
_ARCH = "archive"

RECORDED_FLAGS = {
    # evolution
    "dim": ("setting", "dim"),
    "seed": ("setting", "seed"),
    "generations": ("setting", "generations"),
    "pop": ("setting", "population"),
    "newborns": ("setting", "newborns_per_generation"),
    "survivors": ("setting", "survivors"),
    "lineage_cap": ("setting", "lineage_cap"),
    "cold_front_guarantee": ("setting", "keep_scratch_front", "bool"),
    "pick_front0": ("setting", "pick_front0"),
    "pick_front1": ("setting", "pick_front1"),
    "pick_uniform": ("setting", "pick_uniform"),
    "warm_frac": ("setting", "inherit_fraction"),
    "select_mode": (_FIXED, "age_fitness_pareto"),   # see configs/README.md
    "crossover_prob": (_FIXED, 0.0),
    "extra_mutation": (_FIXED, 0.0),
    "cell_cost": (_FIXED, 0.0),
    "newborn_only": (_FIXED, False),
    "init_from_mode": (_INERT, None),       # only read with --init-from, which was not used
    # body
    "min_cells": ("setting", "min_cells"),
    "max_cells": ("setting", "newborn_max_cells"),
    "evo_max_cells": ("setting", "max_cells"),
    "init_shape": (_FIXED, "accrete_bornclean"),
    "mutate_scheme": (_FIXED, "localized"),
    "canonical_basis": (_FIXED, True),
    "macro_grow": (_FIXED, 0.0),
    "macro_prune": (_FIXED, 0.0),
    "mutate_boundary": (_FIXED, False),
    "simple_mutate": (_FIXED, False),
    "symmetric": (_FIXED, False),
    "actuate_diagonals": (_FIXED, False),
    "seed_cells": (_INERT, None),           # newborn size comes from min/max cells
    "add_bias": (_INERT, None),             # other mutation schemes only
    "simple_ops": (_INERT, None),           # other mutation schemes only
    # material, muscles, world
    "spring_scale": ("setting", "spring_scale"),
    "mass_scale": ("setting", "mass_scale"),
    "mu": ("setting", "mu"),
    "lam": ("setting", "lam"),
    "mass_damping": ("setting", "drag"),
    "friction": ("setting", "friction"),
    "ground_k": ("setting", "ground_stiffness"),
    "ground_c": ("setting", "ground_damping"),
    "collide_r": ("setting", "self_contact_radius"),
    "collide_k": ("setting", "self_contact_stiffness"),
    "mass_floor": ("setting", "mass_floor"),
    "damp_clamp": ("setting", "damping_cap"),   # never on the command line: fixed at 1.5
    "self_collision": (_FIXED, True),
    "coll_grid": (_FIXED, True),
    "megakernel": (_FIXED, True),
    "collide_k_scale": (_FIXED, 1.0),
    "collide_k_auto": (_FIXED, False),
    "coll_kappa": (_FIXED, None),
    "edge_collision": (_FIXED, False),
    "inv_barrier": (_FIXED, False),
    "inv_kbar": (_FIXED, 0.0),
    "inv_j0": (_INERT, None),               # inversion barrier is off (inv_kbar 0)
    "edge_r": (_INERT, None),               # edge collision is off
    "comp_coef": (_FIXED, 0.0),
    "comp_base": (_FIXED, None),
    "comp_mode": (_INERT, None),            # strain penalty is off (comp_coef 0)
    "comp_dimpow": (_INERT, None),
    "height_coef": (_FIXED, 0.0),
    # time
    "diff_episode": ("setting", "episode_seconds"),
    "diff_substeps": ("setting", "substeps"),
    "substeps": (_INERT, None),             # substeps of a removed control mode
    # brain and learning
    "hidden_sizes": ("setting", "hidden_sizes", "int_list"),
    "diff_amplitude": ("setting", "amplitude"),
    "act_omega0": ("setting", "activation_omega0"),
    "omega_scale": ("setting", "clock_scale"),
    "diff_iters": ("setting", "learning_steps"),
    "diff_lr": ("setting", "step_length"),
    "momentum": ("setting", "momentum"),
    "node_jerk_coef": ("setting", "jerk_penalty"),
    "jerk_base": ("setting", "command_change_penalty", "jerk_base"),
    "jerk_coef": (_INERT, None),            # replaced by jerk_base * dim ** jerk_dimpow
    "jerk_dimpow": (_FIXED, 0.0),
    "tumble_mode": ("setting", "rolling_penalty"),
    "tumble_coef": ("setting", "rolling_coefficient"),
    "tumble_theta0": ("setting", "rolling_dead_zone"),
    "tumble_planes": (_FIXED, "watched"),
    "tumble_gate_negdisp": (_FIXED, "plain"),
    "polish_iters": ("setting", "cautious_steps"),
    "polish_factor": ("setting", "cautious_factor"),
    "polish_gate": ("setting", "cautious_gate"),
    "control": (_FIXED, "diff"),
    "diff_backend": (_FIXED, "taichi"),
    "act_fn": (_FIXED, "sin"),
    "siren_init": (_FIXED, True),
    "node_jerk_form": (_FIXED, "n1"),
    "node_bounce_coef": (_FIXED, 0.0),
    "act_lowpass": (_FIXED, 0.0),
    "grad_clip": (_FIXED, 0.0),
    "slow_clock_mult": (_FIXED, 0.0),
    "telem_env": (_FIXED, True),
    "obsnorm_env": (_FIXED, True),
    "det_eval": (_FIXED, False),
    "node_jerk_eps": (_INERT, None),        # used by another jerk form only
    "diff_hidden": (_INERT, None),          # hidden_sizes wins
    "diff_mesh": (_INERT, None),            # only selects a 3D lattice variant not used
    "diff_compile": (_INERT, None),         # removed back end
    "clock_freqs": (_INERT, None),          # removed control mode
    "hidden": (_INERT, None),
    "lr": (_INERT, None),
    "envs": (_INERT, None),
    "minibatch": (_INERT, None),
    "sim_steps": (_INERT, None),
    "inner_updates": (_INERT, None),
    "min_inner": (_INERT, None),
    "plateau_tol": (_INERT, None),
    "rollout_steps": (_INERT, None),
    "action_repeat": (_INERT, None),
    "act_scale": (_INERT, None),
    "act_beta": (_INERT, None),
    "log_std_init": (_INERT, None),
    "smoke": (_FIXED, False),
    # batching and padding
    "diff_max_batch": ("setting", "bodies_per_batch"),
    "balanced_chunks": ("setting", "balanced_batches", "bool"),
    "pad_node_bucket": ("setting", "padding_nodes"),
    "pad_spring_bucket": ("setting", "padding_muscles"),
    "pad_simplex_bucket": ("setting", "padding_elements"),
    "pad_msd_bucket": ("setting", "padding_msd"),
    "pad_sp_bucket": ("setting", "padding_contact_samples"),
    "pack_cell_budget": (_FIXED, 0),
    "shard_balance": (_FIXED, "index"),
    "shard_mib_per_slot": (_INERT, None),   # size-balanced sharding was off
    "shard_vram_budget_mib": (_INERT, None),
    "prewarm_chunks": (_FIXED, False),      # compile pre-warming was off
    "prewarm_parallel": (_INERT, None),
    "prewarm_workers": (_INERT, None),
    "prewarm_timeout": (_INERT, None),
    "prewarm_episode": (_INERT, None),
    "prewarm_every_gen": (_INERT, None),
    "prewarm_growth": (_INERT, None),
    "prewarm_lookahead": (_INERT, None),
    "prewarm_all_shards": (_INERT, None),
    # placement
    "diff_gpus": (_PLACE, None),
    "workers": (_INERT, None),              # GPU workers of a removed control mode
    "workers_per_gpu": (_INERT, None),
    "founder_workers": (_PLACE, None),
    "mutate_workers": (_PLACE, None),
    "mesh_workers": (_PLACE, None),
    "compile_threads": (_PLACE, None),
    "ticache_pin": (_PLACE, None),
    "ticache_root": (_PLACE, None),
    "fric_count": (_ARCH, None),            # stuck-contact fraction; always measured here
    # archive
    "archive": (_ARCH, None),
    "archive_prepolish": (_ARCH, None),
    "archive_survivor_blobs": (_FIXED, False),
    "lineage_best_top_k": ("setting", "archive_top_lineages"),
    "telemetry": (_FIXED, "all"),
    "resumable": (_ARCH, None),
    "save_interval": (_ARCH, None),
    "resume": (_ARCH, None),
    "output": (_ARCH, None),
    "stop_file": (_ARCH, None),
    "resume_allow_fresh_controller": (_ARCH, None),
    "resume_allow_arch_change": (_ARCH, None),
    "init_from": (_FIXED, None),
    "placement": (_PLACE, None),            # added when the records were published
}

# Settings that were never command-line flags: hard-coded in the trainer.
NOT_RECORDED = {"damping_cap": 1.5}


def _convert(kind: str, value, recorded: dict):
    if kind == "bool":
        return bool(value)
    if kind == "int_list":
        if isinstance(value, str):
            return tuple(int(v) for v in value.split(",") if v.strip())
        return tuple(int(v) for v in value)
    if kind == "jerk_base":
        # the trainer used jerk_base * dim ** jerk_dimpow when jerk_base was set, else
        # the plain jerk_coef
        if value:
            return float(value) * float(recorded["dim"]) ** float(recorded.get("jerk_dimpow", 0.0))
        return float(recorded.get("jerk_coef", 0.0))
    raise KeyError(kind)


def from_recorded(recorded: dict, strict: bool = True) -> RunConfig:
    """``RunConfig`` from a recorded configuration (original flag names), e.g. a champion's
    ``settings.json`` or the ``config`` of ``configs/recorded/*.json``.

    With ``strict``, a recorded value that this package does not implement (kind "fixed")
    and an unknown name raise ``ValueError``."""
    rec = recorded.get("config", recorded) if isinstance(recorded, dict) else recorded
    rec = dict(rec)
    rec.setdefault("dim", 3)
    kwargs = {}
    problems = []
    for key, value in rec.items():
        entry = RECORDED_FLAGS.get(key)
        if entry is None:
            if strict:
                problems.append(f"unknown recorded setting {key!r}")
            continue
        kind = entry[0]
        if kind == "setting":
            new = entry[1]
            if len(entry) > 2:
                value = _convert(entry[2], value, rec)
            if value is not None:
                kwargs[new] = value
        elif kind == _FIXED and strict:
            want = entry[1]
            if not _same(value, want):
                problems.append(f"{key}={value!r} is not implemented (the paper's runs used "
                                f"{want!r})")
    if problems:
        raise ValueError("; ".join(problems))
    if "jerk_base" not in rec and "jerk_coef" in rec:
        kwargs["command_change_penalty"] = float(rec["jerk_coef"])
    for key in ("dim", "generations", "population", "newborns_per_generation", "survivors",
                "min_cells", "newborn_max_cells", "max_cells", "substeps", "learning_steps",
                "cautious_steps", "bodies_per_batch", "padding_nodes", "padding_muscles",
                "padding_elements", "padding_msd", "padding_contact_samples",
                "archive_top_lineages"):
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = int(kwargs[key])
    return RunConfig(**kwargs)


def _same(a, b) -> bool:
    if isinstance(b, bool) or isinstance(a, bool):
        return bool(a) == bool(b) if a is not None else b is None
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        return float(a) == float(b)
    return a == b


# The settings a replay of a stored champion takes from its recorded configuration.
PHYSICS_SETTINGS = ("mu", "lam", "mass_scale", "spring_scale", "friction", "ground_stiffness",
                    "ground_damping", "self_contact_radius", "self_contact_stiffness",
                    "mass_floor", "drag", "episode_seconds", "substeps", "damping_cap")


def recorded_names(new_names) -> dict:
    """{recorded name: new name} for the given ``RunConfig`` fields (direct renames only)."""
    want = set(new_names)
    return {old: e[1] for old, e in RECORDED_FLAGS.items()
            if e[0] == "setting" and len(e) == 2 and e[1] in want}


def fixed_values(names=None) -> dict:
    """{recorded name: the only value this package implements} for kind "fixed"."""
    return {old: e[1] for old, e in RECORDED_FLAGS.items()
            if e[0] == _FIXED and (names is None or old in names)}


def _load_raw(path: Path) -> dict:
    data = json.loads(path.read_text())
    settings = {}
    base = data.get("base")
    if base:
        settings.update(_load_raw(path.parent / base))
    settings.update(data.get("settings", {k: v for k, v in data.items()
                                          if k not in ("base", "description")}))
    return settings


def load(path) -> RunConfig:
    """Read a config file: ``{"settings": {...}}`` or a flat dict of ``RunConfig`` fields,
    optionally with ``"base": "<file>"`` (a path relative to this file) whose settings are
    read first and overridden by this file's."""
    return RunConfig(**_load_raw(Path(path)))


def parse_recorded_argv(argv) -> dict:
    """A recorded command line (list of strings, without the program name) as a recorded
    configuration dict: ``--flag v`` -> {"flag": v}, ``--flag`` -> True, ``--no-flag`` ->
    False, several values -> a list. Values are read as JSON where possible."""
    out: dict = {}
    key = None
    for tok in argv:
        if tok.startswith("--") and not _is_number(tok):
            name = tok[2:].replace("-", "_")
            if name.startswith("no_") and name[3:] in RECORDED_FLAGS:
                out[name[3:]] = False
                key = None
                continue
            key = name
            out[key] = True
        elif key is not None:
            val = _json_or_str(tok)
            cur = out[key]
            if cur is True:
                out[key] = val
            else:
                out[key] = cur + [val] if isinstance(cur, list) else [cur, val]
    return out


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _json_or_str(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s
