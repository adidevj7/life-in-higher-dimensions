# Where the code implements the paper

Where each part of the paper's Methods and Supplementary Information is implemented. Paths are relative to the
repository root. `Simulator` is the class in `lihd/simulator/simulator.py`, assembled from one mixin per topic. The
words are those of the paper ([conventions](conventions.md)).

## The package in one paragraph

`lihd/body/` turns a genome (a list of lattice cells) into a body: nodes, muscles and elements. `lihd/simulator/`
moves bodies of any dimension and is differentiable. `lihd/learning/` holds the brain and trains it by gradient
descent through the simulator (the inner loop). `lihd/evolution/` mutates and selects bodies over generations (the
outer loop) and writes the run folder. `lihd/replay.py` replays a stored champion. `scripts/train.py` is the command
line of a run (`--dry-run` prints its plan, `--tiny` shrinks it to minutes on a CPU), and `scripts/train_one.py` runs the
inner loop alone on one newborn. The measures of the paper (speed, length, Froude number) are in `data/measures/`, and rolling is measured in `analysis/common/rolling.py`.

## Methods

### A newborn

A newborn's body grows from a compact core of 8 cells to a random target of 90 to 150 cells:
`lihd/body/newborn.py` (`compact_core`, `newborn_target`, `grow_newborn`, `new_genome`), with the random stream of
each organism from `lihd/body/seeds.py` (`seeded_rng`, `derive_seed`). Its brain is drawn by `Brain.init_weights`
in `lihd/learning/brain.py`: three hidden layers of 512 sine units, the internal clock (`N_CLOCK` = 10 signals), the
inputs normalised per body, and one output per muscle that sets its rest length by up to 40 % either way
(`Brain._brain_step_k`, `Brain._command_k`). The newborns of a generation are made in `lihd/evolution/run.py`
(`run`).

### Inner loop: learning

`Training.train` in `lihd/learning/train.py`: each learning step records one 10-s episode
on Taichi's tape, passes the gradient of the distance back through every step, and moves the weights by a normalised
momentum step (`lihd/learning/optimiser.py`, class `Optimiser`). The loss and its two penalties on jerky motion are
in `lihd/learning/penalties.py` (`_loss_k`, `_add_jerk_loss_k`, `_add_command_change_loss_k`). The best of the 400
versions of the brain is kept and scored in one more episode (`ExtraScoring._extra_scoring_episode` in
`lihd/learning/scoring.py`); that score is the fitness. A generation's bodies are trained in batches by
`lihd/evolution/evaluate.py` (`train_generation`, `BatchEvaluator`, `ShardedEvaluator` for several GPUs,
`apply_scored_fitness`).

### Outer loop: evolution

The generation loop is `run` in `lihd/evolution/run.py`: 36 newborns, then each
generation 36 children of the 18 survivors and 12 new newborns, for 30 generations. A child is made by
`lihd/body/mutation.py` (`mutate`, six operators in `OPERATORS` with `OPERATOR_PROBABILITIES`) and inherits its
parent's brain through `lihd/evolution/inheritance.py` (`mesh_keys`, `copy_parent_weights`, `apply_inherited_brains`): a muscle
the child shares with its parent keeps the parent's weights. Age-fitness Pareto selection is
`lihd/evolution/selection.py` (`pareto_fronts`, `select_next_population`, `scratch_front` for the newborns' guarantee,
`cap_slots_for` for the lineage cap, `pick_parent`). The organism record is `lihd/evolution/organism.py`; all
settings are `RunConfig` in `lihd/evolution/config.py`.

### One cell in every dimension

`lihd/body/lattice.py`: the lattice and its basis (`lattice_basis`, `embed`), the
cell types (`canonical_vertices`, `cell_type`, `enumerate_cells`), volumes, facets and facet neighbours
(`cell_facets`, `facet_stencil`, `cell_neighbours`; the neighbour order is the recorded table in
`lihd/body/facet_table.py`, because it fixes which cell a seeded draw picks). That a body is one solid piece with no
cavity, tunnel or pinch is enforced in `lihd/body/repair.py` (`is_connected`, `fill_cavities`, `betti_numbers`,
`fill_until_solid_ball`, `would_close_handle`, `find_pinches`, `repair_pinches`, `repair_or_reject`). The mesh
(nodes, muscles, elements) is `build_mesh` in `lihd/body/mesh.py`.

### Space and the ground

Positions and velocities are Taichi fields with one column per axis (`Simulator._alloc`);
the time step, gravity along the last axis and the ground at height 0.014 m are in `lihd/simulator/integrate.py`
(`Integration._integrate_k`, the fused step `_build_substep_fused`) and, for 5D and above, in the generated kernel of
`lihd/simulator/codegen.py` (`spring_integrate_kernel_source`).

### What changes with dimension, and what does not

The per-dimension values (spring scale 20, 10, 5, 2.5; mass scale
0.095, 0.37, 1.0, 4.5) are the table `BY_DIMENSION` in `lihd/evolution/config.py`; every other default of
`RunConfig` is shared by all dimensions. The spring scale multiplies muscle stiffness and damping in
`Integration._spring_k` and the fused step; the mass scale multiplies node masses in `Simulator._load`. The run files
are in `configs/` ([`configs/README.md`](../configs/README.md) maps every setting to its name in the code).

### Measures

The speed `v` (4 to 10 s), length `L` (at 5 s), relative speed and Froude number of every organism of
the paper were computed after the runs from the recorded centre-of-mass traces and are in `data/measures/`
(loaders in `analysis/common/measures.py`). The extra scoring episode of a run also records a speed, over 4 to 6 s
(`ExtraScoring._episode_measures`).

### *Ralking*

`analysis/common/rolling.py`: the rigid-rotation fit and net turns per coordinate plane
(`rigid_rotation`, `fit_rotations`, `net_turns`), the cruder winding measure (`winding`) and the split of forward speed
into rolling and change of shape (`contact_split`), computed from the dense CPU replays by
`analysis/build/rolling_measures.py`. During learning, turns in the plane of travel and gravity are measured on the
device by `Penalties._turns_k`.

### The simulator

`Simulator` in `lihd/simulator/simulator.py` (construction, loading of bodies, `rollout`,
`render_rollout` for replays). The elastic material is `Material._fem_k` in `lihd/simulator/material.py`; muscles,
drag, ground and friction are in `lihd/simulator/integrate.py`; self-contact in `lihd/simulator/contact_self.py`; the
mesh arrays a simulator loads in `lihd/simulator/body_mesh.py` (`body_arrays`, `boundary_facets`,
`build_bodies`). In 2D to 4D the kernels are written by hand; for 5D and above `lihd/simulator/codegen.py` generates
them (`fem_kernel_source`, `spring_integrate_kernel_source`). Differentiation is Taichi's automatic differentiation;
the trained weights are stored with PyTorch (`lihd/evolution/archive.py`). The physics checks are
`validation/block_drop.py`.

## Supplementary Information

| Section | Where in the code |
|---|---|
| S1 Every champion | data: `data/champions/`; figure: `analysis/supp_fig_every_champion.py`; replays: `lihd/replay.py` |
| S2 Checking the physics | `validation/block_drop.py` (drops, spins, energy account), `validation/replay_champions.py`; figure `analysis/supp_fig_physics_check.py` |
| S3 Seeing higher-dimensional bodies | drawing: `analysis/common/draw_body.py`; figures `analysis/supp_fig_four_and_five_sides.py`, `analysis/supp_fig_dropping_dimensions.py`, `analysis/supp_fig_cross_sections.py` (cuts), `analysis/fig3_slicing.py`; the interactive viewers `viewers/` |
| S4 The brain | `lihd/learning/brain.py` (`Brain`: `init_weights`, `_brain_step_k`, `brain_blob`) |
| S5 Learning and inheritance | `lihd/learning/train.py` (`Training.train`; cautious first steps of an inherited brain: `_cautious_setup`, `_cautious_decide`), `lihd/learning/optimiser.py`, `lihd/learning/penalties.py`, `lihd/learning/scoring.py`; inheritance `lihd/evolution/inheritance.py` |
| S6 Evolution and mutation | `lihd/evolution/run.py`, `lihd/evolution/selection.py`, `lihd/body/mutation.py` (`mutate`, `operator_size`, `grow_localized`, `prune_localized`, `scatter_steps`) |
| S7 Cells | `lihd/body/lattice.py`; mass per cell `cell_mass` in `lihd/body/mesh.py`; constants `CELL_EDGE` (0.48 m) and `DENSITY` (18) in `lihd/body/` |
| S8 Solid bodies and body size | `lihd/body/repair.py`; newborn sizes `lihd/body/newborn.py`; the 80-320 cell range `MIN_CELLS`, `MAX_CELLS`; a child over 320 cells keeps its parent's body (`run` in `lihd/evolution/run.py`); `simulated_cells` and `body_summary` in `lihd/body/mesh.py` give the body after the repairs made when it is built |
| S9 What changes with dimension | `BY_DIMENSION` and `RunConfig` in `lihd/evolution/config.py`; mass floor `mass_floor_waterfill` in `lihd/simulator/simulator.py`, applied in `Simulator._load`; number of self-contact samples per facet in `lihd/simulator/contact_self.py` |
| S10 Material and muscles | `Material._fem_k` (`lihd/simulator/material.py`) and its generated form (`fem_kernel_source` in `lihd/simulator/codegen.py`); muscles `Integration._spring_k`; damping cap in `Simulator._load` |
| S11 Contact | ground and static friction in `Integration._integrate_k` and the fused step (`lihd/simulator/integrate.py`); self-contact barrier `barrier_magnitude`, sample preparation and step factor `SelfContact._contact_alpha_k` (`lihd/simulator/contact_self.py`) |
| S12 Time stepping and remaining checks | `lihd/simulator/integrate.py` (semi-implicit Euler, 12 steps per control step); champion drops `validation/block_drop.py --kind champion`; CPU replays `lihd/replay.py`, `validation/replay_champions.py` |
| S13 Measures, rolling and ralking | `analysis/common/measures.py`, `analysis/common/rolling.py`; rolling penalty `Penalties._add_rolling_loss_k` and `_rolling_penalty_values` (`lihd/learning/penalties.py`); figures and tables in `analysis/` ([`analysis/README.md`](../analysis/README.md)) |
| S14 Statistics | `analysis/table_tests_main.py` (exact permutation test `perm_p`, interval `perm_ci`, Holm's adjustment `holm`), `analysis/table_tests_pooled.py` (stratified test `strat_p`, `strat_ci`, newborns shared between campaigns `pooling_check`) |
| S15 Compute | `analysis/table_compute.py`; placement of a run (GPUs, bodies per batch) in `scripts/train.py` and `Placement` in `lihd/evolution/config.py` |

## Data flow of one run

```
scripts/train.py  ->  RunConfig, Placement (lihd/evolution/config.py)
                  ->  run (lihd/evolution/run.py)
                        newborns: lihd.body.new_genome          children: lihd.body.mutate
                        brains: inherited (inheritance.py) or new (Brain.init_weights)
                        train_generation (evaluate.py) -> Simulator (lihd/simulator) -> Training.train,
                                                          extra scoring episode -> fitness
                        select_next_population, pick_parent (selection.py)
                        ArchiveWriter, save_run (archive.py) -> run folder
```

The run folder is described in [`reproduce.md`](reproduce.md#what-a-run-folder-contains).
