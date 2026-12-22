# Per-run and per-organism measures

The measures behind every number of the paper that quotes a champion's speed, length, Froude number or
fitness, or the share of mobile newborns and lineages. Loaders: `analysis/common/measures.py`.

Lengths are in metres, speeds in metres per second, and g = 9.8 m s^-2.

- fitness: distance walked along x in 10 s, the score evolution selects on.
- speed (v): mean horizontal speed of the centre of mass between 4 and 10 s.
- length (L, field `L_dir`): extent of the body along the direction of travel at 5 s.
- relative speed: v/L in body lengths per second (`body_lengths_per_s`).
- Froude number: Fr_L = v^2/(g L). A body is mobile if Fr_L >= 0.16.
- Fr_h = v^2/(g h), with h the height of the centre of mass (`h_com`).
- `edges_per_s` = v / `cell_edge_m`, the speed in cell edges per second (edge 0.48 m).

Run ids are `<d>D_seed<seed>`. Main runs: seeds 42, 7, 123, 2026, 2718 in 2D-5D (20 runs, 30
generations, 1,476 organisms each). Rolling-penalised runs: seeds 42, 7, 123 (12 runs).

## run_metrics.json

| Block | Content |
|---|---|
| `speed_window_s` | `[4, 10]`, the window over which speed is averaged |
| `mobile_froude_threshold` | 0.16 |
| `cell_edge_m` | 0.48, edge of one lattice cell |
| `mobile_threshold_rederivation` | how the threshold is set: the median Fr_L of the `n` = 720 organisms with fitness 18-22 m, pooled over the 12 rolling-penalised runs (`pooled_median_FrL_fitness_18_22` = 0.1565), rounded to two significant figures (`rounded_2sf` = 0.16) |
| `main` | one entry per main run (below) |
| `main_per_dimension` | `"2".."5"`: mean over the five main runs of the champion's measures (`Fr_L`, `Fr_h`, `speed`, `speed_axis0`, `L_dir`, `h_com`, `body_lengths_per_s`, `edges_per_s`, `fitness`) and of `best30`, `improve_5_30` |
| `main_lineage` | `"<d>"` -> `"<k>"` for k in 0, 1, 2, 4, 8, 16: share of lineages that contain a mobile organism within k generations of their newborn. `x` mobile lineages of `n` (a newborn counts only if it was born at least k generations before the last generation), `p` = x/n, `lo`/`hi` Wilson 95 % interval, `per_seed` the share in each run. k = 0 is the share of mobile newborns. |
| `main_rolling` | per main run: rolling of the champion in a CPU replay. `net_rev` and `abs_rev`: net and total turns (revolutions) of the body in each coordinate plane (`"01"` = plane of axes 0 and 1, ...); `net_rev_watched`: net turns in the plane of travel and gravity (axes 0 and d-1); `max_abs_net_rev_any_plane`; `replay_disp`: distance (m) the champion walked in the replay; `run_best_fitness` and `run_generation`: the run's best fitness and its generation; `replay_set`: 1 for 2D-4D and 5D seed 42, 2 for 5D seeds 7, 123, 2026 and 2718 |
| `rolling_penalised` | per rolling-penalised run: the champion's `fitness`, `speed`, `L_dir`, `Fr_L`, `Fr_h`, `body_lengths_per_s`, `edges_per_s` (`fitness` is the distance minus the rolling penalty 6 Theta^2, which is under 0.1 m for every champion) |
| `rolling_penalised_lineage` | as `main_lineage`, for the rolling-penalised runs (no `per_seed`) |

Fields of each `main` entry:

| Field | Meaning |
|---|---|
| `last_generation` | 30 |
| `n_organisms` | organisms evaluated in the run (1,476 = 396 newborns + 1,080 children) |
| `n_organisms_with_speed` | organisms whose centre-of-mass trace was stored, so speed, length and Froude number exist |
| `curve_generations`, `curve_best_fitness` | best fitness so far at each generation 0-30 |
| `champion` | the organism with the highest fitness: `uid`, `gen` (generation born), `fitness`, `speed`, `speed_axis0` (speed along x only), `L_dir`, `h_com`, `Fr_L`, `Fr_h`, `body_lengths_per_s`, `edges_per_s`, `n_cells`, `body_nodes` |
| `best30`, `best30_generation` | best fitness at generation 30 (equals the champion's fitness) |
| `best5`, `improve_5_30` | best fitness at generation 5 and the gain from generation 5 to 30 (m) |
| `lineage_outcomes` | `"<k>"` -> one 0/1 per eligible newborn, in uid order: 1 if its lineage has a mobile member within k generations (the per-run inputs of `main_lineage`) |

## organisms/

One gzip-compressed CSV per run, `organisms/<campaign>/<d>D_seed<seed>.csv.gz`, with one row per organism. The
row order is the one the paper's figures read, because it fixes the random jitter each point gets. An empty cell
means the value does not exist for that organism.

| Column | Meaning |
|---|---|
| `uid` | organism id, unique within the run |
| `parent` | uid of the parent; empty for a newborn |
| `lineage` | uid of the newborn at the root of the organism's lineage |
| `generation_born` | generation in which the organism was made (0-30) |
| `kind` | `newborn` (random body, untrained brain) or `child` (mutated copy of a parent; its brain starts from the parent's weights). Rolling-penalised tables have no `mutation`, `cells`, `nodes` or `muscles` columns. |
| `mutation` | the operator that made a child: `limb`, `add`, `remove`, `remodel`, `graft_and_prune`, `amputate`; empty for a newborn |
| `age` | the age used by age-fitness Pareto selection |
| `cells` | lattice cells of the stored body plan (main runs only) |
| `nodes` | nodes of the simulated body (main runs only) |
| `plan_nodes` | nodes of the stored body plan (main runs only). Tunnels are filled when a body is built for simulation, so `nodes` can exceed `plan_nodes` (3D-5D) |
| `muscles` | muscles (lattice edges) of the stored body plan, the degrees-of-freedom measure of Supplementary Fig. "Mobility against degrees of freedom" (main runs only) |
| `fitness` | distance walked along x in 10 s (m) |
| `speed` | horizontal centre-of-mass speed, 4-10 s (m/s) |
| `length` | extent along the direction of travel at 5 s (m) |
| `height` | height of the centre of mass (m) |
| `froude` | Fr_L = speed^2 / (g length) |
| `froude_h` | Fr_h = speed^2 / (g height) |
| `net_turns` | net turns of the body in the plane of travel and gravity, Theta of the rolling penalty (rolling-penalised runs only) |
| `first_mobile_iteration` | newborns of the main runs only: first learning iteration (0-399) at which the newborn counts as mobile (see below); -1 if never mobile |
| `generation_born_uncorrected` | rolling-penalised runs only: the value in the organism's own record, which a resume changed for some organisms of the 5D runs. `generation_born` is the earliest generation in the run's `lineage.jsonl` |

`first_mobile_iteration` is what Supplementary Fig. "Mobile newborns and lineages" a draws. The
length of a body is not stored at every learning iteration, so a newborn is called mobile at
iteration t if its best distance so far is at least F sqrt(0.16 / Fr_L), with F and Fr_L its final
distance and Froude number (speed taken proportional to distance, length fixed during learning).
At the last iteration this equals the final verdict. The learning curves of the newborns
are in `large_data/figure_inputs/newborn_curves/`.

## champion_replays.csv

One row per champion (32): `campaign`, `run`, `cpu_replay_distance_m` (distance walked in a CPU replay of
the stored champion, m), `turns_rigid_fit` (net turns in 10 s in the plane of travel and gravity, from the
rotation that best carries the starting shape onto each frame, centred on the centre of mass and weighted
by node mass; signed; empty for the 2D main champions) and
`turns_summed_node_angle` (absolute net turns from the summed angle each node sweeps about the centre of
mass, a cruder measure). A champion rolls if |`turns_rigid_fit`| > 0.9.

## genome_hashes/

`genome_hashes/<campaign>/<d>D_seed<seed>.csv.gz` for seeds 42, 7 and 123 (the seeds both campaigns
share): `uid`, `genome_hash` (first 16 hex digits of the SHA-1 of the stored body plan written as JSON
with sorted keys). Used to check that a main run and the rolling-penalised run with the same seed start
from the same newborns.

## rolling/

The rolling and *ralking* measures of every champion, one JSON per dense replay,
`rolling/<campaign>/<d>D_seed<seed>__replay_<A|B|C>.json`, written by `analysis/build/rolling_measures.py` from
`large_data/dense_replays/`. The measures are defined in `analysis/common/rolling.py`. Sets A, B and C are separate
replays of the same champion. The paper uses set A for the 3D-5D main champions, set B for the 2D main champions and
the rolling-penalised champions, and set C for the turns of the three 5D rolling-penalised champions.

Planes are keyed by axes: `"03"` is the plane of axes 0 and 3 (x and w), and `travel_gravity_plane` is the plane of
travel and gravity. Turns in plane `"ij"` are positive when axis i turns towards axis j, so rolling forward gives
negative turns in the plane of travel and gravity.

| Field | Meaning |
|---|---|
| `replay_distance_m`, `stored_fitness_m` | distance walked in the replay, and the fitness recorded by the run |
| `rigid_rotation.turns` | net turns in 10 s in every plane, from the rigid-rotation fit; a champion rolls above 0.9 turns |
| `rigid_rotation.winding_turns` | a cruder measure: the mass-weighted angle swept by each node about the centre of mass |
| `winding_every_step` | the same cruder measure computed at every physics step |
| `rigid_rotation.net_principal_turns`, `principal_plane_vs_travel_gravity_deg` | turns in the principal plane of the net rotation, and that plane's angles to the plane of travel and gravity (3D-5D) |
| `rigid_rotation.wheel.share_com_height` | share of the distance explained by rolling without slip on a point below the centre of mass |
| `contact_split.split_share` | share of the distance from rolling, change of shape, slip at the contacts and time in the air |
| `contact_split.split_of_distance.flight_frac_time` | share of the time with no loaded contact |
| `contact_split.stance_slip_over_com_speed` | mean horizontal speed of the loaded contacts over the body's forward speed (from 1 s) |
| `circulation.share_mass_gt1_turn` | share of the body's mass that goes round the centre of mass more than once in the plane of travel and gravity (from 1 s) |

## compute_runs.csv, compute_segments.csv

Time and hardware of the 32 runs. `compute_runs.csv`, one row per run:
`wall_hours` (start to end of each launch segment, summed; includes the learning of the first
population), `median_hours_per_generation_1_to_30`, `gpu_hours` (hours times GPUs in use), `restarts`
(times the run was stopped and resumed). `compute_segments.csv`, one row per launch segment: `gpu`
(model), `n_gpu`, `bodies_per_batch`, `first_generation`, `last_generation`, `wall_hours`, `gpu_hours`,
`gpu_share` (1.0, a fraction when several runs shared the GPUs, or `time-sliced` when the share changed
during the segment).
