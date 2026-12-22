# Settings of the runs

`shared.json` holds the settings shared by every run of the paper. `main/<d>D.json` and `rolling_penalised/<d>D.json`
add those of one dimension and condition. Pass one to `scripts/train.py --config`, or load it with
`lihd.evolution.config.load`.

`recorded/` holds the configuration each of the 32 runs recorded, under the option names of the training script that
made the runs. Pass one to `scripts/train.py --recorded` to repeat that run. `recorded/flag_map.json` maps each
recorded name to the name used here, and the tables below give both.

A new brain's starting weights depend on its slot in the batch, so `bodies_per_batch` and the number of GPUs (each GPU trains every n-th organism) are part of a run's settings. The paper's runs used:

| condition | dimension | bodies per batch | GPUs | seeds |
|---|---|---|---|---|
| main | 2D | 48 | 1 | 7, 42, 123, 2026, 2718 |
| main | 3D | 24 | 1 | 7, 42, 123, 2026, 2718 |
| main | 4D | 48 | 1 | 7, 42, 123, 2026, 2718 |
| main | 5D | 24 | 2 | 7, 42, 123, 2026, 2718 |
| rolling-penalised | 2D | 24 | 2 | 7, 42, 123 |
| rolling-penalised | 3D | 48 | 1 | 7, 42, 123 |
| rolling-penalised | 4D | 48 | 1 | 7, 42, 123 |
| rolling-penalised | 5D | 24 | 2 | 7, 42, 123 |

A few runs differ from these, and some changed between resumed segments. Each file in `main/` and `rolling_penalised/` lists every run's values under `recorded_runs`.

## The paper's settings tables

Supplementary Tables "Settings shared by all dimensions" and "What differs between dimensions". The config key is the name in `lihd.evolution.config.RunConfig` and in the config files; the recorded flag is the name in `recorded/`.

| paper setting | config key | recorded flag | value |
|---|---|---|---|
| **Body** |  |  |  |
| Cell edge (rest length of every muscle) | - (`lihd.body.CELL_EDGE`) | - (hard-coded) | 0.48 m |
| Density of the material, before the mass scale | - (`lihd.body.DENSITY`) | - (hard-coded) | 18 |
| Size of a new random body | `min_cells`, `newborn_max_cells` | `min_cells`, `max_cells` | 80, 160: uniform on [80 + 10, 160 - 10] = 90-150 cells |
| Size limits under mutation | `min_cells`, `max_cells` | `min_cells`, `evo_max_cells` | 80, 320 |
| Body shape (one solid piece, no cavities or tunnels) | - (always) | `init_shape` accrete_bornclean, `mutate_scheme` localized, `canonical_basis` (fixed) | - |
| **Material, muscles and world** |  |  |  |
| Elastic material, Lame mu, lambda | `mu`, `lam` | `mu`, `lam` | 1200, 4800 |
| Muscle stiffness k, damping c (times spring scale) | - (`lihd.body.MUSCLE_STIFFNESS`, `MUSCLE_DAMPING`) | - (hard-coded) | 48, 2.6 |
| Muscle command range | `amplitude` | `diff_amplitude` | 0.4 (rest length x (1 +- 0.4 tanh)) |
| Gravity (on the last axis) | - (simulator) | - (hard-coded) | 9.8 m s^-2 |
| Ground stiffness, damping (per unit mass) | `ground_stiffness`, `ground_damping` | `ground_k`, `ground_c` | 24000, 240 |
| Friction coefficient (static, per horizontal axis) | `friction` | `friction` | 1.5 |
| Drag (per unit mass) | `drag` | `mass_damping` | 1.0 |
| Self-contact radius, stiffness | `self_contact_radius`, `self_contact_stiffness` | `collide_r`, `collide_k` | 0.12, 400 |
| Damping cap; minimum node mass | `damping_cap`; `mass_floor` | - (hard-coded); `mass_floor` | 1.5; 0.08 |
| **Time** |  |  |  |
| Episode; control rate; physics rate | `episode_seconds`; - (120 Hz); `substeps` | `diff_episode`; - ; `diff_substeps` | 10 s; 120 Hz; 12 (1440 Hz) |
| **Brain and learning** |  |  |  |
| Network hidden layers (sine units) | `hidden_sizes`, `activation_omega0` | `hidden_sizes`, `act_omega0`, `act_fn` sin (fixed) | [512, 512, 512]; sin(0.5 z) |
| Internal clock (10 sine signals, 1.2 Hz) | `clock_scale` | `omega_scale` | 0.25 (0.08 pi x 0.25 rad per control step = 1.2 Hz) |
| Inputs normalised per body | - (always) | `obsnorm_env` (fixed) | yes |
| Learning steps per organism | `learning_steps` | `diff_iters` | 400 |
| Step length; momentum | `step_length`; `momentum` | `diff_lr`; `momentum` | 0.025; 0.9 |
| Penalty on jerky motion; on fast command changes | `jerk_penalty`; `command_change_penalty` | `node_jerk_coef`; `jerk_base` x dim ^ `jerk_dimpow` (0) | 16000; 10000 |
| Penalty on rolling | `rolling_penalty`, `rolling_coefficient`, `rolling_dead_zone` | `tumble_mode`, `tumble_coef`, `tumble_theta0` | off (main) / subtract (rolling-penalised); 6; 0 |
| **Evolution** |  |  |  |
| Start newborns; per generation: mutants, new newborns | `population`; `population`, `newborns_per_generation` | `pop`; `pop`, `newborns` | 36; 36, 12 |
| Survivors per generation; generations | `survivors`; `generations` | `survivors`; `generations` | 18; 30 (after generation 0) |
| Selection: age-fitness Pareto | - (always) | `select_mode` age_fitness_pareto (fixed) | - |
| Largest share of survivors from one lineage | `lineage_cap` | `lineage_cap` | 0.34: int(0.34 x 18) = 6 places, beyond the first front |
| Seeds per dimension | `seed` (command line) | `seed` | main 42, 7, 123, 2026, 2718; rolling-penalised 42, 7, 123 |
| **What differs between dimensions** |  |  |  |
| Spring scale s_d (2D, 3D, 4D, 5D) | `spring_scale` | `spring_scale` | 20, 10, 5, 2.5 |
| Mass scale (2D, 3D, 4D, 5D) | `mass_scale` | `mass_scale` | 0.095, 0.37, 1.0, 4.5 |
| Self-contact samples per facet | - (simulator, by dimension) | - | 7, 10, 15, 15 |
| Self-contact pairs rebuilt every (steps) | - (simulator: 1 in 2D, else max(8, substeps)) | - | 1, 12, 12, 12 |

## Settings not in the paper's tables

| setting | config key | recorded flag | value |
|---|---|---|---|
| Parent drawn from first front / second front / all survivors | `pick_front0`, `pick_front1`, `pick_uniform` | same names | 0.35, 0.25, 0.40 |
| Always keep the front of brains trained from scratch | `keep_scratch_front` | `cold_front_guarantee` | true |
| Share of children that inherit the parent's brain | `inherit_fraction` | `warm_frac` | 1.0 |
| Cautious first steps of an inherited brain: steps, factor, gate | `cautious_steps`, `cautious_factor`, `cautious_gate` | `polish_iters`, `polish_factor`, `polish_gate` | 25, 0.1, 0.5 |
| Rolling penalty dead zone | `rolling_dead_zone` | `tumble_theta0` | 0 |
| Bodies trained together; near-equal batches | `bodies_per_batch`, `balanced_batches` | `diff_max_batch`, `balanced_chunks` | per run (see the run files); true |
| Padding of nodes, muscles, elements, msd, self-contact samples | `padding_nodes`, `padding_muscles`, `padding_elements`, `padding_msd`, `padding_contact_samples` | `pad_node_bucket`, `pad_spring_bucket`, `pad_simplex_bucket`, `pad_msd_bucket`, `pad_sp_bucket` | 2D 32, 128; 3D-5D 64, 1536; 256, 4, 256 |
| Lineages whose best weights are archived | `archive_top_lineages` | `lineage_best_top_k` | 5 |

## Other recorded names

The recorded keys not in the tables above are options the runs left at one fixed value,
such as `crossover_prob` 0, and placement options such as worker counts and cache folders.
`recorded/flag_map.json` lists every key with its class: `setting`, `fixed`, `inert`, `placement` or `archive`.
`lihd.evolution.config.from_recorded` refuses a `fixed` key with any other value.
