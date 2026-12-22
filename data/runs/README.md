# Run records

One folder per run, `main/<d>D_seed<seed>/` and `rolling_penalised/<d>D_seed<seed>/`. Every run lasted 30
generations.

![Age against fitness of the population of the main 3D run of seed 42 over 30 generations, the first Pareto front drawn as a staircase](../../docs/media/evolution_pareto_3D_seed42.gif)

*What these records hold, for the main 3D run of seed 42: after each selection, the age and fitness of every survivor
(`survivors/gen_<g>.json`), the first age-fitness Pareto front as a staircase (`fronts.jsonl`, `front0`) and the best
fitness so far (`history.csv`), generation 0 to 30. Generation 0 (no survivors file) shows the 36 newborns, from
`data/measures/organisms/`.*

| file | content |
|---|---|
| `history.csv` | one row per generation: `generation`; `best_fitness` (best fitness so far); `gen_best` (best fitness among the organisms of that generation); `cells` (the number of mesh nodes of the best body); `pareto_front` (size of the first age-fitness Pareto front); `elapsed_s` (wall-clock seconds the generation took); `warm_n` (children that inherited the parent's brain); `warm_gen_best`, `fresh_gen_best` (best fitness among children with an inherited brain and among newborns) |
| `lineage.jsonl` | one line per organism evaluated: `uid` (organism number), `gen_born`, `parent_id` (null for a newborn), `mate_id` (null in all runs, crossover is off), `founder_id` (the newborn this lineage descends from), `op` (the mutation operator applied to the parent: `limb`, `strong_add`, `strong_remove`, `strong_remodel`, `graft_prune` or `amputate`, where the `strong_` operators are the paper's add, remove and remodel; null for a newborn), `warm` (1 if the child started from the parent's brain), `polished` (1 if the cautious first steps of an inherited brain were used), `init_from` (0 in all runs) |
| `fronts.jsonl` | one line per generation: `gen`; `front0`, `front1` (organism numbers on the first and second age-fitness Pareto fronts of the generation); `top5` (five highest fitness); `champion` (highest fitness of the generation); `cum_front` (the cumulative elite front); `blobs_written` and `warm_parent_blobs` (organisms whose brains were stored); `n_candidates` (organisms competing), `n_new` (organisms evaluated this generation); `ops` (count of each mutation operator); `polish` (counts of children with and without the cautious first steps); `warm_cov_mean` (mean fraction of the child's brain parameters filled from the parent); `gen_wall_s`; `peak_vram_mb` |
| `survivors/gen_<g>.json` | the population after selection at generation g, in 24 of the 32 runs (the main 4D and 5D runs of seeds 7, 123, 2026 and 2718 have no survivor files): `gen`, `next_uid`, `best_uid`, `seed` and, per survivor, `uid`, `age`, `founder_id`, `parent_id`, `mate_id`, `op`, `fitness` (full precision), `body_nodes`, `cold_guard` (survived through the guarantee that keeps the front of organisms whose brains were trained from scratch), `init_from`, `warm_started`, `has_blob` |

The record of every organism (genome, fitness, age, learning curve) is in
`large_data/organisms/<campaign>/<d>D_seed<seed>.tar`, one tar per run whose members are `<uid>.json.gz`. Read them
with `analysis/common/organisms.py`. Each record has `uid`, `gen_born`, `genome`, `fitness`, `age`, `rank` (Pareto
front index), `body_nodes`, `parent_id`, `mate_id`, `op`, `founder_id`, `warm`, `polished`, `cold_guard`, `init_from`,
`warm_parent_fit`, `warm_cov`, `curve` (fitness at each learning iteration), `iter0_fitness`, `best_iter`,
`final_fitness` and `has_blob`. Fitness is rounded to six decimals there; `survivors/` keeps full precision.
