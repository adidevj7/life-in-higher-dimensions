# Reproducing the paper

Every command runs from the repository root. Times are for four CPU threads.

## 1. Environment

Python 3.13 and the pinned versions of `requirements.txt` (NumPy 2.3.3, Taichi 1.7.4, PyTorch 2.8.0, SciPy 1.18.0,
Matplotlib 3.10.9):

```
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This installs the CPU build of PyTorch, which only stores the weights. The simulator runs on a GPU through Taichi's
CUDA back end, selected with `--device gpu`.

The scripts find the package when run from the repository root. To import `lihd` from elsewhere, run
`pip install -e .`.

Taichi compiles its kernels the first time they are used, which takes most of the time of a short run. The scripts
keep the compiled kernels in a cache folder (`--taichi-cache` for `scripts/train.py`, `--cache` for the replay and validation scripts), so later
runs start faster. To keep everything on the CPU and limit the threads:

```
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
```

## 2. Tests

```
pytest             # 59 fast tests, about 2 minutes
pytest -m slow     # 9 slow tests, about 8 minutes
```

[`tests/README.md`](../tests/README.md) says what each file covers.

## 3. Quick start

```
python scripts/quickstart.py [--threads 4] [--output outputs/quickstart] [--no-replay]
```

Part 1 runs a tiny 2D evolution: 4 newborns, then 2 generations of 4 children and 1 newborn, 2 survivors, and 3
learning steps of a 1-s episode. It prints every organism, its mutation, whether it inherited its parent's brain, its
fitness, and who survives. Three learning steps are too few to learn to walk, so the distances are small. Part 2
replays the 2D champion of seed 42 for 10 s and compares its distance with the recorded fitness. The whole script
takes about 5 minutes.

The inner loop on its own, one newborn learning to walk:

```
python scripts/train_one.py --dim 2 --seed 0 [--steps 20] [--episode 2] [--threads 4]
```

It grows newborn 0 of generation 0 of a run with that seed, gives it a new brain, measures the distance it walks in
one episode, lets the brain learn for `--steps` steps and measures the distance of the best weights again. With the
defaults (20 steps of a 2-s episode) the distance goes from -1.01 m to +0.69 m in about 6 minutes. The paper's runs
use 400 steps of a 10-s episode.

## 4. Replaying champions

```
python -m lihd.replay data/champions/main/3D_seed42 [--threads 1] [--out frames.json.gz]
python -m lihd.replay data/champions/main/5D_seed2718
python -m lihd.replay data/champions/main/2D_seed7 --brain path/to/brain.npz
```

A champion folder holds `genome.json`, `settings.json` (the run's recorded configuration) and `summary.json`. The
brains of the four seed-42 main champions are in `data/champions/`. Those of all 32 are in
`large_data/champion_brains/`; fetch them with `python scripts/fetch_large_data.py champions`. To replay several
champions and compare each with its recorded fitness:

```
python validation/replay_champions.py                     # the four seed-42 main champions
python validation/replay_champions.py --only 2D,3D --threads 4
python validation/replay_champions.py --all               # all 32
```

A replay with one thread takes about 40 s in 2D, 1 minute in 3D, 4 minutes in 4D and up to 35 minutes in 5D.

With one CPU thread a replay repeats bit for bit. With several threads, or on a GPU, Taichi sums forces in a varying
order, and a 10-s episode with contact amplifies the difference: two 4-thread replays of the 2D seed-42 champion gave
78.78 m and 78.59 m. The recorded fitness came from the learning kernels on a GPU, and a replay agrees with it to
within 2 %.

## 5. Physics checks

```
python validation/block_drop.py --kind drop  --dim 3 --out validation/out
python validation/block_drop.py --kind flick --dim 3 --out validation/out
python validation/block_drop.py --kind champion --dim 2 --genome data/champions/main/2D_seed7/genome.json --out validation/out
```

2D and 3D take under a minute each, 4D about 4 minutes and 5D about 50 minutes.
[`validation/README.md`](../validation/README.md) describes the checks and the values the paper reports.

## 6. Figures, tables and numbers

```
python analysis/fig4_speed_by_dimension.py         # one item
python scripts/make_all_figures.py --skip-slow     # 24 scripts; the six slow ones are left out
python scripts/make_all_figures.py                 # all 30; the six slow ones add about an hour
```

Outputs go to `outputs/`, with a report in `outputs/make_all_figures_report.txt` and one log per script in
`outputs/logs/`. [`analysis/README.md`](../analysis/README.md) maps every item of the paper to its script.

## 7. A full run

```
python scripts/train.py --recorded configs/recorded/main_3D_seed42.json --output runs/main_3D_seed42 \
    --device gpu --gpus 0
```

- `--recorded configs/recorded/<campaign>_<d>D_seed<seed>.json` takes the configuration that run of the paper
  recorded, including its bodies per batch. This is the way to repeat a run of the paper.
- `--config configs/main/<d>D.json` or `configs/rolling_penalised/<d>D.json` takes the settings of that dimension and
  condition, with `--seed`. The paper's seeds are 42, 7, 123, 2026 and 2718 (main) and 42, 7 and 123
  (rolling-penalised).
- `--set KEY=VALUE` changes one setting, for example `--set generations=5`.
- `--bodies-per-batch N` sets how many organisms are trained together.
- `--gpus 0,1` splits each generation over two GPUs, as in the 5D runs.
- `--help` lists every option.

A new brain's starting weights depend on its slot in the batch, so the bodies per batch and the number of GPUs are
part of a run's settings. [`configs/README.md`](../configs/README.md) gives the values each run used.

Cost of the paper's main runs, in wall-clock hours:

| | GPUs per run | Bodies per batch | Hours per run | Hours per generation | GPU-hours, 5 main runs |
|---|---|---|---|---|---|
| 2D | 1 RTX 2080 Ti | 48 | 34-42 | 1.1-1.3 | 184 |
| 3D | 1 RTX 2080 Ti (seed 42: 1 RTX PRO 6000 Blackwell, batch 48) | 24 | 45-97 | 1.5-3.0 | 414 |
| 4D | 1 RTX PRO 6000 Blackwell (seed 42: 2 H100 at batch 24 for generations 0-3, then 4 RTX 2080 Ti at batch 12) | 48 | 118-136 | 3.2-4.5 | 969 |
| 5D | 2 H200 | 24 | 199-287 | 6.2-9.7 | 2,269 |

Every run first prints its plan: each setting with its meaning in the paper's words, the cost and the device.
`--dry-run` prints the plan and stops:

```
python scripts/train.py --recorded configs/recorded/main_3D_seed42.json --output runs/main_3D_seed42 --dry-run
python scripts/check_configs_against_paper.py     # every config against the paper's two settings tables
```

A full run needs a GPU. On a CPU, a run whose plan simulates more than 2,000 s of episodes stops unless
`--i-know-this-is-long` is given. `--tiny` applies the settings of the quick start, and `--set` still changes any of
them:

```
python scripts/train.py --config configs/main/2D.json --tiny --threads 4 --output outputs/tiny_2D
```

A tiny run takes 4 minutes in 2D and 15 minutes in 3D. In 4D and 5D compiling the kernels of the first batch alone
takes 15 to 20 minutes.

On a GPU fitness is not bit-reproducible, and a different fitness can change a selection and so the rest of the run.
A repeated run gives the same kind of result, not the same numbers.

## 8. Stopping and resuming a run

A run stops at the end of a generation when a file named `STOP` appears in its folder (or the file given by
`--stop-file`). Delete it, then continue:

```
python scripts/train.py --resume runs/main_3D_seed42                           # same settings
python scripts/train.py --resume runs/main_3D_seed42 --set generations=40      # extend the run
```

A resumed run uses the settings stored in its `run.json`; only the settings given with `--set` change. Resuming
restores the survivors, their weights and the state of the random stream, so on a CPU with one thread a stopped and
resumed run equals an uninterrupted one.

## What a run folder contains

```
run.json                  settings, history, the Pareto fronts of every generation, the best organism
history.csv               one row per generation
best_brain.pt             trained weights of the best organism so far
fitness_curve.png         best fitness per generation
archive/
  meta.json               settings, versions and what the archive holds
  individuals/<uid>.json.gz   every organism: genome, fitness, age, lineage, learning curve
  lineage.jsonl           one line per organism: parent, lineage, operator, inherited brain
  fronts.jsonl            one line per generation: fronts, best five, cumulative front
  brains/<uid>.pt         weights of every survivor, of every organism in the first or second front or the
                          best five of a generation, and of the parents they inherited from
  lineage_best/           weights of the best organism of the five best lineages
  inherited_start/        the parent's weights a child with cautious first steps started from
  scoring/<uid>.json.gz   measures of the extra scoring episode of every organism
  rng/gen_<g>.json.gz     state of the run's random stream after generation g
  survivors/gen_<g>.json  the survivors of generation g, the resume point
```

The field names are those of the run records in `data/runs/`, so the same analysis code reads both
([`data/runs/README.md`](../data/runs/README.md)).
