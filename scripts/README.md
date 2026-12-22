# Scripts

Run them from the repository root. `python scripts/<name>.py --help` lists the options of each.

| Script | What it does |
|---|---|
| `train.py` | an evolution run: bodies evolve over generations while their brains learn to walk (`--config` or `--recorded`, `--tiny`, `--dry-run`, `--resume`) |
| `train_one.py` | the inner loop alone: one newborn's brain learns for a few steps on a CPU, with the distance before and after |
| `quickstart.py` | a tiny evolution on a CPU, then a replay of the stored 2D champion of seed 42 |
| `make_all_figures.py` | runs every analysis script and writes a PASS/FAIL report to `outputs/` |
| `fetch_large_data.py` | fetches a part of the large files (Git LFS) and checks them against `large_data/MANIFEST.tsv` |
| `make_manifest.py` | writes or verifies `large_data/MANIFEST.tsv` |
| `check_configs_against_paper.py` | checks the settings of every config and recorded run against the paper's settings tables |
| [`readme_media/`](readme_media/) | `plots.py` and `viewer_clips.py` make the animations in `docs/media/`; they need ffmpeg, and `viewer_clips.py` needs Playwright |

## What a run of `train.py` does, generation by generation

![Age against fitness of the population of the main 3D run of seed 42 over 30 generations, the first Pareto front drawn as a staircase, with the best fitness so far beside it](../docs/media/evolution_pareto_3D_seed42.gif)

*The outer loop of the main 3D run of seed 42, from its records in `data/runs/main/3D_seed42/`. Left: age (1 for a
newborn, plus one for each mutation in its lineage since) against fitness of the population after each selection; the
staircase is the first age-fitness Pareto front, the organisms that no other organism beats on both age and fitness;
selection keeps the fronts in order until the population is full; grey dots are the other survivors. Generation 0
shows the 36 newborns. Right: best fitness so far, from 31.1 m at generation 0 to 81.2 m at generation 30.*