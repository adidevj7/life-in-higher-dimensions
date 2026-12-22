# Data

Everything the figures, tables and numbers of the paper need, about 80 MB. The larger files are in
[`large_data/`](../large_data/).

| Folder | What it holds | README |
|---|---|---|
| `champions/` | the champion of each of the 32 runs: genome, recorded settings, summary; brains of the four seed-42 main champions; the paper's table `champions.csv` | [`champions/README.md`](champions/README.md) |
| `runs/` | the record of each run: one row per generation, the lineage of every organism, the Pareto fronts, the survivors after each selection | [`runs/README.md`](runs/README.md) |
| `measures/` | the per-run and per-organism measures (speed, length, Froude number, mobility, rolling, compute) | [`measures/README.md`](measures/README.md) |
| `figures/` | inputs of the figures that need more than the three folders above | [`figures/README.md`](figures/README.md) |

![Best fitness so far against generation for the 20 main runs, one line per run, coloured by dimension](../docs/media/runs_best_fitness.gif)

*Best fitness so far (distance walked in 10 s) against generation for each of the 20 main runs, drawn generation by
generation; one line per run, in the colour of its dimension. After 30 generations the five runs of each dimension
reach 75.8 to 79.8 m (2D), 76.0 to 81.2 m (3D), 63.5 to 80.7 m (4D) and 54.6 to 63.9 m (5D). Data:
`runs/main/<d>D_seed<seed>/history.csv` (column `best_fitness`).*
