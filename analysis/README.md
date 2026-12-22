# Analysis

One script per figure, table and set of in-text numbers of the paper. Each reads `data/`, runs on a CPU from the
repository root without simulating anything, and writes into `outputs/`.

```
python analysis/fig4_speed_by_dimension.py         # one figure, about 10 s
python scripts/make_all_figures.py --skip-slow     # all but the six slowest, with a PASS/FAIL report
python scripts/make_all_figures.py                 # all 30
```

![Fig. 4 of the paper: relative speed, Froude number and mobile newborns against dimension](../docs/img/fig4_speed_by_dimension.png)

*Fig. 4, drawn by `fig4_speed_by_dimension.py`: the speed of each run's champion in body lengths per second and as a
Froude number (solid, rolling allowed; dashed, rolling penalised), and the share of mobile newborns with their average
degrees of freedom.*

A figure script writes `<name>.pdf`, `<name>.png` and `<name>_values.json`, the numbers it drew. A table script
writes `<name>.tex` and `<name>.csv`, and stops with an error if a cell differs from the paper's table. Most scripts
take seconds. The six that `--skip-slow` leaves out take 4 to 20 minutes each.

![Fig. 1 of the paper: the champions and their relative speed](../docs/img/fig1_champions_and_speed.png)

*Fig. 1, drawn by `fig1_speed_and_creatures.py`: the champions of the four dimensions and their relative speed.*

[`common/`](common/) holds the shared code: the figure style, body drawing and the loaders of the measures.

## Main text and Methods

| Item | Script | Reads |
|---|---|---|
| Fig. 1, Organisms evolved in each dimension | `fig1_speed_and_creatures.py` | `data/measures/run_metrics.json`, `data/figures/fig1_speed_and_creatures/` |
| Fig. 2, Walking evolves in every dimension | `fig2_evolution.py` | `data/measures/run_metrics.json`, `data/figures/champion_poses/`, `data/figures/fig2_evolution/` |
| Fig. 3, Seeing higher dimensions by slicing | `fig3_slicing.py` | `data/figures/champion_poses/` |
| Fig. 4, Three and four dimensions produce the fastest organisms for their size | `fig4_speed_by_dimension.py` | `data/measures/` |
| Methods, How an organism learns and evolves (3D) | `methods_fig_learning_and_evolution.py` | `data/figures/methods_fig_learning_and_evolution/` |
| Methods, A body in any number of dimensions | `methods_fig_dimensions.py` | `lihd.body`, `configs/recorded/`, `data/figures/methods_fig_dimensions/` |

Five figures reuse stored drawings. In Fig. 1 the chart is drawn from the data and the four creatures are a stored
picture. In Fig. 2 the curves and three of the twelve body tiles are drawn from the data and nine tiles are stored
pictures. Fig. 3 as printed is `data/figures/fig3_slicing/fig3_slicing.pdf`; `fig3_slicing.py` draws its 4D and 5D
rows from the data, into `outputs/fig3_slicing_method.pdf`. In "A body in any number of dimensions" panels c to e are computed from the body model and
panels a and b are a stored drawing. "How an organism learns and evolves (3D)" is a stored drawing, and its script
checks graphs B, E and F against `data/measures/`.

## Supplementary Information

| Item | Script | Reads |
|---|---|---|
| S1, Fig. Every champion | `supp_fig_every_champion.py` (slow) | `data/figures/champion_poses/`, `data/measures/run_metrics.json`, `data/figures/supp_fig_every_champion/` |
| S2, Fig. Physics check in every dimension | `supp_fig_physics_check.py` (slow) | `data/figures/supp_fig_physics_check/` |
| S3, Fig. From four and five sides | `supp_fig_four_and_five_sides.py` (slow) | `data/figures/champion_poses/` |
| S3, Fig. Dropping dimensions | `supp_fig_dropping_dimensions.py` (slow) | `data/figures/champion_poses/` |
| S3, Fig. Cross-sections | `supp_fig_cross_sections.py` (slow) | `data/figures/champion_poses/` |
| S4, Fig. The brain | `supp_fig_brain.py` | `data/figures/supp_fig_brain/` |
| S5, Fig. Learning with and without inheritance | `supp_fig_inheritance.py` | `data/figures/supp_fig_inheritance/`, `data/measures/organisms/main/` |
| S6, Table and Fig. The six mutation operators | `table_mutation_operators.py`, `supp_fig_mutation_operators.py` | `lihd.body`, `data/figures/supp_fig_mutation_operators/` |
| S7, Table The cell types | `table_cell_types.py` | `lihd.body`, `configs/recorded/` |
| S8, Fig. Bodies, defects and repairs | `supp_fig_defects_and_repairs.py` | `lihd.body`, `data/figures/supp_fig_defects_and_repairs/` |
| S8, Fig. Bodies in the reported runs | `supp_fig_bodies.py` | `data/figures/supp_fig_bodies/`, `data/measures/organisms/main/` |
| S9, Tables What differs between dimensions, Settings shared by all dimensions | `table_settings.py` | `configs/recorded/`, `lihd` |
| S13, Fig. Length, speed and Froude number | `supp_fig_length_speed_froude.py` | `data/measures/` |
| S13, Fig. Mobile newborns and lineages | `supp_fig_mobile_newborns.py` | `data/measures/` |
| S13, Fig. Mobility against degrees of freedom | `supp_fig_mobility_dof.py` | `data/measures/` |
| S13, Table Every run's champion | `table_champions.py` | `data/champions/champions.csv`, `data/measures/` |
| S13, Fig. Rolling and *ralking* | `supp_fig_rolling_ralking.py` | `data/measures/rolling/`, `data/figures/supp_fig_rolling_ralking/` |
| S14, Table Tests between dimensions, main runs | `table_tests_main.py` | `data/measures/run_metrics.json` |
| S14, Table Tests between dimensions, main and rolling-penalised runs | `table_tests_pooled.py` (slow) | `data/measures/` |
| S15, Table Compute | `table_compute.py` | `data/measures/compute_runs.csv`, `compute_segments.csv` |

## Numbers in the text

Three scripts print the numbers quoted in the text beside the sentence each belongs to, and write them to
`outputs/text_numbers_*.json`.

| Script | Numbers |
|---|---|
| `text_numbers_main.py` | Results and Methods: speeds, lengths and Froude numbers by dimension, p = 0.02 for 4D against 3D, mobile newborns and lineages, compute |
| `text_numbers_rolling.py` | Methods and S13: which champions *ralk*, their turns, the split of forward speed into rolling and change of shape |
| `text_numbers_physics.py` | S2, S11 and S12: energy and momentum in the drops and spins, sinking under own weight, steps shortened by self-contact |

The numbers of S3 are in the values files of `supp_fig_four_and_five_sides.py` and `supp_fig_cross_sections.py`,
those of S4 in `supp_fig_brain_values.json`, those of S5 in `supp_fig_inheritance_values.json` and those of S8 in
`supp_fig_bodies_values.json`.

## Rebuilding the inputs

The scripts in [`build/`](build/) made the inputs in `data/` from the large files and the run folders. No figure needs them to be run
again.

| Script | Reads | Writes |
|---|---|---|
| `build/champion_poses.py` | `large_data/figure_replays/` | `data/figures/champion_poses/` |
| `build/rolling_measures.py` | `large_data/dense_replays/` | `data/measures/rolling/`, `data/figures/supp_fig_rolling_ralking/` |
| `build/measures_genome_hashes.py` | `large_data/organisms/` | `data/measures/genome_hashes/` |
| `build/measures_organisms.py` | the per-organism tables and centre-of-mass traces of the runs | `data/measures/organisms/` |
| `build/measures_run_metrics.py` | the per-run measures file of the runs | `data/measures/run_metrics.json` |

The first three run from this repository once the large files are fetched
(`python scripts/fetch_large_data.py figures`, `replays` or `organisms`). The last two read tables made from the
full run folders, which are available from the authors.
