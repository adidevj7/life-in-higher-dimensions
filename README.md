# Life in Higher Dimensions

![Four evolved soft bodies walking to the right, one per panel: 2D, 3D, 4D and 5D](docs/media/hero_champions.gif)

The fittest champion of the main runs in each dimension: 2D seed 7, 3D seed 42, 4D seed 7 and 5D seed 42. The 4D
and 5D champions are *ralkers*. The 4D body is drawn along x, z and w, the 5D body along x, w and v.

Code and data for the paper *Life in Higher Dimensions* by Adidev Jhunjhunwala, Jiong Lin, Judah Goldfeder and
Hod Lipson (Creative Machines Lab, Columbia University).

The paper presents a physics simulator in which the number of spatial dimensions is a parameter, and uses it to
co-evolve the bodies and brains of soft organisms in two to five dimensions. A body is a set of cells whose edges are
muscles. Its brain, a neural network, learns to walk by gradient descent through the simulation (the inner loop),
while evolution mutates the bodies over 30 generations (the outer loop). Each added dimension opens new ways to move,
such as *ralking*, a walk and a roll at the same time, but makes a working body harder to find. Organisms evolved in
four dimensions are faster for their size than those evolved in three (p = 0.02, permutation test over the 16 runs
of the two dimensions).

- Paper: [arXiv:2612.29177](https://arxiv.org/abs/2612.29177)
- Interactive viewers of all 32 champions: <https://ajhun.com/life-in-higher-dims> (source in [`viewers/`](viewers/))

![Fig. 4 of the paper: relative speed, Froude number and mobile newborns against dimension](docs/img/fig4_speed_by_dimension.png)

*Fig. 4. Three and four dimensions produce the fastest organisms for their size. Left and middle, speed of each run's
champion, in body lengths per second and as a Froude number (solid, rolling allowed; dashed, rolling penalised);
right, share of newborns that are mobile (none of 1,980 in 5D) and their average degrees of freedom.*

| 3D, seed 42 | 4D *ralker*, seed 7 | 4D walker, seed 123 | 5D *ralker*, seed 42 |
|---|---|---|---|
| ![3D champion of seed 42](docs/img/still_3d_seed42.webp) | ![4D ralker, champion of seed 7](docs/img/still_4d_ralker_seed7.webp) | ![4D walker, champion of seed 123](docs/img/still_4d_walker_seed123.webp) | ![5D ralker, champion of seed 42](docs/img/still_5d_ralker_seed42.webp) |

## Install

Python 3.13. A CPU is enough for everything except full-length runs.

```
git clone https://github.com/adidevj7/life-in-higher-dimensions
cd life-in-higher-dimensions
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The simulator runs on a GPU through Taichi's CUDA back end (`--device gpu`). PyTorch only stores the weights, so
its CPU build, which `requirements.txt` installs, is enough.

The large files (1.07 GB: the brains of all 32 champions, dense replays and the record of every organism) are in
Git LFS. To clone without them, set `GIT_LFS_SKIP_SMUDGE=1` and fetch a part later with
`python scripts/fetch_large_data.py champions` ([`large_data/README.md`](large_data/README.md)).

## Reproduce the figures

```
python analysis/fig4_speed_by_dimension.py       # Fig. 4, about 10 s
python scripts/make_all_figures.py --skip-slow   # every figure and table except the six slowest
python scripts/make_all_figures.py               # all of them, about an hour more
```

Each figure, table and set of in-text numbers has one script in [`analysis/`](analysis/), which reads `data/` and
writes to `outputs/`. All 8 tables and 15 of the 20 figures are drawn entirely from the data; the other five reuse
stored drawings in part or in whole. [`analysis/README.md`](analysis/README.md) maps every item of the paper to its
script.

## Watch and replay the champions

The viewers at <https://ajhun.com/life-in-higher-dims> show all 32 champions walking, with controls to turn, colour
and cut the bodies. To serve the same page locally:

```
cd viewers
python3 -m http.server 8000 --bind 127.0.0.1    # then open http://127.0.0.1:8000/
```

To replay a champion in the simulator:

```
python -m lihd.replay data/champions/main/3D_seed42   # 80.9 m in 10 s; the run recorded 81.2 m
```

A replay with one CPU thread repeats bit for bit and agrees with the recorded fitness to within 2 %.

## Run evolution

```
python scripts/quickstart.py                    # a tiny 2D evolution, then a replay (about 5 min)
python scripts/train_one.py --dim 2 --seed 0    # one newborn learns to walk (about 6 min)
```

A run of the paper is repeated from the configuration it recorded:

```
python scripts/train.py --recorded configs/recorded/main_3D_seed42.json --output runs/main_3D_seed42 --device gpu --gpus 0
```

`--dry-run` prints the plan of a run without starting it, and `--tiny` shrinks a 2D or 3D run to minutes on a CPU:

```
python scripts/train.py --config configs/main/3D.json --tiny --threads 4 --output outputs/tiny_3D
```

A main run of the paper took 34 to 42 hours in 2D, 45 to 97 hours in 3D, 118 to 136 hours in 4D and 199 to 287 hours
in 5D. The settings are in [`configs/`](configs/README.md), and [`docs/reproduce.md`](docs/reproduce.md) has the
full walk-through and the GPUs each dimension used.

## Layout

| Folder | Contents |
|---|---|
| [`lihd/`](lihd/) | the package: body model, simulator, learning, evolution and replay ([tour of the code](docs/structure.md)) |
| [`scripts/`](scripts/) | command lines: a run, one newborn, the quick start, all figures, the large files |
| [`configs/`](configs/) | settings of the main and rolling-penalised runs, and the configuration each of the 32 runs recorded |
| [`analysis/`](analysis/) | one script per figure, table and set of in-text numbers |
| [`validation/`](validation/) | physics checks and replays of the champions |
| [`viewers/`](viewers/) | the interactive viewers, a static web page |
| [`tests/`](tests/) | `pytest` runs the 59 fast tests in about 2 minutes |
| [`data/`](data/) | champions, run records, measures and figure inputs (80 MB) |
| [`large_data/`](large_data/) | brains, dense replays and per-organism records (Git LFS) |
| [`docs/`](docs/) | [conventions](docs/conventions.md), [reproduction](docs/reproduce.md), [code tour](docs/structure.md), [implementation notes](docs/implementation_notes.md) |

Axis 0 (x) is the direction of travel and the last axis is up. The paper's table of champions is
[`data/champions/champions.csv`](data/champions/champions.csv).

## Citation

```
@article{jhunjhunwala2026life,
  title  = {Life in Higher Dimensions},
  author = {Jhunjhunwala, Adidev and Lin, Jiong and Goldfeder, Judah and Lipson, Hod},
  year   = {2026},
  journal = {arXiv preprint arXiv:2612.29177},
  url    = {https://arxiv.org/abs/2612.29177}
}
```

## Licence

Code is under the MIT licence ([`LICENSE`](LICENSE)). Data, figures and documentation are under CC BY 4.0
([`LICENSE-DATA`](LICENSE-DATA)).

## Acknowledgements

We would like to thank the NSF AI Institute in Dynamic Systems (Grant #2624398) for supporting this work. We gratefully
acknowledge use of the research computing resources of the Empire AI Consortium, Inc, with support from Empire State
Development of the State of New York, the Simons Foundation, and the Secunda Family Foundation. Generative AI has been
used in the preparation of portions of this document, both in manuscript editing as well as in code writing, design,
and data analysis.
