# Champions of the 32 runs

One folder per run: `main/<d>D_seed<seed>/` (the five main runs of each dimension, rolling allowed) and
`rolling_penalised/<d>D_seed<seed>/` (the three rolling-penalised runs of each dimension). The champion of a run is the
organism with the highest fitness (distance walked in 10 s) of that run. `champions.csv` is the paper's table of the
32 champions, with the full-precision fitness, the champion's organism number (`champion_uid`, the key into `data/runs`
and the per-organism records), the SHA-256 of its brain file and where that file is (`git` or `large_data`).

![All 32 champions walking in place, in four rows by dimension and eight columns by run](../../docs/media/all_champions.gif)

*The 32 champions, walking in place (the camera follows each body). Rows: 2D to 5D. Columns: `main/` seeds 42, 7, 123,
2026 and 2718, then `rolling_penalised/` seeds 42, 7 and 123. Real time, 2.3 to 6.5 s of the 10-s episode, drawn by
the viewer in [`viewers/`](../../viewers/) from the CPU replays of the champions.*

| file | content |
|---|---|
| `genome.json` | the body: `{"dimension": d, "cells": [[k, [t0, ..., td]], ...]}` |
| `settings.json` | the recorded configuration of the run and `placement`, one entry per launch segment |
| `summary.json` | campaign, dimension, seed, champion organism and generation born, cells, muscles, fitness, the paper's table row |
| `brain.npz` | the brain (weights), here for the four seed-42 main champions. All 32 are in `large_data/champion_brains/<campaign>/<d>D_seed<seed>/brain.npz`, where `python -m lihd.replay` finds them |

## Cell encoding

A body is a list of cells of the A_d lattice. A cell `[k, [t0, ..., td]]` has a type `k` and a translation `t`. The lattice is
the set of integer vectors of length d+1 that sum to zero, so `t` always has d+1 integers that sum to zero. The cell types are
the Delaunay cells of the lattice, the hypersimplices with k ones among d+1 coordinates, k = 1 to d: in 2D, two triangle
orientations; in 3D, tetrahedra (k = 1, 3) and octahedra (k = 2); in 4D, 5-cells (k = 1, 4) and rectified 5-cells (k = 2, 3). The
vertices of the cell are the C(d+1, k) integer points nearest the hole of type k (the canonical vertex set, with entries in
{-1, 0, 1}), moved by `t`. Positions in space come from projecting the integer vectors on the lattice basis, with every muscle
(cell edge) of length 1 before the body is scaled by the spacing 0.48 used in the simulation. The simulator splits each cell into
elements (simplices) and turns every edge into a muscle (`lihd.body.build_mesh`).

## Brains

`brain.npz` loads with `np.load(path)`. Its arrays are float32: `W1`, `b1` (first hidden layer), `W1x_0`, `b1x_0`, `W1x_1`, `b1x_1`
(further hidden layers; three hidden layers of 512 in every run), `W2`, `b2` (output layer; the number of rows of `W2`
is the number of muscles the brain drives). `meta` is a JSON string with the
settings of the brain: `hidden_sizes`, `act_fn` (sin), `act_omega0`, `omega_scale`, `amplitude`, `dim` and the names of the arrays.

## Settings

Key names in `settings.json` are those of the training script that made the runs; [`configs/README.md`](../../configs/README.md)
maps them to the names used in `lihd`. Seventeen runs were stopped and resumed, and `placement` lists, for each
launch segment, the number of GPUs, the bodies per batch and the library versions. All 32 runs share every setting
except these:

| key | meaning | values |
|---|---|---|
| `dim` | dimension d | 2, 3, 4, 5 |
| `seed` | random seed | 42, 7, 123 (all campaigns); 2026, 2718 (main runs only) |
| `spring_scale` | spring scale | 20, 10, 5, 2.5 for 2D to 5D |
| `mass_scale` | mass scale | 0.095, 0.37, 1.0, 4.5 for 2D to 5D |
| `tumble_mode` | rolling penalty | `off` (main runs), `subtract` (rolling-penalised runs; `tumble_coef` 6 times the squared turns is subtracted from the distance) |
| `pad_node_bucket`, `pad_spring_bucket` | sizes of the padded memory blocks for batching bodies | 32 and 128 in 2D; 64 and 1536 in 3D to 5D |
| `diff_max_batch`, `diff_gpus` | bodies per batch, GPUs | 12 to 48; 1 to 4 |
