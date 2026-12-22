# Inputs of the figures

One folder per figure whose script needs more than `data/champions/`, `data/runs/` and `data/measures/`.
[`analysis/README.md`](../../analysis/README.md) says which script reads which folder.

| Folder | Contents |
|---|---|
| `champion_poses/` | node positions of the 32 champions at the frames the figures draw |
| `fig1_speed_and_creatures/` | `creatures.png`, the four creatures of Fig. 1 |
| `fig2_evolution/` | nine of the twelve body tiles of Fig. 2 as pictures, with their positions on the page |
| `fig3_slicing/` | Fig. 3 as printed in the paper |
| `methods_fig_dimensions/` | panels a and b of "A body in any number of dimensions", as a drawing |
| `methods_fig_learning_and_evolution/` | "How an organism learns and evolves (3D)", as a drawing with the limits of its axes |
| `supp_fig_bodies/` | per main run, the number of cells of each type in every organism |
| `supp_fig_brain/` | body sizes of sampled trained bodies per dimension, and the mesh of the 2D newborn drawn in panel a |
| `supp_fig_defects_and_repairs/` | the genome of the 3D body with two tunnels in panel h, the champion of a pilot 3D run |
| `supp_fig_every_champion/` | net turns of each champion in the plane of travel and gravity |
| `supp_fig_inheritance/` | per main run and organism: whether it inherited a brain, the iteration of its best weights and its learning curve |
| `supp_fig_mutation_operators/` | the 12 parent and child pairs drawn, one 2D and one 3D pair per operator |
| `supp_fig_physics_check/` | energy and momentum series of the block drops, spins and champion drops of `validation/block_drop.py` |
| `supp_fig_rolling_ralking/` | the time series of panel b: the 4D *ralker* of seed 7 |

## champion_poses/

One pair of files per champion, `<campaign>/<d>D_seed<seed>.npz` and `.json`, written by
`analysis/build/champion_poses.py` from the replays in `large_data/figure_replays/` and read with `load_poses` in
`analysis/common/draw_body.py`.

The `.npz` holds `cells` (the elements of the body, as node indices), `boundary_triangles` (the surface that is
drawn), `frame_index` and `time` (the frames kept) and `nodes` (node positions in metres, frames x nodes x d).

The `.json` holds `frames`, the frame each figure draws: `gallery` is the frame of greatest length along x between 4
and 6 s with the body on the ground, `dropping` is five frames 0.2 s apart from 4.5 s, and `slicing` is the frame at
6.14 s. It also holds `steady_travel` (the displacement from 3 s to the end, which the heading rotation turns to +x),
`colour_range` (the ranges of the hidden axes used for colour) and `pooled_covariance_heading` (the covariance of node
positions over all frames, from which the hidden spread of "From four and five sides" is computed).

## Stored drawings

The two Methods figures are stored as recordings: a `.json` and `.npz` pair that lists every path and text of the
drawing in page points and drawing order. `analysis/common/recorded_drawing.py` describes the format and redraws it.
