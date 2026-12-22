# Large files

The files in this folder are tracked with Git LFS: 174 files, 1.07 GB. `MANIFEST.tsv` lists each with its size,
SHA-256 and folder.

| Part | Folder | Contents | Files | Size |
|---|---|---|---|---|
| `champions` | `champion_brains/<campaign>/<d>D_seed<seed>/brain.npz` | the brains of the 32 champions | 32 | 364 MB |
| `replays` | `dense_replays/<campaign>/<d>D_seed<seed>__replay_<A\|B\|C>.npz` | replays of the champions with the position of every node every 8 physics steps (1,801 frames over 10 s), the masses, elements and muscles | 45 | 452 MB |
| `organisms` | `organisms/<campaign>/<d>D_seed<seed>.tar` | the record of each of the 47,232 organisms: genome, fitness, age, parent, mutation operator, learning curve | 32 | 152 MB |
| `figures` | `figure_replays/<campaign>/<d>D_seed<seed>/` | the 253-frame replays from which the figures draw the champions | 64 | 94 MB |
| `figures` | `figure_inputs/newborn_curves/newborn_curves.npz` | the learning curves of the newborns of the main runs | 1 | 11 MB |

## Fetching

A plain `git clone` with [git-lfs](https://git-lfs.com) installed fetches everything. To clone without the large
files and fetch one part later:

```
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/adidevj7/life-in-higher-dimensions
cd life-in-higher-dimensions
python scripts/fetch_large_data.py champions    # or: replays | organisms | figures | all
```

`fetch_large_data.py` runs `git lfs pull` for that part and checks every file against `MANIFEST.tsv`.
`--verify-only` checks without pulling.

## What needs them

No figure or table needs a large file. They are needed to replay the 28 champions whose brains are not in
`data/champions/` (part `champions`), to rebuild the rolling measures and the viewer packs (`replays`), to read the genome
or learning curve of any organism with `analysis/common/organisms.py` (`organisms`), and to rebuild the drawn poses
(`figures`).

![The 2D champion of seed 42 walking to the right over a ground line with metre ticks, read from its dense replay](../docs/media/dense_replay_2D_seed42.gif)

*`dense_replays/main/2D_seed42__replay_B.npz`, drawn from the node positions and elements in the file: the 2D
champion of seed 42 from 4 to 9 s, with a tick every metre.*

## Replay sets

Sets A, B and C in `dense_replays/` are separate replays of the same champions. Set A covers the 3D-5D main
champions, set B the 12 rolling-penalised champions and 15 of the main ones, including all five in 2D, and set C the
three 5D rolling-penalised champions. The replayed distance and the net turns in every plane are in `meta` of each file.

The centre-of-mass trace of every organism (6.9 GB) and the weights of every organism are available from the authors.
