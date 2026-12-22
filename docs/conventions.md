# Conventions

Axes, units and words used in the code, the data files, the figures and the viewers.

## Axes

- A body in `d` dimensions has node positions in an array of shape `(nodes, d)`: one row per node, one
  column per axis.
- Axis 0 (`x`) is the direction of travel. Fitness is the distance the centre of mass moves along `x`
  in one 10-s episode.
- The last axis is up. Gravity (9.8 m s⁻²) acts along it, and the ground is everything below a
  fixed height on it (0.014 m): a line under a 2D body, a plane under a 3D body, a three-dimensional
  hyperplane under a 4D body and a four-dimensional one under a 5D body.
- Axis letters are `x y z w v`. The up axis is therefore `y` in 2D, `z` in 3D, `w` in 4D and `v` in 5D.
- Coordinate planes are named by their two axes: the plane of travel and gravity is `xy`, `xz`, `xw`,
  `xv` in 2D to 5D. Rolling is rotation in that plane.

A screen shows three axes, so a 4D or 5D body is drawn along three of its axes and the others are shown as colour.

![The 4D ralker of seed 7 in four views: a large view along x, z and w with y as colour, and three small views that each leave out one axis](media/ralker_4D_views.gif)

The 4D champion of seed 7, a *ralker*. The large view draws x, z and w and colours the body by y, with posts every
5 m along x. The small views leave out x, z and w in turn; the one without w is the view from above. Each is coloured
by the axis it leaves out.

## Units

Metres, seconds, and the simulator's mass unit. A cell edge (the rest length of every muscle) is 0.48 m.

## Time

An episode lasts 10 s. Nodes advance at 1,440 Hz. The brain reads the body and sets the muscles at
120 Hz, so each command holds for twelve physics steps.

## Words

| Word | Meaning |
|---|---|
| cell | one lattice cell of a body; every edge of a cell is a muscle |
| node | a corner shared by cells; a point mass |
| muscle | a damped spring whose rest length the brain sets, by up to 40 % either way |
| element | a simplex that a cell is split into for the elastic material |
| degrees of freedom | the number of muscles the brain drives |
| body, brain, organism | the cells; the neural network; the two together |
| newborn | a random body with an untrained brain; it starts a lineage |
| child | a mutated copy of a parent's body that inherits the parent's brain and trains it again |
| lineage | a newborn and all of its descendants |
| inner loop: learning | 400 steps of gradient descent on the brain's weights, through the simulation |
| outer loop: evolution | 30 generations of mutation and age-fitness Pareto selection |
| fitness | distance walked in 10 s by the best of the 400 versions of the brain, scored in one more episode |
| champion | the organism with the highest fitness of a run, over all generations |
| main runs | five seeds (42, 7, 123, 2026, 2718) in each of 2D to 5D; rolling is allowed |
| rolling-penalised runs | three seeds (42, 7, 123) per dimension; `6 Θ²` is subtracted from distance, `Θ` being the net turns in the plane of travel and gravity |
| speed `v` | mean horizontal speed of the centre of mass between 4 and 10 s |
| length `L` | extent of the body along the direction of travel at 5 s |
| relative speed | `v / L`, in body lengths per second |
| Froude number | `Fr_L = v² / (g L)` |
| mobile | `Fr_L ≥ 0.16` |
| *ralking*, *ralker* | rolling and walking at once: more than one full turn in 10 s, with more than half of the forward speed coming from change of shape |
| spring scale | per-dimension factor on muscle stiffness and damping: 20, 10, 5, 2.5 in 2D to 5D |
| mass scale | per-dimension factor on the density of the material: 0.095, 0.37, 1.0, 4.5 |
| mass floor | no node is lighter than 8 % of the body's mean node mass |
| damping cap | each node's damping rate times the time step is at most 1.5 |

## Identifiers in the data

- Campaigns: `main`, `rolling_penalised`.
- Runs: `<d>D_seed<seed>`, for example `4D_seed7`.
- Organisms within a run: an integer `uid`, in order of creation.
