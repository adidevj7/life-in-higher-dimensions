# The `lihd` package

The body model, the simulator, learning and evolution, for any number of dimensions.
[`docs/structure.md`](../docs/structure.md) names the function that implements each part of the Methods, and
[`docs/conventions.md`](../docs/conventions.md) gives the axes, units and words.

| Folder | What it holds |
|---|---|
| [`body/`](body/) | the body model: cells on the lattice, newborns, the six mutation operators, repairs, meshes |
| [`simulator/`](simulator/) | the differentiable soft-body simulator: elastic material, muscles, ground, friction, self-contact, time stepping |
| [`learning/`](learning/) | the brain, the inner loop (gradient descent through the simulation), the penalties and the extra scoring episode |
| [`evolution/`](evolution/) | the outer loop: settings, age-fitness Pareto selection, inherited brains, the run folder, resuming |
| [`replay.py`](replay.py) | replay of a stored champion on a CPU (`python -m lihd.replay data/champions/main/3D_seed42`) |

## Mutation: a parent and its child

![The six mutation operators in turn: a 2D parent body on the left and its child on the right, cells added in blue and removed in orange](../docs/media/mutation_operators.gif)

*The six mutation operators of `lihd/body/mutation.py` in turn (limb, add, remove, remodel, graft and prune,
amputate), each shown on a 2D parent from the paper's runs and the child it produced; cells added are blue, cells
removed are outlined in orange. A repair follows each mutation and can also add cells: the child of the remove
example has three cells its parent did not have.*

## Learning: what the inner loop does to a newborn

![Median fitness of newborns against learning iteration, 0 to 399, with interquartile bands, one colour per dimension](../docs/media/learning_curves_by_dimension.gif)

*Fitness (distance walked in the 10-s episode) of the newborns of the 20 main runs at each of the 400 learning
iterations of `lihd/learning/train.py`: median line and interquartile band per dimension (1,957 to 1,977 newborns
per dimension). At the last iteration the medians are 15.8 m (2D), 5.1 m (3D), 3.5 m (4D) and 4.0 m (5D). Data:
`large_data/figure_inputs/newborn_curves/newborn_curves.npz`.*

To watch one newborn learn on a CPU: `python scripts/train_one.py --dim 2 --seed 0` (20 learning steps of a 2-s
episode, about 6 minutes).
