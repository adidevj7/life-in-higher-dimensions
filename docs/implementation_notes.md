# Implementation notes

Details of the code that the paper's text leaves out. Section numbers are those of the Supplementary
Information.

## Simulator (S10 to S12)

- Kernels per dimension: the same equations run in every dimension. In 2D, 3D and 4D the
  element and muscle kernels are written out by hand; from 5D upwards they are emitted by the code
  generator (`lihd/simulator/codegen.py`).
- Friction: the friction force on a node is limited on each horizontal axis separately to
  `mu N` (a box, not a cone), as S11 states. With several horizontal axes the combined limit can
  therefore reach `mu N sqrt(d - 1)`.
- Ground: ground stiffness and damping are per unit mass, and the ground force has the extra
  quadratic term of S11.
- Self-contact samples: 7, 10, 15 and 15 sample points per boundary facet in 2D to 5D; candidate
  pairs are rebuilt every step in 2D and every 12 steps in 3D to 5D.
- Repeatability: on a CPU with one thread a run repeats bit for bit. With several threads, or on
  a GPU, the order of additions varies and a 10-s episode amplifies the last-bit differences:
  replays of one champion differ by a few tenths of a per cent, and a fitness can differ in its
  third or fourth digit.

## Body (S7 and S8)

- Stored genome and simulated body: cavities and pinches are repaired when a body is created
  or mutated. Tunnels are filled when the body is built for simulation (`lihd.body.build_mesh`).
  A stored genome can therefore list fewer cells than the simulated body
  (`lihd.body.simulated_cells` gives the latter). The "Muscles" column of the champions table
  counts the muscles of the simulated body.
- Size of a newborn: the target is drawn uniformly from 90 to 150 cells; repairs can add
  cells, so a newborn can be larger than 150 cells (S8 shows the distribution).
- Size limits under mutation: a child of more than 320 cells is rejected and keeps its
  parent's body; its record still names the operator that was drawn.
- Order of lattice neighbours: the order in which a cell's neighbours are listed fixes which
  cell a seeded draw picks. The order used in the runs is stored as a table
  (`lihd/body/facet_table.py`) so that a seed gives the same bodies as in the paper.

## Learning (S4 and S5)

- Activation: hidden units are `sin(0.5 z)`, with the further hidden layers initialised as in sinusoidal
  representation networks.
- Internal clock: ten sine signals with equally spaced phases at one frequency, 1.2 Hz.
- Steps: each learning step moves the weights by a fixed length (0.025) along a normalised,
  momentum-averaged gradient.
- Best of 400: the brain is scored before each of the 400 updates and the best version is
  kept; the brain after the last update is not scored. The best version is then scored in one
  more episode, which gives the fitness.
- Inherited brains: a child starts from its parent's weights; weights of muscles and nodes that
  the mutation left in place are copied, the rest start fresh. If the child's first score is at
  least half of its parent's fitness, its first 25 steps are a tenth as long.
- Starting weights: a new brain's starting weights come from a fixed seed and depend on the
  body's place in its batch, so the number of bodies per batch and the number of GPUs change which
  starting weights a body gets, not their distribution. They do not follow the run seed (S6).
- Measures recorded during a run: the extra scoring episode records a speed over 4 to 6 s.
  The paper's speed, over 4 to 10 s, and the length at 5 s were computed afterwards from the
  recorded centre-of-mass traces; the reduced measures are in `data/measures/`.

## Evolution (S6)

- Age: a newborn has age 1 in the records, and each mutation adds 1.
- Generation 0: there is no selection after generation 0. The parents of generation 1's children
  are drawn from all 36 newborns, and the first selection is among those newborns, their 36
  children and 12 new newborns.
- Survivors: survivors are taken front by front; beyond the first front no lineage may hold
  more than a third of the 18 places. Two groups are then always kept: the fittest non-dominated
  organism of each age among the candidates (the first front, one organism per age), and the
  first front of the organisms trained from scratch, which includes the fittest of them.
  The lineage cap does not remove organisms kept by these two rules, so a lineage can hold more
  than six places. In a very small run the cap matters more: with 2 survivors it leaves one place
  per lineage beyond the first front, as in the quick start.
- Parents: a parent is drawn from the first front of the survivors with probability 0.35,
  from the second front with probability 0.25, and uniformly from all survivors otherwise.
- Resumed runs: 17 of the 32 runs were stopped and resumed. A resumed run restores the
  random states and continues with the same bodies, parents and mutations.

## Statistics (S14)

- The headline p value: p = 0.02 is a permutation test of relative speed, 4D against 3D,
  over the 16 main and rolling-penalised runs of the two dimensions, with labels permuted within
  each campaign (5,040 relabellings). The main runs alone give p = 0.087. The paper's tables of
  tests state both (`analysis/table_tests_pooled.py`, `analysis/table_tests_main.py`).

## Runs (S15)

- The rolling-penalised runs use the same settings as the main runs except for the rolling
  penalty. As in the main runs, the number of bodies per batch and the number of GPUs differ
  between runs and between resumed parts of a run; each file in `configs/main/` and
  `configs/rolling_penalised/` lists them under `recorded_runs`.
