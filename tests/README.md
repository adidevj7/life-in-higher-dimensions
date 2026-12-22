# Tests

The tests compare the code with the paper's tables and with reference values in `golden/`. They need no GPU, no
large files and no network.

```
pytest                         # the 59 fast tests, about 2 minutes
pytest -m slow                 # the 9 slow tests, about 8 minutes
pytest -m "slow or not slow"   # all tests
pytest tests/test_body.py      # one file
```

Run from the repository root. The simulator tests start Taichi on one CPU thread, where results repeat bit for bit.
Much of the time is spent compiling kernels.

| File | Checks |
|---|---|
| `test_body.py` | the body model: the cell-type and mutation-operator tables of the paper, the lattice, newborns, meshes and chains of mutations, the meshes of the 2D to 4D seed-42 champions, repair of a cavity, a tunnel and a pinch |
| `test_simulator.py` | the generated kernel source, the mass floor, a passive drop that settles on the ground, a short 2D replay |
| `test_learning.py` | three learning steps against a reference learning curve, the fixed length of every step, cautious first steps, the rolling penalty |
| `test_selection.py` | age-fitness Pareto selection and parent choice against 200 random populations and against every recorded generation of the 32 runs |
| `test_evolution_tiny.py` | whole evolutions with a deterministic stand-in for learning; a resumed run equals an uninterrupted one; every config file loads |
| `test_validation.py` | the energy account of `validation/block_drop.py` on a small 2D block |
