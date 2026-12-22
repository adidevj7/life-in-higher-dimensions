# Physics checks

Supplementary S2, S11 and S12. `block_drop.py` runs the simulator with every muscle off, in 2D to 5D, with the
settings of the paper's runs:

- `--kind drop`: a block of cells is dropped from 1 m.
- `--kind flick`: the same block stands on the floor and is set spinning in the plane of travel and gravity, with
  rotational energy M g (0.3 m).
- `--kind champion`: a champion's evolved body is dropped from 1 m.

At every step it recomputes, in double precision, the kinetic energy, the gravitational energy, the elastic energy
(material, muscles, floor, self-contact) and the work of every other force (drag, muscle damping, floor damping,
friction). The total energy plus the energy removed so far is constant for an exact integrator, and its drift is the
check. It also splits the kinetic energy into the motion of the centre of mass, the best-fitting rigid rotation and
the rest, and records the momentum and the sum of the internal forces.

![The 2D block dropped from 1 m beside its energy account, drawn as a stack up to the current time](../docs/media/block_drop_energy_2D.gif)

*The 2D block drop, slowed two times. Right: the energy as a stack (motion, height, elastic, and the energy removed
so far by the floor, friction, drag and damping) as a share of the energy at the start. The stack stays on the line
at 1.*

## Running

```
python validation/block_drop.py --kind drop  --dim 3 --out validation/out
python validation/block_drop.py --kind flick --dim 3 --out validation/out
python validation/block_drop.py --kind champion --dim 2 --genome data/champions/main/2D_seed7/genome.json --out validation/out
python validation/replay_champions.py --only 2D,3D --threads 4
```

`block_drop.py` takes under a minute in 2D and 3D, about 4 minutes in 4D and about 50 minutes in 5D, on four CPU
threads. `--threads 1` gives a result that repeats bit for bit. `--genome` takes any JSON file with a `cells` list.

`python analysis/supp_fig_physics_check.py --raw validation/out` turns the outputs into the inputs of Supplementary
Fig. "Physics check in every dimension" and draws it.

## Results

| Check | 2D | 3D | 4D | 5D |
|---|---|---|---|---|
| Block drop, largest drift of the energy account (% of the energy at the start) | 0.55 | 0.60 | 0.50 | 0.39 |
| Flick, largest drift (%) | 0.73 | 1.11 | 1.05 | 0.89 |
| Champion drop, drift at the end (% of the energy at release) | +1.80 | -0.25 | -0.42 | +4.09 |
| Champion drop, steps shortened by the self-contact safeguard (%) | 2.3 | 0 | 0 | 4.2 |

In the free fall of the drops the momentum follows gravity and drag to within 1.5e-7 of its value, and the internal forces sum
to at most 7.1e-7 of the body's weight. `analysis/text_numbers_physics.py` computes these values from
`data/figures/supp_fig_physics_check/`.

## Replays

`replay_champions.py` replays champions on a CPU and prints, for each, the replayed distance beside the recorded
fitness and the paper's replay column. By default it replays the four seed-42 main champions; `--all` replays all 32
and needs `large_data/champion_brains/`. The 2D seed-42 champion replays to 78.88 m against a recorded 79.00 m, and
the 3D one to 80.92 m against 81.23 m.

## Settings

Material mu = 1,200 and lambda = 4,800; spring scale 20, 10, 5, 2.5 and mass scale 0.095, 0.37, 1.0, 4.5 in 2D to
5D; friction 1.5; floor stiffness 24,000 s^-2 and damping 240 s^-1; drag 1 s^-1; time step 1/1,440 s; mass floor
8 %; damping cap 1.5; self-contact radius 0.12 m and stiffness 400. The runs last 3 s. The blocks are the cells of
the lattice box [-r, r]^(d+1) with r = 3 in 2D and r = 2 in 3D to 5D.
