"""The record of one organism (a body, its brain and its place in the lineage).

Methods, Outer loop: evolution; Supplementary S6. Fitness is the distance walked in 10 s
(minus the rolling penalty in the rolling-penalised runs). Age counts mutations since the
lineage's newborn: a newborn has age 1, a child its parent's age plus one, and an organism
that survives a generation keeps its age.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass


class UidCounter:
    """Organism numbers of a run: 1, 2, 3, ... in order of creation (the newborns of
    generation 0 first)."""

    def __init__(self, start: int = 1):
        self._it = itertools.count(int(start))

    def __call__(self) -> int:
        return next(self._it)


@dataclass
class Organism:
    genome: dict
    uid: int
    key: int                  # a random number drawn from the run's seeded stream at
                              # creation; it labels the organism inside an evaluation, and
                              # the draw itself is part of the stream, so it is kept
    age: int = 1
    fitness: float | None = None
    fitness_learning: float | None = None   # best learning episode (before rescoring)
    rank: int = 0             # Pareto front index in the last front computation
    elite: bool = False       # member of the cumulative front of the last generation
    brain: bytes | None = None    # best weights after learning (torch.save bytes)
    curve: list | None = None     # learning fitness at every learning step
    body_nodes: int = 0
    parent_id: int | None = None
    founder_id: int | None = None     # the newborn the lineage descends from
    op: str | None = None             # mutation operator that made this child
    # inherited brain: set at creation for a child whose parent has trained weights
    inherited: bool = False
    parent_genome: dict | None = None
    parent_brain: bytes | None = None
    parent_fitness: float | None = None
    cautious: int | None = None       # 1 if it took cautious first steps, 0 if not,
                                      # None if not evaluated with cautious steps on
    coverage: float | None = None     # share of the brain's weights taken from the parent
    scoring: dict | None = None       # measures of the extra scoring episode
    kept_as_scratch: bool = False     # survived once through the scratch-front guarantee

    def __post_init__(self):
        if self.founder_id is None:
            self.founder_id = self.uid
