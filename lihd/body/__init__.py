"""The body model: cells on the A_d lattice, newborns, repairs and mutation.

Methods, One cell in every dimension; Supplementary S6 (mutation), S7 (cells), S8 (solid
bodies and size).

A genome is ``{"dim": d, "cells": [(k, t), ...]}``: each cell is its type k (1..d) and its
integer translate t on the lattice (d+1 coordinates that sum to zero).

    new_genome(dim, rng)               a newborn (90 to 150 cells grown, then made solid)
    mutate(genome, rng)                one of the six operators, then repair; (child, name)
    build_mesh(dim, cells, spacing=CELL_EDGE, lift=True)
                                       nodes, muscles and elements of the simulated body
    seeded_rng(seed, gen, idx, ns)     the per-organism random stream of the paper's runs
"""
from .lattice import (
    CELL_NAMES, canonical_vertices, cell_centroid, cell_facets, cell_neighbours, cell_type,
    cell_vertices_int, cell_volume, embed, facet_stencil, lattice_basis,
)
from .mesh import (
    CELL_EDGE, DENSITY, MUSCLE_DAMPING, MUSCLE_STIFFNESS, Node, body_summary, build_mesh,
    cell_mass, genome_mesh, simulated_cells,
)
from .mutation import (
    MAX_CELLS, MIN_CELLS, OPERATOR_PROBABILITIES, OPERATORS, grow_localized, mutate,
    prune_localized, scatter_steps,
)
from .newborn import CORE_CELLS, compact_core, grow_newborn, new_genome, newborn_target
from .repair import (
    betti_numbers, fill_cavities, fill_until_solid_ball, find_pinches, is_connected,
    is_solid_ball, pinch_free, repair_or_reject, repair_pinches, would_close_handle,
)
from .seeds import derive_seed, seeded_rng

__all__ = [
    "CELL_EDGE", "CELL_NAMES", "CORE_CELLS", "DENSITY", "MAX_CELLS", "MIN_CELLS",
    "MUSCLE_DAMPING", "MUSCLE_STIFFNESS", "Node", "OPERATORS", "OPERATOR_PROBABILITIES",
    "betti_numbers", "body_summary", "build_mesh", "canonical_vertices", "cell_centroid",
    "cell_facets", "cell_mass", "cell_neighbours", "cell_type", "cell_vertices_int",
    "cell_volume", "compact_core", "derive_seed", "embed", "facet_stencil", "fill_cavities",
    "fill_until_solid_ball", "find_pinches", "genome_mesh", "grow_localized", "grow_newborn",
    "is_connected", "is_solid_ball", "lattice_basis", "mutate", "new_genome",
    "newborn_target", "pinch_free", "prune_localized", "repair_or_reject", "repair_pinches",
    "scatter_steps", "seeded_rng", "simulated_cells", "would_close_handle",
]
