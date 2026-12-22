"""N-dimensional differentiable soft-body simulation in Taichi (Methods, The simulator;
Supplementary S9-S12).

``Simulator`` simulates a batch of bodies of one dimension, each with its own brain, and
trains the brains by gradient descent through the simulation. ``validate_bodies`` and
``init_mesh_pool`` mesh genomes in parallel before a simulator is built. Dimensions 2-4 run
hand-written kernels; dimensions 5 and up run kernels written by ``codegen``.
"""
from .body_mesh import (Body, body_arrays, build_bodies, init_mesh_pool, shutdown_mesh_pool,
                        validate_bodies)
from .simulator import DEFAULT_PADDING, Simulator, mass_floor_waterfill

__all__ = ["Simulator", "Body", "body_arrays", "build_bodies", "validate_bodies",
           "init_mesh_pool", "shutdown_mesh_pool", "DEFAULT_PADDING", "mass_floor_waterfill"]
