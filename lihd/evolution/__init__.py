"""The outer loop: evolution of bodies whose brains learn (Methods, Outer loop: evolution;
Supplementary S6).

    config      the settings of a run (``RunConfig``), loaders, the map from recorded names
    organism    the record of one organism
    selection   age-fitness Pareto selection and parent choice
    inheritance a child starts from its parent's trained brain
    evaluate    training a generation in the inner loop, in batches, on one or more devices
    archive     what a run writes
    resume      continuing a run from its last completed generation
    run         the generation loop

Start a run with ``scripts/train.py`` or ``lihd.evolution.run.run(config, placement, folder)``.
"""
from .config import Placement, RunConfig, from_recorded, load

__all__ = ["Placement", "RunConfig", "from_recorded", "load"]
