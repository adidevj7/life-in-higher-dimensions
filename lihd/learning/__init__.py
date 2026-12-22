"""The brain and the inner loop: learning by gradient descent through the simulation
(Methods, Inner loop: learning; Supplementary S4-S5).

The modules here are mixins combined into ``lihd.simulator.Simulator``: ``brain`` (network,
internal clock, initialisation, weights), ``penalties`` (loss terms), ``optimiser``
(normalised momentum steps), ``train`` (the learning loop, cautious first steps of an
inherited brain) and ``scoring`` (the extra scoring episode).
"""
