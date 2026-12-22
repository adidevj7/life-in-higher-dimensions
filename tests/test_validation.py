"""Fast test of the physics check (Supplementary S2 and S12): the 2D block of the check is dropped
for 0.8 s of simulated time (instead of 3 s) with its muscles off, and the energy account of
``validation/block_drop.py`` must close.

The account is: kinetic + gravitational + elastic + contact energy, minus the work of the forces
outside that potential (drag, damping, friction), minus the energy at release. For an exact
integrator it is zero; the largest absolute value over the run, divided by M g h (the energy at
release), is the check. The paper reports it within about 1 % for the 3-s drops; the tolerance
here is 2 %.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import block_drop  # noqa: E402

SECONDS = 0.8          # the block lands after about 0.45 s and rebounds once
TOLERANCE = 0.02


@pytest.fixture(scope="module")
def drop(tmp_path_factory):
    cache = tmp_path_factory.mktemp("taichi_cache")
    out = tmp_path_factory.mktemp("block_drop")
    old = block_drop.EPISODE_S
    block_drop.EPISODE_S = SECONDS
    try:
        stats = block_drop.run("drop", 2, None, out, 1, cache)
    finally:
        block_drop.EPISODE_S = old
    return stats, np.load(out / "drop_2D.npz"), json.loads((out / "drop_2D.json").read_text())


def test_muscles_are_off_and_the_run_is_finite(drop):
    stats, _, _ = drop
    assert stats["command_max_abs"] == 0.0
    assert stats["finite"]
    assert stats["settle"]["max_inverted_simplices"] == 0


def test_energy_account_closes(drop):
    stats, z, _ = drop
    b = stats["budget"]
    assert b["residual_max_abs_over_Mgh"] < TOLERANCE
    # the block really fell and lost energy to damping, and the account is not trivially zero
    assert b["dissipated_by_nc_forces"] > 0.1 * b["Mgh"]
    assert np.nanmax(np.abs(z["budget"])) > 0.0


def test_forces_and_gradient_agree_with_the_simulator(drop):
    stats, _, _ = drop
    assert max(c["rel_err"] for c in stats["force_check"]) < 1e-3
    assert stats["gradient_check"]["rel_err"] < 1e-6
