"""Tests of the inner loop (Methods, Inner loop: learning; Supplementary S5): golden
learning curve, the fixed step length of normalised momentum steps, cautious first steps of
an inherited brain, and the rolling penalty in the fitness.

A small 2D body and a small brain (two hidden layers of 32) keep compilation short. Golden
values come from one CPU thread; they are compared with a relative tolerance of 1e-3 (see
test_simulator.py for why).
"""
import json

import numpy as np
import pytest

from _sim_helpers import GOLDEN, small_simulator

VALUES = json.loads((GOLDEN / "values.json").read_text())


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("taichi_cache")


def _flat(arr):
    return np.concatenate([np.ravel(arr["W1"]), arr["b1"], np.ravel(arr["W2"]), arr["b2"]]
                          + [np.ravel(w) for w in arr["W1x"]] + list(arr["b1x"]))


def test_three_learning_steps_match_golden(cache):
    sim = small_simulator(cache, episode_seconds=0.5)
    sim.init_weights(seed=0)
    res = sim.train(3, 0.025, 0.9)
    want = VALUES["learn_2d_3steps"]
    best, blob, curve = res[0]
    assert np.allclose(curve, want["curve"], rtol=1e-3, atol=1e-5)
    assert best == pytest.approx(want["best"], rel=1e-3, abs=1e-5)
    assert best == pytest.approx(max(curve), abs=1e-5)       # the curve is rounded
    assert sim.last_scoring[0]["fitness"] == pytest.approx(want["scoring_fitness"],
                                                           rel=1e-3, abs=1e-5)
    assert isinstance(blob, bytes) and len(blob) > 0


def test_every_step_has_the_same_length(cache):
    """With u reset to zero, the first normalised momentum step moves the weights by exactly
    the step length (up to float32 rounding)."""
    sim = small_simulator(cache, episode_seconds=0.5)
    sim.init_weights(seed=0)
    w0 = _flat(sim.get_brain(0)).astype(np.float64)
    sim.train(1, 0.025, 0.9, extra_scoring_episode=False)
    w1 = _flat(sim.get_brain(0)).astype(np.float64)
    assert np.linalg.norm(w1 - w0) == pytest.approx(0.025, rel=1e-3)


@pytest.mark.slow
def test_inherited_brain_takes_cautious_steps(cache):
    sim = small_simulator(cache, episode_seconds=0.5)
    sim.init_weights(seed=0)
    w0 = _flat(sim.get_brain(0)).astype(np.float64)
    sim.train(1, 0.025, 0.9, inherited=[True], parent_fitness=[-1.0],
              extra_scoring_episode=False)
    assert sim.last_cautious == [1]
    w1 = _flat(sim.get_brain(0)).astype(np.float64)
    assert np.linalg.norm(w1 - w0) == pytest.approx(0.0025, rel=1e-3)
    sim.train(1, 0.025, 0.9, inherited=[True], parent_fitness=[1e6],
              extra_scoring_episode=False)
    assert sim.last_cautious == [0]


@pytest.mark.slow
def test_rolling_penalty_is_subtracted_from_fitness(cache):
    sim = small_simulator(cache, episode_seconds=0.5, rolling_penalty="subtract",
                          rolling_coefficient=6.0)
    sim.init_weights(seed=0)
    sim.train(1, 0.025, 0.9)
    rec = sim.last_scoring[0]
    assert rec["rolling_penalty"] == pytest.approx(6.0 * rec["turns"] ** 2, rel=1e-9)
    assert rec["fitness"] == pytest.approx(rec["distance"] - rec["rolling_penalty"], rel=1e-9)
