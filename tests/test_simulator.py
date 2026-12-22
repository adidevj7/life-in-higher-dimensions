"""Fast tests of the simulator (Supplementary S10-S12): generated kernel source, mass floor,
a passive drop, and a short 2D replay against golden values.

Golden values were produced by this code on one CPU thread, where a run is bit-repeatable.
Other machines or Taichi builds may round differently, so distances are compared with a
relative tolerance of 1e-3; for scale, the run-to-run spread of a 10-s 2D replay with four
threads (atomic additions in a different order) is about 2e-3.
"""
import hashlib
import json

import numpy as np
import pytest

from _sim_helpers import GOLDEN, small_simulator, zero_brain

VALUES = json.loads((GOLDEN / "values.json").read_text())


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("taichi_cache")


def test_generated_kernel_source_is_unchanged():
    from lihd.simulator import codegen
    for D, want in VALUES["codegen_sha256"].items():
        D = int(D)
        assert hashlib.sha256(codegen.fem_kernel_source(D).encode()).hexdigest() == want["fem"]
        got = hashlib.sha256(codegen.spring_integrate_kernel_source(D).encode()).hexdigest()
        assert got == want["spring_integrate"]


def test_mass_floor_conserves_mass_and_raises_light_nodes():
    from lihd.simulator import mass_floor_waterfill
    m = np.array([0.001, 0.5, 1.0, 2.0, 0.02])
    out = mass_floor_waterfill(m, 0.08)
    assert out.sum() == pytest.approx(m.sum(), rel=1e-12)
    assert out.min() >= 0.08 * m.mean() - 1e-12
    heavy = np.array([1.0, 1.1, 0.9])
    assert np.array_equal(mass_floor_waterfill(heavy, 0.08), heavy)


def test_passive_drop_settles_on_the_ground(cache):
    sim = small_simulator(cache, episode_seconds=1.0)
    sim.init_weights(seed=0)
    zero_brain(sim)                       # commands 0: muscles hold their rest length
    frames, com0, comT, dist = sim.render_rollout(0, record_every=1200)
    n = sim.n_nodes[0]
    x = sim.x.to_numpy()[0][:, :n, :]
    v = sim.v.to_numpy()[0][:, :n, :]
    m = sim.mass_f.to_numpy()[0][:n].astype(np.float64)
    # lands: lowest node at the ground plane (0.014 m) within a few millimetres
    assert 0.005 < x[-1, :, 1].min() < 0.02
    # at rest at the end, and no walking
    assert np.abs(v[-1]).max() < 0.05
    assert abs(dist) < 0.02
    # energy account: what is left as kinetic energy is a tiny part of the fall's energy
    drop = (m * (x[0, :, 1] - x[-1, :, 1])).sum() * 9.8
    ke = 0.5 * (m[:, None] * v[-1] ** 2).sum()
    assert drop > 0 and ke < 0.01 * drop


def test_short_2d_replay_matches_golden(cache):
    sim = small_simulator(cache, episode_seconds=1.0)
    sim.init_weights(seed=0)
    frames, com0, comT, dist = sim.render_rollout(0, record_every=60)
    want = VALUES["replay_2d_1s"]
    assert dist == pytest.approx(want["distance"], rel=1e-3, abs=1e-5)
    assert np.allclose(comT, want["com_end"], rtol=1e-3, atol=1e-5)
    assert len(frames) == sim.T_phys // 60 + 1


@pytest.mark.slow
def test_learning_path_agrees_with_replay_path(cache):
    """The fused learning kernels and the separate replay kernels sum forces in a different
    order; over a 1-s episode they agree to a fraction of a millimetre."""
    sim = small_simulator(cache, episode_seconds=1.0)
    sim.init_weights(seed=0)
    _, _, _, dist = sim.render_rollout(0, record_every=1200)
    sim.rollout()
    fused = sim.read_distances()[0]
    assert fused == pytest.approx(VALUES["fused_2d_1s"]["distance"], rel=1e-3, abs=1e-5)
    assert abs(fused - dist) < 1e-3
