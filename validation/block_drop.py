"""Physics check in every dimension: a block (or a champion's body) with its muscles off.

Supplementary S2 and Supplementary Fig. "Physics check in every dimension"; Supplementary S12
(champion drops) and S11 (the self-contact safeguard shortens 0 to 4 % of steps in passive drops).

Three kinds of run, all with the settings of the reported runs (Supplementary Table of settings)
and the brain's output layer set to zero, so that every muscle command is exactly 0:
  drop       a compact block of cells is lifted by 1 m and released;
  flick      the same block stands on the floor and is given, at t = 0, a rigid spin about its centre
             of mass in the plane of x and gravity with rotational energy M g (0.3 m);
  champion   a champion's evolved body (cell list given with --genome) is lifted by 1 m and released.
Each run lasts 3 s at the training time step (1/1,440 s). From the stored positions and velocities
the script recomputes, in double precision, the kinetic energy, the gravitational energy, the
elastic energy (material, muscles, floor penalty, self-contact barrier) and the work of every force
that is not in that potential (drag, muscle damping, floor damping, friction). The total energy
plus the energy removed so far is constant for an exact integrator; its drift is the check.
It also splits the kinetic energy into the motion of the centre of mass, the best-fitting rigid
rotation and the rest (the stacked energy of the figure), and records the momentum, the sum of the
internal forces (zero by Newton's third law) and the free-fall momentum balance (the momentum check).
It also checks the potential's gradient against the simulator's own forces and against finite
differences.

Private parts of the simulator. The public rollout (``Simulator.render_rollout``) cannot start a
body with a velocity (the flick), does not keep the self-contact pair list and does not return the
per-step forces, so ``rollout`` below repeats its loop by calling the simulator's private kernels
directly: ``_init_state_k``, ``_cx0_k``, ``_com_k``, ``_hidden_k``, ``_hidden_extra_ks``,
``_command_k``, ``_clear_force_k``, ``_spring_k``, ``_fem_k``, ``_self_contact`` and
``_integrate_k``. It also reads simulator fields that are not a public interface: the body's
masses, muscles, elements, start positions and contact samples (``mass_f``, ``sa``, ``sb``,
``srest``, ``sstiff``, ``sdamp``, ``spr_mask``, ``tn``, ``dm_inv``, ``rest_vol``, ``x0``,
``samp_node``, ``samp_w``), the state (``x``, ``v``, ``force``), the step scale of the self-contact
safeguard (``alpha``), the commands (``act``) and the pair list (``pair_cnt``, ``pair_a``,
``pair_b``), and the brain's output layer (``W2``, ``b2``), which it sets to zero. A change to
any of these names or to the kernel sequence of ``render_rollout`` must be mirrored here.

Output: <out>/<kind>_<d>D.npz (energy series, kinetic split, momentum series, recorded frames,
elements) and .json (summary).
Turn these into the figure's compact inputs with
    python analysis/supp_fig_physics_check.py --raw <out>
Run:  python validation/block_drop.py --kind drop --dim 3 [--out validation/out]
      python validation/block_drop.py --kind champion --dim 4 --genome genome.json
Run time on 4 CPU threads: 2D and 3D under a minute, 4D about 4 minutes, 5D about 50 minutes.
Needs `lihd` (Taichi, CPU). See validation/README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

REPO = Path(__file__).resolve().parents[1]

EPISODE_S = 3.0
DROP_HEIGHT = 1.0                  # m, along the last axis
FLICK_HEIGHT = 0.3                 # m: rotational energy of the flick = M g FLICK_HEIGHT
BLOCK_HALF_WIDTH = {2: 3, 3: 2, 4: 2, 5: 2}   # lattice box [-r, r]^(d+1) of the block
G = 9.8
FLOOR = 0.014                      # m, height of the floor plane (delta_0)
N_FRAMES = 181                     # recorded frames (about every 1/60 s)

# Settings of the reported runs. Only the spring scale and the mass scale change with dimension.
SETTINGS = {
    "mu": 1200.0, "lambda": 4800.0, "drag": 1.0, "friction": 1.5, "ground_k": 24000.0, "ground_c": 240.0,
    "substeps": 12, "mass_floor": 0.08, "damping_cap": 1.5, "self_contact": True, "contact_radius_m": 0.12,
    "muscle_amplitude": 0.4, "brain_hidden_sizes": [512, 512, 512], "brain_activation": "sin",
    "brain_omega0": 0.5, "brain_omega_scale": 0.25, "jerk_penalty": 10000.0,
}
SPRING_SCALE = {2: 20.0, 3: 10.0, 4: 5.0, 5: 2.5}
MASS_SCALE = {2: 0.095, 3: 0.37, 4: 1.0, 5: 4.5}


# ======================================================================================
# Adapter to the simulator (`lihd.simulator.Simulator`). Everything that touches the
# simulator's internals is in this section; the rest of the file works on NumPy arrays only.
# `rollout` is the one function that needs more than the public interface offers: it
# drives the simulator's own kernels by hand (see its docstring for why).
# ======================================================================================
def block_cells(d):
    """Cells of a compact block: every cell in the lattice box [-r, r]^(d+1), with enclosed voids filled."""
    from lihd.body import fill_cavities, is_connected
    from lihd.body.lattice import cells_in_box
    r = BLOCK_HALF_WIDTH[d]
    cells = fill_cavities(d, cells_in_box(d, [-r] * (d + 1), [r] * (d + 1)))
    assert is_connected(d, cells), "block is not facet-connected"
    return sorted(cells)


def build_simulator(d, cells, cpu_threads, cache_dir):
    """Build the simulator for one body with the reported settings and every muscle command at 0."""
    import taichi as ti
    from lihd import user_cache_dir
    from lihd.simulator import Simulator
    s = SETTINGS
    init = dict(arch=ti.cpu, offline_cache=True, log_level=ti.WARN, cpu_max_num_threads=cpu_threads,
                offline_cache_file_path=str(cache_dir or user_cache_dir("taichi")))   # default ~/.cache/lihd/taichi
    ti.init(**init)
    sim = Simulator(
        [{"dim": d, "cells": list(cells)}], d, spring_scale=SPRING_SCALE[d], mass_scale=MASS_SCALE[d],
        episode_seconds=EPISODE_S, substeps=s["substeps"], hidden_sizes=s["brain_hidden_sizes"],
        amplitude=s["muscle_amplitude"], activation_omega0=s["brain_omega0"], clock_scale=s["brain_omega_scale"],
        mu=s["mu"], lam=s["lambda"], drag=s["drag"], friction=s["friction"],
        ground_stiffness=s["ground_k"], ground_damping=s["ground_c"],
        self_contact_radius=s["contact_radius_m"], self_contact_stiffness=400.0,
        mass_floor=s["mass_floor"], damping_cap=s["damping_cap"], command_change_penalty=s["jerk_penalty"],
        kernel_cache_dir=cache_dir)
    sim.init_weights(seed=0)
    for name in ("W2", "b2"):       # brain output layer at zero: command = amplitude * tanh(0) = 0
        f = getattr(sim, name)
        a = f.to_numpy()
        a[:] = 0.0
        f.from_numpy(a)
    return sim


def body_arrays(env):
    """The body as NumPy arrays (first and only body of the batch), as the simulator holds it.
    The fields are the simulator's own (masses, muscles, elements, start positions, contact samples)."""
    b = 0
    n = int(env.n_nodes[0])
    sm = env.spr_mask.to_numpy()[b] > 0
    sm[int(env.n_springs[0]):] = False
    nk = int(env.bodies[0].n_simplexes)
    rv = env.rest_vol.to_numpy()[b, :nk].astype(np.float64)
    keep = rv > 0
    out = {
        "d": env.D, "n": n, "mass": env.mass_f.to_numpy()[b, :n].astype(np.float64),
        "muscle_a": env.sa.to_numpy()[b][sm].astype(np.int64), "muscle_b": env.sb.to_numpy()[b][sm].astype(np.int64),
        "muscle_rest": env.srest.to_numpy()[b][sm].astype(np.float64),
        "muscle_k": env.sstiff.to_numpy()[b][sm].astype(np.float64),
        "muscle_c": env.sdamp.to_numpy()[b][sm].astype(np.float64), "spring_scale": float(env.spring_scale),
        "elements": env.tn.to_numpy()[b, :nk][keep].astype(np.int64),
        "dm_inv": env.dm_inv.to_numpy()[b, :nk][keep].astype(np.float64), "rest_volume": rv[keep],
        "mu": float(env.mu), "lam": float(env.lam), "ground_k": float(env.ground_stiffness),
        "ground_c": float(env.ground_damping),
        "drag": float(env.drag), "dt": float(env.dt), "self_contact": True,
        "mass_floor": float(env.mass_floor), "damping_cap": float(env.damping_cap), "substeps": int(env.substeps),
        "friction": float(env.friction), "contact_radius": float(env.self_contact_radius),
        "rebuild_every": int(env.contact_rebuild_every),
        "start": env.x0.to_numpy()[b, :n].astype(np.float64),
        "sample_node": env.samp_node.to_numpy()[b].astype(np.int64),
        "sample_w": env.samp_w.to_numpy()[b].astype(np.float64),
        "barrier_band": float(env.contact_band), "kappa": float(env.self_contact_stiffness),
    }
    return out


def rollout(env, start_positions, start_velocity=None):
    """Run the whole episode from the given start; return positions, velocities, internal forces,
    the self-contact step scale and the self-contact pair list at each rebuild step.

    This is the one place that goes beyond the public interface. ``Simulator.render_rollout`` runs the
    same kernel sequence but cannot start a body with a velocity (the flick), does not keep the pair
    list that the contact energy is recomputed from, and does not return the forces; so the loop is
    repeated here with the simulator's kernels, exactly as in ``render_rollout`` (brain at command 0,
    muscles, elements, self-contact, time step), plus those three additions."""
    import taichi as ti
    n = int(env.n_nodes[0])
    x0 = env.x0.to_numpy()
    x0[0, :n] = start_positions
    env.x0.from_numpy(x0)
    sub, Tc = env.substeps, env.T_ctrl
    Nmax, Smax = max(env.n_nodes), max(env.n_springs)
    Kmax = max(s.n_simplexes for s in env.bodies) if env.Kmax > 0 else 0
    rebuild = int(env.contact_rebuild_every)
    env._init_state_k(Nmax)
    if start_velocity is not None:      # added to v[0] after the state is initialised
        B, D = env.B, env.D
        dv = ti.Vector.field(D, ti.f32, shape=(B, Nmax))
        arr = np.zeros((B, Nmax, D), np.float32)
        arr[0, :len(start_velocity)] = start_velocity
        dv.from_numpy(arr)
        vf = env.v

        @ti.kernel
        def add_v0():
            for b, i in ti.ndrange(B, Nmax):
                vf[b, 0, i] = vf[b, 0, i] + dv[b, i]
        add_v0()
    env._cx0_k(Nmax)
    pairs = {}
    for c in range(Tc):                 # the same kernel sequence as render_rollout, without recording
        env._com_k(c, Nmax)
        env._hidden_k(c, Nmax)
        for kx in env._hidden_extra_ks:
            kx(c)
        env._command_k(c, Smax)
        for s_ in range(sub):
            t = c * sub + s_
            env._clear_force_k(t, Nmax)
            env._spring_k(t, c, Smax)
            if Kmax > 0:
                env._fem_k(t, Kmax)
            env._self_contact(t, Nmax)
            if t % rebuild == 0:
                pc = int(env.pair_cnt.to_numpy()[0])
                if pc > 0:
                    pc = min(pc, env.pair_capacity)
                    pairs[t] = np.stack([env.pair_a.to_numpy()[0][:pc], env.pair_b.to_numpy()[0][:pc]], 1)
            env._integrate_k(t, Nmax)
    ti.sync()
    return {"x": env.x.to_numpy()[0][:, :n, :].astype(np.float64),
            "v": env.v.to_numpy()[0][:, :n, :].astype(np.float64),
            "force": env.force.to_numpy()[0][:, :n, :].astype(np.float64),
            "step_scale": env.alpha.to_numpy()[0],
            "command_max_abs": float(np.abs(env.act.to_numpy()[0]).max()),
            "pairs": pairs}
# ======================================================================================


class Energy:
    """Energy of a body in double precision, from the simulator's own body arrays."""

    def __init__(self, body):
        self.D, self.n = body["d"], body["n"]
        self.m = body["mass"]
        self.sa, self.sb = body["muscle_a"], body["muscle_b"]
        self.srest, self.sk, self.sc = body["muscle_rest"], body["muscle_k"], body["muscle_c"]
        self.sscale = body["spring_scale"]
        self.tn, self.mi, self.vol0 = body["elements"], body["dm_inv"], body["rest_volume"]
        self.mu, self.lam = body["mu"], body["lam"]
        self.alpha_v = 1.0 + self.mu / self.lam
        self.gk = body["ground_k"]
        self.dt = body["dt"]
        self.coll = body["self_contact"]
        if self.coll:
            self.samp_node, self.samp_w = body["sample_node"], body["sample_w"]
            self.dhat, self.kappa = body["barrier_band"], body["kappa"]

    def defgrad(self, X):
        P = X[self.tn]                                              # (K, D+1, D)
        E = np.transpose(P[:, 1:, :] - P[:, :1, :], (0, 2, 1))      # column j = edge j
        return E @ self.mi

    def material(self, X):
        """Stable neo-Hookean energy without the log term, zero at rest; also the volume ratios J."""
        F = self.defgrad(X)
        J = np.linalg.det(F)
        psi = 0.5 * self.mu * ((F * F).sum((1, 2)) - self.D) + 0.5 * self.lam * (J - self.alpha_v) ** 2 \
            - self.mu ** 2 / (2 * self.lam)
        return float((self.vol0 * psi).sum()), J

    def material_force(self, X):
        F = self.defgrad(X)
        J = np.linalg.det(F)
        try:
            cof = J[:, None, None] * np.transpose(np.linalg.inv(F), (0, 2, 1))
        except np.linalg.LinAlgError:          # a collapsed element: explicit cofactor matrix
            D = self.D
            cof = np.empty_like(F)
            for i in range(D):
                for j in range(D):
                    mnr = np.delete(np.delete(F, i, 1), j, 2)
                    cof[:, i, j] = (-1) ** (i + j) * np.linalg.det(mnr)
        Pk = self.mu * F + (self.lam * (J - self.alpha_v))[:, None, None] * cof
        H = -self.vol0[:, None, None] * (Pk @ np.transpose(self.mi, (0, 2, 1)))
        f = np.zeros((self.n, self.D))
        for c in range(self.D):
            np.add.at(f, self.tn[:, c + 1], H[:, :, c])
        np.add.at(f, self.tn[:, 0], -H.sum(2))
        return f

    def muscles(self, X, V):
        """Elastic energy of the muscles at command 0, their elastic force and their damping force."""
        d = X[self.sb] - X[self.sa]
        cur = np.sqrt((d * d).sum(1) + 1e-9)
        nrm = d / cur[:, None]
        ext = cur - self.srest
        e = 0.5 * self.sscale * (self.sk * ext * ext).sum()
        f_el = np.zeros((self.n, self.D))
        f_dmp = np.zeros((self.n, self.D))
        mag_el = self.sscale * self.sk * ext
        np.add.at(f_el, self.sa, nrm * mag_el[:, None])
        np.add.at(f_el, self.sb, -nrm * mag_el[:, None])
        if V is not None:
            rel = ((V[self.sb] - V[self.sa]) * nrm).sum(1)
            mag_d = self.sscale * self.sc * rel
            np.add.at(f_dmp, self.sa, nrm * mag_d[:, None])
            np.add.at(f_dmp, self.sb, -nrm * mag_d[:, None])
        return float(e), f_el, f_dmp

    def floor(self, X):
        """Conservative part of the floor penalty (its damping and friction remove energy)."""
        up = X[:, self.D - 1]
        p = np.maximum(FLOOR - up, 0.0)
        e = float((self.m * self.gk * (0.5 * p * p + p ** 3 / (3 * FLOOR))).sum())
        f = np.zeros_like(X)
        f[:, self.D - 1] = self.m * self.gk * (p + p * p / FLOOR)
        return e, f

    def barrier(self, X, pairs):
        """Self-contact barrier over the pair list the simulator itself built."""
        if not self.coll or pairs is None or len(pairs) == 0:
            return 0.0, np.zeros_like(X)
        a, bq = pairs[:, 0], pairs[:, 1]
        pa = np.einsum("pk,pkd->pd", self.samp_w[a], X[self.samp_node[a]])
        pb = np.einsum("pk,pkd->pd", self.samp_w[bq], X[self.samp_node[bq]])
        wv = pa - pb
        d = np.sqrt((wv * wv).sum(1) + 1e-12)
        act = d < self.dhat
        dd = d[act]
        e = float((self.kappa * -(dd - self.dhat) ** 2 * np.log(dd / self.dhat)).sum())
        mag = 2.0 * (dd - self.dhat) * np.log(dd / self.dhat) + (dd - self.dhat) ** 2 / dd
        fv = wv[act] * (self.kappa * mag / dd)[:, None]
        f = np.zeros_like(X)
        for k in range(self.D):
            np.add.at(f, self.samp_node[a[act], k], self.samp_w[a[act], k][:, None] * fv)
            np.add.at(f, self.samp_node[bq[act], k], -self.samp_w[bq[act], k][:, None] * fv)
        return e, f


def kinetic_split_and_momentum(X, V, F_internal, m, KE, nT, dt, body):
    """Kinetic energy split into the motion of the centre of mass, rigid rotation and the rest, and the
    momentum series of the run, per step, in double precision.

    KE_rot is the energy of the rigid rotation that best fits the velocities about the centre of mass
    (mass-weighted least squares over the D(D-1)/2 rotation generators); KE_def = KE - KE_trans - KE_rot
    is non-negative because the fit is an orthogonal projection in the mass-weighted inner product.
    Momentum: P = sum m v; Fint_sum and Fint_abs are the sum and the summed magnitude of the internal forces
    (muscles with their dampers, material, self-contact), which cancel by Newton's third law; mom_res is
    P(t+1) - P(t) - dt (-drag P(t) - M g e_up), the free-flight momentum balance; airborne marks the steps
    in which the floor pushes on no node (the floor's own force law, with its damper); w_drag is the
    work of the drag over the step."""
    T = X.shape[0] - 1
    D = X.shape[2]
    up = D - 1
    Mtot = float(m.sum())
    drag, gk, gc = body["drag"], body["ground_k"], body["ground_c"]
    eup = np.zeros(D); eup[up] = 1.0
    P = np.full((T + 1, D), np.nan); Fs = np.full((T + 1, D), np.nan); Fa = np.full(T + 1, np.nan)
    E = {k: np.full(T + 1, np.nan) for k in ("KE_trans", "KE_rot", "KE_def", "airborne", "w_drag")}
    gens = [(i, j) for i in range(D) for j in range(i + 1, D)]
    for t in range(nT):
        x, v = X[t], V[t]
        P[t] = (m[:, None] * v).sum(0)
        vc = P[t] / Mtot; xc = (m[:, None] * x).sum(0) / Mtot
        u = v - vc; r = x - xc
        E["KE_trans"][t] = 0.5 * Mtot * float(vc @ vc)
        # generator (i, j) of a rotation moves component i by -r_j and component j by +r_i
        A = np.zeros((len(r) * D, len(gens)))
        for c, (i, j) in enumerate(gens):
            col = np.zeros_like(r); col[:, i] = -r[:, j]; col[:, j] = r[:, i]; A[:, c] = (col * np.sqrt(m)[:, None]).ravel()
        b = (u * np.sqrt(m)[:, None]).ravel()
        w, *_ = np.linalg.lstsq(A, b, rcond=None)
        fit = A @ w
        E["KE_rot"][t] = 0.5 * float(fit @ fit)
        E["KE_def"][t] = KE[t] - E["KE_trans"][t] - E["KE_rot"][t]
        if t < len(F_internal):
            Fs[t] = F_internal[t].sum(0); Fa[t] = float(np.linalg.norm(F_internal[t], axis=1).sum())
        depth = FLOOR - x[:, up]; pen = np.maximum(depth, 0.0)
        normal = np.maximum(gk * (depth + pen * pen / FLOOR) * m - gc * np.minimum(0.0, v[:, up]) * m, 0.0)
        E["airborne"][t] = float((normal <= 0).all())
        if t < T and t + 1 < nT:
            E["w_drag"][t] = float(((-drag * m[:, None] * v) * V[t + 1]).sum() * dt)
    mom_res = np.full((T + 1, D), np.nan)
    mom_res[:nT - 1] = P[1:nT] - P[:nT - 1] - dt * (-drag * P[:nT - 1] - Mtot * G * eup)
    return E, {"P": P, "Fint_sum": Fs, "Fint_abs": Fa, "mom_res": mom_res}


def increment_stats(total, ok, contact_step, tt):
    """How often, and by how much, the total energy rises from one step to the next."""
    y = total[ok]
    y = y[np.isfinite(y)]
    d = np.diff(y)
    cs = contact_step[:len(y)]
    nc = ~(cs[:-1] | cs[1:])           # increments with no self-contact at either end
    drop = float(y[0] - y[-1])
    rise = (y - np.minimum.accumulate(y)).max()
    return {"E0": float(y[0]), "E_end": float(y[-1]), "dissipated": drop,
            "max_step_increase": float(d.max()), "max_step_increase_rel_drop": float(d.max() / max(abs(drop), 1e-12)),
            "argmax_step_increase_t": float(tt[int(d.argmax()) + 1]),
            "n_increasing_steps": int((d > 0).sum()), "n_steps": int(d.size),
            "sum_positive_increments": float(d[d > 0].sum()),
            "sum_positive_increments_rel_drop": float(d[d > 0].sum() / max(abs(drop), 1e-12)),
            "max_rise_above_running_min": float(rise),
            "max_rise_above_running_min_rel_drop": float(rise / max(abs(drop), 1e-12)),
            "float32_scale": float(np.abs(y).max() * 2 ** -23),
            "max_step_increase_no_selfcontact": float(d[nc].max()) if nc.any() else None,
            "max_step_increase_no_selfcontact_rel_drop":
                float(d[nc].max() / max(abs(drop), 1e-12)) if nc.any() else None,
            "n_selfcontact_steps": int(cs.sum()),
            "sum_positive_increments_during_selfcontact": float(d[~nc][d[~nc] > 0].sum()) if (~nc).any() else 0.0}


def run(kind, d, genome_path, out_dir, cpu_threads, cache_dir):
    if kind == "champion":
        if genome_path is None:
            raise SystemExit("--kind champion needs --genome (a JSON file with the champion's 'cells')")
        g = json.loads(Path(genome_path).read_text())
        cells = g["cells"]
    else:
        cells = block_cells(d)
    t0 = time.time()
    env = build_simulator(d, cells, cpu_threads, cache_dir)
    body = body_arrays(env)
    n, up = body["n"], d - 1
    start = body["start"].astype(np.float32)        # single precision, as the simulator stores it
    v_init, flick = None, None
    if kind == "flick":
        # Lower the resting body so its lowest node is at the floor, then spin it about its centre of
        # mass in the (x, up) plane with rotational energy M g FLICK_HEIGHT.
        start[:, up] -= float(start[:, up].min()) - FLOOR
        m0 = body["mass"]
        q0 = start.astype(np.float64)
        com = (m0[:, None] * q0).sum(0) / m0.sum()
        rr = q0 - com
        inertia = float((m0 * (rr[:, 0] ** 2 + rr[:, up] ** 2)).sum())
        omega = math.sqrt(2 * m0.sum() * G * FLICK_HEIGHT / inertia)
        v_init = np.zeros((n, d))
        v_init[:, 0] = -omega * rr[:, up]
        v_init[:, up] = omega * rr[:, 0]
        flick = {"H_flick_m": FLICK_HEIGHT, "omega_rad_s": omega, "I_xu": inertia,
                 "KE_flick": 0.5 * float((m0[:, None] * v_init ** 2).sum()), "Mg_Hflick": float(m0.sum() * G * FLICK_HEIGHT),
                 "half_width_x": float(np.ptp(q0[:, 0]) / 2), "height": float(np.ptp(q0[:, up]))}
    else:
        start[:, up] += DROP_HEIGHT
    t_build = time.time() - t0
    t0 = time.time()
    r = rollout(env, start, v_init)
    t_sim = time.time() - t0

    X, V, Fsim, alpha, pairs = r["x"], r["v"], r["force"], r["step_scale"], r["pairs"]
    T = X.shape[0] - 1
    M = Energy(body)
    reb = body["rebuild_every"]
    finite = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(V).all(axis=(1, 2))
    T_ok = int(np.argmin(finite)) if not finite.all() else T + 1

    def pairs_at(t):                   # the pair list in force at step t was built at the last rebuild
        return pairs.get((t // reb) * reb)

    m = M.m
    keys = ("KE", "grav", "fem", "spring", "ground", "ipc", "vol_ratio", "n_inverted", "n_pairs", "shadow", "work_nc")
    E = {k: np.full(T + 1, np.nan) for k in keys}
    vol0_sum = M.vol0.sum()
    for t in range(min(T_ok, T + 1)):
        x, v = X[t], V[t]
        E["KE"][t] = 0.5 * (m * (v * v).sum(1)).sum()
        E["grav"][t] = (m * G * x[:, up]).sum()
        ef, J = M.material(x)
        E["fem"][t] = ef
        E["vol_ratio"][t] = (M.vol0 * J).sum() / vol0_sum
        E["n_inverted"][t] = int((J <= 0).sum())
        es, f_el, _ = M.muscles(x, None)
        E["spring"][t] = es
        eg, f_g = M.floor(x)
        E["ground"][t] = eg
        pr = pairs_at(t)
        ei, f_i = M.barrier(x, pr)
        E["ipc"][t] = ei
        E["n_pairs"][t] = 0 if pr is None else len(pr)
        if t < T and t + 1 < T_ok:
            Fc = M.material_force(x) + f_el + f_g + f_i
            Fc[:, up] -= m * G
            v1 = V[t + 1]
            U = E["grav"][t] + ef + es + eg + ei
            # energy of the semi-implicit Euler scheme (nearly conserved; the plain total wobbles at stiff contact)
            E["shadow"][t] = 0.5 * (m * (v1 * v1).sum(1)).sum() + U - 0.5 * M.dt * (v1 * Fc).sum()
            # work over the step of every force outside the potential: F_nc = m (v_{t+1} - v_t)/dt - Fc(x_t)
            Fnc = m[:, None] * (v1 - v) / M.dt - Fc
            E["work_nc"][t] = float((Fnc * v1).sum() * M.dt)
    kinetic, momentum = kinetic_split_and_momentum(X, V, Fsim, m, E["KE"], min(T_ok, T + 1), M.dt, body)
    E.update(kinetic)
    E["elastic"] = E["fem"] + E["spring"]
    E["contact"] = E["ground"] + E["ipc"]
    E["total"] = E["KE"] + E["grav"] + E["elastic"] + E["contact"]
    wcum = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(E["work_nc"][:-1]))])
    E["budget"] = E["total"] - E["total"][0] - wcum      # zero for an exact integrator

    # the conservative forces against the simulator's own (after removing the muscle dampers)
    fchk = []
    for t in np.unique(np.linspace(1, min(T_ok, T) - 1, 9).astype(int)):
        x, v = X[t], V[t]
        _, f_el, f_d = M.muscles(x, v)
        f_num = M.material_force(x) + f_el + f_d + M.barrier(x, pairs_at(t))[1]
        scale = max(np.linalg.norm(Fsim[t]), np.linalg.norm(m * G))
        fchk.append({"t": int(t), "rel_err": float(np.linalg.norm(Fsim[t] - f_num) / scale),
                     "norm": float(np.linalg.norm(Fsim[t])), "weight_norm": float(np.linalg.norm(m * G))})
    # finite-difference check of the potential's gradient at the most squashed step
    tf = int(np.nanargmax(E["fem"][:min(T_ok, T + 1)]))
    rng = np.random.default_rng(0)
    dX = rng.normal(size=X[tf].shape)
    eps = 1e-6

    def potential(x):
        return M.material(x)[0] + M.muscles(x, None)[0] + M.floor(x)[0] + M.barrier(x, pairs_at(tf))[0] \
            + (m * G * x[:, up]).sum()
    fd = (potential(X[tf] + eps * dX) - potential(X[tf] - eps * dX)) / (2 * eps)
    Fc = M.material_force(X[tf]) + M.muscles(X[tf], None)[1] + M.floor(X[tf])[1] + M.barrier(X[tf], pairs_at(tf))[1]
    Fc[:, up] -= m * G
    an = -(Fc * dX).sum()
    fdchk = {"t": tf, "fd": float(fd), "analytic": float(an), "rel_err": float(abs(fd - an) / max(abs(an), 1e-12))}

    dt = M.dt
    tt = np.arange(T + 1) * dt
    ok = slice(0, min(T_ok, T + 1))
    nT = min(T_ok, T + 1)
    contact_step = E["ipc"][:nT] > 0          # self-contact engaged: a pair in the band, or a shortened step
    if alpha is not None:
        contact_step[:-1] |= alpha[:nT - 1] < 1.0
    E["selfcontact"] = np.zeros(T + 1)
    E["selfcontact"][:nT] = contact_step
    E["alpha"] = np.ones(T + 1)
    if alpha is not None:
        E["alpha"][:min(nT, len(alpha))] = alpha[:min(nT, len(alpha))]

    nb = nT - 1
    dE = np.diff(E["total"][:nb + 1]) - np.nan_to_num(E["work_nc"][:nb])
    cap = alpha[:nb] < 1.0 if alpha is not None else np.zeros(nb, bool)
    Mgh = float(m.sum()) * G * DROP_HEIGHT
    budget = {"Mgh": Mgh, "dissipated_by_nc_forces": float(-np.nansum(E["work_nc"][:nb])),
              "residual_max_abs": float(np.nanmax(np.abs(E["budget"][:nb]))), "residual_final": float(E["budget"][nb - 1]),
              "residual_max_abs_over_Mgh": float(np.nanmax(np.abs(E["budget"][:nb])) / Mgh),
              "residual_final_over_Mgh": float(E["budget"][nb - 1] / Mgh),
              "injected_in_capped_steps": float(dE[cap].sum()), "injected_in_capped_steps_over_Mgh": float(dE[cap].sum() / Mgh),
              "n_capped_steps": int(cap.sum()), "residual_other_steps_over_Mgh": float(dE[~cap].sum() / Mgh)}
    tend = nT - 1
    late = V[max(0, tend - int(0.5 / dt)):tend + 1]
    stats = {
        "kind": kind, "dim": d, "champion": kind == "champion",
        "deviations": {"episode_s": EPISODE_S, "drop_height": 0.0 if kind == "flick" else DROP_HEIGHT,
                       "brain": "output layer set to zero, every muscle command is 0",
                       "body": "evolved body" if kind == "champion" else
                               f"block: lattice box [-{BLOCK_HALF_WIDTH[d]}, {BLOCK_HALF_WIDTH[d]}]^{d + 1}"},
        "command_max_abs": r["command_max_abs"], "flick": flick,
        "settings": {"mu": M.mu, "lambda": M.lam, "spring_scale": M.sscale, "mass_scale": MASS_SCALE[d],
                     "mass_floor": body["mass_floor"], "damping_cap": body["damping_cap"], "substeps": body["substeps"],
                     "dt_s": dt, "friction": body["friction"], "ground_k": M.gk, "ground_c": body["ground_c"],
                     "drag": body["drag"], "self_contact": M.coll, "contact_radius_m": body["contact_radius"],
                     "kappa": getattr(M, "kappa", None), "pair_rebuild_every": reb},
        "body": {"nodes": n, "muscles": int(len(M.sa)), "elements": int(len(M.tn)), "total_mass": float(m.sum()),
                 "m_min": float(m.min()), "m_max": float(m.max()), "rest_volume": float(vol0_sum), "cells": len(cells)},
        "finite": bool(finite.all()), "first_nonfinite_time": None if finite.all() else float(T_ok * dt),
        "settle": {"vol_ratio_final": float(E["vol_ratio"][tend]), "vol_ratio_min": float(np.nanmin(E["vol_ratio"][ok])),
                   "vol_ratio_max": float(np.nanmax(E["vol_ratio"][ok])),
                   "max_inverted_simplices": int(np.nanmax(E["n_inverted"][ok])),
                   "max_late_speed": float(np.linalg.norm(late, axis=-1).max()),
                   "final_KE": float(E["KE"][tend]), "min_up_ever": float(np.nanmin(X[ok][:, :, up])),
                   "final_com_up": float((m * X[tend][:, up]).sum() / m.sum()),
                   "alpha_min": None if alpha is None else float(alpha[:tend].min()),
                   "n_alpha_lt1": None if alpha is None else int((alpha[:tend] < 1).sum()),
                   "max_ipc_pairs": int(np.nanmax(E["n_pairs"][ok])), "max_ipc_energy": float(np.nanmax(E["ipc"][ok]))},
        "energy_total": increment_stats(E["total"], ok, contact_step, tt),
        "energy_scheme": increment_stats(E["shadow"][:-1], ok, contact_step, tt),
        "budget": budget, "force_check": fchk, "gradient_check": fdchk,
        "kinetic_split": {"KE_def_min": float(np.nanmin(E["KE_def"][:nT])),
                          "KE_def_min_rel_KEmax": float(np.nanmin(E["KE_def"][:nT]) / np.nanmax(E["KE"][:nT])),
                          "n_airborne_steps": int(np.nansum(E["airborne"][:nT])),
                          "first_contact_t": float(tt[int(np.argmin(E["airborne"][:nT]))]) if (E["airborne"][:nT] < 1).any() else None,
                          "internal_force_sum_max_over_Mg": float(np.nanmax(np.linalg.norm(momentum["Fint_sum"][:nT], axis=1)) / (m.sum() * G)),
                          "internal_force_sum_max_over_abs": float(np.nanmax(np.linalg.norm(momentum["Fint_sum"][:nT], axis=1)
                                                                             / np.maximum(momentum["Fint_abs"][:nT], 1e-12)))},
        "timing_s": {"build": round(t_build, 1), "sim": round(t_sim, 1)},
    }
    idx = np.unique(np.linspace(0, tend, N_FRAMES).astype(int))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}_{d}D"
    np.savez_compressed(out_dir / f"{stem}.npz", t=tt, frame_idx=idx, frames=X[idx].astype(np.float32),
                        simplexes=M.tn, mass=m, **momentum, **E)
    (out_dir / f"{stem}.json").write_text(json.dumps(stats, indent=1))
    ec = stats["energy_total"]
    print(f"[{stem}] nodes={n} elements={len(M.tn)} build={t_build:.0f}s sim={t_sim:.0f}s finite={finite.all()} "
          f"volume_final={stats['settle']['vol_ratio_final']:.3f} E0={ec['E0']:.3f} J E_end={ec['E_end']:.3f} J "
          f"force_check={max(c['rel_err'] for c in fchk):.1e} gradient_check={fdchk['rel_err']:.1e}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description="Block drop, flick and champion drop with the muscles off.")
    ap.add_argument("--kind", choices=("drop", "flick", "champion"), required=True)
    ap.add_argument("--dim", type=int, choices=(2, 3, 4, 5), required=True)
    ap.add_argument("--genome", type=Path, help="champion body: JSON with a 'cells' list (for --kind champion)")
    ap.add_argument("--out", type=Path, default=REPO / "validation" / "out")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cache", type=Path, help="Taichi kernel cache folder")
    a = ap.parse_args()
    run(a.kind, a.dim, a.genome, a.out, a.threads, a.cache)


if __name__ == "__main__":
    main()
