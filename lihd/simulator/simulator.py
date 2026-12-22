"""The N-dimensional differentiable soft-body simulator, with its brains and learning loop.

Methods (The simulator; Inner loop: learning); Supplementary S4, S5, S9-S12.

``Simulator`` holds a batch of B bodies of one dimension D (2 to 5 in the paper; the code is
written for any D >= 2) and one brain per body. It can

* run one episode forward and backward through Taichi's automatic differentiation and train
  every brain by normalised gradient steps (``train``, from ``lihd.learning.train``);
* replay an episode without gradients, recording frames (``render_rollout``).

Conventions. Axis 0 is the direction of travel; the last axis (D-1) is up and gravity
(9.8 m s^-2) acts along it. The ground is the plane x_up = 0.014 m. Units are metres,
the simulator's mass unit and seconds; node masses are the mesh masses times the mass scale.
The brain acts 120 times a second; each control step has ``substeps`` physics steps (12 in the
reported runs, so dt = 1/1440 s). Distance (fitness before any penalty) is the travel of the
mass centre along axis 0 over the episode (10 s in the reported runs).

Memory layout. Every time-indexed field has the batch first, (B, T+1, N); the whole history
of positions and velocities is stored so the backward pass can run. Body sizes are padded up
to multiples of the ``padding`` granularities so that compiled kernels can be reused; padded
slots are masked. Loops run over the real maxima.

The class is assembled from mixins, one per topic: ``Material`` (elements), ``SelfContact``,
``Integration`` (muscles, ground, friction, time step), and from ``lihd.learning``: ``Brain``,
``Penalties``, ``Optimiser``, ``Training`` and ``ExtraScoring``. All kernels are closures
built lazily on first use (``cached_property``), so no ``@ti.data_oriented`` is needed.

Taichi must be initialised (``ti.init``) before a ``Simulator`` is built; each simulator
allocates new fields, so re-initialise Taichi between simulators of different shapes.
"""
import logging
import math

import numpy as np
import taichi as ti
from functools import cached_property

from lihd.learning.brain import Brain, N_CLOCK
from lihd.learning.optimiser import Optimiser
from lihd.learning.penalties import Penalties
from lihd.learning.scoring import ExtraScoring
from lihd.learning.train import Training

from .body_mesh import body_arrays, build_bodies
from .contact_self import SelfContact
from .integrate import Integration
from .material import Material

log = logging.getLogger(__name__)

# Padding granularities of the reported runs (2D runs used node 32 and spring 128).
DEFAULT_PADDING = dict(node=64, spring=1536, simplex=256, msd=4, sp=256)


def mass_floor_waterfill(m, alpha):
    """Raise every node mass to at least ``alpha`` times the mean node mass, taking the added
    mass from the heavier nodes in proportion to their excess over the floor, so that the
    total is unchanged (Supplementary S9, mass floor). A body with no node below the floor is
    returned unchanged. Returns a float64 array."""
    m = np.asarray(m, np.float64).copy()
    if m.size == 0 or alpha <= 0.0:
        return m
    tot = m.sum()
    floor = alpha * (tot / m.size)
    below = m < floor
    if not below.any():
        return m
    donor = m > floor
    deficit = float((floor - m[below]).sum())
    cap = float((m[donor] - floor).sum())
    m[below] = floor
    if deficit <= cap + 1e-30 and cap > 0.0:
        excess = m[donor] - floor
        m[donor] = m[donor] - deficit * excess / excess.sum()
    else:
        # floor too high for the heavier nodes to supply: uniform masses, same total
        m[:] = tot / m.size
    return m


class Simulator(Training, ExtraScoring, Optimiser, Penalties, Brain, Integration,
                SelfContact, Material):
    """A batch of bodies of one dimension, each with its own brain.

    Parameters (defaults are the values of the reported runs; ``spring_scale`` and
    ``mass_scale`` depend on the dimension: 20/10/5/2.5 and 0.095/0.37/1.0/4.5 for 2D-5D):

    genomes                 list of genome dicts (``{"dim": D, "cells": [...]}``), one per body
    dim                     number of spatial dimensions D
    spring_scale            s_d, multiplies muscle stiffness and damping
    mass_scale              multiplies every node mass
    episode_seconds         episode length (10 s)
    substeps                physics steps per control step (12; control at 120 Hz)
    hidden_sizes            widths of the brain's hidden layers ((512, 512, 512))
    amplitude               muscle command range, rest length times (1 +- amplitude) (0.4)
    activation_omega0       hidden units compute sin(omega0 * z) (0.5)
    clock_scale             internal clock frequency is 0.08 pi * clock_scale radians per
                            control step (0.25, i.e. 1.2 Hz)
    mu, lam                 Lamé parameters of the elastic material (1200, 4800)
    drag                    drag per unit mass, force -drag * m * v (1.0)
    friction                static friction coefficient, per horizontal axis (1.5)
    ground_stiffness        ground stiffness per unit mass (24000 s^-2)
    ground_damping          ground damping per unit mass (240 s^-1)
    self_contact_radius     contact radius; the barrier acts below twice this distance (0.12 m)
    self_contact_stiffness  barrier stiffness kappa (400)
    mass_floor              minimum node mass as a fraction of the body's mean (0.08)
    damping_cap             cap on each node's muscle damping rate times dt (1.5)
    command_change_penalty  weight of the penalty on fast command changes (10000)
    jerk_penalty            weight of the penalty on jerky node motion (16000)
    rolling_penalty         "off" (main runs) or "subtract" (rolling-penalised runs)
    rolling_coefficient     c in the subtracted c * max(|Theta| - dead_zone, 0)^2 (6.0)
    rolling_dead_zone       turns below which rolling is free (0.0)
    padding                 dict of padding granularities (node, spring, simplex, msd, sp);
                            "sp" sizes the self-contact hash and changes the physics, keep 256
    count_stick             add the stuck-contact fraction to the extra scoring episode
    kernel_cache_dir        folder for generated kernel source (see ``codegen``)

    Call ``init_weights(seed=0)`` for new brains (or ``set_brain`` to load one), then
    ``train(...)`` or ``render_rollout(...)``.
    """

    def __init__(self, genomes, dim, *, spring_scale, mass_scale,
                 episode_seconds=10.0, substeps=12, hidden_sizes=(512, 512, 512),
                 amplitude=0.4, activation_omega0=0.5, clock_scale=0.25,
                 mu=1200.0, lam=4800.0, drag=1.0, friction=1.5,
                 ground_stiffness=24000.0, ground_damping=240.0,
                 self_contact_radius=0.12, self_contact_stiffness=400.0,
                 mass_floor=0.08, damping_cap=1.5,
                 command_change_penalty=10000.0, jerk_penalty=16000.0,
                 rolling_penalty="off", rolling_coefficient=6.0, rolling_dead_zone=0.0,
                 padding=None, count_stick=True, kernel_cache_dir=None):
        self.D = int(dim)
        self.substeps = int(substeps)
        self.T_ctrl = int(round(episode_seconds * 120))     # control steps per episode
        self.T_phys = self.T_ctrl * self.substeps          # physics steps per episode
        self.dt = (1.0 / 120.0) / self.substeps
        self.hidden_sizes = [int(v) for v in hidden_sizes]
        self.hidden = self.hidden_sizes[0]
        self.n_extra = len(self.hidden_sizes) - 1
        self.h_out = self.hidden_sizes[-1]
        self.count_stick = bool(count_stick)
        self.activation_omega0 = float(activation_omega0)
        self.clock_scale = float(clock_scale)
        self.mu = float(mu)
        self.lam = float(lam)
        self.drag = float(drag)
        self.spring_scale = float(spring_scale)
        self.friction = float(friction)
        self.amplitude = float(amplitude)
        self.command_change_penalty = float(command_change_penalty)
        self.jerk_penalty = float(jerk_penalty)
        # jerk is measured on 60 Hz frames: block averages of 2 * substeps physics steps
        self.jerk_frame_len = 2 * self.substeps
        self.jerk_frames = self.T_phys // self.jerk_frame_len
        if self.jerk_penalty > 0 and self.jerk_frames < 4:
            raise ValueError(f"the jerk penalty needs at least 4 frames of 60 Hz; got "
                             f"{self.jerk_frames} (episode too short)")
        self.rolling_penalty = str(rolling_penalty).lower()
        if self.rolling_penalty not in ("off", "subtract"):
            raise ValueError(f"rolling_penalty must be 'off' or 'subtract', got {rolling_penalty!r}")
        self.rolling_coefficient = float(rolling_coefficient)
        self.rolling_dead_zone = float(rolling_dead_zone)
        self.rolling_on = self.rolling_penalty == "subtract" and self.rolling_coefficient > 0
        # turns are always measured in the plane of travel and gravity (axes 0 and D-1);
        # the other gravity-containing planes (p, D-1) are recorded for diagnostics
        self.n_turn_planes = max(self.D - 1, 1)
        self.clock_omega = 0.08 * math.pi * self.clock_scale
        self.mass_scale = float(mass_scale)
        self._inversion_stiffness = 0.0      # inversion barrier off (see material.py)
        self._inversion_j0 = 0.3
        self.self_contact_radius = float(self_contact_radius)
        self.self_contact_stiffness = float(self_contact_stiffness)
        self.ground_stiffness = float(ground_stiffness)
        self.ground_damping = float(ground_damping)
        self.damping_cap = float(damping_cap)
        self.mass_floor = float(mass_floor)
        self.contact_band = 2.0 * self.self_contact_radius
        self.kernel_cache_dir = kernel_cache_dir

        bodies = build_bodies(genomes, dim)
        self.B = len(bodies)
        self.n_nodes = [s.n_nodes for s in bodies]
        self.n_springs = [s.n_springs for s in bodies]
        self.n_in = [N_CLOCK + 2 * dim * s.n_nodes for s in bodies]
        self.genomes = [s.genome for s in bodies]
        self.bodies = bodies

        self._padg = dict(DEFAULT_PADDING)
        if padding:
            self._padg.update({k: int(v) for k, v in padding.items() if v and int(v) > 0})
        _r = lambda v, g: -(-int(v) // g) * g
        self.Nmax = _r(max(s.n_nodes for s in bodies), self._padg["node"])
        self.Smax = _r(max(s.n_springs for s in bodies), self._padg["spring"])
        self.Kmax = max(s.n_simplexes for s in bodies)
        if self.Kmax > 0:
            self.Kmax = _r(self.Kmax, self._padg["simplex"])
        self.n_in_max = N_CLOCK + 2 * dim * self.Nmax

        self._MSD = 1
        self._compute_adjacency(bodies)
        # 2D-4D learn with one fused kernel per physics step; 5D and up with separate
        # element, self-contact and generated node kernels
        self.fused_substeps = self.D in (2, 3, 4)
        self._prepare_contact_samples(bodies)

        self._alloc()
        self._load(bodies, mass_scale)

        self._self_contact = self._self_contact_hooks()
        self._substep = self._substep_hooks() if self.fused_substeps else None

    # ---------------------------------------------------------------- set-up
    def _compute_adjacency(self, bodies):
        """For every node, its muscles (index and sign: +1 if the node is the muscle's first
        end) padded to the largest muscle count per node, for the per-node gather kernels."""
        B = self.B
        spr_lists = [[[] for _ in range(self.Nmax)] for _ in range(B)]
        for b, s in enumerate(bodies):
            arr = body_arrays(s)
            sa, sb = arr["sa"], arr["sb"]
            srest = arr["srest"]
            for si in range(s.n_springs):
                if srest[si] > 0.0:
                    spr_lists[b][int(sa[si])].append((si, 1.0))
                    spr_lists[b][int(sb[si])].append((si, -1.0))

        self._MSD = max(1, max((len(spr_lists[b][n]) for b in range(B)
                                for n in range(self.Nmax)), default=1))
        _gm = self._padg["msd"]
        self._MSD = -(-self._MSD // _gm) * _gm

        MSD, N = self._MSD, self.Nmax
        self._nsp_cnt = np.zeros((B, N), np.int32)
        self._nsp_idx = np.zeros((B, N, MSD), np.int32)
        self._nsp_sgn = np.zeros((B, N, MSD), np.float32)
        for b in range(B):
            for n in range(N):
                lst = spr_lists[b][n]
                self._nsp_cnt[b, n] = len(lst)
                for j, (si, sg) in enumerate(lst):
                    self._nsp_idx[b, n, j] = si
                    self._nsp_sgn[b, n, j] = sg

    def _alloc(self):
        """Allocate every Taichi field (sizes fixed by the padded batch maxima)."""
        B, T, N, S, K, H, D = (
            self.B, self.T_phys, self.Nmax, self.Smax,
            self.Kmax, self.hidden, self.D,
        )
        Tc = self.T_ctrl
        n_in = self.n_in_max

        # state history, batch first
        self.x     = ti.Vector.field(D, ti.f32, shape=(B, T + 1, N), needs_grad=True)
        self.v     = ti.Vector.field(D, ti.f32, shape=(B, T + 1, N), needs_grad=True)
        self.force = ti.Vector.field(D, ti.f32, shape=(B, T,     N), needs_grad=True)

        # brain intermediates (pre-activations kept separately for the adjoint)
        self.com   = ti.Vector.field(D, ti.f32, shape=(B, Tc + 1), needs_grad=True)
        self.vcom  = ti.Vector.field(D, ti.f32, shape=(B, Tc),     needs_grad=True)
        self.hid   = ti.field(ti.f32, shape=(B, Tc, H), needs_grad=True)
        self.act   = ti.field(ti.f32, shape=(B, Tc, S), needs_grad=True)
        self.hpre  = ti.field(ti.f32, shape=(B, Tc, H), needs_grad=True)
        self.apre  = ti.field(ti.f32, shape=(B, Tc, S), needs_grad=True)

        self.loss = ti.field(ti.f32, shape=(), needs_grad=True)
        self.cx0  = ti.field(ti.f32, shape=(B,))
        self.xfinal0 = ti.field(ti.f32, shape=(B, N))

        # penalty accumulators, allocated only when the penalty is on
        if self.command_change_penalty > 0:
            self.command_change_acc = ti.field(ti.f32, shape=(B,), needs_grad=True)
            self.n_act_f  = ti.field(ti.f32, shape=(B,))
        if self.jerk_penalty > 0:
            self.n_node_f = ti.field(ti.f32, shape=(B,))
            self.jerk_motion_acc = ti.field(ti.f32, shape=(B,), needs_grad=True)
            self.xbar = ti.Vector.field(D, ti.f32, shape=(B, self.jerk_frames, N),
                                        needs_grad=True)
            self.fcom = ti.Vector.field(D, ti.f32, shape=(B, self.jerk_frames),
                                        needs_grad=True)
        if self.rolling_on:
            self.turn_com = ti.Vector.field(D, ti.f32, shape=(B, T + 1), needs_grad=True)
            self.turn_acc = ti.field(ti.f32, shape=(B,), needs_grad=True)
            self.turn_planes = ti.field(ti.f32, shape=(B, self.n_turn_planes),
                                        needs_grad=True)
            self.turn_abs_planes = ti.field(ti.f32, shape=(B, self.n_turn_planes))

        # brain weights, one brain per body
        self.W1 = ti.field(ti.f32, shape=(B, H,    n_in), needs_grad=True)
        self.b1 = ti.field(ti.f32, shape=(B, H),          needs_grad=True)
        self.W2 = ti.field(ti.f32, shape=(B, S, self.h_out), needs_grad=True)
        self.b2 = ti.field(ti.f32, shape=(B, S),          needs_grad=True)
        if self.n_extra:
            hs = self.hidden_sizes
            self.W1x   = [ti.field(ti.f32, shape=(B, hs[i + 1], hs[i]),
                                   needs_grad=True) for i in range(self.n_extra)]
            self.b1x   = [ti.field(ti.f32, shape=(B, hs[i + 1]),
                                   needs_grad=True) for i in range(self.n_extra)]
            self.hprex = [ti.field(ti.f32, shape=(B, Tc, hs[i + 1]),
                                   needs_grad=True) for i in range(self.n_extra)]
            self.hidx  = [ti.field(ti.f32, shape=(B, Tc, hs[i + 1]),
                                   needs_grad=True) for i in range(self.n_extra)]

        # body data (constant during an episode)
        self.x0        = ti.Vector.field(D, ti.f32, shape=(B, N))
        self.mass_f    = ti.field(ti.f32,           shape=(B, N))
        self.rest_rel  = ti.Vector.field(D, ti.f32, shape=(B, N))
        self.node_mask = ti.field(ti.f32,           shape=(B, N))
        self.tot_mass  = ti.field(ti.f32,           shape=(B,))
        # per-body input scales of the brain: 1 / length and 1 / speed
        self.obs_dscale_inv = ti.field(ti.f32, shape=(B,))
        self.obs_vscale_inv = ti.field(ti.f32, shape=(B,))

        self.sa        = ti.field(ti.i32, shape=(B, S))
        self.sb        = ti.field(ti.i32, shape=(B, S))
        self.srest     = ti.field(ti.f32, shape=(B, S))
        self.sstiff    = ti.field(ti.f32, shape=(B, S))
        self.sdamp     = ti.field(ti.f32, shape=(B, S))
        self.act_mask  = ti.field(ti.f32, shape=(B, S))
        self.spr_mask  = ti.field(ti.f32, shape=(B, S))

        self.tn        = ti.field(ti.i32, shape=(B, K, D + 1))
        self.dm_inv    = ti.Matrix.field(D, D, ti.f32, shape=(B, K))
        self.rest_vol  = ti.field(ti.f32,           shape=(B, K))

        MSD = self._MSD
        self.nsp_cnt = ti.field(ti.i32, shape=(B, N))
        self.nsp_idx = ti.field(ti.i32, shape=(B, N, MSD))
        self.nsp_sgn = ti.field(ti.f32, shape=(B, N, MSD))

        # pairs of nodes joined by a muscle (excluded from self-contact)
        self.bonded = ti.field(ti.i32, shape=(B, N, N))

        # self-contact: samples, spatial hash, pair list, step factor
        SP, Cc, G = self.SPmax, self.bucket_capacity, self.hash_size
        self.samp_node = ti.field(ti.i32, shape=(B, SP, D))
        self.samp_w    = ti.field(ti.f32, shape=(B, SP, D))
        self.samp_cnt  = ti.field(ti.i32, shape=(B,))
        self.grid_cnt  = ti.field(ti.i32, shape=(B, G))
        self.grid_nodes= ti.field(ti.i32, shape=(B, G, Cc))
        self.grid_ovf  = ti.field(ti.i32, shape=())
        PM = self.pair_capacity
        self.pair_a    = ti.field(ti.i32, shape=(B, PM))
        self.pair_b    = ti.field(ti.i32, shape=(B, PM))
        self.pair_cnt  = ti.field(ti.i32, shape=(B,))
        self.samp_pos  = ti.Vector.field(D, ti.f32, shape=(B, SP))
        self.alpha     = ti.field(ti.f32, shape=(B, self.T_phys))

        # optimiser state: best weights so far and the momentum buffers
        Ho = self.h_out
        self.gsq_f  = ti.field(ti.f64, shape=(B,))
        self.usq_f  = ti.field(ti.f64, shape=(B,))
        self.ginv_f = ti.field(ti.f32, shape=(B,))
        self.step_f = ti.field(ti.f32, shape=(B,))
        self.imp_f  = ti.field(ti.i32, shape=(B,))
        self.bW1 = ti.field(ti.f32, shape=(B, H, n_in))
        self.bb1 = ti.field(ti.f32, shape=(B, H))
        self.bW2 = ti.field(ti.f32, shape=(B, S, Ho))
        self.bb2 = ti.field(ti.f32, shape=(B, S))
        self.uW1 = ti.field(ti.f32, shape=(B, H, n_in))
        self.ub1 = ti.field(ti.f32, shape=(B, H))
        self.uW2 = ti.field(ti.f32, shape=(B, S, Ho))
        self.ub2 = ti.field(ti.f32, shape=(B, S))
        if self.n_extra:
            hs = self.hidden_sizes
            self.bW1x = [ti.field(ti.f32, shape=(B, hs[i + 1], hs[i]))
                         for i in range(self.n_extra)]
            self.bb1x = [ti.field(ti.f32, shape=(B, hs[i + 1]))
                         for i in range(self.n_extra)]
            self.uW1x = [ti.field(ti.f32, shape=(B, hs[i + 1], hs[i]))
                         for i in range(self.n_extra)]
            self.ub1x = [ti.field(ti.f32, shape=(B, hs[i + 1]))
                         for i in range(self.n_extra)]

    def _load(self, bodies, mass_scale: float):
        """Copy the bodies into the fields: mass scale and mass floor, damping cap, the
        brain's input scales, muscle adjacency, muscle-joined pairs and contact samples."""
        B, N, S, K, D = self.B, self.Nmax, self.Smax, self.Kmax, self.D
        x0_np    = np.zeros((B, N, D),     np.float32)
        mass_np  = np.zeros((B, N),        np.float32)
        rrel_np  = np.zeros((B, N, D),     np.float32)
        nmask_np = np.zeros((B, N),        np.float32)
        tmass_np = np.zeros(B,             np.float32)

        sa_np    = np.zeros((B, S), np.int32)
        sb_np    = np.zeros((B, S), np.int32)
        srest_np = np.zeros((B, S), np.float32)
        sstiff_np= np.zeros((B, S), np.float32)
        sdamp_np = np.zeros((B, S), np.float32)
        amask_np = np.zeros((B, S), np.float32)
        smask_np = np.zeros((B, S), np.float32)

        tn_np    = np.zeros((B, K, D + 1), np.int32)
        dmi_np   = np.tile(np.eye(D, dtype=np.float32), (B, K, 1, 1))
        rvol_np  = np.zeros((B, K),        np.float32)

        for b, s in enumerate(bodies):
            arr = body_arrays(s)
            n, ns, nk = s.n_nodes, s.n_springs, s.n_simplexes

            m = arr["mass"] * mass_scale
            if self.mass_floor > 0.0 and m.size:
                m = mass_floor_waterfill(m.astype(np.float64),
                                         self.mass_floor).astype(m.dtype)
            tmass = m.sum()
            x0_np[b, :n]    = arr["x0"]
            mass_np[b, :n]  = m
            nmask_np[b, :n] = 1.0
            tmass_np[b]      = tmass
            rrel_np[b, :n]   = arr["rest_rel"]

            sa_np[b, :ns]    = arr["sa"]
            sb_np[b, :ns]    = arr["sb"]
            srest_np[b, :ns] = arr["srest"]
            sstiff_np[b,:ns] = arr["sstiff"]
            sdamp_np[b, :ns] = arr["sdamp"]
            amask_np[b, :ns] = arr["act_mask"]
            smask_np[b, :ns] = (arr["srest"] > 0).astype(np.float32)

            tn_np[b, :nk]    = arr["tn"]
            dmi_np[b, :nk]   = arr["dm_inv"]
            rvol_np[b, :nk]  = arr["rest_vol"]

        # Damping cap (Supplementary S10): node damping rate gamma_n = sum of s_d * c over
        # the node's muscles / m_n. Where gamma_n * dt exceeds the cap, the node's factor is
        # cap / (gamma_n dt); every muscle's damping is scaled by the smaller factor of its
        # two end nodes. Elastic forces are untouched.
        if self.damping_cap > 0.0:
            n_cl, ret = 0, []
            for b in range(B):
                valid = smask_np[b] > 0
                c = np.where(valid, self.spring_scale * sdamp_np[b], 0.0)
                ceff = np.zeros(N, np.float64)
                np.add.at(ceff, sa_np[b][valid], c[valid])
                np.add.at(ceff, sb_np[b][valid], c[valid])
                gdt = ceff / np.maximum(mass_np[b], 1e-12) * self.dt
                nscale = np.minimum(1.0, self.damping_cap / np.maximum(gdt, 1e-12))
                sscl = np.minimum(nscale[sa_np[b]], nscale[sb_np[b]])
                over = valid & (sscl < 1.0)
                if over.any():
                    sdamp_np[b] = (sdamp_np[b] * np.where(over, sscl, 1.0)).astype(np.float32)
                    n_cl += int(over.sum())
                ret.append(float(np.where(valid, sscl, np.nan)[valid].mean()))
            log.info("damping cap %.2f: damping reduced on %d muscles, mean retention %.1f%%",
                     self.damping_cap, n_cl, 100 * np.mean(ret))

        # Brain input scales per body (Supplementary S4): L = RMS distance of the rest nodes
        # from the rest mass centre, V = L * clock frequency (radians per control step) /
        # control step length. Positions are divided by L and velocities by V.
        active = nmask_np > 0.0
        node_cnt = np.maximum(active.sum(axis=1), 1.0)
        rrel_sqnorm = np.sum(rrel_np * rrel_np, axis=2) * active
        L_np = np.sqrt(rrel_sqnorm.sum(axis=1) / node_cnt).astype(np.float64)
        L_np = np.maximum(L_np, 1e-3)
        control_dt = self.dt * self.substeps
        V_np = np.maximum(L_np * self.clock_omega / max(control_dt, 1e-12), 1e-3)
        self.obs_dscale_inv.from_numpy((1.0 / L_np).astype(np.float32))
        self.obs_vscale_inv.from_numpy((1.0 / V_np).astype(np.float32))

        self.x0.from_numpy(x0_np)
        self.mass_f.from_numpy(mass_np)
        self.rest_rel.from_numpy(rrel_np)
        self.node_mask.from_numpy(nmask_np)
        self.tot_mass.from_numpy(tmass_np)
        self.sa.from_numpy(sa_np)
        self.sb.from_numpy(sb_np)
        self.srest.from_numpy(srest_np)
        self.sstiff.from_numpy(sstiff_np)
        self.sdamp.from_numpy(sdamp_np)
        self.act_mask.from_numpy(amask_np)
        self.spr_mask.from_numpy(smask_np)
        self.tn.from_numpy(tn_np)
        self.dm_inv.from_numpy(dmi_np)
        self.rest_vol.from_numpy(rvol_np)

        self.nsp_cnt.from_numpy(self._nsp_cnt)
        self.nsp_idx.from_numpy(self._nsp_idx)
        self.nsp_sgn.from_numpy(self._nsp_sgn)

        bonded_np = np.zeros((B, N, N), np.int32)
        for b in range(B):
            for s_i in range(S):
                if smask_np[b, s_i] > 0:
                    a, bb = int(sa_np[b, s_i]), int(sb_np[b, s_i])
                    bonded_np[b, a, bb] = 1
                    bonded_np[b, bb, a] = 1
        self.bonded.from_numpy(bonded_np)

        SP = self.SPmax
        snode_np = np.zeros((B, SP, D), np.int32)
        sw_np    = np.zeros((B, SP, D), np.float32)
        scnt_np  = np.zeros((B,), np.int32)
        for b in range(B):
            samples = self._samples[b]
            scnt_np[b] = len(samples)
            for sp, (nodes, weights) in enumerate(samples):
                nv = len(nodes)
                for a in range(D):
                    if a < nv:
                        snode_np[b, sp, a] = nodes[a]
                        sw_np[b, sp, a] = weights[a]
                    else:
                        snode_np[b, sp, a] = nodes[0]
                        sw_np[b, sp, a] = 0.0
        self.samp_node.from_numpy(snode_np)
        self.samp_w.from_numpy(sw_np)
        self.samp_cnt.from_numpy(scnt_np)
        self.alpha.fill(1.0)
        self.grid_ovf[None] = 0

        if self.command_change_penalty > 0:
            nact_np = amask_np.sum(axis=1).clip(min=1).astype(np.float32)
            self.n_act_f.from_numpy(nact_np)
        if self.jerk_penalty > 0:
            nnode_np = nmask_np.sum(axis=1).clip(min=1).astype(np.float32)
            self.n_node_f.from_numpy(nnode_np)

    # --------------------------------------------------------------- kernels
    @cached_property
    def _init_state_k(self):
        x, v, x0 = self.x, self.v, self.x0
        B, D = self.B, self.D

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, n in ti.ndrange(B, n_nodes):
                x[b, 0, n] = x0[b, n]
                v[b, 0, n] = ti.Vector.zero(ti.f32, D)
        return k

    @cached_property
    def _cx0_k(self):
        # start position of the mass centre along axis 0
        x0, mass_f, tot_mass, cx0 = self.x0, self.mass_f, self.tot_mass, self.cx0
        B = self.B

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b in ti.ndrange(B):
                cx0[b] = 0.0
            for b, n in ti.ndrange(B, n_nodes):
                cx0[b] += mass_f[b, n] * x0[b, n][0] / tot_mass[b]
        return k

    @cached_property
    def _clear_force_k(self):
        force = self.force
        B, D = self.B, self.D

        @ti.kernel
        def k(t: ti.i32, n_nodes: ti.i32):
            for b, n in ti.ndrange(B, n_nodes):
                force[b, t, n] = ti.Vector.zero(ti.f32, D)
        return k

    @cached_property
    def _clear_all_force_k(self):
        force = self.force
        B, T, D = self.B, self.T_phys, self.D

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, t, n in ti.ndrange(B, T, n_nodes):
                force[b, t, n] = ti.Vector.zero(ti.f32, D)
        return k

    @cached_property
    def _final_xslice_k(self):
        x, xfinal0 = self.x, self.xfinal0
        B, T = self.B, self.T_phys

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, n in ti.ndrange(B, n_nodes):
                xfinal0[b, n] = x[b, T, n][0]
        return k

    # -------------------------------------------------------------- episodes
    def read_distances(self):
        """Distance of each body in the last episode: final minus initial position of the
        mass centre along axis 0 (sum over the padded node axis, as in the reported runs)."""
        m_np   = self.mass_f.to_numpy()
        tm_np  = self.tot_mass.to_numpy()
        cx0_np = self.cx0.to_numpy()
        N = m_np.shape[1]
        self._final_xslice_k(N)
        xf = self.xfinal0.to_numpy()
        disps = []
        for b in range(self.B):
            cxT = (m_np[b] * xf[b]).sum()
            disps.append(float(cxT / tm_np[b]) - float(cx0_np[b]))
        return disps

    def rollout(self):
        """One episode of the learning loop: brains and physics for every control step, then
        the penalties and the loss. Differentiable when run inside ``ti.ad.Tape``.

        loss = -sum_b (final mass-centre x of body b) + command-change, jerk and rolling
        penalties (the constant start position does not change the gradient)."""
        Tc   = self.T_ctrl
        sub  = self.substeps
        Nmax = max(self.n_nodes)
        Smax = max(self.n_springs)
        Kmax = max(s.n_simplexes for s in self.bodies) if self.Kmax > 0 else 0

        self._init_state_k(Nmax)
        self._cx0_k(Nmax)
        self._clear_all_force_k(Nmax)

        for c in range(Tc):
            self._brain_step_k(c, Nmax, Smax)
            for s_idx in range(sub):
                t = c * sub + s_idx
                if self.fused_substeps:
                    self._substep(t, c, Nmax, Kmax)
                else:
                    if Kmax > 0:
                        self._fem_k(t, Kmax)
                    self._self_contact(t, Nmax)
                    self._spring_integrate_k(t, c, Nmax)

        if self.jerk_penalty > 0:
            self._jerk_frames_k(Nmax)
            self._jerk_k(self.jerk_frames - 3, Nmax)
        if self.rolling_on:
            self._turns_k(Nmax)

        self._loss_k(Nmax)
        if self.command_change_penalty > 0:
            self._add_command_change_loss_k()
        if self.jerk_penalty > 0:
            self._add_jerk_loss_k()
        if self.rolling_on:
            self._add_rolling_loss_k()

    def render_rollout(self, b: int = 0, record_every: int = 8, radius_override=None):
        """Replay one episode without gradients and record frames of body ``b``.

        Uses the separate (unfused) kernels for every dimension: brain, muscles scattered
        per muscle, elements, self-contact, time step. Returns ``(frames, com0, comT,
        distance)``: frames every ``record_every`` physics steps (dicts with ``step``,
        ``time`` and ``nodes``: position ``q`` and ``radius`` of each node), the mass centre
        at the start and the end, and the distance along axis 0. The full history stays in
        ``self.x`` (shape (B, T_phys + 1, Nmax, D))."""
        D     = self.D
        sub   = self.substeps
        Tc    = self.T_ctrl
        Nmax  = max(self.n_nodes)
        Smax  = max(self.n_springs)
        Kmax  = max(s.n_simplexes for s in self.bodies) if self.Kmax > 0 else 0
        n     = self.n_nodes[b]
        rad   = self.bodies[b].node_radius
        if radius_override is not None:
            rad = [float(radius_override)] * n

        self._init_state_k(Nmax)
        self._cx0_k(Nmax)

        frames = []

        def snap(step):
            cur = self.x.to_numpy()[b][step]
            frames.append({
                "step": step, "time": step * self.dt,
                "nodes": [{"q": [float(cur[i, k]) for k in range(D)],
                           "radius": rad[i]} for i in range(n)],
            })

        snap(0)
        step = 0
        for c in range(Tc):
            self._com_k(c, Nmax)
            self._hidden_k(c, Nmax)
            for kx in self._hidden_extra_ks:
                kx(c)
            self._command_k(c, Smax)
            for _ in range(sub):
                t = c * sub + _
                self._clear_force_k(t, Nmax)
                self._spring_k(t, c, Smax)
                if Kmax > 0:
                    self._fem_k(t, Kmax)
                self._self_contact(t, Nmax)
                self._integrate_k(t, Nmax)
                step += 1
                if step % record_every == 0:
                    snap(step)

        x_np = self.x.to_numpy()[b]
        m_np = self.mass_f.to_numpy()[b]
        tm   = float(self.tot_mass.to_numpy()[b])
        com0 = [(m_np * self.x0.to_numpy()[b, :, k]).sum() / tm for k in range(D)]
        comT = [(m_np * x_np[self.T_phys, :, k]).sum() / tm for k in range(D)]
        return frames, com0, comT, comT[0] - com0[0]
