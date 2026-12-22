"""The loss of the inner loop: distance, the two penalties on vibrating gaits, and rolling.

Methods (Inner loop: learning); Supplementary S5. For a batch of bodies the loss is

    loss = - sum_b xbar_b(T)                                (mass-centre x at the end)
           + command_change_penalty * sum_b C_b / (T_ctrl - 1)
           + jerk_penalty * sum_b J_b / (F - 3)
           + rolling_coefficient * sum_b max(|Theta_b| - dead_zone, 0)^2   (subtract mode)

* Fast command changes: ``C_b = sum_{c >= 1} mean over driven muscles (a_c - a_{c-1})^2``.
* Jerky motion: node positions are averaged over blocks of 2 * substeps physics steps
  (60 Hz frames), taken relative to the frame's mass centre, and
  ``J_b = sum over frames f >= 3 of mean over nodes |third difference over frames|^2``;
  F is the number of frames.
* Rolling: ``Theta_b`` is the net number of turns of the body about its mass centre in the
  plane of travel and gravity (axes 0 and D-1): per node and physics step the angle change
  ``(a dc - c da) / (a^2 + c^2 + 1e-6)`` of its offset (a, c) from the mass centre, averaged
  over nodes by mass, summed over the episode and divided by 2 pi.

The penalties shape learning only. In the rolling-penalised runs the rolling term is also
subtracted from fitness (``_selection_fitness``); the jerk terms never are. Accumulators are
zeroed outside the tape; each kernel adds with atomics over flat index ranges.
"""
import math
from functools import cached_property

import numpy as np
import taichi as ti


class Penalties:
    """Mixin of ``Simulator``: loss kernels and the host-side rolling measures."""

    @cached_property
    def _loss_k(self):
        """loss += -(mass-centre x of every body at the end of the episode)."""
        x, mass_f, tot_mass = self.x, self.mass_f, self.tot_mass
        loss = self.loss
        B, T = self.B, self.T_phys

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, n in ti.ndrange(B, n_nodes):
                loss[None] += -mass_f[b, n] * x[b, T, n][0] / tot_mass[b]
        return k

    @cached_property
    def _add_command_change_loss_k(self):
        """loss += penalty * C_b / (T_ctrl - 1) (C_b is accumulated in ``_brain_step_k``)."""
        command_change_acc, loss = self.command_change_acc, self.loss
        B, T_ctrl = self.B, self.T_ctrl
        coef = self.command_change_penalty
        denom = float(max(T_ctrl - 1, 1))

        @ti.kernel
        def k():
            for b in ti.ndrange(B):
                ti.atomic_add(loss[None], coef * command_change_acc[b] / denom)
        return k

    @cached_property
    def _jerk_frames_k(self):
        """60 Hz frames: block averages ``xbar`` of node positions and their mass centres."""
        x, node_mask = self.x, self.node_mask
        mass_f, tot_mass = self.mass_f, self.tot_mass
        xbar, fcom = self.xbar, self.fcom
        B, D = self.B, self.D
        F, K = self.jerk_frames, self.jerk_frame_len
        T_used = F * K
        invK = 1.0 / float(K)

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, f, n in ti.ndrange(B, F, n_nodes):
                xbar[b, f, n] = ti.Vector.zero(ti.f32, D)
            for b, f in ti.ndrange(B, F):
                fcom[b, f] = ti.Vector.zero(ti.f32, D)
            for b, t, n in ti.ndrange(B, T_used, n_nodes):
                if node_mask[b, n] > 0:
                    xbar[b, t // K, n] += invK * x[b, t, n]
            for b, f, n in ti.ndrange(B, F, n_nodes):
                if node_mask[b, n] > 0:
                    fcom[b, f] += (mass_f[b, n] / tot_mass[b]) * xbar[b, f, n]
        return k

    @cached_property
    def _jerk_k(self):
        """J_b += |third difference of (xbar - fcom)|^2 / n_nodes, frames f >= 3."""
        xbar, fcom, node_mask = self.xbar, self.fcom, self.node_mask
        jerk_motion_acc, n_node_f = self.jerk_motion_acc, self.n_node_f
        B = self.B

        @ti.kernel
        def k(n_f: ti.i32, n_nodes: ti.i32):
            for b, ff, n in ti.ndrange(B, n_f, n_nodes):
                if node_mask[b, n] > 0:
                    f = ff + 3
                    d3 = ((xbar[b, f, n] - fcom[b, f])
                          - 3.0 * (xbar[b, f - 1, n] - fcom[b, f - 1])
                          + 3.0 * (xbar[b, f - 2, n] - fcom[b, f - 2])
                          - (xbar[b, f - 3, n] - fcom[b, f - 3]))
                    ti.atomic_add(jerk_motion_acc[b],
                                  d3.dot(d3) / n_node_f[b])
        return k

    @cached_property
    def _add_jerk_loss_k(self):
        """loss += penalty * J_b / (F - 3)."""
        jerk_motion_acc, loss = self.jerk_motion_acc, self.loss
        B = self.B
        coef = self.jerk_penalty
        denom = float(max(self.jerk_frames - 3, 1))

        @ti.kernel
        def k():
            for b in ti.ndrange(B):
                ti.atomic_add(loss[None], coef * jerk_motion_acc[b] / denom)
        return k

    @cached_property
    def _turns_k(self):
        """Net turns (in radians) in the plane of travel and gravity, into ``turn_acc``."""
        x, node_mask = self.x, self.node_mask
        mass_f, tot_mass = self.mass_f, self.tot_mass
        turn_com, turn_acc = self.turn_com, self.turn_acc
        B, D, T = self.B, self.D, self.T_phys
        up = self.D - 1
        EPS = 1e-6

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, t in ti.ndrange(B, T + 1):
                turn_com[b, t] = ti.Vector.zero(ti.f32, D)
            for b, t, n in ti.ndrange(B, T + 1, n_nodes):
                if node_mask[b, n] > 0:
                    turn_com[b, t] += (mass_f[b, n] / tot_mass[b]) * x[b, t, n]
            for b, tt, n in ti.ndrange(B, T, n_nodes):
                if node_mask[b, n] > 0:
                    t = tt + 1
                    r  = x[b, t, n]     - turn_com[b, t]
                    rp = x[b, t - 1, n] - turn_com[b, t - 1]
                    a  = r[0];  c  = r[up]
                    ap = rp[0]; cp = rp[up]
                    adot = a - ap
                    cdot = c - cp
                    dtheta = (a * cdot - c * adot) / (a * a + c * c + EPS)
                    ti.atomic_add(turn_acc[b],
                                  (mass_f[b, n] / tot_mass[b]) * dtheta)
        return k

    @cached_property
    def _add_rolling_loss_k(self):
        """loss += c * max(|Theta| - dead_zone, 0)^2, Theta in turns."""
        turn_acc, loss = self.turn_acc, self.loss
        B = self.B
        coef = self.rolling_coefficient
        theta0 = self.rolling_dead_zone
        inv2pi = 1.0 / (2.0 * math.pi)

        @ti.kernel
        def k():
            for b in ti.ndrange(B):
                theta = turn_acc[b] * inv2pi
                ex = ti.abs(theta) - theta0
                rel = ti.max(ex, 0.0)
                ti.atomic_add(loss[None], coef * rel * rel)
        return k

    @cached_property
    def _turns_planes_k(self):
        """Diagnostics: net turns in every plane (p, D-1); needs ``turn_com`` from
        ``_turns_k``. Plane 0 repeats ``turn_acc``."""
        x, node_mask = self.x, self.node_mask
        mass_f, tot_mass = self.mass_f, self.tot_mass
        turn_com, turn_planes = self.turn_com, self.turn_planes
        B, T = self.B, self.T_phys
        P = self.n_turn_planes
        up = self.D - 1
        EPS = 1e-6

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, tt, n in ti.ndrange(B, T, n_nodes):
                if node_mask[b, n] > 0:
                    t = tt + 1
                    r  = x[b, t, n]     - turn_com[b, t]
                    rp = x[b, t - 1, n] - turn_com[b, t - 1]
                    w  = mass_f[b, n] / tot_mass[b]
                    c  = r[up]
                    cp = rp[up]
                    cdot = c - cp
                    for p in ti.static(range(P)):
                        a  = r[p]
                        ap = rp[p]
                        adot = a - ap
                        dtheta = (a * cdot - c * adot) / (a * a + c * c + EPS)
                        ti.atomic_add(turn_planes[b, p], w * dtheta)
        return k

    @cached_property
    def _turns_abs_k(self):
        """Diagnostics: sum of |angle change| per plane (equals |net turns| for a steady roll,
        larger for rocking)."""
        x, node_mask = self.x, self.node_mask
        mass_f, tot_mass = self.mass_f, self.tot_mass
        turn_com, turn_abs_planes = self.turn_com, self.turn_abs_planes
        B, T = self.B, self.T_phys
        P = self.n_turn_planes
        up = self.D - 1
        EPS = 1e-6

        @ti.kernel
        def k(n_nodes: ti.i32):
            for b, tt, n in ti.ndrange(B, T, n_nodes):
                if node_mask[b, n] > 0:
                    t = tt + 1
                    r  = x[b, t, n]     - turn_com[b, t]
                    rp = x[b, t - 1, n] - turn_com[b, t - 1]
                    w  = mass_f[b, n] / tot_mass[b]
                    c  = r[up]
                    cp = rp[up]
                    cdot = c - cp
                    for p in ti.static(range(P)):
                        a  = r[p]
                        ap = rp[p]
                        adot = a - ap
                        dtheta = (a * cdot - c * adot) / (a * a + c * c + EPS)
                        ti.atomic_add(turn_abs_planes[b, p], w * ti.abs(dtheta))
        return k

    # -------------------------------------------------------- host side
    def _zero_turn_accumulators(self):
        """Zero the turn accumulators (outside the tape, before an episode)."""
        if self.rolling_on:
            self.turn_acc.fill(0)
            self.turn_planes.fill(0)
            self.turn_abs_planes.fill(0)

    def _measure_turn_planes(self, n_nodes):
        """After an episode: fill the per-plane diagnostics (no gradient)."""
        if not self.rolling_on:
            return
        self.turn_planes.fill(0)
        self._turns_planes_k(n_nodes)
        self.turn_abs_planes.fill(0)
        self._turns_abs_k(n_nodes)

    def _read_turns(self):
        """Net turns Theta of every body in the last episode (None when rolling is off)."""
        if not self.rolling_on:
            return None
        inv2pi = 1.0 / (2.0 * math.pi)
        return self.turn_acc.to_numpy() * inv2pi

    def _read_turns_all(self, n_nodes=None):
        """(Theta, turns per plane (B, D-1), absolute turns per plane), or Nones."""
        if not self.rolling_on:
            return None, None, None
        if n_nodes is not None:
            self._measure_turn_planes(n_nodes)
        inv2pi = 1.0 / (2.0 * math.pi)
        pl = self.turn_planes.to_numpy() * inv2pi
        apl = self.turn_abs_planes.to_numpy() * inv2pi
        used = self.turn_acc.to_numpy() * inv2pi
        return used, pl, apl

    def _rolling_penalty_values(self, theta):
        """c * max(|Theta| - dead_zone, 0)^2 per body (zeros unless mode "subtract")."""
        B = self.B
        if self.rolling_penalty != "subtract" or theta is None:
            return np.zeros(B, dtype=np.float64)
        th = np.abs(np.asarray(theta, dtype=np.float64))
        rel = np.maximum(th - self.rolling_dead_zone, 0.0)
        return self.rolling_coefficient * rel * rel

    def _selection_fitness(self, raw_disp, theta):
        """Fitness: the distance, minus the rolling penalty in mode "subtract" (so it can be
        negative). Used for the best-of-learning snapshot and the extra scoring episode."""
        if self.rolling_penalty != "subtract":
            return list(raw_disp)
        d = np.asarray(raw_disp, dtype=np.float64)
        return [float(v) for v in (d - self._rolling_penalty_values(theta))]
