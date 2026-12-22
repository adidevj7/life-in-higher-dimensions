"""The brain: a sine-activated multilayer perceptron per body, driven by an internal clock.

Methods (A newborn); Supplementary S4 (The brain). Every control step (120 Hz) the brain of
body b reads

* the internal clock: ``N_CLOCK = 10`` signals ``sin(omega c + 2 pi k / 10)``, k = 0..9, at
  control step c, with ``omega = 0.08 pi * clock_scale`` radians per control step
  (clock_scale 0.25: 0.02 pi rad per step, i.e. 1.2 Hz at 120 Hz);
* for every node n, its velocity relative to the mass-centre velocity divided by V_b, and its
  displacement from its rest position relative to the mass centre divided by L_b
  (``2 D`` inputs per node). L_b is the RMS rest distance of the nodes from the mass centre
  and V_b = L_b omega / (control step length) (inputs normalised per body);

and computes hidden layers ``h = sin(omega0 * (W h_prev + b))`` (omega0 = 0.5; three layers
of 512 in the reported runs) and one command per muscle,
``a = amplitude * tanh(W2 h + b2)`` (amplitude 0.4), which sets the muscle's rest length to
``l_0 (1 + a)``.

New brains (``init_weights``): first layer normal with standard deviation
``1.7 * sqrt(2 / (n_in + H))``, first-layer biases uniform in ``+-pi / (2 omega0)``, further
hidden layers uniform in ``+-sqrt(6 / fan_in) / omega0`` with biases as the first layer, and
the output layer normal with ``sqrt(2 / (H + n_muscles))``, zero bias. All draws come from one
generator seeded with ``seed`` (0 in the reported runs) in body-slot order, so a newborn's
starting weights depend on its slot and the batch, not on the run seed. Some draws are
overwritten (a plain initialisation is drawn first and then replaced); they are kept so the
stream, and hence every weight, matches the reported runs.

Kernels accumulate sums by atomic adds over flat index ranges, not in local variables, so the
adjoint kernels stay simple.
"""
import io
import math
from functools import cached_property

import numpy as np
import taichi as ti

N_CLOCK = 10      # internal clock signals (phases 2 pi k / 10)


class Brain:
    """Mixin of ``Simulator``: brain weights and kernels."""

    def init_weights(self, seed: int = 0):
        """Fresh brains for every body (see the module docstring for the rule)."""
        B, H, n_in_max = self.B, self.hidden, self.n_in_max
        Ho = self.h_out
        rng = np.random.default_rng(seed)

        W1_np = np.zeros((B, H, n_in_max), np.float32)
        b1_np = np.zeros((B, H),           np.float32)
        W2_np = np.zeros((B, self.Smax, Ho), np.float32)
        b2_np = np.zeros((B, self.Smax),   np.float32)

        for b in range(B):
            nin = self.n_in[b]
            E   = self.n_springs[b]
            W1_np[b, :, :nin] = rng.normal(0, math.sqrt(2.0 / (nin + H)),
                                            (H, nin)).astype(np.float32)
            W2_np[b, :E, :]   = rng.normal(0, math.sqrt(2.0 / (Ho + E)),
                                            (E, Ho)).astype(np.float32)

        self.W1.from_numpy(W1_np)
        self.b1.from_numpy(b1_np)
        self.W2.from_numpy(W2_np)
        self.b2.from_numpy(b2_np)

        if self.n_extra:
            for i in range(self.n_extra):
                Hin, Hout = self.hidden_sizes[i], self.hidden_sizes[i + 1]
                Wx = rng.normal(0, math.sqrt(2.0 / (Hin + Hout)),
                                (B, Hout, Hin)).astype(np.float32)
                self.W1x[i].from_numpy(Wx)
                self.b1x[i].from_numpy(np.zeros((B, Hout), np.float32))

        # sine-network initialisation: replaces W1, b1 and the further hidden layers
        w0 = max(self.activation_omega0, 1e-6)
        gain1 = 1.7
        for b in range(B):
            nin = self.n_in[b]
            W1_np[b, :, :nin] = (rng.normal(0, math.sqrt(2.0 / (nin + H)),
                                            (H, nin)) * gain1).astype(np.float32)
        b1_np = rng.uniform(-math.pi / (2 * w0), math.pi / (2 * w0),
                            (B, H)).astype(np.float32)
        self.W1.from_numpy(W1_np)
        self.b1.from_numpy(b1_np)
        for i in range(self.n_extra):
            Hin, Hout = self.hidden_sizes[i], self.hidden_sizes[i + 1]
            lim = math.sqrt(6.0 / Hin) / w0
            self.W1x[i].from_numpy(
                rng.uniform(-lim, lim, (B, Hout, Hin)).astype(np.float32))
            self.b1x[i].from_numpy(
                rng.uniform(-math.pi / (2 * w0), math.pi / (2 * w0),
                            (B, Hout)).astype(np.float32))
        return self

    @cached_property
    def _com_k(self):
        """Replay path: mass centre position and velocity at the start of control step c."""
        x, v = self.x, self.v
        mass_f, tot_mass = self.mass_f, self.tot_mass
        node_mask = self.node_mask
        com, vcom = self.com, self.vcom
        B, D, sub = self.B, self.D, self.substeps

        @ti.kernel
        def k(c: ti.i32, n_nodes: ti.i32):
            for b in ti.ndrange(B):
                com[b, c]  = ti.Vector.zero(ti.f32, D)
                vcom[b, c] = ti.Vector.zero(ti.f32, D)
            for b, n in ti.ndrange(B, n_nodes):
                if node_mask[b, n] > 0:
                    t = c * sub
                    m = mass_f[b, n] / tot_mass[b]
                    com[b, c]  += m * x[b, t, n]
                    vcom[b, c] += m * v[b, t, n]
        return k

    @cached_property
    def _hidden_k(self):
        """Replay path: inputs and the first hidden layer."""
        x, v = self.x, self.v
        com, vcom, rest_rel = self.com, self.vcom, self.rest_rel
        W1, b1, hid, hpre = self.W1, self.b1, self.hid, self.hpre
        node_mask = self.node_mask
        dscale_inv, vscale_inv = self.obs_dscale_inv, self.obs_vscale_inv
        B, H, D = self.B, self.hidden, self.D
        sub, omega = self.substeps, self.clock_omega
        omega0 = self.activation_omega0

        @ti.kernel
        def k(c: ti.i32, n_nodes: ti.i32):
            for b, h in ti.ndrange(B, H):
                hpre[b, c, h] = b1[b, h]
            # internal clock
            for b, h, kk in ti.ndrange(B, H, N_CLOCK):
                hpre[b, c, h] += W1[b, h, kk] * ti.sin(omega * c + 6.28318530 * kk / N_CLOCK)
            # node inputs: relative velocity / V and displacement / L, per axis
            for b, h, n in ti.ndrange(B, H, n_nodes):
                if node_mask[b, n] > 0:
                    t = c * sub
                    base = N_CLOCK + 2 * D * n
                    for d in range(D):
                        vrel_d = (v[b, t, n][d] - vcom[b, c][d]) * vscale_inv[b]
                        drel_d = ((x[b, t, n][d] - com[b, c][d]) - rest_rel[b, n][d]) * dscale_inv[b]
                        hpre[b, c, h] += W1[b, h, base + d]     * vrel_d
                        hpre[b, c, h] += W1[b, h, base + D + d] * drel_d
            for b, h in ti.ndrange(B, H):
                hid[b, c, h] = ti.sin(omega0 * hpre[b, c, h])
        return k

    @cached_property
    def _hidden_extra_ks(self):
        """Replay path: one kernel per further hidden layer."""
        B = self.B
        omega0 = self.activation_omega0

        def make(prev, W, bb, hpre2, hid2, Hin, Hout):
            @ti.kernel
            def k(c: ti.i32):
                for b, h in ti.ndrange(B, Hout):
                    hpre2[b, c, h] = bb[b, h]
                for b, h, j in ti.ndrange(B, Hout, Hin):
                    hpre2[b, c, h] += W[b, h, j] * prev[b, c, j]
                for b, h in ti.ndrange(B, Hout):
                    hid2[b, c, h] = ti.sin(omega0 * hpre2[b, c, h])
            return k

        return [make(self.hid if i == 0 else self.hidx[i - 1],
                     self.W1x[i], self.b1x[i], self.hprex[i], self.hidx[i],
                     self.hidden_sizes[i], self.hidden_sizes[i + 1])
                for i in range(self.n_extra)]

    @cached_property
    def _command_k(self):
        """Replay path: output layer, the muscle commands."""
        hid = self.hid if self.n_extra == 0 else self.hidx[-1]
        W2, b2, act, act_mask = self.W2, self.b2, self.act, self.act_mask
        apre = self.apre
        B, H = self.B, self.h_out
        amplitude_ = self.amplitude

        @ti.kernel
        def k(c: ti.i32, n_springs: ti.i32):
            for b, s in ti.ndrange(B, n_springs):
                apre[b, c, s] = b2[b, s]
            for b, s, h in ti.ndrange(B, n_springs, H):
                apre[b, c, s] += W2[b, s, h] * hid[b, c, h]
            for b, s in ti.ndrange(B, n_springs):
                raw = ti.tanh(apre[b, c, s]) * amplitude_ * act_mask[b, s]
                act[b, c, s] = raw
        return k

    @cached_property
    def _brain_step_k(self):
        """Learning loop: the whole brain for one control step in one kernel (mass centre,
        inputs, hidden layers, commands) plus the command-change penalty term. The loops are
        copies of the four replay kernels above, in the same order."""
        x, v = self.x, self.v
        mass_f, tot_mass, node_mask = self.mass_f, self.tot_mass, self.node_mask
        com, vcom, rest_rel = self.com, self.vcom, self.rest_rel
        W1, b1, hid, hpre = self.W1, self.b1, self.hid, self.hpre
        W2, b2, act, act_mask, apre = (self.W2, self.b2, self.act,
                                       self.act_mask, self.apre)
        dscale_inv, vscale_inv = self.obs_dscale_inv, self.obs_vscale_inv
        B, H, D = self.B, self.hidden, self.D
        sub, omega = self.substeps, self.clock_omega
        omega0 = self.activation_omega0
        amplitude_ = self.amplitude
        Ho = self.h_out
        nx = self.n_extra
        hs = self.hidden_sizes
        W1xs = list(self.W1x) if nx else []
        b1xs = list(self.b1x) if nx else []
        hprexs = list(self.hprex) if nx else []
        hidxs = list(self.hidx) if nx else []
        prevs = ([self.hid] + hidxs[:-1]) if nx else []
        hid_out = self.hid if nx == 0 else hidxs[-1]
        command_change_on = self.command_change_penalty > 0
        command_change_acc = self.command_change_acc if command_change_on else None
        n_act_f = self.n_act_f if command_change_on else None

        @ti.kernel
        def k(c: ti.i32, n_nodes: ti.i32, n_springs: ti.i32):
            for b in ti.ndrange(B):
                com[b, c]  = ti.Vector.zero(ti.f32, D)
                vcom[b, c] = ti.Vector.zero(ti.f32, D)
            for b, n in ti.ndrange(B, n_nodes):
                if node_mask[b, n] > 0:
                    t = c * sub
                    m = mass_f[b, n] / tot_mass[b]
                    com[b, c]  += m * x[b, t, n]
                    vcom[b, c] += m * v[b, t, n]
            for b, h in ti.ndrange(B, H):
                hpre[b, c, h] = b1[b, h]
            # internal clock
            for b, h, kk in ti.ndrange(B, H, N_CLOCK):
                hpre[b, c, h] += W1[b, h, kk] * ti.sin(omega * c + 6.28318530 * kk / N_CLOCK)
            # node inputs: relative velocity / V and displacement / L, per axis
            for b, h, n in ti.ndrange(B, H, n_nodes):
                if node_mask[b, n] > 0:
                    t = c * sub
                    base = N_CLOCK + 2 * D * n
                    for d in range(D):
                        vrel_d = (v[b, t, n][d] - vcom[b, c][d]) * vscale_inv[b]
                        drel_d = ((x[b, t, n][d] - com[b, c][d]) - rest_rel[b, n][d]) * dscale_inv[b]
                        hpre[b, c, h] += W1[b, h, base + d]     * vrel_d
                        hpre[b, c, h] += W1[b, h, base + D + d] * drel_d
            for b, h in ti.ndrange(B, H):
                hid[b, c, h] = ti.sin(omega0 * hpre[b, c, h])
            for i in ti.static(range(nx)):
                for b, h in ti.ndrange(B, hs[i + 1]):
                    hprexs[i][b, c, h] = b1xs[i][b, h]
                for b, h, j in ti.ndrange(B, hs[i + 1], hs[i]):
                    hprexs[i][b, c, h] += W1xs[i][b, h, j] * prevs[i][b, c, j]
                for b, h in ti.ndrange(B, hs[i + 1]):
                    hidxs[i][b, c, h] = ti.sin(omega0 * hprexs[i][b, c, h])
            for b, s in ti.ndrange(B, n_springs):
                apre[b, c, s] = b2[b, s]
            for b, s, h in ti.ndrange(B, n_springs, Ho):
                apre[b, c, s] += W2[b, s, h] * hid_out[b, c, h]
            for b, s in ti.ndrange(B, n_springs):
                raw = ti.tanh(apre[b, c, s]) * amplitude_ * act_mask[b, s]
                act[b, c, s] = raw
            # penalty on fast command changes: sum over steps of the mean squared change
            if ti.static(command_change_on):
                for b, s in ti.ndrange(B, n_springs):
                    if c >= 1 and act_mask[b, s] > 0:
                        da = act[b, c, s] - act[b, c - 1, s]
                        ti.atomic_add(command_change_acc[b], (da * da) / n_act_f[b])
        return k

    # ------------------------------------------------------------ weights
    def get_brain(self, b, best=False):
        """Weights of body ``b`` as NumPy arrays, cut to the body's true sizes: ``W1``
        (H, n_in), ``b1`` (H,), ``W2`` (n_muscles, H_out), ``b2`` (n_muscles,), and lists
        ``W1x``, ``b1x`` for the further hidden layers. ``best=True`` reads the best weights
        found by the last ``train`` call instead of the current ones."""
        if best:
            W1, b1, W2, b2 = self.bW1, self.bb1, self.bW2, self.bb2
            W1x, b1x = getattr(self, "bW1x", []), getattr(self, "bb1x", [])
        else:
            W1, b1, W2, b2 = self.W1, self.b1, self.W2, self.b2
            W1x, b1x = getattr(self, "W1x", []), getattr(self, "b1x", [])
        E = self.n_springs[b]
        return {
            "W1": W1.to_numpy()[b, :, :self.n_in[b]].copy(),
            "b1": b1.to_numpy()[b].copy(),
            "W2": W2.to_numpy()[b, :E, :].copy(),
            "b2": b2.to_numpy()[b, :E].copy(),
            "W1x": [f.to_numpy()[b].copy() for f in W1x],
            "b1x": [f.to_numpy()[b].copy() for f in b1x],
        }

    def set_brain(self, b, arrays):
        """Load weights into body ``b`` (same layout as ``get_brain``; ``W1x``/``b1x`` may be
        lists or stacked arrays). Padding entries of the body are set to zero."""
        H, Ho, E, nin = self.hidden, self.h_out, self.n_springs[b], self.n_in[b]
        W1 = np.asarray(arrays["W1"], np.float32)
        W2 = np.asarray(arrays["W2"], np.float32)
        if W1.shape != (H, nin) or W2.shape != (E, Ho):
            raise ValueError(f"brain does not fit body {b}: W1 {W1.shape} vs {(H, nin)}, "
                             f"W2 {W2.shape} vs {(E, Ho)}")
        W1p = self.W1.to_numpy(); W1p[b] = 0.0; W1p[b, :, :nin] = W1
        b1p = self.b1.to_numpy(); b1p[b] = np.asarray(arrays["b1"], np.float32)
        W2p = self.W2.to_numpy(); W2p[b] = 0.0; W2p[b, :E] = W2
        b2p = self.b2.to_numpy(); b2p[b] = 0.0
        b2p[b, :E] = np.asarray(arrays["b2"], np.float32)[:E]
        self.W1.from_numpy(W1p); self.b1.from_numpy(b1p)
        self.W2.from_numpy(W2p); self.b2.from_numpy(b2p)
        W1x, b1x = list(arrays.get("W1x", [])), list(arrays.get("b1x", []))
        if len(W1x) != self.n_extra or len(b1x) != self.n_extra:
            raise ValueError(f"brain has {len(W1x)} further hidden layers, "
                             f"simulator has {self.n_extra}")
        for i in range(self.n_extra):
            Wx = self.W1x[i].to_numpy(); Wx[b] = np.asarray(W1x[i], np.float32)
            bx = self.b1x[i].to_numpy(); bx[b] = np.asarray(b1x[i], np.float32)
            self.W1x[i].from_numpy(Wx); self.b1x[i].from_numpy(bx)

    def _best_brain_arrays(self):
        """Best weights of every body (cut to true sizes), as lists over bodies."""
        W1n = self.bW1.to_numpy()
        b1n = self.bb1.to_numpy()
        W2n = self.bW2.to_numpy()
        b2n = self.bb2.to_numpy()
        best_W1 = [W1n[b, :, :self.n_in[b]].copy() for b in range(self.B)]
        best_b1 = [b1n[b].copy() for b in range(self.B)]
        best_W2 = [W2n[b, :self.n_springs[b], :].copy() for b in range(self.B)]
        best_b2 = [b2n[b, :self.n_springs[b]].copy() for b in range(self.B)]
        best_W1x = [[arr[b].copy() for b in range(self.B)]
                    for arr in (self.bW1x[i].to_numpy() for i in range(self.n_extra))]
        best_b1x = [[arr[b].copy() for b in range(self.B)]
                    for arr in (self.bb1x[i].to_numpy() for i in range(self.n_extra))]
        return best_W1, best_b1, best_W2, best_b2, best_W1x, best_b1x

    def _load_brain_arrays(self, best_arrays):
        """Write the output of ``_best_brain_arrays`` back into the weight fields."""
        best_W1, best_b1, best_W2, best_b2, best_W1x, best_b1x = best_arrays
        B, H = self.B, self.hidden
        W1_pad = np.zeros((B, H, self.n_in_max), np.float32)
        b1_pad = np.zeros((B, H), np.float32)
        W2_pad = np.zeros((B, self.Smax, self.h_out), np.float32)
        b2_pad = np.zeros((B, self.Smax), np.float32)
        for b in range(B):
            nin = self.n_in[b]
            E = self.n_springs[b]
            W1_pad[b, :, :nin] = best_W1[b]
            b1_pad[b] = best_b1[b]
            W2_pad[b, :E, :] = best_W2[b]
            b2_pad[b, :E] = best_b2[b]
        self.W1.from_numpy(W1_pad)
        self.b1.from_numpy(b1_pad)
        self.W2.from_numpy(W2_pad)
        self.b2.from_numpy(b2_pad)
        for i in range(self.n_extra):
            self.W1x[i].from_numpy(
                np.stack([best_W1x[i][b] for b in range(B)]).astype(np.float32))
            self.b1x[i].from_numpy(
                np.stack([best_b1x[i][b] for b in range(B)]).astype(np.float32))

    def brain_blob(self, b, W1_arr, b1_arr, W2_arr, b2_arr, W1x_arr=None, b1x_arr=None):
        """Body ``b``'s weights from the given per-body lists as a ``torch.save`` blob (the
        format of the archived ``best_policy.pt`` files; keys as in the reported runs)."""
        import torch
        d = {
            "W1": torch.from_numpy(W1_arr[b]),
            "b1": torch.from_numpy(b1_arr[b]),
            "W2": torch.from_numpy(W2_arr[b]),
            "b2": torch.from_numpy(b2_arr[b]),
            "hidden": self.hidden,
            "amplitude": self.amplitude,
            "dim": self.D,
            "slow_clock_mult": 0.0,
            "hidden_sizes": list(self.hidden_sizes),
            "act_fn": "sin",
            "act_omega0": self.activation_omega0,
            "omega_scale": self.clock_scale,
        }
        if self.n_extra and W1x_arr is not None:
            d["W1x"] = [torch.from_numpy(W1x_arr[i][b]) for i in range(self.n_extra)]
            d["b1x"] = [torch.from_numpy(b1x_arr[i][b]) for i in range(self.n_extra)]
        buf = io.BytesIO()
        torch.save(d, buf)
        return buf.getvalue()
