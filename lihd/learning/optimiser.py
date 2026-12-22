"""Normalised gradient steps with momentum, on the device.

Methods (Inner loop: learning); Supplementary S5. For each body, with g the gradient of the
loss with respect to all of its brain's weights (one vector):

    u <- momentum * u + (1 - momentum) * g / |g|
    w <- w - step_length * u / |u|

so every update moves the weights by exactly ``step_length`` (0.025 in the reported runs;
momentum 0.9; u starts at zero in each ``train`` call). Norms are accumulated in float64. A
body whose gradient norm is not finite skips the update and keeps its u. Before each update
the current weights are copied into the "best" buffers for every body whose fitness in this
episode beat its best so far, so the best buffers hold the weights that produced the best
episode (the best of the 400 brains of the learning run).
"""
from functools import cached_property

import taichi as ti


class Optimiser:
    """Mixin of ``Simulator``: optimiser kernels."""

    @cached_property
    def _opt_gsq_k(self):
        """|g|^2 per body (float64)."""
        W1g, b1g = self.W1.grad, self.b1.grad
        W2g, b2g = self.W2.grad, self.b2.grad
        gsq = self.gsq_f
        B, H, NI, S, Ho = self.B, self.hidden, self.n_in_max, self.Smax, self.h_out
        nx = self.n_extra
        hs = self.hidden_sizes
        Wxg = [f.grad for f in self.W1x] if nx else []
        bxg = [f.grad for f in self.b1x] if nx else []

        @ti.kernel
        def k():
            for b in ti.ndrange(B):
                gsq[b] = 0.0
            for b, h, i in ti.ndrange(B, H, NI):
                g = ti.cast(W1g[b, h, i], ti.f64)
                gsq[b] += g * g
            for b, h in ti.ndrange(B, H):
                g = ti.cast(b1g[b, h], ti.f64)
                gsq[b] += g * g
            for b, s, h in ti.ndrange(B, S, Ho):
                g = ti.cast(W2g[b, s, h], ti.f64)
                gsq[b] += g * g
            for b, s in ti.ndrange(B, S):
                g = ti.cast(b2g[b, s], ti.f64)
                gsq[b] += g * g
            for i in ti.static(range(nx)):
                for b, h, j in ti.ndrange(B, hs[i + 1], hs[i]):
                    g = ti.cast(Wxg[i][b, h, j], ti.f64)
                    gsq[b] += g * g
                for b, h in ti.ndrange(B, hs[i + 1]):
                    g = ti.cast(bxg[i][b, h], ti.f64)
                    gsq[b] += g * g
        return k

    @cached_property
    def _opt_capture_k(self):
        """Copy current weights to the best buffers where ``imp_f[b] == 1``."""
        W1, b1, W2, b2 = self.W1, self.b1, self.W2, self.b2
        bW1, bb1, bW2, bb2 = self.bW1, self.bb1, self.bW2, self.bb2
        imp = self.imp_f
        B, H, NI, S, Ho = self.B, self.hidden, self.n_in_max, self.Smax, self.h_out
        nx = self.n_extra
        hs = self.hidden_sizes
        Wx = list(self.W1x) if nx else []
        bx = list(self.b1x) if nx else []
        bWx = self.bW1x if nx else []
        bbx = self.bb1x if nx else []

        @ti.kernel
        def k():
            for b, h, i in ti.ndrange(B, H, NI):
                if imp[b] == 1:
                    bW1[b, h, i] = W1[b, h, i]
            for b, h in ti.ndrange(B, H):
                if imp[b] == 1:
                    bb1[b, h] = b1[b, h]
            for b, s, h in ti.ndrange(B, S, Ho):
                if imp[b] == 1:
                    bW2[b, s, h] = W2[b, s, h]
            for b, s in ti.ndrange(B, S):
                if imp[b] == 1:
                    bb2[b, s] = b2[b, s]
            for i in ti.static(range(nx)):
                for b, h, j in ti.ndrange(B, hs[i + 1], hs[i]):
                    if imp[b] == 1:
                        bWx[i][b, h, j] = Wx[i][b, h, j]
                for b, h in ti.ndrange(B, hs[i + 1]):
                    if imp[b] == 1:
                        bbx[i][b, h] = bx[i][b, h]
        return k

    @cached_property
    def _opt_mom_u_k(self):
        """u <- beta u + (1 - beta) g / |g| (bodies with ``ginv_f > 0``), and |u|^2."""
        uW1, ub1, uW2, ub2 = self.uW1, self.ub1, self.uW2, self.ub2
        W1g, b1g = self.W1.grad, self.b1.grad
        W2g, b2g = self.W2.grad, self.b2.grad
        ginv, usq = self.ginv_f, self.usq_f
        B, H, NI, S, Ho = self.B, self.hidden, self.n_in_max, self.Smax, self.h_out
        nx = self.n_extra
        hs = self.hidden_sizes
        Wxg = [f.grad for f in self.W1x] if nx else []
        bxg = [f.grad for f in self.b1x] if nx else []
        uWx = self.uW1x if nx else []
        ubx = self.ub1x if nx else []

        @ti.kernel
        def k(beta: ti.f32):
            for b in ti.ndrange(B):
                usq[b] = 0.0
            for b, h, i in ti.ndrange(B, H, NI):
                if ginv[b] > 0.0:
                    uW1[b, h, i] = beta * uW1[b, h, i] + (1.0 - beta) * W1g[b, h, i] * ginv[b]
                    u = ti.cast(uW1[b, h, i], ti.f64)
                    usq[b] += u * u
            for b, h in ti.ndrange(B, H):
                if ginv[b] > 0.0:
                    ub1[b, h] = beta * ub1[b, h] + (1.0 - beta) * b1g[b, h] * ginv[b]
                    u = ti.cast(ub1[b, h], ti.f64)
                    usq[b] += u * u
            for b, s, h in ti.ndrange(B, S, Ho):
                if ginv[b] > 0.0:
                    uW2[b, s, h] = beta * uW2[b, s, h] + (1.0 - beta) * W2g[b, s, h] * ginv[b]
                    u = ti.cast(uW2[b, s, h], ti.f64)
                    usq[b] += u * u
            for b, s in ti.ndrange(B, S):
                if ginv[b] > 0.0:
                    ub2[b, s] = beta * ub2[b, s] + (1.0 - beta) * b2g[b, s] * ginv[b]
                    u = ti.cast(ub2[b, s], ti.f64)
                    usq[b] += u * u
            for i in ti.static(range(nx)):
                for b, h, j in ti.ndrange(B, hs[i + 1], hs[i]):
                    if ginv[b] > 0.0:
                        uWx[i][b, h, j] = beta * uWx[i][b, h, j] + (1.0 - beta) * Wxg[i][b, h, j] * ginv[b]
                        u = ti.cast(uWx[i][b, h, j], ti.f64)
                        usq[b] += u * u
                for b, h in ti.ndrange(B, hs[i + 1]):
                    if ginv[b] > 0.0:
                        ubx[i][b, h] = beta * ubx[i][b, h] + (1.0 - beta) * bxg[i][b, h] * ginv[b]
                        u = ti.cast(ubx[i][b, h], ti.f64)
                        usq[b] += u * u
        return k

    @cached_property
    def _opt_mom_step_k(self):
        """w <- w - step_f[b] * u, with step_f = step_length / |u| (0 skips the body)."""
        W1, b1, W2, b2 = self.W1, self.b1, self.W2, self.b2
        uW1, ub1, uW2, ub2 = self.uW1, self.ub1, self.uW2, self.ub2
        step = self.step_f
        B, H, NI, S, Ho = self.B, self.hidden, self.n_in_max, self.Smax, self.h_out
        nx = self.n_extra
        hs = self.hidden_sizes
        Wx = list(self.W1x) if nx else []
        bx = list(self.b1x) if nx else []
        uWx = self.uW1x if nx else []
        ubx = self.ub1x if nx else []

        @ti.kernel
        def k():
            for b, h, i in ti.ndrange(B, H, NI):
                W1[b, h, i] -= step[b] * uW1[b, h, i]
            for b, h in ti.ndrange(B, H):
                b1[b, h] -= step[b] * ub1[b, h]
            for b, s, h in ti.ndrange(B, S, Ho):
                W2[b, s, h] -= step[b] * uW2[b, s, h]
            for b, s in ti.ndrange(B, S):
                b2[b, s] -= step[b] * ub2[b, s]
            for i in ti.static(range(nx)):
                for b, h, j in ti.ndrange(B, hs[i + 1], hs[i]):
                    Wx[i][b, h, j] -= step[b] * uWx[i][b, h, j]
                for b, h in ti.ndrange(B, hs[i + 1]):
                    bx[i][b, h] -= step[b] * ubx[i][b, h]
        return k
