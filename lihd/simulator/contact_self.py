"""Self-contact: a barrier between points sampled on the body's boundary.

Supplementary S11 (Contact). The boundary of a body is the set of facets ((D-1)-simplices)
that belong to exactly one element. Points are sampled on every boundary facet with fixed
barycentric weights; a pair of samples closer than the band ``r_hat = 2 * contact radius``
repels with the incremental-potential-contact barrier ``b(r) = -kappa (r - r_hat)^2
ln(r / r_hat)``, the force being spread back to each sample's defining nodes by its weights.
Pairs whose samples share a node, or whose nodes are joined by a muscle, are excluded.

Samples per facet (a per-dimension choice of the sampling only; the contact law is the same):
2D, 7 points on each edge (barycentric lattice of depth 6); 3D, 10 points on each triangle
(depth 3); 4D, the 15 barycentres of all vertex subsets of each tetrahedron; 5D and up, the
vertices and edge midpoints of each facet (15 at 5D).

Candidate pairs come from a spatial hash (cell size 1.25 * r_hat, 3^D neighbouring cells).
Buckets and the pair list have fixed capacities; overflow is counted in ``grid_ovf`` and the
excess is dropped silently. The pair list is rebuilt every step in 2D and every
``max(8, substeps)`` steps (12 in the reported runs) in 3D and up; on the other steps the
standing list is reused. On every step a factor ``alpha <= 1`` per body is computed so that,
at start-of-step velocities, no listed pair that is outside the band would enter it within
the step; the position update of that body (not its velocity) is scaled by ``alpha``.

The pair search and ``alpha`` are not differentiated. For the backward pass the pair list of
each rebuild step is rebuilt from the stored positions (``_self_contact_hooks``), so forward
and backward use the same pairs.
"""
from fractions import Fraction
from functools import cached_property
from itertools import product

import taichi as ti

from .body_mesh import body_arrays, boundary_facets

# Large primes for the spatial hash, one per axis (enough for D <= 10).
HASH_PRIMES = (73856093, 19349663, 83492791, 49979687, 32452867, 28349863, 15485863,
               100663319, 201326611, 402653189)


@ti.func
def barrier_magnitude(d, dhat):
    """Repulsive force magnitude per unit stiffness, -db/dr of the barrier above, for
    0 < d < dhat; it falls to zero smoothly at d = dhat."""
    ln = ti.log(d / dhat)
    return 2.0 * (d - dhat) * ln + (d - dhat) * (d - dhat) / d


class SelfContact:
    """Mixin of ``Simulator``: sample points, pair search and the barrier force."""

    def _prepare_contact_samples(self, subs):
        """Enumerate the sample points of every body and size the hash and pair buffers.

        Each sample is stored as its defining nodes and weights, padded to D entries by
        repeating the first node with weight 0 (a zero weight adds nothing). Samples shared
        by neighbouring facets are kept once (exact rational weights as the key)."""
        D = self.D
        if D >= 5:
            points = []
            for i in range(D):
                pick = [0] * D
                pick[i] = 1
                points.append((tuple(pick), 1))
            for i in range(D):
                for j in range(i + 1, D):
                    pick = [0] * D
                    pick[i] = 1
                    pick[j] = 1
                    points.append((tuple(pick), 2))
        elif D == 4:
            points = []
            for pick in product(range(2), repeat=D):
                r = sum(pick)
                if r > 0:
                    points.append((pick, r))
        else:
            Q = 6 if D == 2 else 3
            points = [(k, Q) for k in product(range(Q + 1), repeat=D)
                      if sum(k) == Q]
        self._samples = []
        max_sp = 1
        for s in subs:
            arr = body_arrays(s)
            facets = boundary_facets(arr["tn"], D)
            seen = set()
            samples = []
            for f in facets:
                for kvec, q in points:
                    support = tuple((n, Fraction(k, q))
                                    for n, k in zip(f, kvec) if k > 0)
                    if support not in seen:
                        seen.add(support)
                        samples.append((tuple(n for n, _ in support),
                                        tuple(float(w) for _, w in support)))
            self._samples.append(samples)
            max_sp = max(max_sp, len(samples))
        self.SPmax = int(max_sp)
        # rounded up so that compiled kernels can be reused across bodies; the hash size
        # and pair capacity derive from this padded count, so the padding granularity
        # ("sp", 256 in all runs) is part of the physics settings
        _gs = self._padg["sp"]
        self.SPmax = -(-self.SPmax // _gs) * _gs
        self.hash_cell  = 1.25 * self.contact_band
        self.bucket_capacity = 64 if D == 2 else (96 if D == 3 else (128 if D == 4 else 256))
        self.pair_capacity = max(64, 12 * self.SPmax)
        self.contact_rebuild_every = 1 if D == 2 else max(8, self.substeps)
        self.hash_size = 1
        while self.hash_size < 4 * (self.SPmax + 4):
            self.hash_size <<= 1

    def _contact_prep_kernel(self, with_alpha: bool):
        """Kernel for a rebuild step: clear the hash, hash every sample, then scan the 3^D
        neighbouring cells of each sample and list the accepted pairs (distance below the
        hash cell size, no shared or muscle-joined nodes). The forward variant also computes
        the step factor alpha; the backward variant only rebuilds the pair list."""
        x, v, alpha = self.x, self.v, self.alpha
        samp_node, samp_w, samp_cnt = self.samp_node, self.samp_w, self.samp_cnt
        samp_pos = self.samp_pos
        grid_cnt, grid_nodes, grid_ovf = self.grid_cnt, self.grid_nodes, self.grid_ovf
        pair_a, pair_b, pair_cnt = self.pair_a, self.pair_b, self.pair_cnt
        bonded = self.bonded
        B, SP, G, C, PM, D = (self.B, self.SPmax, self.hash_size, self.bucket_capacity,
                              self.pair_capacity, self.D)
        h = self.hash_cell
        band = self.contact_band
        dt_v = self.dt
        PR = HASH_PRIMES
        STEN = 3 ** D
        ALPHA = with_alpha

        @ti.kernel
        def k(t: ti.i32):
            # clear the hash and the pair counter
            for b, g in ti.ndrange(B, G):
                grid_cnt[b, g] = 0
                if g == 0:
                    pair_cnt[b] = 0
                    if ti.static(ALPHA):
                        alpha[b, t] = 1.0
            # hash every sample by its cell
            for b, sp in ti.ndrange(B, SP):
                if sp < samp_cnt[b]:
                    pos = ti.Vector.zero(ti.f32, D)
                    for a in ti.static(range(D)):
                        pos += samp_w[b, sp, a] * x[b, t, samp_node[b, sp, a]]
                    samp_pos[b, sp] = pos
                    g = 0
                    for d in ti.static(range(D)):
                        g = g ^ (int(ti.floor(pos[d] / h)) * PR[d])
                    g = g & (G - 1)
                    idx = ti.atomic_add(grid_cnt[b, g], 1)
                    if idx < C:
                        grid_nodes[b, g, idx] = sp
                    else:
                        grid_ovf[None] += 1
            # scan neighbouring cells; keep each pair once (j > sp)
            for b, sp in ti.ndrange(B, SP):
                if sp < samp_cnt[b]:
                    pos = samp_pos[b, sp]
                    ci = ti.Vector.zero(ti.i32, D)
                    for d in ti.static(range(D)):
                        ci[d] = int(ti.floor(pos[d] / h))
                    for off in range(STEN):
                        rem = off
                        nc = ti.Vector.zero(ti.i32, D)
                        g = 0
                        for d in ti.static(range(D)):
                            nc[d] = ci[d] + (rem % 3) - 1
                            rem = rem // 3
                            g = g ^ (nc[d] * PR[d])
                        g = g & (G - 1)
                        m = ti.min(grid_cnt[b, g], C)
                        for s in range(m):
                            j = grid_nodes[b, g, s]
                            if j > sp:
                                pj = samp_pos[b, j]
                                # guard against hash collisions: j must lie in cell nc
                                match = 1
                                for d in ti.static(range(D)):
                                    if int(ti.floor(pj[d] / h)) != nc[d]:
                                        match = 0
                                dv = pos - pj
                                if match == 1 and dv.dot(dv) < h * h:
                                    # exclude shared or muscle-joined nodes
                                    ok = 1
                                    for a in ti.static(range(D)):
                                        if ok == 1:
                                            na = samp_node[b, sp, a]
                                            for c in ti.static(range(D)):
                                                if ok == 1:
                                                    nb = samp_node[b, j, c]
                                                    if na == nb or bonded[b, na, nb] == 1:
                                                        ok = 0
                                    if ok == 1:
                                        idx = ti.atomic_add(pair_cnt[b], 1)
                                        if idx < PM:
                                            pair_a[b, idx] = sp
                                            pair_b[b, idx] = j
                                        else:
                                            grid_ovf[None] += 1
                                        if ti.static(ALPHA):
                                            # largest step fraction that keeps this
                                            # pair out of the band at current speeds
                                            d1 = ti.sqrt(dv.dot(dv) + 1e-12)
                                            gsep = d1 - band
                                            if gsep > 1e-6:
                                                vi = ti.Vector.zero(ti.f32, D)
                                                vj = ti.Vector.zero(ti.f32, D)
                                                for a in ti.static(range(D)):
                                                    vi += samp_w[b, sp, a] * v[b, t, samp_node[b, sp, a]]
                                                    vj += samp_w[b, j, a] * v[b, t, samp_node[b, j, a]]
                                                srel = -(vi - vj).dot(dv / d1)
                                                if srel > 1e-6:
                                                    ratio = gsep / (srel * dt_v)
                                                    ti.atomic_min(alpha[b, t],
                                                                  ti.min(1.0, ratio))
        return k

    @cached_property
    def _contact_prep_fwd_k(self):
        return self._contact_prep_kernel(with_alpha=True)

    @cached_property
    def _contact_prep_bwd_k(self):
        return self._contact_prep_kernel(with_alpha=False)

    @cached_property
    def _contact_alpha_k(self):
        """Step factor alpha on a non-rebuild step, over the standing pair list with the
        current positions and velocities (8 pairs per thread)."""
        x, v, alpha = self.x, self.v, self.alpha
        samp_node, samp_w = self.samp_node, self.samp_w
        pair_a, pair_b, pair_cnt = self.pair_a, self.pair_b, self.pair_cnt
        B, PM, D = self.B, self.pair_capacity, self.D
        PB = (self.pair_capacity + 7) // 8
        band = self.contact_band
        dt_v = self.dt

        @ti.kernel
        def k(t: ti.i32):
            for b in ti.ndrange(B):
                alpha[b, t] = 1.0
            for b, pb in ti.ndrange(B, PB):
                if pb * 8 < pair_cnt[b]:
                    for i in ti.static(range(8)):
                        p = pb * 8 + i
                        if p < pair_cnt[b] and p < PM:
                            sp = pair_a[b, p]
                            j  = pair_b[b, p]
                            pi = ti.Vector.zero(ti.f32, D)
                            pj = ti.Vector.zero(ti.f32, D)
                            vi = ti.Vector.zero(ti.f32, D)
                            vj = ti.Vector.zero(ti.f32, D)
                            for a in ti.static(range(D)):
                                pi += samp_w[b, sp, a] * x[b, t, samp_node[b, sp, a]]
                                pj += samp_w[b, j, a] * x[b, t, samp_node[b, j, a]]
                                vi += samp_w[b, sp, a] * v[b, t, samp_node[b, sp, a]]
                                vj += samp_w[b, j, a] * v[b, t, samp_node[b, j, a]]
                            wv = pi - pj
                            d1 = ti.sqrt(wv.dot(wv) + 1e-12)
                            gsep = d1 - band
                            if gsep > 1e-6:
                                srel = -(vi - vj).dot(wv / d1)
                                if srel > 1e-6:
                                    ratio = gsep / (srel * dt_v)
                                    ti.atomic_min(alpha[b, t], ti.min(1.0, ratio))
        return k

    @cached_property
    def _contact_force_k(self):
        """Barrier force over the pair list, added into ``force``; differentiable (sample
        positions are recomputed from x so gradients reach the nodes)."""
        x, force = self.x, self.force
        samp_node, samp_w = self.samp_node, self.samp_w
        pair_a, pair_b, pair_cnt = self.pair_a, self.pair_b, self.pair_cnt
        B, PM, D = self.B, self.pair_capacity, self.D
        PB = (self.pair_capacity + 7) // 8
        dhat = self.contact_band
        kappa = self.self_contact_stiffness

        @ti.kernel
        def k(t: ti.i32):
            for b, pb in ti.ndrange(B, PB):
                if pb * 8 < pair_cnt[b]:
                    for i in ti.static(range(8)):
                        p = pb * 8 + i
                        if p < pair_cnt[b] and p < PM:
                            sp = pair_a[b, p]
                            j  = pair_b[b, p]
                            pi = ti.Vector.zero(ti.f32, D)
                            pj = ti.Vector.zero(ti.f32, D)
                            for a in ti.static(range(D)):
                                pi += samp_w[b, sp, a] * x[b, t, samp_node[b, sp, a]]
                                pj += samp_w[b, j, a] * x[b, t, samp_node[b, j, a]]
                            wv = pi - pj
                            d = ti.sqrt(wv.dot(wv) + 1e-12)
                            if d < dhat:
                                s = kappa * barrier_magnitude(d, dhat)
                                fv = wv * (s / d)
                                for a in ti.static(range(D)):
                                    ti.atomic_add(force[b, t, samp_node[b, sp, a]],
                                                  samp_w[b, sp, a] * fv)
                                    ti.atomic_add(force[b, t, samp_node[b, j, a]],
                                                  -samp_w[b, j, a] * fv)
        return k

    def _self_contact_hooks(self):
        """Self-contact for one physics step as a function with a custom gradient.

        Forward: on rebuild steps (t % R == 0) rebuild the pair list and compute alpha,
        otherwise only alpha over the standing list; then add the barrier force. Backward:
        rebuild the pair list of the step's rebuild window from the stored positions (once
        per window, as the tape runs in reverse order) and run the force kernel's adjoint.
        Used by the 5D learning loop and by every replay; the fused 2D-4D substep has its
        own hook in ``integrate.py``."""
        prep_f  = self._contact_prep_fwd_k
        prep_b  = self._contact_prep_bwd_k
        alpha_k = self._contact_alpha_k
        force   = self._contact_force_k
        R = int(self.contact_rebuild_every)
        self._pair_built = -1

        @ti.ad.grad_replaced
        def self_contact_step(t, n):
            if t % R == 0:
                prep_f(t)
                self._pair_built = t
            else:
                alpha_k(t)
            force(t)

        @ti.ad.grad_for(self_contact_step)
        def self_contact_step_grad(t, n):
            tb = (t // R) * R
            if self._pair_built != tb:
                prep_b(tb)
                self._pair_built = tb
            force.grad(t)

        return self_contact_step
