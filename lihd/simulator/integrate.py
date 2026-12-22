"""Time stepping: muscles, drag, gravity, ground contact, static friction, and the fused step.

Supplementary S10 (muscles, damping cap) and S11 (ground and friction). One physics step of
length dt = 1 / (120 * substeps) s (1/1440 s in the reported runs, 12 steps per control step)
updates every node by semi-implicit Euler:

    f = f_elements + f_self_contact + f_muscles - drag * m * v - 9.8 m e_up + N e_up + f_friction
    v' = v + f dt / m,    x' = x + v' dt alpha

* Muscle (every spring): ``s_d [k (l - l_0 (1 + a)) + c dl/dt]`` along the muscle, with the
  command ``a`` from the brain; ``k`` and ``c`` are per muscle (48 and 2.6, damping possibly
  reduced by the damping cap at load time) and ``s_d`` is the spring scale.
* Ground: the plane x_up = 0.014 m. Normal force per node
  ``N = max(0, k_g (delta + delta_+^2 / 0.014) m - c_g min(0, v_up) m)`` with
  ``delta = 0.014 - x_up``: stiffness and damping are per unit mass, and the quadratic term
  stiffens the floor below the surface.
* Static friction, separately on each horizontal axis: the force that would bring that
  velocity component to zero within this step (computed from the velocity the node would
  otherwise have), clamped to ``[-mu N, +mu N]``. The limit is per axis, so the combined
  horizontal force can reach ``mu N sqrt(D - 1)``.
* ``alpha`` is the self-contact step factor of the body (``contact_self.py``); it scales the
  position step only.

Axis 0 is the direction of travel, the last axis is up and gravity acts along it.

Which kernels run where (reported settings):
* learning loop, 2D-4D: one fused kernel per physics step (``_build_substep_fused``) holding
  the element forces, the self-contact step factor and barrier, and the muscle gather and
  time step, driven by ``_substep_hooks``;
* learning loop, 5D and up: ``Material._fem_k`` (generated), ``_self_contact`` and the
  generated ``_spring_integrate_k``;
* replay (``Simulator.render_rollout``), every dimension: muscles scattered by
  ``_spring_k``, ``_fem_k``, ``_self_contact`` and ``_integrate_k`` below.
The paths perform the same arithmetic but sum forces in a different order, so their
results agree closely but not to the last bit.
"""
from functools import cached_property

import taichi as ti

from .codegen import build_spring_integrate_kernel
from .contact_self import barrier_magnitude


class Integration:
    """Mixin of ``Simulator``: time-step kernels."""

    @cached_property
    def _integrate_k(self):
        """Replay path: forces already summed in ``force`` (muscles, elements, self-contact)
        plus drag, gravity, ground and friction, then the step. Written out per dimension
        with scalar locals (no compile-time branches inside the loop)."""
        x, v, force = self.x, self.v, self.force
        mass_f, node_mask = self.mass_f, self.node_mask
        B, D = self.B, self.D
        dt_v = self.dt
        md   = self.drag
        fric = self.friction
        gk   = self.ground_stiffness
        gc   = self.ground_damping

        if D == 2:
            alpha = self.alpha
            @ti.kernel
            def k(t: ti.i32, n_nodes: ti.i32):
                for b, n in ti.ndrange(B, n_nodes):
                    if node_mask[b, n] > 0:
                        m  = mass_f[b, n]
                        fx = force[b,t,n][0] - md*m*v[b,t,n][0]
                        fy = force[b,t,n][1] - md*m*v[b,t,n][1] - 9.8*m
                        depth = 0.014 - x[b,t,n][1]
                        v_up  = v[b,t,n][1]
                        pen   = ti.max(depth, 0.0)
                        normal= ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)
                        fy   += normal
                        lim   = normal * fric
                        # static friction: force that stops the trial velocity, clamped to +-mu N
                        stopx = -v[b,t,n][0]*m/dt_v - fx
                        fx   += ti.max(-lim, ti.min(lim, stopx))
                        nvy   = v[b,t,n][1] + fy*dt_v/m
                        nvx   = v[b,t,n][0] + fx*dt_v/m
                        v[b,t+1,n] = ti.Vector([nvx, nvy])
                        x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*(dt_v*alpha[b,t])

        elif D == 3:
            alpha = self.alpha
            @ti.kernel
            def k(t: ti.i32, n_nodes: ti.i32):
                for b, n in ti.ndrange(B, n_nodes):
                    if node_mask[b, n] > 0:
                        m  = mass_f[b, n]
                        fx = force[b,t,n][0] - md*m*v[b,t,n][0]
                        fy = force[b,t,n][1] - md*m*v[b,t,n][1]
                        fz = force[b,t,n][2] - md*m*v[b,t,n][2] - 9.8*m
                        depth = 0.014 - x[b,t,n][2]
                        v_up  = v[b,t,n][2]
                        pen   = ti.max(depth, 0.0)
                        normal= ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)
                        fz   += normal
                        lim   = normal * fric
                        # static friction: force that stops the trial velocity, clamped to +-mu N
                        stopx = -v[b,t,n][0]*m/dt_v - fx
                        stopy = -v[b,t,n][1]*m/dt_v - fy
                        fx   += ti.max(-lim, ti.min(lim, stopx))
                        fy   += ti.max(-lim, ti.min(lim, stopy))
                        nvz   = v[b,t,n][2] + fz*dt_v/m
                        nvx   = v[b,t,n][0] + fx*dt_v/m
                        nvy   = v[b,t,n][1] + fy*dt_v/m
                        v[b,t+1,n] = ti.Vector([nvx, nvy, nvz])
                        x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*(dt_v*alpha[b,t])

        elif D == 4:
            alpha = self.alpha
            @ti.kernel
            def k(t: ti.i32, n_nodes: ti.i32):
                for b, n in ti.ndrange(B, n_nodes):
                    if node_mask[b, n] > 0:
                        m  = mass_f[b, n]
                        fx = force[b,t,n][0] - md*m*v[b,t,n][0]
                        fy = force[b,t,n][1] - md*m*v[b,t,n][1]
                        fz = force[b,t,n][2] - md*m*v[b,t,n][2]
                        fw = force[b,t,n][3] - md*m*v[b,t,n][3] - 9.8*m
                        depth = 0.014 - x[b,t,n][3]
                        v_up  = v[b,t,n][3]
                        pen   = ti.max(depth, 0.0)
                        normal= ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)
                        fw   += normal
                        lim   = normal * fric
                        # static friction: force that stops the trial velocity, clamped to +-mu N
                        stopx = -v[b,t,n][0]*m/dt_v - fx
                        stopy = -v[b,t,n][1]*m/dt_v - fy
                        stopz = -v[b,t,n][2]*m/dt_v - fz
                        fx   += ti.max(-lim, ti.min(lim, stopx))
                        fy   += ti.max(-lim, ti.min(lim, stopy))
                        fz   += ti.max(-lim, ti.min(lim, stopz))
                        nvw   = v[b,t,n][3] + fw*dt_v/m
                        nvx   = v[b,t,n][0] + fx*dt_v/m
                        nvy   = v[b,t,n][1] + fy*dt_v/m
                        nvz   = v[b,t,n][2] + fz*dt_v/m
                        v[b,t+1,n] = ti.Vector([nvx, nvy, nvz, nvw])
                        x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*(dt_v*alpha[b,t])

        else:
            up = D - 1
            alpha = self.alpha
            @ti.kernel
            def k(t: ti.i32, n_nodes: ti.i32):
                for b, n in ti.ndrange(B, n_nodes):
                    if node_mask[b, n] > 0:
                        m  = mass_f[b, n]
                        f  = force[b, t, n]
                        for d2 in ti.static(range(D)):
                            f[d2] -= md * m * v[b,t,n][d2]
                        f[up] -= 9.8 * m
                        depth  = 0.014 - x[b,t,n][up]
                        v_up   = v[b,t,n][up]
                        pen    = ti.max(depth, 0.0)
                        normal = ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)
                        f[up] += normal
                        lim    = normal * fric
                        nv     = ti.Vector.zero(ti.f32, D)
                        nv[up] = v[b,t,n][up] + f[up]*dt_v/m
                        for d2 in ti.static(range(D-1)):
                            stop   = -v[b,t,n][d2]*m/dt_v - f[d2]
                            nv[d2] = v[b,t,n][d2] + (f[d2]+ti.max(-lim,ti.min(lim,stop)))*dt_v/m
                        v[b,t+1,n] = nv
                        x[b,t+1,n] = x[b,t,n] + nv*(dt_v*alpha[b,t])
        return k

    @cached_property
    def _spring_k(self):
        """Replay path: muscle forces, one thread per muscle, added to both end nodes."""
        x, v, force = self.x, self.v, self.force
        sa, sb = self.sa, self.sb
        srest, sstiff, sdamp = self.srest, self.sstiff, self.sdamp
        act, spr_mask = self.act, self.spr_mask
        B = self.B
        sscale = self.spring_scale

        @ti.kernel
        def k(t: ti.i32, c: ti.i32, n_springs: ti.i32):
            for b, s in ti.ndrange(B, n_springs):
                if spr_mask[b, s] > 0:
                    ia = sa[b, s]; ib = sb[b, s]
                    d  = x[b, t, ib] - x[b, t, ia]
                    cur = ti.sqrt(d.dot(d) + 1e-9)
                    nrm = d / cur
                    rest = srest[b, s] * (1.0 + act[b, c, s])
                    rel  = (v[b, t, ib] - v[b, t, ia]).dot(nrm)
                    mag  = sscale * (sstiff[b, s] * (cur - rest) + sdamp[b, s] * rel)
                    fvec = nrm * mag
                    ti.atomic_add(force[b, t, ia], fvec)
                    ti.atomic_add(force[b, t, ib], -fvec)
        return k

    @cached_property
    def _spring_integrate_k(self):
        """Node kernel of the 5D (and higher) learning loop: muscle forces gathered per node
        plus the time step (generated, see ``codegen.spring_integrate_kernel_source``)."""
        if self.D < 5:
            raise RuntimeError("the gathered spring-integrate kernel is used only for D >= 5")
        x, v, force = self.x, self.v, self.force
        mass_f, node_mask = self.mass_f, self.node_mask
        sa, sb = self.sa, self.sb
        srest, sstiff, sdamp = self.srest, self.sstiff, self.sdamp
        act = self.act
        nsp_cnt, nsp_idx, nsp_sgn = self.nsp_cnt, self.nsp_idx, self.nsp_sgn
        B, D = self.B, self.D
        sscale = self.spring_scale
        dt_v = self.dt
        md   = self.drag
        fric = self.friction
        gk   = self.ground_stiffness
        gc   = self.ground_damping
        MSD = self._MSD
        alpha = self.alpha
        return build_spring_integrate_kernel(
            D, x, v, force, mass_f, node_mask, sa, sb, srest, sstiff, sdamp, act, nsp_cnt,
            nsp_idx, nsp_sgn, B, sscale, dt_v, md, fric, gk, gc, MSD, alpha,
            cache_dir=self.kernel_cache_dir)

    def _build_substep_fused(self, mode: str):
        """One differentiated kernel per physics step for the 2D-4D learning loop.

        Top-level loops in order: element forces (copy of ``_fem_k``); in mode "std" only,
        the step factor alpha over the standing pair list (copy of ``_contact_alpha_k``);
        the barrier force over the pair list (copy of ``_contact_force_k``); the muscle
        gather and time step. Mode "rebuild" is used on pair-rebuild steps, where the pair
        list and alpha have just been computed by the prep kernel. The adjoint runs the
        loops in reverse order, as the tape did for separate kernels."""
        x, v, force = self.x, self.v, self.force
        tn, dm_inv, rest_vol = self.tn, self.dm_inv, self.rest_vol
        mass_f, node_mask = self.mass_f, self.node_mask
        sa, sb = self.sa, self.sb
        srest, sstiff, sdamp = self.srest, self.sstiff, self.sdamp
        act = self.act
        nsp_cnt, nsp_idx, nsp_sgn = self.nsp_cnt, self.nsp_idx, self.nsp_sgn
        B, D = self.B, self.D
        mu, lam = self.mu, self.lam
        alpha_v = 1.0 + mu / lam
        kbar, j0 = self._inversion_stiffness, self._inversion_j0
        inv_j0sq = 1.0 / (j0 * j0)
        sscale = self.spring_scale
        dt_v = self.dt
        md   = self.drag
        fric = self.friction
        gk   = self.ground_stiffness
        gc   = self.ground_damping
        MSD = self._MSD
        HAS_FEM = self.Kmax > 0
        STD  = (mode == "std")
        alpha = self.alpha
        samp_node, samp_w = self.samp_node, self.samp_w
        pair_a, pair_b, pair_cnt = self.pair_a, self.pair_b, self.pair_cnt
        PM = self.pair_capacity
        PB = (self.pair_capacity + 7) // 8
        dhat = self.contact_band
        kappa = self.self_contact_stiffness
        band = self.contact_band

        @ti.func
        def volbar(J: ti.f32) -> ti.f32:
            # inversion barrier with zero stiffness in all runs (see material.py)
            pen = ti.max(0.0, j0 - J)
            return kbar * pen * pen * inv_j0sq

        if D == 2:
            @ti.kernel
            def k(t: ti.i32, c: ti.i32, n_nodes: ti.i32, n_simpl: ti.i32):
                # element forces (as Material._fem_k)
                if ti.static(HAS_FEM):
                    for b, ki in ti.ndrange(B, n_simpl):
                        vol0 = rest_vol[b, ki]
                        if vol0 > 0.0:
                            n0=tn[b,ki,0]; n1=tn[b,ki,1]; n2=tn[b,ki,2]
                            e1x=x[b,t,n1][0]-x[b,t,n0][0]; e1y=x[b,t,n1][1]-x[b,t,n0][1]
                            e2x=x[b,t,n2][0]-x[b,t,n0][0]; e2y=x[b,t,n2][1]-x[b,t,n0][1]
                            mi=dm_inv[b,ki]
                            F00=e1x*mi[0,0]+e2x*mi[1,0]; F01=e1x*mi[0,1]+e2x*mi[1,1]
                            F10=e1y*mi[0,0]+e2y*mi[1,0]; F11=e1y*mi[0,1]+e2y*mi[1,1]
                            J=F00*F11-F01*F10; coef=lam*(J-alpha_v)-volbar(J)
                            P00=mu*F00+coef*F11; P01=mu*F01-coef*F10
                            P10=mu*F10-coef*F01; P11=mu*F11+coef*F00
                            H00=-vol0*(P00*mi[0,0]+P01*mi[0,1]); H10=-vol0*(P10*mi[0,0]+P11*mi[0,1])
                            H01=-vol0*(P00*mi[1,0]+P01*mi[1,1]); H11=-vol0*(P10*mi[1,0]+P11*mi[1,1])
                            ti.atomic_add(force[b,t,n1][0], H00); ti.atomic_add(force[b,t,n1][1], H10)
                            ti.atomic_add(force[b,t,n2][0], H01); ti.atomic_add(force[b,t,n2][1], H11)
                            ti.atomic_add(force[b,t,n0][0],-H00-H01); ti.atomic_add(force[b,t,n0][1],-H10-H11)
                # non-rebuild steps: step factor alpha over the standing pairs
                if ti.static(STD):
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
                # self-contact barrier force over the pair list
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
                # muscles gathered per node, then drag, gravity, ground, friction, step
                for b, n in ti.ndrange(B, n_nodes):
                    if node_mask[b, n] > 0:
                        fx = 0.0
                        fy = 0.0
                        for j in ti.static(range(MSD)):
                            if j < nsp_cnt[b, n]:
                                s  = nsp_idx[b, n, j]
                                sg = nsp_sgn[b, n, j]
                                ia = sa[b, s]; ib = sb[b, s]
                                dx = x[b,t,ib][0]-x[b,t,ia][0]; dy = x[b,t,ib][1]-x[b,t,ia][1]
                                cur = ti.sqrt(dx*dx + dy*dy + 1e-9)
                                nx = dx/cur; ny = dy/cur
                                rest = srest[b,s]*(1.0+act[b,c,s])
                                rel  = (v[b,t,ib][0]-v[b,t,ia][0])*nx + (v[b,t,ib][1]-v[b,t,ia][1])*ny
                                mag  = sscale*(sstiff[b,s]*(cur-rest)+sdamp[b,s]*rel)
                                fx += sg*nx*mag; fy += sg*ny*mag
                        fx += force[b,t,n][0]; fy += force[b,t,n][1]
                        m  = mass_f[b, n]
                        fx = fx - md*m*v[b,t,n][0]
                        fy = fy - md*m*v[b,t,n][1] - 9.8*m
                        depth = 0.014 - x[b,t,n][1]
                        v_up  = v[b,t,n][1]
                        pen   = ti.max(depth, 0.0)
                        normal= ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)
                        fy   += normal
                        lim   = normal * fric
                        # static friction: force that stops the trial velocity, clamped to +-mu N
                        stopx = -v[b,t,n][0]*m/dt_v - fx
                        fx   += ti.max(-lim, ti.min(lim, stopx))
                        nvy   = v[b,t,n][1] + fy*dt_v/m
                        nvx   = v[b,t,n][0] + fx*dt_v/m
                        v[b,t+1,n] = ti.Vector([nvx, nvy])
                        x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*(dt_v*alpha[b,t])
        elif D == 3:
            @ti.kernel
            def k(t: ti.i32, c: ti.i32, n_nodes: ti.i32, n_simpl: ti.i32):
                # element forces (as Material._fem_k)
                if ti.static(HAS_FEM):
                    for b, ki in ti.ndrange(B, n_simpl):
                        vol0 = rest_vol[b, ki]
                        if vol0 > 0.0:
                            n0=tn[b,ki,0]; n1=tn[b,ki,1]; n2=tn[b,ki,2]; n3=tn[b,ki,3]
                            e1x=x[b,t,n1][0]-x[b,t,n0][0]; e1y=x[b,t,n1][1]-x[b,t,n0][1]; e1z=x[b,t,n1][2]-x[b,t,n0][2]
                            e2x=x[b,t,n2][0]-x[b,t,n0][0]; e2y=x[b,t,n2][1]-x[b,t,n0][1]; e2z=x[b,t,n2][2]-x[b,t,n0][2]
                            e3x=x[b,t,n3][0]-x[b,t,n0][0]; e3y=x[b,t,n3][1]-x[b,t,n0][1]; e3z=x[b,t,n3][2]-x[b,t,n0][2]
                            mi=dm_inv[b,ki]
                            F00=e1x*mi[0,0]+e2x*mi[1,0]+e3x*mi[2,0]
                            F01=e1x*mi[0,1]+e2x*mi[1,1]+e3x*mi[2,1]
                            F02=e1x*mi[0,2]+e2x*mi[1,2]+e3x*mi[2,2]
                            F10=e1y*mi[0,0]+e2y*mi[1,0]+e3y*mi[2,0]
                            F11=e1y*mi[0,1]+e2y*mi[1,1]+e3y*mi[2,1]
                            F12=e1y*mi[0,2]+e2y*mi[1,2]+e3y*mi[2,2]
                            F20=e1z*mi[0,0]+e2z*mi[1,0]+e3z*mi[2,0]
                            F21=e1z*mi[0,1]+e2z*mi[1,1]+e3z*mi[2,1]
                            F22=e1z*mi[0,2]+e2z*mi[1,2]+e3z*mi[2,2]
                            J=F00*(F11*F22-F12*F21)-F01*(F10*F22-F12*F20)+F02*(F10*F21-F11*F20)
                            C00= F11*F22-F12*F21; C01=-F10*F22+F12*F20; C02= F10*F21-F11*F20
                            C10=-F01*F22+F02*F21; C11= F00*F22-F02*F20; C12=-F00*F21+F01*F20
                            C20= F01*F12-F02*F11; C21=-F00*F12+F02*F10; C22= F00*F11-F01*F10
                            coef=lam*(J-alpha_v)-volbar(J)
                            P00=mu*F00+coef*C00; P01=mu*F01+coef*C01; P02=mu*F02+coef*C02
                            P10=mu*F10+coef*C10; P11=mu*F11+coef*C11; P12=mu*F12+coef*C12
                            P20=mu*F20+coef*C20; P21=mu*F21+coef*C21; P22=mu*F22+coef*C22
                            H00=-vol0*(P00*mi[0,0]+P01*mi[0,1]+P02*mi[0,2])
                            H10=-vol0*(P10*mi[0,0]+P11*mi[0,1]+P12*mi[0,2])
                            H20=-vol0*(P20*mi[0,0]+P21*mi[0,1]+P22*mi[0,2])
                            H01=-vol0*(P00*mi[1,0]+P01*mi[1,1]+P02*mi[1,2])
                            H11=-vol0*(P10*mi[1,0]+P11*mi[1,1]+P12*mi[1,2])
                            H21=-vol0*(P20*mi[1,0]+P21*mi[1,1]+P22*mi[1,2])
                            H02=-vol0*(P00*mi[2,0]+P01*mi[2,1]+P02*mi[2,2])
                            H12=-vol0*(P10*mi[2,0]+P11*mi[2,1]+P12*mi[2,2])
                            H22=-vol0*(P20*mi[2,0]+P21*mi[2,1]+P22*mi[2,2])
                            ti.atomic_add(force[b,t,n1][0], H00); ti.atomic_add(force[b,t,n1][1], H10); ti.atomic_add(force[b,t,n1][2], H20)
                            ti.atomic_add(force[b,t,n2][0], H01); ti.atomic_add(force[b,t,n2][1], H11); ti.atomic_add(force[b,t,n2][2], H21)
                            ti.atomic_add(force[b,t,n3][0], H02); ti.atomic_add(force[b,t,n3][1], H12); ti.atomic_add(force[b,t,n3][2], H22)
                            ti.atomic_add(force[b,t,n0][0],-H00-H01-H02)
                            ti.atomic_add(force[b,t,n0][1],-H10-H11-H12)
                            ti.atomic_add(force[b,t,n0][2],-H20-H21-H22)
                # non-rebuild steps: step factor alpha over the standing pairs
                if ti.static(STD):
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
                # self-contact barrier force over the pair list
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
                # muscles gathered per node, then drag, gravity, ground, friction, step
                for b, n in ti.ndrange(B, n_nodes):
                    if node_mask[b, n] > 0:
                        fx = 0.0
                        fy = 0.0
                        fz = 0.0
                        for j in ti.static(range(MSD)):
                            if j < nsp_cnt[b, n]:
                                s  = nsp_idx[b, n, j]
                                sg = nsp_sgn[b, n, j]
                                ia = sa[b, s]; ib = sb[b, s]
                                dx = x[b,t,ib][0]-x[b,t,ia][0]; dy = x[b,t,ib][1]-x[b,t,ia][1]; dz = x[b,t,ib][2]-x[b,t,ia][2]
                                cur = ti.sqrt(dx*dx + dy*dy + dz*dz + 1e-9)
                                nx = dx/cur; ny = dy/cur; nz = dz/cur
                                rest = srest[b,s]*(1.0+act[b,c,s])
                                rel  = (v[b,t,ib][0]-v[b,t,ia][0])*nx + (v[b,t,ib][1]-v[b,t,ia][1])*ny + (v[b,t,ib][2]-v[b,t,ia][2])*nz
                                mag  = sscale*(sstiff[b,s]*(cur-rest)+sdamp[b,s]*rel)
                                fx += sg*nx*mag; fy += sg*ny*mag; fz += sg*nz*mag
                        fx += force[b,t,n][0]; fy += force[b,t,n][1]; fz += force[b,t,n][2]
                        m  = mass_f[b, n]
                        fx = fx - md*m*v[b,t,n][0]
                        fy = fy - md*m*v[b,t,n][1]
                        fz = fz - md*m*v[b,t,n][2] - 9.8*m
                        depth = 0.014 - x[b,t,n][2]
                        v_up  = v[b,t,n][2]
                        pen   = ti.max(depth, 0.0)
                        normal= ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)
                        fz   += normal
                        lim   = normal * fric
                        # static friction: force that stops the trial velocity, clamped to +-mu N
                        stopx = -v[b,t,n][0]*m/dt_v - fx
                        stopy = -v[b,t,n][1]*m/dt_v - fy
                        fx   += ti.max(-lim, ti.min(lim, stopx))
                        fy   += ti.max(-lim, ti.min(lim, stopy))
                        nvz   = v[b,t,n][2] + fz*dt_v/m
                        nvx   = v[b,t,n][0] + fx*dt_v/m
                        nvy   = v[b,t,n][1] + fy*dt_v/m
                        v[b,t+1,n] = ti.Vector([nvx, nvy, nvz])
                        x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*(dt_v*alpha[b,t])
        else:
            @ti.kernel
            def k(t: ti.i32, c: ti.i32, n_nodes: ti.i32, n_simpl: ti.i32):
                # element forces (as Material._fem_k)
                if ti.static(HAS_FEM):
                    for b, ki in ti.ndrange(B, n_simpl):
                        vol0 = rest_vol[b, ki]
                        if vol0 > 0.0:
                            n0=tn[b,ki,0]; n1=tn[b,ki,1]; n2=tn[b,ki,2]; n3=tn[b,ki,3]; n4=tn[b,ki,4]
                            mi=dm_inv[b,ki]
                            e1x=x[b,t,n1][0]-x[b,t,n0][0]; e1y=x[b,t,n1][1]-x[b,t,n0][1]; e1z=x[b,t,n1][2]-x[b,t,n0][2]; e1w=x[b,t,n1][3]-x[b,t,n0][3]
                            e2x=x[b,t,n2][0]-x[b,t,n0][0]; e2y=x[b,t,n2][1]-x[b,t,n0][1]; e2z=x[b,t,n2][2]-x[b,t,n0][2]; e2w=x[b,t,n2][3]-x[b,t,n0][3]
                            e3x=x[b,t,n3][0]-x[b,t,n0][0]; e3y=x[b,t,n3][1]-x[b,t,n0][1]; e3z=x[b,t,n3][2]-x[b,t,n0][2]; e3w=x[b,t,n3][3]-x[b,t,n0][3]
                            e4x=x[b,t,n4][0]-x[b,t,n0][0]; e4y=x[b,t,n4][1]-x[b,t,n0][1]; e4z=x[b,t,n4][2]-x[b,t,n0][2]; e4w=x[b,t,n4][3]-x[b,t,n0][3]
                            F00=e1x*mi[0,0]+e2x*mi[1,0]+e3x*mi[2,0]+e4x*mi[3,0]
                            F01=e1x*mi[0,1]+e2x*mi[1,1]+e3x*mi[2,1]+e4x*mi[3,1]
                            F02=e1x*mi[0,2]+e2x*mi[1,2]+e3x*mi[2,2]+e4x*mi[3,2]
                            F03=e1x*mi[0,3]+e2x*mi[1,3]+e3x*mi[2,3]+e4x*mi[3,3]
                            F10=e1y*mi[0,0]+e2y*mi[1,0]+e3y*mi[2,0]+e4y*mi[3,0]
                            F11=e1y*mi[0,1]+e2y*mi[1,1]+e3y*mi[2,1]+e4y*mi[3,1]
                            F12=e1y*mi[0,2]+e2y*mi[1,2]+e3y*mi[2,2]+e4y*mi[3,2]
                            F13=e1y*mi[0,3]+e2y*mi[1,3]+e3y*mi[2,3]+e4y*mi[3,3]
                            F20=e1z*mi[0,0]+e2z*mi[1,0]+e3z*mi[2,0]+e4z*mi[3,0]
                            F21=e1z*mi[0,1]+e2z*mi[1,1]+e3z*mi[2,1]+e4z*mi[3,1]
                            F22=e1z*mi[0,2]+e2z*mi[1,2]+e3z*mi[2,2]+e4z*mi[3,2]
                            F23=e1z*mi[0,3]+e2z*mi[1,3]+e3z*mi[2,3]+e4z*mi[3,3]
                            F30=e1w*mi[0,0]+e2w*mi[1,0]+e3w*mi[2,0]+e4w*mi[3,0]
                            F31=e1w*mi[0,1]+e2w*mi[1,1]+e3w*mi[2,1]+e4w*mi[3,1]
                            F32=e1w*mi[0,2]+e2w*mi[1,2]+e3w*mi[2,2]+e4w*mi[3,2]
                            F33=e1w*mi[0,3]+e2w*mi[1,3]+e3w*mi[2,3]+e4w*mi[3,3]
                            d00=F11*(F22*F33-F23*F32)-F12*(F21*F33-F23*F31)+F13*(F21*F32-F22*F31)
                            d01=F10*(F22*F33-F23*F32)-F12*(F20*F33-F23*F30)+F13*(F20*F32-F22*F30)
                            d02=F10*(F21*F33-F23*F31)-F11*(F20*F33-F23*F30)+F13*(F20*F31-F21*F30)
                            d03=F10*(F21*F32-F22*F31)-F11*(F20*F32-F22*F30)+F12*(F20*F31-F21*F30)
                            J=F00*d00-F01*d01+F02*d02-F03*d03
                            C00= d00; C01=-d01; C02= d02; C03=-d03
                            m10=F01*(F22*F33-F23*F32)-F02*(F21*F33-F23*F31)+F03*(F21*F32-F22*F31)
                            m11=F00*(F22*F33-F23*F32)-F02*(F20*F33-F23*F30)+F03*(F20*F32-F22*F30)
                            m12=F00*(F21*F33-F23*F31)-F01*(F20*F33-F23*F30)+F03*(F20*F31-F21*F30)
                            m13=F00*(F21*F32-F22*F31)-F01*(F20*F32-F22*F30)+F02*(F20*F31-F21*F30)
                            C10=-m10; C11= m11; C12=-m12; C13= m13
                            m20=F01*(F12*F33-F13*F32)-F02*(F11*F33-F13*F31)+F03*(F11*F32-F12*F31)
                            m21=F00*(F12*F33-F13*F32)-F02*(F10*F33-F13*F30)+F03*(F10*F32-F12*F30)
                            m22=F00*(F11*F33-F13*F31)-F01*(F10*F33-F13*F30)+F03*(F10*F31-F11*F30)
                            m23=F00*(F11*F32-F12*F31)-F01*(F10*F32-F12*F30)+F02*(F10*F31-F11*F30)
                            C20= m20; C21=-m21; C22= m22; C23=-m23
                            m30=F01*(F12*F23-F13*F22)-F02*(F11*F23-F13*F21)+F03*(F11*F22-F12*F21)
                            m31=F00*(F12*F23-F13*F22)-F02*(F10*F23-F13*F20)+F03*(F10*F22-F12*F20)
                            m32=F00*(F11*F23-F13*F21)-F01*(F10*F23-F13*F20)+F03*(F10*F21-F11*F20)
                            m33=F00*(F11*F22-F12*F21)-F01*(F10*F22-F12*F20)+F02*(F10*F21-F11*F20)
                            C30=-m30; C31= m31; C32=-m32; C33= m33
                            coef=lam*(J-alpha_v)-volbar(J)
                            P00=mu*F00+coef*C00; P01=mu*F01+coef*C01; P02=mu*F02+coef*C02; P03=mu*F03+coef*C03
                            P10=mu*F10+coef*C10; P11=mu*F11+coef*C11; P12=mu*F12+coef*C12; P13=mu*F13+coef*C13
                            P20=mu*F20+coef*C20; P21=mu*F21+coef*C21; P22=mu*F22+coef*C22; P23=mu*F23+coef*C23
                            P30=mu*F30+coef*C30; P31=mu*F31+coef*C31; P32=mu*F32+coef*C32; P33=mu*F33+coef*C33
                            H00=-vol0*(P00*mi[0,0]+P01*mi[0,1]+P02*mi[0,2]+P03*mi[0,3])
                            H10=-vol0*(P10*mi[0,0]+P11*mi[0,1]+P12*mi[0,2]+P13*mi[0,3])
                            H20=-vol0*(P20*mi[0,0]+P21*mi[0,1]+P22*mi[0,2]+P23*mi[0,3])
                            H30=-vol0*(P30*mi[0,0]+P31*mi[0,1]+P32*mi[0,2]+P33*mi[0,3])
                            H01=-vol0*(P00*mi[1,0]+P01*mi[1,1]+P02*mi[1,2]+P03*mi[1,3])
                            H11=-vol0*(P10*mi[1,0]+P11*mi[1,1]+P12*mi[1,2]+P13*mi[1,3])
                            H21=-vol0*(P20*mi[1,0]+P21*mi[1,1]+P22*mi[1,2]+P23*mi[1,3])
                            H31=-vol0*(P30*mi[1,0]+P31*mi[1,1]+P32*mi[1,2]+P33*mi[1,3])
                            H02=-vol0*(P00*mi[2,0]+P01*mi[2,1]+P02*mi[2,2]+P03*mi[2,3])
                            H12=-vol0*(P10*mi[2,0]+P11*mi[2,1]+P12*mi[2,2]+P13*mi[2,3])
                            H22=-vol0*(P20*mi[2,0]+P21*mi[2,1]+P22*mi[2,2]+P23*mi[2,3])
                            H32=-vol0*(P30*mi[2,0]+P31*mi[2,1]+P32*mi[2,2]+P33*mi[2,3])
                            H03=-vol0*(P00*mi[3,0]+P01*mi[3,1]+P02*mi[3,2]+P03*mi[3,3])
                            H13=-vol0*(P10*mi[3,0]+P11*mi[3,1]+P12*mi[3,2]+P13*mi[3,3])
                            H23=-vol0*(P20*mi[3,0]+P21*mi[3,1]+P22*mi[3,2]+P23*mi[3,3])
                            H33=-vol0*(P30*mi[3,0]+P31*mi[3,1]+P32*mi[3,2]+P33*mi[3,3])
                            ti.atomic_add(force[b,t,n1][0], H00); ti.atomic_add(force[b,t,n1][1], H10); ti.atomic_add(force[b,t,n1][2], H20); ti.atomic_add(force[b,t,n1][3], H30)
                            ti.atomic_add(force[b,t,n2][0], H01); ti.atomic_add(force[b,t,n2][1], H11); ti.atomic_add(force[b,t,n2][2], H21); ti.atomic_add(force[b,t,n2][3], H31)
                            ti.atomic_add(force[b,t,n3][0], H02); ti.atomic_add(force[b,t,n3][1], H12); ti.atomic_add(force[b,t,n3][2], H22); ti.atomic_add(force[b,t,n3][3], H32)
                            ti.atomic_add(force[b,t,n4][0], H03); ti.atomic_add(force[b,t,n4][1], H13); ti.atomic_add(force[b,t,n4][2], H23); ti.atomic_add(force[b,t,n4][3], H33)
                            ti.atomic_add(force[b,t,n0][0],-H00-H01-H02-H03)
                            ti.atomic_add(force[b,t,n0][1],-H10-H11-H12-H13)
                            ti.atomic_add(force[b,t,n0][2],-H20-H21-H22-H23)
                            ti.atomic_add(force[b,t,n0][3],-H30-H31-H32-H33)
                # non-rebuild steps: step factor alpha over the standing pairs
                if ti.static(STD):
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
                # self-contact barrier force over the pair list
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
                # muscles gathered per node, then drag, gravity, ground, friction, step
                for b, n in ti.ndrange(B, n_nodes):
                    if node_mask[b, n] > 0:
                        fx = 0.0
                        fy = 0.0
                        fz = 0.0
                        fw = 0.0
                        for j in ti.static(range(MSD)):
                            if j < nsp_cnt[b, n]:
                                s  = nsp_idx[b, n, j]
                                sg = nsp_sgn[b, n, j]
                                ia = sa[b, s]; ib = sb[b, s]
                                dx = x[b,t,ib][0]-x[b,t,ia][0]; dy = x[b,t,ib][1]-x[b,t,ia][1]
                                dz = x[b,t,ib][2]-x[b,t,ia][2]; dw = x[b,t,ib][3]-x[b,t,ia][3]
                                cur = ti.sqrt(dx*dx + dy*dy + dz*dz + dw*dw + 1e-9)
                                nx = dx/cur; ny = dy/cur; nz = dz/cur; nw = dw/cur
                                rest = srest[b,s]*(1.0+act[b,c,s])
                                rel  = ((v[b,t,ib][0]-v[b,t,ia][0])*nx + (v[b,t,ib][1]-v[b,t,ia][1])*ny
                                        + (v[b,t,ib][2]-v[b,t,ia][2])*nz + (v[b,t,ib][3]-v[b,t,ia][3])*nw)
                                mag  = sscale*(sstiff[b,s]*(cur-rest)+sdamp[b,s]*rel)
                                fx += sg*nx*mag; fy += sg*ny*mag; fz += sg*nz*mag; fw += sg*nw*mag
                        fx += force[b,t,n][0]; fy += force[b,t,n][1]
                        fz += force[b,t,n][2]; fw += force[b,t,n][3]
                        m  = mass_f[b, n]
                        fx = fx - md*m*v[b,t,n][0]
                        fy = fy - md*m*v[b,t,n][1]
                        fz = fz - md*m*v[b,t,n][2]
                        fw = fw - md*m*v[b,t,n][3] - 9.8*m
                        depth = 0.014 - x[b,t,n][3]
                        v_up  = v[b,t,n][3]
                        pen   = ti.max(depth, 0.0)
                        normal= ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)
                        fw   += normal
                        lim   = normal * fric
                        # static friction: force that stops the trial velocity, clamped to +-mu N
                        stopx = -v[b,t,n][0]*m/dt_v - fx
                        stopy = -v[b,t,n][1]*m/dt_v - fy
                        stopz = -v[b,t,n][2]*m/dt_v - fz
                        fx   += ti.max(-lim, ti.min(lim, stopx))
                        fy   += ti.max(-lim, ti.min(lim, stopy))
                        fz   += ti.max(-lim, ti.min(lim, stopz))
                        nvw   = v[b,t,n][3] + fw*dt_v/m
                        nvx   = v[b,t,n][0] + fx*dt_v/m
                        nvy   = v[b,t,n][1] + fy*dt_v/m
                        nvz   = v[b,t,n][2] + fz*dt_v/m
                        v[b,t+1,n] = ti.Vector([nvx, nvy, nvz, nvw])
                        x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*(dt_v*alpha[b,t])
        return k

    @cached_property
    def _substep_fused_std_k(self):
        return self._build_substep_fused("std")

    @cached_property
    def _substep_fused_rebuild_k(self):
        return self._build_substep_fused("rebuild")

    def _substep_hooks(self):
        """The fused physics step as a function with a custom gradient: on rebuild steps
        the (non-differentiated) pair search and alpha run first; backward rebuilds the
        pair list from stored positions once per rebuild window, then runs the fused
        kernel's adjoint."""
        prep_f = self._contact_prep_fwd_k
        prep_b = self._contact_prep_bwd_k
        k_reb  = self._substep_fused_rebuild_k
        k_std  = self._substep_fused_std_k
        R = int(self.contact_rebuild_every)
        self._pair_built = -1

        @ti.ad.grad_replaced
        def substep(t, c, n, ns):
            if t % R == 0:
                prep_f(t)
                self._pair_built = t
                k_reb(t, c, n, ns)
            else:
                k_std(t, c, n, ns)

        @ti.ad.grad_for(substep)
        def substep_grad(t, c, n, ns):
            tb = (t // R) * R
            if self._pair_built != tb:
                prep_b(tb)
                self._pair_built = tb
            if t % R == 0:
                k_reb.grad(t, c, n, ns)
            else:
                k_std.grad(t, c, n, ns)

        return substep
