"""Elastic elements: the stable neo-Hookean material of every cell.

Supplementary S10 (Material and muscles). Each cell is split into elements (simplices). For
an element with rest edge matrix ``D_m`` and rest volume ``V_0`` the deformation gradient is
``F = D_s D_m^-1`` and the first Piola-Kirchhoff stress is

    P = mu F + (lambda (J - alpha) - b(J)) cof F,   J = det F,   alpha = 1 + mu / lambda,

with nodal forces ``-V_0 P D_m^-T`` (the force on the first node is minus the sum of the
others). ``b(J)`` is an inversion barrier whose stiffness is zero in every reported run, so it
adds exactly nothing; it is kept so that the compiled kernels are the ones that ran.

Dimensions 2, 3 and 4 use the hand-written kernels below. Dimensions 5 and up use a kernel
emitted by ``codegen.fem_kernel_source`` (same expression structure as the 4D kernel,
cofactors by Laplace expansion along the first row, shared minors). In the reported runs the
learning loop at 2D-4D uses the fused substep kernel in ``integrate.py`` (whose element loop
is a copy of these kernels); this standalone kernel serves the 5D learning loop and every
replay (``Simulator.render_rollout``).

All arithmetic is written with scalar locals so that Taichi's automatic differentiation
produces simple per-scalar adjoints.
"""
from functools import cached_property

import taichi as ti

from .codegen import build_fem_kernel


class Material:
    """Mixin of ``Simulator``: the element force kernel."""

    @cached_property
    def _fem_k(self):
        x, force = self.x, self.force
        tn, dm_inv, rest_vol = self.tn, self.dm_inv, self.rest_vol
        B, D = self.B, self.D
        mu, lam = self.mu, self.lam
        alpha_v = 1.0 + mu / lam
        kbar, j0 = self._inversion_stiffness, self._inversion_j0
        inv_j0sq = 1.0 / (j0 * j0)

        @ti.func
        def volbar(J: ti.f32) -> ti.f32:
            # inversion barrier, zero for J >= j0; kbar is 0 in all reported runs
            pen = ti.max(0.0, j0 - J)
            return kbar * pen * pen * inv_j0sq

        # elastic force of every element of every body at physics step t
        if D == 2:
            @ti.kernel
            def k(t: ti.i32, n_simpl: ti.i32):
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

        elif D == 3:
            @ti.kernel
            def k(t: ti.i32, n_simpl: ti.i32):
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

        elif D == 4:
            @ti.kernel
            def k(t: ti.i32, n_simpl: ti.i32):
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

        else:
            # D >= 5: generated kernel (same structure as the 4D one)
            k = build_fem_kernel(
                D, x, force, tn, dm_inv, rest_vol, B, mu, lam, alpha_v, volbar,
                cache_dir=self.kernel_cache_dir)

        return k
