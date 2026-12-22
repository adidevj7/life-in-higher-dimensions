"""Code generator for the dimension-general Taichi kernels.

Supplementary S10. For a given dimension ``D`` this module emits the Python source of two
Taichi kernels, writes it to a cache folder (Taichi re-reads kernel source from a real file,
so an ``exec`` of a bare string is not enough) and compiles it:

* ``fem_kernel_source(D)``: the elastic element force (stable neo-Hookean), the general-D
  version of the hand-written kernels in ``material.py``;
* ``spring_integrate_kernel_source(D)``: muscle forces gathered per node, plus drag, gravity,
  ground contact, static friction and the time step.

Which dimensions use generated kernels: in the reported runs only ``D >= 5``. Dimensions 2, 3
and 4 use hand-written kernels with the same arithmetic (``material.py``, ``integrate.py``).

The emitted text is a pure function of ``D``. The spring-integrate source keeps two
compile-time switches that were off in every run (``DO_COL``: a node-sphere self-contact
gather; ``FCOUNT``: a friction-clamp counter); being compile-time constants they emit no code.

Cache folder: the argument ``cache_dir`` of the build functions, else the environment
variable ``LIHD_KERNEL_CACHE``, else ``$XDG_CACHE_HOME/lihd/kernels`` (default
``~/.cache/lihd/kernels``). Nothing is written inside the package.
"""
import os
import tempfile
from pathlib import Path

import taichi as ti


def _emit_det(rows, cols, temps, lines):
    """Append lines computing det(F[rows][:, cols]) by Laplace expansion along rows[0];
    sub-determinants are memoised in ``temps`` so each is computed once. Returns the name
    of the variable (or the F entry, for a 1x1 minor) that holds the determinant."""
    if len(rows) == 1:
        return f"F{rows[0]}{cols[0]}"
    key = (rows, cols)
    if key in temps:
        return temps[key]
    rs = "".join(str(r) for r in rows)
    cs = "".join(str(c) for c in cols)
    if len(rows) == 2:
        r0, r1 = rows
        c0, c1 = cols
        name = f"t{rs}_{cs}"
        lines.append(f"{name} = F{r0}{c0}*F{r1}{c1} - F{r0}{c1}*F{r1}{c0}")
    else:
        r0, rest = rows[0], rows[1:]
        terms = []
        for j, c in enumerate(cols):
            sub = _emit_det(rest, cols[:j] + cols[j + 1:], temps, lines)
            terms.append(("-" if j % 2 else "+", f"F{r0}{c}*{sub}"))
        expr = terms[0][1] if terms[0][0] == "+" else "-" + terms[0][1]
        for sign, term in terms[1:]:
            expr += f" {sign} {term}"
        name = f"m{rs}_{cs}"
        lines.append(f"{name} = {expr}")
    temps[key] = name
    return name


def _emit_fjc(D):
    """Lines computing J = det F and the cofactors C{r}{c} from scalars F{r}{c}."""
    lines = []
    temps = {}
    allr = tuple(range(D))
    terms = []
    for j in range(D):
        sub = _emit_det(allr[1:], allr[:j] + allr[j + 1:], temps, lines)
        terms.append(("-" if j % 2 else "+", f"F0{j}*{sub}"))
    expr = terms[0][1] if terms[0][0] == "+" else "-" + terms[0][1]
    for sign, term in terms[1:]:
        expr += f" {sign} {term}"
    lines.append(f"J = {expr}")
    for r in range(D):
        rows = tuple(v for v in allr if v != r)
        for c in range(D):
            cols = tuple(v for v in allr if v != c)
            minor = _emit_det(rows, cols, temps, lines)
            if (r + c) % 2 == 0:
                lines.append(f"C{r}{c} = {minor}")
            else:
                lines.append(f"C{r}{c} = -{minor}")
    return lines


def fem_kernel_source(D):
    """Source of a factory ``_make_fem_kernel(...)`` returning the element force kernel.

    Per element: edge vectors, F = E D_m^-1, J and cofactors, ``coef = lam*(J - alpha_v) -
    volbar(J)``, P = mu F + coef C, H = -V_0 P D_m^-T, scattered to the element's nodes."""
    ind = " " * 16
    body = []
    body.append("; ".join(f"n{i}=tn[b,ki,{i}]" for i in range(D + 1)))
    body.append("mi=dm_inv[b,ki]")
    for i in range(1, D + 1):
        body.append("; ".join(
            f"e{i}_{d}=x[b,t,n{i}][{d}]-x[b,t,n0][{d}]" for d in range(D)))
    for r in range(D):
        for c in range(D):
            expr = "+".join(f"e{i}_{r}*mi[{i - 1},{c}]" for i in range(1, D + 1))
            body.append(f"F{r}{c}={expr}")
    body.extend(_emit_fjc(D))
    body.append("coef = lam*(J-alpha_v) - volbar(J)")
    for r in range(D):
        body.append("; ".join(
            f"P{r}{c}=mu*F{r}{c}+coef*C{r}{c}" for c in range(D)))
    for c in range(D):
        for r in range(D):
            expr = "+".join(f"P{r}{j}*mi[{c},{j}]" for j in range(D))
            body.append(f"H{r}{c}=-vol0*({expr})")
    for c in range(D):
        body.append("; ".join(
            f"ti.atomic_add(force[b,t,n{c + 1}][{r}], H{r}{c})" for r in range(D)))
    for r in range(D):
        neg = "".join(f"-H{r}{c}" for c in range(D))
        body.append(f"ti.atomic_add(force[b,t,n0][{r}], {neg})")
    body_src = "\n".join(ind + ln for ln in body)
    return (
        "def _make_fem_kernel(ti, x, force, tn, dm_inv, rest_vol, B, mu, lam,"
        " alpha_v, volbar):\n"
        "    @ti.kernel\n"
        "    def k(t: ti.i32, n_simpl: ti.i32):\n"
        "        for b, ki in ti.ndrange(B, n_simpl):\n"
        "            vol0 = rest_vol[b, ki]\n"
        "            if vol0 > 0.0:\n"
        f"{body_src}\n"
        "    return k\n"
    )


def spring_integrate_kernel_source(D):
    """Source of a factory ``_make_spring_integrate_kernel(...)`` returning the node kernel.

    Per node: gather the forces of its muscles (``f = s_d [k (l - l_0 (1 + a)) + c dl/dt]``
    along the muscle), add the element and self-contact forces already in ``force``, then
    drag ``-md m v``, gravity ``-9.8 m`` on the last axis, the ground normal force
    ``max(0, gk (delta + delta_+^2 / 0.014) m - gc min(0, v_up) m)`` with
    ``delta = 0.014 - x_up``, and static friction: on each horizontal axis the force that
    would stop the node within this step, clamped to ``+-fric * normal``. Velocity is then
    updated and the position advanced by ``v dt alpha`` (``alpha`` is the self-contact step
    factor)."""
    up = D - 1
    L = []
    A = L.append
    A("; ".join(f"f{d} = 0.0" for d in range(D)))
    A("for j in ti.static(range(MSD)):")
    A("    if j < nsp_cnt[b, n]:")
    A("        s  = nsp_idx[b, n, j]")
    A("        sg = nsp_sgn[b, n, j]")
    A("        ia = sa[b, s]; ib = sb[b, s]")
    A("        " + "; ".join(
        f"d{d} = x[b,t,ib][{d}]-x[b,t,ia][{d}]" for d in range(D)))
    A("        cur = ti.sqrt(" +
      " + ".join(f"d{d}*d{d}" for d in range(D)) + " + 1e-9)")
    A("        " + "; ".join(f"n{d} = d{d}/cur" for d in range(D)))
    A("        rest = srest[b,s]*(1.0+act[b,c,s])")
    A("        rel  = (" + " + ".join(
        f"(v[b,t,ib][{d}]-v[b,t,ia][{d}])*n{d}" for d in range(D)) + ")")
    A("        mag  = sscale*(sstiff[b,s]*(cur-rest)+sdamp[b,s]*rel)")
    A("        " + "; ".join(f"f{d} += sg*n{d}*mag" for d in range(D)))
    A("if ti.static(DO_COL):")
    A("    for jj in ti.static(range(NMAX)):")
    A("        if jj != n and node_mask[b, jj] > 0.0 and bonded[b, n, jj] == 0:")
    A("            " + "; ".join(
        f"dc{d} = x[b,t,n][{d}]-x[b,t,jj][{d}]" for d in range(D)))
    A("            cdist = ti.sqrt(" +
      " + ".join(f"dc{d}*dc{d}" for d in range(D)) + " + 1e-12)")
    A("            cpen = cthresh - cdist")
    A("            if cpen > 0.0:")
    A("                cs = ckc * cpen / cdist")
    A("                " + "; ".join(f"f{d} += cs*dc{d}" for d in range(D)))
    A("; ".join(f"f{d} += force[b,t,n][{d}]" for d in range(D)))
    A("m = mass_f[b, n]")
    for d in range(up):
        A(f"f{d} = f{d} - md*m*v[b,t,n][{d}]")
    A(f"f{up} = f{up} - md*m*v[b,t,n][{up}] - 9.8*m")
    A(f"depth = 0.014 - x[b,t,n][{up}]")
    A(f"v_up  = v[b,t,n][{up}]")
    A("pen   = ti.max(depth, 0.0)")
    A("normal= ti.max(gk*(depth + pen*pen/0.014)*m - gc*ti.min(0.0,v_up)*m, 0.0)")
    A(f"f{up} += normal")
    A("lim   = normal * fric")
    for d in range(up):
        A(f"stop{d} = -v[b,t,n][{d}]*m/dt_v - f{d}   # static friction: zero the trial velocity")
    for d in range(up):
        A("if ti.static(FCOUNT):")
        A(f"    _vt = v[b,t,n][{d}] + f{d}*dt_v/m")
        A(f"    _fo = ti.max(-lim, ti.min(lim, -v[b,t,n][{d}]*m/dt_v))")
        A("    if ti.abs(_vt + _fo*dt_v/m) > ti.abs(_vt) + 1e-9:")
        A("        fcnt[b] += 1")
        A(f"f{d} += ti.max(-lim, ti.min(lim, stop{d}))")
    A(f"nv{up} = v[b,t,n][{up}] + f{up}*dt_v/m")
    for d in range(up):
        A(f"nv{d} = v[b,t,n][{d}] + f{d}*dt_v/m")
    A("v[b,t+1,n] = ti.Vector([" + ", ".join(f"nv{d}" for d in range(D)) + "])")
    A("if ti.static(USE_ALPHA):")
    A("    x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*(dt_v*alpha[b,t])")
    A("else:")
    A("    x[b,t+1,n] = x[b,t,n] + v[b,t+1,n]*dt_v")
    ind = " " * 16
    body_src = "\n".join(ind + ln for ln in L)
    return (
        "def _make_spring_integrate_kernel(ti, x, v, force, mass_f, node_mask,"
        " sa, sb, srest, sstiff, sdamp, act, nsp_cnt, nsp_idx, nsp_sgn, B,"
        " sscale, dt_v, md, fric, fcnt, gk, gc, MSD, DO_COL, NMAX, cthresh,"
        " ckc, bonded, USE_ALPHA, alpha, FCOUNT):\n"
        "    @ti.kernel\n"
        "    def k(t: ti.i32, c: ti.i32, n_nodes: ti.i32):\n"
        "        for b, n in ti.ndrange(B, n_nodes):\n"
        "            if node_mask[b, n] > 0:\n"
        f"{body_src}\n"
        "    return k\n"
    )


def kernel_cache_dir(cache_dir=None):
    """Folder that receives the generated kernel files (created if missing)."""
    if cache_dir is None:
        cache_dir = os.environ.get("LIHD_KERNEL_CACHE")
    if cache_dir is None:
        from lihd import user_cache_dir
        cache_dir = user_cache_dir("kernels")
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _compile_source(src, filename, cache_dir=None):
    """Write ``src`` to the cache folder (atomically, only if changed) and exec it."""
    folder = kernel_cache_dir(cache_dir)
    path = folder / filename
    try:
        stale = path.read_text() != src
    except OSError:
        stale = True
    if stale:
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".py.tmp")
        with os.fdopen(fd, "w") as fh:
            fh.write(src)
        os.replace(tmp, path)
    ns = {}
    exec(compile(src, str(path), "exec"), ns)
    return ns


def build_fem_kernel(D, x, force, tn, dm_inv, rest_vol, B, mu, lam, alpha_v, volbar,
                     cache_dir=None):
    """Compile the generated element force kernel for dimension ``D``."""
    ns = _compile_source(fem_kernel_source(D), f"fem_D{D}.py", cache_dir)
    return ns["_make_fem_kernel"](ti, x, force, tn, dm_inv, rest_vol, B, mu, lam,
                                  alpha_v, volbar)


def build_spring_integrate_kernel(D, x, v, force, mass_f, node_mask, sa, sb, srest, sstiff,
                                  sdamp, act, nsp_cnt, nsp_idx, nsp_sgn, B, sscale, dt_v, md,
                                  fric, gk, gc, MSD, alpha, cache_dir=None):
    """Compile the generated muscle-gather and time-step kernel for dimension ``D``.

    The switches that were off in every run are passed as constants: no node-sphere gather
    (``DO_COL=False``), no friction counter (``FCOUNT=False``), and the self-contact step
    factor ``alpha`` always applied (``USE_ALPHA=True``)."""
    ns = _compile_source(spring_integrate_kernel_source(D), f"spring_integrate_D{D}.py",
                         cache_dir)
    return ns["_make_spring_integrate_kernel"](
        ti, x, v, force, mass_f, node_mask, sa, sb, srest, sstiff, sdamp, act, nsp_cnt,
        nsp_idx, nsp_sgn, B, sscale, dt_v, md, fric, None, gk, gc, MSD, False, 1, 0.0, 0.0,
        None, True, alpha, False)
