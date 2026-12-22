"""Measures of rolling and ralking from dense CPU replays of the champions.

Methods, Ralking; Supplementary S13 (Measures, rolling and ralking) and Supplementary Fig. "Rolling and ralking";
the "Turns" column of the Supplementary Table of champions.

A dense replay stores the position of every node every 8 physics steps (180 frames per second over
the 10-s episode) and the node weights (mass over body mass). Axis 0 is the direction of travel and
the last axis is up; the floor is the plane x_up = 0.014 m. Three measures are computed here:

1. Rigid-rotation fit (`rigid_rotation`): at every frame the rotation that best carries the
   starting shape onto the current one (centred on the centre of mass, weighted by mass, no
   mirror images), and the net turns in every coordinate plane from the summed small rotations
   between frames. A champion rolls if it turns more than 0.9 times in the plane of travel and
   gravity. Also the cruder winding measure (summed angle each node sweeps about the centre of
   mass) and the "rolling without slip on a point below the centre of mass" share of distance.
2. Velocity split at the ground contacts (`contact_split`): the body's rotation rate is fitted to
   the node velocities at every frame; at the loaded contacts the forward speed of the centre of
   mass is split exactly into slip, rolling (one term per plane that contains x) and change of
   shape; frames with no contact are counted as in the air.
3. Circulation (`circulation`): the share of the body's mass whose angle about the centre of mass,
   in the plane of travel and gravity, goes round more than once (from 1 s to the end).

Planes are keyed by simulator axes: "ij" is the plane of axes i and j, so "0j" is (x, axis j), with
axis letters x y z w v.
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
from scipy.linalg import logm

ROLL_THRESHOLD = 0.9          # turns in 10 s in the plane of travel and gravity
FLOOR = 0.014                 # m, height of the floor plane
GROUND_K, GROUND_C, G = 24000.0, 240.0, 9.8   # floor stiffness (s^-2) and damping (s^-1) per unit mass; gravity (m s^-2)


def load_dense(path):
    """A dense replay: positions X (frames, nodes, d) in float64, weights, frame step, elements, muscles, meta."""
    z = np.load(path, allow_pickle=False)
    return {"X": z["X"].astype(np.float64), "w": z["w"].astype(np.float64), "dt": float(z["dt"]),
            "simp": z["simp"], "springs": z["springs"], "meta": json.loads(str(z["meta"]))}


# ---------------------------------------------------------------------- 1. rigid-rotation fit
def kabsch(Y0, Y, w):
    """Rotation R (det +1) minimising sum w |R y0 - y|^2 for centred clouds, and the relative RMS residual."""
    H = (Y0 * w[:, None]).T @ Y
    U, S, Vt = np.linalg.svd(H)
    Dg = np.ones(len(S))
    Dg[-1] = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag(Dg) @ U.T
    den = max((Y ** 2).sum(1) @ w, 1e-12)
    res = math.sqrt(max(((Y - Y0 @ R.T) ** 2).sum(1) @ w, 0.0) / den)
    return R, res


def _logrot(R):
    L = np.real(logm(R))
    return 0.5 * (L - L.T)


def fit_rotations(X, w):
    """Best rotation of frame 0 onto every frame; residuals, centre of mass and centred positions."""
    com = np.einsum("tnd,n->td", X, w)
    Y = X - com[:, None, :]
    Rs, res = zip(*(kabsch(Y[0], Y[t], w) for t in range(len(Y))))
    return np.array(Rs), np.array(res), com, Y


def step_generators(Rs):
    """Small rotation between successive frames, log(R(t+1) R(t)^T); entry [j, i] turns axis i towards j."""
    return np.array([_logrot(Rs[t + 1] @ Rs[t].T) for t in range(len(Rs) - 1)])


def net_turns(L):
    """Net turns per plane: the summed small rotations divided by 2 pi, as a matrix and as {'ij': turns}."""
    N = L.sum(0) / (2 * math.pi)
    d = N.shape[0]
    return N, {f"{i}{j}": float(N[j, i]) for i, j in itertools.combinations(range(d), 2)}


def invariant(A):
    """Rates w1 >= w2 and bases of the invariant planes of an antisymmetric matrix."""
    d = A.shape[0]
    ev, V = np.linalg.eigh(-A @ A)
    o = np.argsort(ev)[::-1]
    ev, V = np.clip(ev[o], 0, None), V[:, o]
    w1 = math.sqrt(ev[0])
    w2 = math.sqrt(ev[2]) if d >= 4 else 0.0
    return w1, w2, V[:, :2], (V[:, 2:4] if d >= 4 else None), V


def _plane_angles(P, Q):
    s = np.clip(np.linalg.svd(P.T @ Q, compute_uv=False), 0, 1)
    return np.degrees(np.arccos(s))


def winding(Y, w):
    """Mass-weighted mean over nodes of the angle swept about the centre of mass in each plane, in turns."""
    d = Y.shape[2]
    out = {}
    for i, j in itertools.combinations(range(d), 2):
        ph = np.arctan2(Y[:, :, j], Y[:, :, i])
        dp = (np.diff(ph, axis=0) + np.pi) % (2 * np.pi) - np.pi
        out[f"{i}{j}"] = float((dp @ w).sum() / (2 * math.pi))
    return out


def rigid_rotation(X, w, dt, distance=None):
    """Net turns per plane from the rigid-rotation fit, and the rolling share of distance of a wheel.

    Sign: turns in plane 'ij' > 0 rotate axis i towards axis j, so rolling forward along +x gives
    negative turns in the plane of travel and gravity."""
    F, n, d = X.shape
    up = d - 1
    Rs, res, com, Y = fit_rotations(X, w)
    L = step_generators(Rs)
    N, turns = net_turns(L)
    out = {"turns": turns, "winding_turns": winding(Y, w),
           "fit_residual_mean": float(res.mean()), "fit_residual_p95": float(np.percentile(res, 95)),
           "cumulative_travel_gravity": (np.cumsum([l[up, 0] for l in L]) / (2 * math.pi)).astype(np.float32)}
    if d >= 3:
        n1, n2, P1, _, _ = invariant(N)
        E = np.zeros((d, 2))
        E[0, 0] = 1
        E[up, 1] = 1
        B = P1 @ P1.T @ N @ P1 @ P1.T
        out["net_principal_turns"] = float(n1) * (1 if float(B[up, 0]) >= 0 else -1)
        out["net_second_turns"] = float(n2)
        out["principal_plane_vs_travel_gravity_deg"] = _plane_angles(P1, E).tolist()
    # Rolling without slip on a point below the centre of mass: distance 2 pi |turns| h.
    dist = float(com[-1, 0] - com[0, 0]) if distance is None else distance
    n_roll = turns[f"0{up}"]
    h = com[:, up] - FLOOR
    r_enc = np.sqrt(Y[:, :, 0] ** 2 + Y[:, :, up] ** 2).max(1)
    out["wheel"] = {"distance": dist, "com_distance": float(com[-1, 0] - com[0, 0]), "turns_travel_gravity": n_roll,
                    "com_height_mean": float(h.mean()), "share_com_height": float(-2 * math.pi * n_roll * h.mean() / dist),
                    "share_enclosing_radius": float(-2 * math.pi * n_roll * r_enc.mean() / dist)}
    return out


# ---------------------------------------------------------------------- 2. split at the ground contacts
def _planes(d):
    return [(i, j) for i in range(d) for j in range(i + 1, d)]


def contact_split(X, w, dt, chunk=200, feet=8):
    """Split of forward speed at the loaded contacts into rolling, change of shape and slip.

    At a loaded node c the forward speed of the centre of mass is exactly
        v_com = v_c - (Omega r_c)_x - u_c,x,
    with Omega the body's rotation rate fitted by mass-weighted least squares to the node velocities
    about the centre of mass, r_c the node's offset from the centre of mass and u_c the velocity
    left after removing translation and rotation (change of shape). Each term is averaged over the
    contacts, weighted by the floor's normal force, and integrated over time; frames with no loaded
    node are counted as in the air."""
    w = w / w.sum()
    T, N, D = X.shape
    up = D - 1
    V = np.gradient(X, dt, axis=0)
    c = np.einsum("tnd,n->td", X, w)
    vc = np.einsum("tnd,n->td", V, w)
    r = X - c[:, None]
    u_rel = V - vc[:, None]
    P = _planes(D)
    nP = len(P)
    om = np.zeros((T, nP))
    U = np.zeros_like(X)
    for t0 in range(0, T, chunk):       # A is (frames, nodes, d, planes): built a chunk at a time
        sl = slice(t0, min(T, t0 + chunk))
        A = np.zeros((sl.stop - sl.start, N, D, nP))
        for k, (i, j) in enumerate(P):
            A[:, :, i, k] = -r[sl][:, :, j]
            A[:, :, j, k] = r[sl][:, :, i]
        M = np.einsum("tndp,tndq,n->tpq", A, A, w)
        b = np.einsum("tndp,tnd,n->tp", A, u_rel[sl], w)
        om[sl] = np.linalg.solve(M + 1e-12 * np.eye(nP), b[..., None])[..., 0]
        U[sl] = u_rel[sl] - np.einsum("tndp,tp->tnd", A, om[sl])
    theta = np.concatenate([np.zeros((1, nP)), np.cumsum(0.5 * (om[1:] + om[:-1]) * dt, axis=0)]) / (2 * np.pi)
    # floor normal force per unit body mass (the simulator's penalty law)
    h = X[:, :, up]
    depth = FLOOR - h
    pen = np.maximum(depth, 0)
    Nf = np.maximum(GROUND_K * (depth + pen ** 2 / FLOOR) * w[None] - GROUND_C * np.minimum(0, V[:, :, up]) * w[None], 0)
    Nf[h >= FLOOR] = 0.0
    hor = [k for k in range(D) if k != up]
    sp_h = np.linalg.norm(V[:, :, hor], axis=2)
    cont = Nf > 0
    vfwd = vc[:, 0]
    dist = float(c[-1, 0] - c[0, 0])
    Ws = Nf.sum(1)

    def cavg(F_):
        return np.where(Ws > 0, (Nf * F_).sum(1) / np.maximum(Ws, 1e-12), np.nan)
    slip_speed = cavg(sp_h)
    slip_x = cavg(V[:, :, 0])
    defo_x = -cavg(U[:, :, 0])
    roll_by_plane = {f"{i}{j}": om[:, k] * cavg(r[:, :, j]) for k, (i, j) in enumerate(P) if i == 0}
    flight = Ws <= 0
    ok = ~flight

    def tint(y):
        return float(np.nansum(y[ok]) * dt)
    split = {"distance": dist, "flight_frac_time": float(flight.mean()), "flight_distance": float(vfwd[flight].sum() * dt),
             "slip": tint(slip_x), "deformation": tint(defo_x), "roll_by_plane": {k: tint(v) for k, v in roll_by_plane.items()}}
    split["roll_total"] = float(sum(split["roll_by_plane"].values()))
    split["check_sum_minus_com"] = split["slip"] + split["deformation"] + split["roll_total"] + split["flight_distance"] \
        - float(vfwd.sum() * dt)
    share = {"roll": split["roll_total"] / dist, "deformation": split["deformation"] / dist,
             "slip": split["slip"] / dist, "flight": split["flight_distance"] / dist}
    m1 = np.arange(T) * dt >= 1.0
    out = {"distance": dist, "split_of_distance": split, "split_share": share,
           "net_turns_velocity_fit": {f"{i}{j}": float(theta[-1, k]) for k, (i, j) in enumerate(P)},
           "stance_slip_speed_mean": float(np.nanmean(slip_speed[m1])),
           "stance_slip_over_com_speed": float(np.nanmean(slip_speed[m1]) / max(abs(vfwd[m1].mean()), 1e-9)),
           "stick_frac_loaded_node_frames": float((cont & (sp_h < 0.05)).sum() / max(cont.sum(), 1)),
           "mean_load_over_weight": float(Nf.sum(1).mean() / G)}
    # Time series for drawing one champion: roll angle in the plane of travel and gravity (forward
    # positive), the rolling and shape-change terms, the forward speed, and which foot is down.
    kxu = P.index((0, up))
    series = {"dt": dt, "roll_angle": -theta[:, kxu] * 2 * np.pi, "roll_travel_gravity": roll_by_plane[f"0{up}"],
              "shape_change": defo_x, "forward_speed": vfwd}
    ever = np.where(cont.any(0))[0]
    if len(ever):
        # feet: every node that is ever loaded, grouped by k-means on its starting position and
        # ordered by angle about the centre of mass in the starting plane of travel and gravity
        from scipy.cluster.vq import kmeans2
        k_feet = min(feet, len(ever))
        cen, lab = kmeans2(r[0][ever], k_feet, minit="++", seed=np.random.default_rng(0))
        order = np.argsort(np.arctan2(cen[:, up], cen[:, 0]))
        raster = np.zeros((k_feet, T), bool)
        for gi, g in enumerate(order):
            raster[gi] = cont[:, ever[lab == g]].any(1)
        series["feet_down"] = raster
    return out, series


# ---------------------------------------------------------------------- 3. circulation
def circulation(X, w, dt, t0=1.0):
    """Share of the mass that goes round the centre of mass more than once (and three times) in the
    plane of travel and gravity, from t0 to the end; and the mass-weighted mean number of turns."""
    w = w / w.sum()
    F, N, D = X.shape
    up = D - 1
    k0 = int(round(t0 / dt))
    com = np.einsum("n,fnd->fd", w, X)
    sgn = np.sign(com[-1, 0] - com[0, 0]) or 1.0
    R = X - com[:, None, :]
    ang = np.unwrap(np.arctan2(R[k0:, :, up], R[k0:, :, 0]), axis=0)
    turns = (ang[-1] - ang[0]) / (2 * np.pi)
    fwd = -sgn * turns                                 # positive in the sense of a wheel rolling forward
    hmin = X[:, :, up].min(1)
    return {"share_mass_gt1_turn": float(w[np.abs(turns) > 1].sum()),
            "share_mass_gt3_turns": float(w[np.abs(turns) > 3].sum()),
            "mean_turns_forward_sense": float(w @ fwd),
            "airborne_frac_after_1s": float((hmin[k0:] > FLOOR).mean())}
