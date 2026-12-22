"""Supplementary Fig. "Physics check in every dimension" (Supplementary S2).

A block of cells with its muscles off, simulated with the settings of the reported runs in 2D to 5D:
a, dropped from 1 m (released, first touch, deepest squash, settled); b, its energy over time,
stacked: kinetic energy of the motion of the centre of mass, of the best-fitting rigid rotation and
of the remaining motion, height, elastic energy, and on top the energy removed so far by the floor,
friction, drag and damping; a line marks the energy at the start, so any energy not accounted for
shows as the gap between the top of the stack and the line; c, the same for the block standing on
the floor and set spinning.

Inputs:  data/figures/supp_fig_physics_check/drop_{2..5}D.{npz,json} (panel a: the drawn frames) and
         {drop,flick}_split_{2..5}D.{npz,json} (panels b and c: energy series with the kinetic split),
         compact copies of the passive runs made for the paper (validation/block_drop.py repeats
         them). --raw also writes the compact flicks without the
         split (flick_{2..5}D) and the champion drops (champion_{2..5}D), which
         analysis/text_numbers_physics.py reads.
Outputs: outputs/supp_fig_physics_check.{pdf,png} and outputs/supp_fig_physics_check_values.json
         (energy at the start, gap between the top of the stack and the energy at the start, smallest
         value of each band, frame times).
Run:     python analysis/supp_fig_physics_check.py
         python analysis/supp_fig_physics_check.py --raw DIR   re-make the compact inputs from the
                                                               full outputs of validation/block_drop.py,
                                                               into outputs/physics_check_inputs/, and
                                                               draw the figure from them
         add --update-data to write the compact inputs into data/figures/supp_fig_physics_check/ instead
         (replacing the shipped ones), --no-draw to stop after writing them
Run time: 9 to 15 minutes on one CPU core (the pictures are drawn by a small software rasteriser).
Needs the simulator: no (only to regenerate the drops with validation/block_drop.py).
"""
from __future__ import annotations

import argparse
import colorsys
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import paths  # noqa: E402

NAME = "supp_fig_physics_check"
DATA = paths.FIGURE_DATA / NAME
DIMS = (2, 3, 4, 5)
MM = 1 / 25.4
INK = "#1b2430"
INK_RGB = np.array([0.106, 0.141, 0.188])
GREY_RGB = np.array([0x9e, 0xa3, 0xad]) / 255.0
# Dimension colours as printed in this figure (row labels only).
DIMC = {2: "#440154", 3: "#31688E", 4: "#21918C", 5: "#5EC962"}
# Stacked energy bands of b and c, bottom to top: motion in warm shades, stored energy in cool and grey, removed energy pale.
BANDS = (("KE_trans", "motion of centre", "#8c2d1c"), ("KE_rot", "rotation", "#cf6a43"), ("KE_def", "other motion", "#f4b183"),
         ("height", "height", "#4f6d8f"), ("elastic", "elastic", "#a9a9a9"),
         ("removed", "removed (floor, friction, drag, damping)", "#ddd3bb"))
T_PANEL = 2.0          # seconds shown in b and c (both blocks are at rest by then)

# ---------------------------------------------------------------- data
ENERGY_KEYS = ("t", "KE", "grav", "elastic", "contact", "work_nc", "total")
SPLIT_KEYS = ("t", "KE", "grav", "elastic", "contact", "work_nc", "KE_trans", "KE_rot", "KE_def")


def contact_frame_and_squash(frame_t, frame_up_min, frame_vol):
    """Indices of the recorded frames shown in a: release, first touch, deepest squash, last."""
    touch = frame_up_min <= 0.02
    k_contact = int(np.argmax(touch)) if touch.any() else len(frame_t) // 4
    k_comp = int(np.nanargmin(np.where(frame_t < 1.5, frame_vol, np.inf)))
    if k_comp <= k_contact:
        k_comp = min(k_contact + 3, len(frame_t) - 1)
    return [0, k_contact, k_comp, len(frame_t) - 1]


def compact_run(npz, stats, keep_frames):
    """Keep only what this figure and the text numbers read from a full block_drop.py output."""
    z = np.load(npz, allow_pickle=False)
    out = {k: z[k].astype(np.float64) for k in ENERGY_KEYS}
    out["vol_ratio"] = z["vol_ratio"].astype(np.float64)
    idx = z["frame_idx"]
    frames = z["frames"].astype(np.float32)
    up = frames.shape[2] - 1
    out["frame_t"] = z["t"][idx].astype(np.float64)
    out["frame_up_min"] = frames[:, :, up].min(1)
    out["frame_up_max"] = frames[:, :, up].max(1)
    out["frame_vol"] = z["vol_ratio"][idx].astype(np.float64)
    if keep_frames:
        sel = np.array(contact_frame_and_squash(out["frame_t"], out["frame_up_min"], out["frame_vol"]))
        out["frame_sel"] = sel.astype(np.int32)
        out["frames"] = frames[sel]
        out["simplexes"] = z["simplexes"].astype(np.int32)
    s = json.loads(Path(stats).read_text())
    ph = s["settings"]
    meta = {
        "dimension": s["dim"], "finite": s["finite"],
        "body": {"cells": s["body"]["cells"], "nodes": s["body"]["nodes"], "total_mass_kg": s["body"]["total_mass"]},
        "settings": {k: ph[k] for k in ("mu", "lambda", "spring_scale", "mass_scale", "mass_floor", "damping_cap",
                                         "substeps", "dt_s", "friction", "ground_k", "ground_c", "drag", "self_contact",
                                         "contact_radius_m", "kappa")},
        "energy_total": {k: s["energy_total"][k] for k in ("max_step_increase", "n_increasing_steps", "float32_scale")},
        "settle": {k: s["settle"][k] for k in ("vol_ratio_min", "vol_ratio_final", "max_inverted_simplices")},
        "budget": {k: s["budget"][k] for k in ("n_capped_steps", "injected_in_capped_steps_over_Mgh",
                                                "residual_other_steps_over_Mgh")},
        "force_check_max_rel_err": max(c["rel_err"] for c in s["force_check"]),
        "gradient_check_rel_err": s["gradient_check"]["rel_err"],
        "flick": s.get("flick"),
    }
    return out, meta


def compact_split(npz, stats):
    """Keep the energy series with the kinetic split (panels b, c) and the momentum series (the momentum check of
    analysis/text_numbers_physics.py) from a full validation/block_drop.py output."""
    npz = Path(npz)
    z = np.load(npz, allow_pickle=False)
    out = {k: z[k].astype(np.float64) for k in SPLIT_KEYS}
    if npz.name.startswith("drop"):                  # momentum at release and at first contact (free-fall check)
        out["P"] = z["P"].astype(np.float64)
    out["momentum_residual_norm"] = np.linalg.norm(z["mom_res"], axis=1)
    out["internal_force_sum_norm"] = np.linalg.norm(z["Fint_sum"], axis=1)
    out["internal_force_abs_sum"] = z["Fint_abs"].astype(np.float64)
    out["airborne"] = np.where(np.isfinite(z["airborne"]), z["airborne"], -1).astype(np.int8)   # -1: not computed
    s = json.loads(Path(stats).read_text())
    meta = {"dimension": s["dim"], "total_mass_kg": float(z["mass"].sum()), "dt_s": s["settings"]["dt_s"],
            "drag": s["settings"]["drag"], "kinetic_split": s["kinetic_split"], "flick": s.get("flick")}
    return out, meta


def write_compact(raw_dir):
    """Write the compact inputs of this figure (into DATA) from validation/block_drop.py outputs in raw_dir.

    Expected names in raw_dir: drop_<d>D, flick_<d>D and champion_<d>D (.npz and .json). Each drop and flick gives
    two compact files: <kind>_<d>D (frames of the drops, energy series, summary) and <kind>_split_<d>D."""
    raw = Path(raw_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    for kind in ("drop", "flick", "champion"):
        for d in DIMS:
            stem = f"{kind}_{d}D"
            if not (raw / f"{stem}.npz").exists():
                print("missing", raw / f"{stem}.npz")
                continue
            arrays, meta = compact_run(raw / f"{stem}.npz", raw / f"{stem}.json", keep_frames=(kind == "drop"))
            if kind in ("drop", "flick"):
                sa, sm = compact_split(raw / f"{stem}.npz", raw / f"{stem}.json")
                np.savez_compressed(DATA / f"{kind}_split_{d}D.npz", **sa)
                (DATA / f"{kind}_split_{d}D.json").write_text(json.dumps(sm, indent=1))
                print("wrote", DATA / f"{kind}_split_{d}D.npz")
            if kind == "champion":
                z = np.load(raw / f"{stem}.npz", allow_pickle=False)
                arrays["self_contact"] = z["selfcontact"].astype(np.int8)
                arrays["step_scale"] = z["alpha"].astype(np.float32)
            np.savez_compressed(DATA / f"{stem}.npz", **arrays)
            (DATA / f"{stem}.json").write_text(json.dumps(meta, indent=1))
            print("wrote", DATA / f"{stem}.npz")


def load(kind, d):
    p = DATA / f"{kind}_{d}D.npz"
    if not p.exists():
        raise SystemExit(f"missing {p}: fetch the repository data or run validation/block_drop.py and --raw")
    z = np.load(p, allow_pickle=False)
    run = {k: z[k] for k in z.files}
    run["meta"] = json.loads((DATA / f"{kind}_{d}D.json").read_text())
    run["src"] = str(p.relative_to(paths.REPO))
    return run


def load_split(kind, d):
    return load(f"{kind}_split", d)


def frame(run, k):
    """Positions of recorded frame k (only the frames this figure draws are stored)."""
    hit = np.where(run["frame_sel"] == k)[0]
    if not len(hit):
        raise KeyError(f"frame {k} is not stored")
    return run["frames"][hit[0]].astype(float)


# ---------------------------------------------------------------- energy
def components(run):
    """Energy terms over the energy at t = 0; height is measured from the final resting height. Used by
    analysis/text_numbers_physics.py for the drift of the energy account (the figure uses `stacked`)."""
    ok = np.isfinite(run["total"])
    last = np.where(ok)[0][-1]
    ke = run["KE"]
    gr = run["grav"] - run["grav"][last]
    el = run["elastic"] + run["contact"]
    tot = ke + gr + el
    wcum = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(run["work_nc"][:-1]))])
    acc = tot - wcum            # total plus the energy removed so far: constant for an exact integrator
    e0 = tot[0]
    return {"KE": ke / e0, "grav": gr / e0, "elastic": el / e0, "total": tot / e0, "account": acc / e0,
            "E0": e0, "removed": -wcum / e0}


def stacked(run):
    """Bands of b and c over the energy at t = 0. Height is measured from the lowest centre-of-mass height reached in the
    run, so that every band is non-negative; the top of the stack is total energy plus the energy removed so far."""
    assert all(np.isfinite(run[k]).all() for k in ("KE", "grav", "elastic", "contact")), "non-finite energy"
    gr = run["grav"] - np.nanmin(run["grav"])
    el = run["elastic"] + run["contact"]
    wcum = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(run["work_nc"][:-1]))])
    b = {"KE_trans": run["KE_trans"], "KE_rot": run["KE_rot"], "KE_def": run["KE_def"], "height": gr, "elastic": el,
         "removed": -wcum}
    tot = run["KE"] + gr + el
    e0 = tot[0]
    out = {k: v / e0 for k, v in b.items()}
    out["total"] = tot / e0
    out["account"] = (tot - wcum) / e0
    out["E0"] = e0
    return out


# ---------------------------------------------------------------- pictures
# The block is drawn as the outer surface of its elements projected to (x, y, up); in 4D the
# hidden axis z is a colour ramp, in 5D the hidden axes z and w are red and blue.
PW = PH = 900          # tile size in pixels
SS = 2                 # supersampling
HULL_RGB = np.array([0.86, 0.41, 0.31])
TURBO = np.array([[0x3b, 0x4c, 0xc0], [0x22, 0xc5, 0x5e], [0xea, 0xb3, 0x08], [0xef, 0x44, 0x44]]) / 255.0
KEY_L = np.array([-0.35, -0.55, 0.76]) / np.linalg.norm([-0.35, -0.55, 0.76])
SHADOW_OPACITY = 0.36
GRID_S = 0.5           # floor grid spacing (m)
GAIN5 = 2.5            # contrast stretch of the 5D colours about mid-range
CAMERA = {"az": 0.50, "el": 0.30, "dist": 3.8 * 2.2, "edges": 0.14}
AZ = {3: 1.0}          # 3D camera turned so the face the block rests on spans the picture


def boundary_tris(simp):
    """Triangles of the boundary faces of a simplicial complex (faces shared by one element only)."""
    fc = Counter()
    for s in simp:
        s = sorted(int(v) for v in s)
        for i in range(len(s)):
            fc[tuple(s[:i] + s[i + 1:])] += 1
    tr = set()
    for f, c in fc.items():
        if c == 1:
            tr.update(itertools.combinations(f, 3))
    return np.array(sorted(tr), int)


class Cam:
    """Perspective look-at camera; az = 0 looks along +y, so travel (+x) runs left to right."""

    def __init__(self, target, az, el, dist):
        self.T = np.asarray(target, float)
        d = np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])
        self.C = self.T + dist * d
        self.f = -d
        self.r = np.cross(self.f, [0, 0, 1.0])
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)

    def proj(self, P):
        P = np.asarray(P, float) - self.C
        x, y, z = P @ self.r, P @ self.u, P @ self.f
        return x / z, y / z, -z

    def rays(self, sx, sy):
        d = self.f[None] + sx[..., None] * self.r + sy[..., None] * self.u
        return np.broadcast_to(self.C, d.shape), d


def raster(sx, sy, dep, tris, win, W, H, attrs):
    """z-buffer: triangle id (-1 empty), depth (larger = nearer) and interpolated vertex attributes."""
    x0, x1, y0, y1 = win
    X = (sx - x0) / (x1 - x0) * W
    Y = (y1 - sy) / (y1 - y0) * H
    zb = np.full((H, W), -1e9, np.float32)
    ib = np.full((H, W), -1, np.int32)
    A = attrs.shape[1]
    ab = np.zeros((H, W, A), np.float32)
    for m, f in enumerate(tris):
        xa, xb, xc = X[f]
        ya, yb, yc = Y[f]
        minx = max(int(min(xa, xb, xc)), 0)
        maxx = min(int(math.ceil(max(xa, xb, xc))), W - 1)
        miny = max(int(min(ya, yb, yc)), 0)
        maxy = min(int(math.ceil(max(ya, yb, yc))), H - 1)
        if maxx < minx or maxy < miny:
            continue
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(den) < 1e-9:
            continue
        gx = np.arange(minx, maxx + 1) + 0.5
        gy = (np.arange(miny, maxy + 1) + 0.5)[:, None]
        l1 = ((yb - yc) * (gx - xc) + (xc - xb) * (gy - yc)) / den
        l2 = ((yc - ya) * (gx - xc) + (xa - xc) * (gy - yc)) / den
        l3 = 1 - l1 - l2
        ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not ins.any():
            continue
        d = l1 * dep[f[0]] + l2 * dep[f[1]] + l3 * dep[f[2]]
        sub = zb[miny:maxy + 1, minx:maxx + 1]
        wm = ins & (d > sub)
        if not wm.any():
            continue
        sub[wm] = d[wm]
        ib[miny:maxy + 1, minx:maxx + 1][wm] = m
        v = l1[..., None] * attrs[f[0]] + l2[..., None] * attrs[f[1]] + l3[..., None] * attrs[f[2]]
        ab[miny:maxy + 1, minx:maxx + 1][wm] = v[wm]
    return ib, zb, ab


def down(img, s):
    H, W = img.shape[:2]
    return img.reshape(H // s, s, W // s, s, *img.shape[2:]).mean((1, 3))


def _hls_pair(rgb):
    h, _, s = colorsys.rgb_to_hls(*np.clip(rgb, 0, 1))
    s = max(s, 0.35)
    return np.array(colorsys.hls_to_rgb(h, 0.33, s)), np.array(colorsys.hls_to_rgb(h, 0.76, s))


def ramp_at(stops, t):
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(len(stops) - 2, np.floor(t).astype(int))
    f = (t - i)[..., None]
    return stops[i] + (stops[i + 1] - stops[i]) * f


def _ramp_table(stops, n=256):
    lo, hi = np.zeros((n, 3)), np.zeros((n, 3))
    for i in range(n):
        lo[i], hi[i] = _hls_pair(ramp_at(stops, np.array(i / (n - 1))))
    return lo, hi


TURBO_LO, TURBO_HI = _ramp_table(TURBO)


def rb_color(r, b):
    return np.stack([0.08 + 0.92 * r, 0.04 + 0 * r, 0.08 + 0.92 * b], axis=-1)


def shade_tris(P3, tris, cam):
    """Lambert shading with a key light from the upper front left, a weak fill and sky light."""
    a, b, c = P3[tris[:, 0]], P3[tris[:, 1]], P3[tris[:, 2]]
    n = np.cross(b - a, c - a)
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(nl > 1e-12, n / np.maximum(nl, 1e-12), np.array([0, 0, 1.0]))
    ctr = (a + b + c) / 3
    n = n * np.sign((n * (cam.C - ctr)).sum(1, keepdims=True) + 1e-12)   # every visible face faces the camera
    L2 = np.array([0.6, 0.3, 0.3]) / np.linalg.norm([0.6, 0.3, 0.3])
    diff = np.clip(n @ KEY_L, 0, 1)
    fill = np.clip(n @ L2, 0, 1)
    sky = 0.5 * (n[:, 2] + 1)
    return np.clip(0.10 + 0.70 * diff + 0.12 * fill + 0.20 * sky, 0, 1)


def natural_shadow(P3, tris, FX, FY, hit, R):
    """Shadow of the body on the floor along the key light, sharper where the body touches it."""
    z = np.maximum(P3[:, 2], 0)
    proj = P3[:, :2] - (z / KEY_L[2])[:, None] * KEY_L[None, :2]
    zt = z[tris].mean(1)
    lo = proj.min(0) - 2.5 * R
    hi = proj.max(0) + 2.5 * R
    cell = float(max(hi - lo) / 900)
    nx = int(math.ceil((hi[0] - lo[0]) / cell)) + 1
    ny = int(math.ceil((hi[1] - lo[1]) / cell)) + 1
    zmax = max(z.max(), 1e-6)
    edges = np.array([0, 0.06, 0.15, 0.30, 0.50, 0.75, 1.01]) * zmax
    acc = np.zeros((ny, nx))
    for b in range(len(edges) - 1):
        sel = (zt >= edges[b]) & (zt < edges[b + 1])
        if not sel.any():
            continue
        im = Image.new("L", (nx, ny), 0)
        dr = ImageDraw.Draw(im)
        for tr in tris[sel]:
            dr.polygon([((proj[v, 0] - lo[0]) / cell, (proj[v, 1] - lo[1]) / cell) for v in tr], fill=255)
        m = np.asarray(im, np.float32) / 255.0
        hmid = 0.5 * (edges[b] + edges[b + 1])
        sig = min(0.035 * R + 0.40 * hmid, 0.45 * R) / cell
        dark = 1.0 / (1.0 + 3.0 * hmid / max(R, 1e-6))
        acc = np.maximum(acc, ndimage.gaussian_filter(m, sig) * dark)
    ix = (FY - lo[1]) / cell
    iy = (FX - lo[0]) / cell
    inside = hit & (ix >= 0) & (ix < ny - 1) & (iy >= 0) & (iy < nx - 1)
    s = ndimage.map_coordinates(acc, [np.clip(ix, 0, ny - 1).ravel(), np.clip(iy, 0, nx - 1).ravel()],
                                order=1).reshape(FX.shape)
    return np.clip(s, 0, 1) * inside


def make_view(first, last, up_max):
    """One fixed camera and window for a whole run, from its first and last frames."""
    D = first.shape[1]
    up = D - 1
    if D == 2:
        L = np.ptp(last[:, 0])
        ww = max(L / 0.62, up_max / 0.86)
        hh = ww * PH / PW
        cx = 0.5 * (last[:, 0].min() + last[:, 0].max())
        return dict(win=(cx - ww / 2, cx + ww / 2, -0.06 * hh, 0.94 * hh))
    P3f = last[:, [0, 1, up]]
    com = P3f.mean(0)
    R = float(np.percentile(np.linalg.norm(P3f - com, axis=1), 90))
    cam = Cam(np.array([com[0], com[1], 0.5 * up_max]), AZ.get(D, CAMERA["az"]), CAMERA["el"],
              CAMERA["dist"] * max(R, 0.45 * up_max))
    xs, ys = [], []
    for q in (first, last):
        P3 = q[:, [0, 1, up]]
        sx, sy, _ = cam.proj(P3)
        z = np.maximum(P3[:, 2], 0)
        sh = np.c_[P3[:, :2] - (z / KEY_L[2])[:, None] * KEY_L[None, :2], np.zeros(len(P3))]
        fx, fy, _ = cam.proj(sh)
        xs += [sx, fx]
        ys += [sy, fy]
    ux, uy = np.concatenate(xs), np.concatenate(ys)
    ww = max(np.ptp(ux) / 0.86, np.ptp(uy) / 0.86 * PW / PH)
    hh = ww * PH / PW
    cx, cy = 0.5 * (ux.min() + ux.max()), 0.5 * (uy.min() + uy.max())
    view = dict(cam=cam, win=(cx - ww / 2, cx + ww / 2, cy - hh / 2, cy + hh / 2), R=R)
    if D == 4:
        rel = last[:, 2] - last[:, 2].mean()
        view["key"] = (float(rel.min()), float(rel.max()))
    view["floor_c"] = last[:, :2].mean(0)
    view["floor_r"] = max(2.2 * R, 1.0)
    if D == 5:   # hidden axes mapped through their rank in the settled frame, so red and blue both read
        rel = last[:, 2:4] - last[:, 2:4].mean(0)
        view["cdf5"] = (np.sort(rel[:, 0]), np.sort(rel[:, 1]))
    return view


def render_2d(q, simp, view):
    win = view["win"]
    ww, hh = win[1] - win[0], win[3] - win[2]
    Wp, Hp = PW * SS, PH * SS

    def px(p):
        return ((p[0] - win[0]) / ww * Wp, (win[3] - p[1]) / hh * Hp)
    hgt = np.maximum(q[:, 1], 0)
    L = np.ptp(q[:, 0])
    w = np.exp(-hgt / (0.06 * max(q[:, 1].max() - q[:, 1].min(), 0.5)))
    xs = ((q[:, 0] - win[0]) / ww * Wp).astype(int)
    row = np.zeros(Wp)
    np.add.at(row, np.clip(xs, 0, Wp - 1), w)
    ppu = Wp / ww
    row = ndimage.gaussian_filter1d(row, 0.025 * L * ppu) + 0.35 * ndimage.gaussian_filter1d(row, 0.08 * L * ppu)
    row = row / max(row.max(), 1e-9) * min(1.0, w.max() * 1.0)
    gy = (win[3] - 0) / hh * Hp
    yy = np.arange(Hp)[:, None] - gy
    prof = np.exp(-0.5 * (yy / (0.007 * Hp)) ** 2)
    a = (np.clip(1.3 * row[None, :] * prof, 0, 1) * 0.28)[..., None]
    bg = (1 - a) * 255 + a * np.array([0.22, 0.24, 0.30]) * 255
    im = Image.fromarray(bg.astype(np.uint8))
    dr = ImageDraw.Draw(im)
    dr.line([(0, gy), (Wp, gy)], fill=(200, 203, 210), width=max(1, SS))
    ylo, yhi = q[:, 1].min(), q[:, 1].max()
    for tr in simp:
        pq = q[tr]
        sh = 0.62 + 0.38 * (pq[:, 1].mean() - ylo) / max(yhi - ylo, 1e-6)
        dr.polygon([px(v) for v in pq], fill=tuple(int(255 * v) for v in np.clip(HULL_RGB * sh, 0, 1)))
    ew = max(1, int(round(1.1 * SS)))
    for tr in simp:
        pts = [px(v) for v in q[tr]]
        dr.line(pts + [pts[0]], fill=(64, 26, 18), width=ew, joint="curve")
    img = np.clip(down(np.asarray(im).astype(np.float32) / 255.0, SS), 0, 1)
    # floor line redrawn in the figure's grey wherever the body does not cover it
    H = img.shape[0]
    gyi = int(round((win[3] - 0) / hh * H))
    body = np.abs(img - 1).sum(2) > 0.25
    for r in range(max(gyi - 1, 0), min(gyi + 1, H)):
        img[r, ~body[r]] = GREY_RGB
    return img


def render(q, simp, view, tris):
    """One picture of the body with positions q (n, d)."""
    D = q.shape[1]
    if D == 2:
        return render_2d(q, simp, view).astype(np.float32)
    up = D - 1
    Wp, Hp = PW * SS, PH * SS
    cam, win, R = view["cam"], view["win"], view["R"]
    P3 = q[:, [0, 1, up]]
    sx, sy, dep = cam.proj(P3)
    if D == 3:
        attrs = np.zeros((len(P3), 1))
    elif D == 4:
        lo, hi = view["key"]
        rel = q[:, 2] - q[:, 2].mean()
        attrs = np.clip((rel - lo) / max(hi - lo, 1e-9), 0, 1)[:, None]
    else:
        rel = q[:, 2:4] - q[:, 2:4].mean(0)
        attrs = np.stack([np.interp(rel[:, j], view["cdf5"][j], np.linspace(0, 1, len(view["cdf5"][j])))
                          for j in (0, 1)], 1)
    ib, zb, ab = raster(sx, sy, dep, tris, win, Wp, Hp, attrs)
    if D == 5:   # interpolation across large faces pulls pixels to mid-range; stretch about the middle
        ab = np.clip(0.5 + (ab - 0.5) * GAIN5, 0, 1)
    cov = ib >= 0
    kk = shade_tris(P3, tris, cam)
    kpix = np.where(cov, kk[np.maximum(ib, 0)], 0.0)[..., None]
    if D == 3:
        col = np.clip(HULL_RGB * (0.30 + 0.76 * kpix) + 0.10 * np.clip(kpix - 0.75, 0, 1), 0, 1)
    elif D == 4:
        idx = np.clip((ab[..., 0] * 255).astype(int), 0, 255)
        col = TURBO_LO[idx] + (TURBO_HI[idx] - TURBO_LO[idx]) * kpix
    else:
        base = rb_color(ab[..., 0], ab[..., 1])
        lo_, hi_ = base * 0.50, base + (1 - base) * 0.35
        col = lo_ + (hi_ - lo_) * kpix
    if cov.any():
        # screen-space occlusion, edges between faces, creases and the silhouette
        depn = np.where(cov, zb, 0).astype(np.float32)
        sig = 0.012 * Wp
        avg = ndimage.gaussian_filter(depn, sig) / np.maximum(ndimage.gaussian_filter(cov.astype(np.float32), sig), 1e-4)
        occl = np.clip((avg - zb) / (0.25 * R), 0, 1) * cov
        col = col * (1 - 0.55 * occl)[..., None]
        e = np.zeros_like(cov)
        for dy, dx in ((0, 1), (1, 0)):
            b = np.roll(np.roll(ib, -dy, 0), -dx, 1)
            zb2 = np.roll(np.roll(zb, -dy, 0), -dx, 1)
            e |= (ib != b) & (ib >= 0) & (b >= 0) & (np.abs(zb - zb2) < 0.06 * R)
        e = ndimage.binary_dilation(e, iterations=1)
        col = np.where(e[..., None], col * (1 - CAMERA["edges"]), col)
        zz = np.where(cov, zb, zb[cov].min() - 10 * R)
        crease = ((ndimage.maximum_filter(zz, 3) - ndimage.minimum_filter(zz, 3)) > 0.35 * R) & cov
        sil = cov ^ ndimage.binary_erosion(cov, iterations=1)
        sil = ndimage.binary_dilation(sil, iterations=2)
        crease = ndimage.binary_dilation(crease, iterations=1)
        line = np.maximum(sil * 0.85, crease * 0.45).astype(np.float32)
    else:
        line = np.zeros(cov.shape, np.float32)
    gx = (np.arange(Wp) + 0.5) / Wp * (win[1] - win[0]) + win[0]
    gy = win[3] - (np.arange(Hp) + 0.5) / Hp * (win[3] - win[2])
    SX, SY = np.meshgrid(gx, gy)
    o, dr_ = cam.rays(SX, SY)
    dz = dr_[..., 2]
    hit = dz < -1e-9
    tt = np.where(hit, -o[..., 2] / np.where(hit, dz, -1), 0.0)
    FX = np.where(hit, o[..., 0] + tt * dr_[..., 0], 0.0)
    FY = np.where(hit, o[..., 1] + tt * dr_[..., 1], 0.0)
    # light grey floor grid, fading with distance from the settled body
    fpx = np.hypot(np.gradient(FX, axis=1), np.gradient(FX, axis=0)) + 1e-9
    fpy = np.hypot(np.gradient(FY, axis=1), np.gradient(FY, axis=0)) + 1e-9
    c0 = view["floor_c"]
    ux = (FX - c0[0]) / GRID_S
    uy = (FY - c0[1]) / GRID_S
    dx = np.abs(ux - np.round(ux)) * GRID_S / fpx
    dy = np.abs(uy - np.round(uy)) * GRID_S / fpy
    hw = 0.75 * SS
    gl = np.maximum(np.clip(0.5 + hw - dx, 0, 1), np.clip(0.5 + hw - dy, 0, 1))
    rr = np.hypot(FX - c0[0], FY - c0[1]) / view["floor_r"]
    gl = gl * np.clip(1.6 - rr, 0, 1) * hit * 0.85
    sa = natural_shadow(P3, tris, FX, FY, hit, R) * SHADOW_OPACITY
    bg = np.ones((Hp, Wp, 3), np.float32)
    bg = bg * (1 - gl[..., None]) + GREY_RGB[None, None] * gl[..., None]
    bg = bg * (1 - sa[..., None]) + np.array([0.22, 0.24, 0.30]) * sa[..., None]
    img = np.where(cov[..., None], col, bg)
    img = img * (1 - line[..., None]) + INK_RGB * line[..., None]
    img = down(np.clip(img, 0, 1), SS)
    img[(img >= 252 / 255).all(2)] = 1.0
    return img.astype(np.float32)


def outline_over(img, ref):
    """Draw the boundary of the body in `ref` as a thin ink line over `img`."""
    m = (ref.max(2) - ref.min(2)) > 0.12
    m = ndimage.binary_opening(ndimage.binary_fill_holes(m), iterations=1)
    edge = m ^ ndimage.binary_erosion(m, iterations=6)
    out = img.copy()
    out[edge] = 0.1 * out[edge] + 0.9 * INK_RGB
    return out


# ---------------------------------------------------------------- figure
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.common import style
    style.apply()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": style.FONT_FAMILY,
                         "mathtext.it": f"{style.FONT_FAMILY}:bold:italic", "mathtext.bf": f"{style.FONT_FAMILY}:bold",
                         "axes.unicode_minus": True,
                         "font.size": 7.5, "font.weight": "bold", "axes.labelweight": "bold",
                         "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                         "xtick.major.size": 3, "ytick.major.size": 3, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK, "text.color": INK, "lines.solid_capstyle": "round"})
    return plt


def key_strip(fig, rect, D):
    """Colour key of the hidden axes: a bar for z in 4D, a red-blue square for z and w in 5D."""
    ax = fig.add_axes(rect)
    if D == 4:
        ramp = np.stack([ramp_at(TURBO, np.array(v)) for v in np.linspace(0, 1, 256)])
        ax.imshow(ramp[None], aspect="auto", interpolation="none")
    else:
        gr, gb = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64))
        ax.imshow(rb_color(gr, gb), origin="lower", aspect="auto", interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def stacked_panel(ax, run, values, key):
    c = stacked(run)
    t = run["t"]
    sl = t <= T_PANEL + 1e-9
    low = np.zeros_like(t)
    band_min = {}
    for k, _, col in BANDS:
        v = c[k]
        band_min[k] = float(np.min(v))
        assert band_min[k] > -1e-6, ("negative band", key, k, band_min[k])     # rounding noise only
        hi = low + np.maximum(v, 0.0)
        ax.fill_between(t[sl], low[sl], hi[sl], color=col, lw=0, zorder=2)
        low = hi
    ax.axhline(1.0, color=INK, lw=0.7, zorder=3)                                # energy at the start
    ax.set_xlim(0, T_PANEL)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1])
    gap = c["account"] - 1.0                                                    # top of the stack minus energy at the start
    m = run["meta"]
    values[key] = {"E0_J": float(c["E0"]), "source": run["src"],
                   "stack_top_minus_start_min_pct": 100 * float(gap.min()), "stack_top_minus_start_max_pct": 100 * float(gap.max()),
                   "stack_top_minus_start_final_pct": 100 * float(gap[-1]),
                   "stack_top_minus_start_max_abs_pct_shown_0_2s": 100 * float(np.abs(gap[sl]).max()),
                   "t_of_max_abs_gap_s": float(t[int(np.argmax(np.abs(gap)))]),
                   "band_min_over_E0": band_min, "kinetic_split": m["kinetic_split"], "flick": m.get("flick"),
                   "removed_end_pct": 100 * float(c["removed"][-1])}


def ptitle(fig, Wf, x, y, letter, title):
    fig.text(x, y, letter, fontsize=10, fontweight="bold", va="bottom", ha="left")
    fig.text(x + 3.6 * MM / Wf, y, title, fontsize=8.5, fontweight="bold", va="bottom", ha="left")


def draw(plt, values):
    drops = {D: load("drop", D) for D in DIMS}
    Wf = 183 * MM
    lab_w, gap = 7.5 * MM, 0.6 * MM
    ylab_w, pgap, pw = 11.0 * MM, 3.5 * MM, 32.0 * MM
    img_w = (Wf - lab_w - 3 * gap - ylab_w - 2 * pw - pgap - 1.5 * MM) / 4
    img_h = img_w
    top = 7.5 * MM
    grid_h = 4 * img_h + 3 * gap
    leg_top = top + grid_h + 9.0 * MM      # a full-width legend band ends the figure
    Hf = leg_top + 7.6 * MM
    fig = plt.figure(figsize=(Wf, Hf), facecolor="white")
    fx = lambda x: x / Wf            # noqa: E731
    fy = lambda y: 1 - y / Hf        # noqa: E731
    ptitle(fig, Wf, fx(0.5 * MM), fy(3.6 * MM), "a", "Block dropped from 1 m")
    for c, h in enumerate(("released", "first touch", "deepest squash", "settled")):
        fig.text(fx(lab_w + c * (img_w + gap) + img_w / 2), fy(top - 0.8 * MM), h, fontsize=7.5, ha="center", va="bottom")
    xb = lab_w + 4 * img_w + 3 * gap + ylab_w
    xc = xb + pw + pgap
    ptitle(fig, Wf, fx(xb - 9.5 * MM), fy(3.6 * MM), "b", "Drop energy")
    ptitle(fig, Wf, fx(xc), fy(3.6 * MM), "c", "Flick energy")
    values["frames_s"], values["drop"], values["flick"] = {}, {}, {}
    for r, D in enumerate(DIMS):
        run = drops[D]
        y0 = top + r * (img_h + gap)
        ylab = y0 + img_h / 2 - (4 * MM if D >= 4 else 0)
        fig.text(fx(0.8 * MM), fy(ylab), f"{D}D", fontsize=8.5, fontweight="bold", va="center", color=DIMC[D])
        if D == 4:
            key_strip(fig, [fx(1.0 * MM), fy(ylab + 5.2 * MM), fx(5.6 * MM), 1.2 * MM / Hf], 4)
            fig.text(fx(3.8 * MM), fy(ylab + 5.5 * MM), "$Z$", fontsize=7.5, va="top", ha="center")
        if D == 5:
            key_strip(fig, [fx(1.4 * MM), fy(ylab + 7.6 * MM), fx(3.4 * MM), 3.4 * MM / Hf], 5)
            fig.text(fx(3.1 * MM), fy(ylab + 7.9 * MM), "$Z$", fontsize=7.5, va="top", ha="center")
            fig.text(fx(5.2 * MM), fy(ylab + 5.9 * MM), "$W$", fontsize=7.5, va="center", ha="left")
        ks = contact_frame_and_squash(run["frame_t"], run["frame_up_min"], run["frame_vol"])
        up = run["frames"].shape[2] - 1
        view = make_view(frame(run, 0), frame(run, ks[-1]), float(run["frame_up_max"].max()))
        tris = boundary_tris(run["simplexes"]) if D >= 3 else None
        tf = run["frame_t"]
        tiles = {}
        for c, k in enumerate(ks):
            tiles[k] = render(frame(run, k), run["simplexes"], view, tris)
            print(f"  {D}D drop, frame {k} drawn", flush=True)
        for c, k in enumerate(ks):
            x0 = lab_w + c * (img_w + gap)
            ax = fig.add_axes([fx(x0), fy(y0 + img_h), fx(img_w), img_h / Hf])
            im = tiles[k]
            if c == 2 and D <= 3:     # thin outline of the body at first touch over the deepest squash
                im = outline_over(im, tiles[ks[1]])
            ax.imshow(im, interpolation="none")
            ax.set_axis_off()
            tlab = "0 s" if c == 0 else ("3 s" if c == 3 else f"{tf[k]:.2f} s")
            fig.text(fx(x0 + img_w - 1.0 * MM), fy(y0 + 1.0 * MM), tlab, fontsize=7.5, va="top", ha="right")
        assert up == D - 1
        values["frames_s"][f"{D}D"] = [round(float(tf[k]), 3) for k in ks]
        ph = img_h - 1.6 * MM
        axb = fig.add_axes([fx(xb), fy(y0 + 0.4 * MM + ph), fx(pw), ph / Hf])
        axc = fig.add_axes([fx(xc), fy(y0 + 0.4 * MM + ph), fx(pw), ph / Hf])
        stacked_panel(axb, load_split("drop", D), values["drop"], f"{D}D")
        stacked_panel(axc, load_split("flick", D), values["flick"], f"{D}D")
        for ax in (axb, axc):
            ax.set_xticks([0, 0.5, 1, 1.5, 2])
            ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
        axc.tick_params(axis="y", labelleft=False)
        if r < 3:
            axb.tick_params(axis="x", labelbottom=False)
            axc.tick_params(axis="x", labelbottom=False)
        else:
            axb.set_xlabel("time (s)", labelpad=1)
            axc.set_xlabel("time (s)", labelpad=1)
        if r == 1:
            axb.set_ylabel("energy / energy at start", labelpad=2)
            axb.yaxis.set_label_coords(-0.21, -0.02)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Patch(facecolor=col, edgecolor="none") for _, _, col in BANDS] + [Line2D([], [], color=INK, lw=0.7)]
    labels = [lab for _, lab, _ in BANDS] + ["energy at start"]
    order = [0, 3, 1, 4, 2, 6, 5]        # filled column by column in two rows
    lax = fig.add_axes([fx(lab_w), fy(Hf - 0.3 * MM), fx(Wf - lab_w), (Hf - leg_top - 0.3 * MM) / Hf])
    lax.set_axis_off()
    lax.legend([hs[i] for i in order], [labels[i] for i in order], ncol=4, frameon=False, loc="center", handlelength=2.0,
               columnspacing=1.6, borderaxespad=0.0, handletextpad=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(paths.output_path(f"{NAME}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, help="folder of validation/block_drop.py outputs; re-make the compact inputs")
    ap.add_argument("--update-data", action="store_true",
                    help="with --raw: write the compact inputs into data/figures/ (replacing the shipped files) "
                         "instead of outputs/physics_check_inputs/")
    ap.add_argument("--no-draw", action="store_true", help="with --raw: stop after writing the compact inputs")
    a = ap.parse_args()
    global DATA
    if a.raw:
        DATA = DATA if a.update_data else paths.OUTPUTS / "physics_check_inputs"
        write_compact(a.raw)
        missing = [f"{k}_{d}D" for k in ("drop", "drop_split", "flick_split") for d in DIMS
                   if not (DATA / f"{k}_{d}D.npz").exists()]
        if a.no_draw or missing:
            print("not drawing:" if missing else "done;", f"compact inputs are in {DATA.relative_to(paths.REPO)}",
                  f"(missing {', '.join(missing)})" if missing else "")
            return
    plt = setup_mpl()
    values = {"note": "E0 = energy at t = 0, with height measured from the lowest centre-of-mass height of the run; "
                      "gap = top of the stack (total energy + energy removed by the floor, friction, drag and damping) "
                      "minus the energy at the start"}
    draw(plt, values)
    values["stack_top_minus_start_max_abs_pct_all_runs"] = max(
        max(abs(v["stack_top_minus_start_min_pct"]), abs(v["stack_top_minus_start_max_pct"]))
        for k in ("drop", "flick") for v in values[k].values())
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(values, indent=1, default=float))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", paths.output_path(f"{NAME}{ext}"))


if __name__ == "__main__":
    main()
