"""Drawing of a body from its node positions and cells, shared by every figure that shows bodies.

Serves Fig. 2, the method illustration of Fig. 3, the Supplementary figures "Every champion",
"From four and five sides" and "Dropping dimensions" (Supplementary S1 and S3), and
analysis/build/champion_poses.py. A body of dimension d is a set of nodes (positions in d dimensions) and
cells split into elements (d-simplices). It is drawn as follows.

- 2D: the elements are filled triangles, shaded by height, with their edges on top; the floor
  is a line.
- 3D and above: three axes are drawn as geometry (the last of them is up), the surface is the
  set of boundary facets of the elements, broken into triangles, rasterised with a z-buffer
  under a perspective camera, lit by a key light and a sky fill, with crease occlusion, faint
  cell edges and a silhouette outline. The floor is a light grey 1 m grid that receives a
  soft shadow. Hidden axes are shown as colour: one hidden axis as a blue-green-yellow-red
  ramp, two hidden axes as red (first) and blue (second).

Axis 0 (x) is the direction of travel and the last axis is up; axis letters are x y z w v.
Nothing here reads files except ``load_gait_frames`` and ``load_poses``.
"""
from __future__ import annotations

import colorsys
import gzip
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import paths
from .style import AXIS_LETTERS

POSES = paths.FIGURE_DATA / "champion_poses"

# ------------------------------------------------------------------ colours
INK = np.array([0.106, 0.141, 0.188])            # outline colour (RGB 0-1)
HULL_RGB = np.array([0.86, 0.41, 0.31])          # terracotta of a plain body
SHADOW_RGB = np.array([0.22, 0.24, 0.30])
GRID_RGB = np.array([0.80, 0.81, 0.83])
LINE_RGB = np.array([0.40, 0.42, 0.46])          # floor line of 2D bodies
RAMP_STOPS = np.array([[0x3b, 0x4c, 0xc0], [0x22, 0xc5, 0x5e], [0xea, 0xb3, 0x08], [0xef, 0x44, 0x44]]) / 255.0

# key light from the upper front left (camera side), as (x, y, up)
KEY_LIGHT = np.array([-0.35, -0.55, 0.76]); KEY_LIGHT /= np.linalg.norm(KEY_LIGHT)
FILL_LIGHT = np.array([0.6, 0.3, 0.3]); FILL_LIGHT /= np.linalg.norm(FILL_LIGHT)
SHADOW_OPACITY = 0.36
EDGE_DARKENING = 0.14                            # faint cell edges on the surface

# default camera: azimuth 0.50 rad toward the front, elevation 0.20 rad, distance 3.8 body radii
CAM_AZ, CAM_EL, CAM_DIST = 0.50, 0.20, 3.8


def axis_letter(i):
    """Upper-case letter of simulator axis i (X = travel, last axis up), as printed on the figures."""
    return AXIS_LETTERS[i].upper()


def _hls_pair(rgb):
    h, l, s = colorsys.rgb_to_hls(*np.clip(rgb, 0, 1))
    s = max(s, 0.35)
    return np.array(colorsys.hls_to_rgb(h, 0.33, s)), np.array(colorsys.hls_to_rgb(h, 0.76, s))


def ramp_at(stops, t):
    """Piecewise linear colour ramp through ``stops`` at t in [0, 1]."""
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(len(stops) - 2, np.floor(t).astype(int)); f = (t - i)[..., None]
    return stops[i] + (stops[i + 1] - stops[i]) * f


def _ramp_table(stops, n=256):
    lo = np.zeros((n, 3)); hi = np.zeros((n, 3))
    for i in range(n):
        lo[i], hi[i] = _hls_pair(ramp_at(stops, np.array(i / (n - 1))))
    return lo, hi


# shadowed and lit tone of every ramp colour (same hue, lightness 0.33 and 0.76)
RAMP_LO, RAMP_HI = _ramp_table(RAMP_STOPS)


def red_blue(r, b):
    """Colour of two hidden axes: red channel = first axis, blue channel = second (both in [0, 1])."""
    return np.stack([0.08 + 0.92 * r, 0.04 + 0 * r, 0.08 + 0.92 * b], axis=-1)


def ramp_image(n=256):
    """1 x n RGB image of the one-hidden-axis ramp, for colour keys."""
    return np.stack([ramp_at(RAMP_STOPS, np.array(v)) for v in np.linspace(0, 1, n)])[None]


def red_blue_square(n=64):
    """n x n RGB image of the two-hidden-axis key (red to the right, blue upward with origin='lower')."""
    gr, gb = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    return red_blue(gr, gb)


# ------------------------------------------------------------------ data
def load_gait_frames(path):
    """Recorded frames of a replay (gait_frames.json.gz): returns (cells, Q (T, N, d) float64, t (T,), the whole record)."""
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    Q = np.array([[n["q"] for n in fr["nodes"]] for fr in d["frames"]], float)
    t = np.array([fr["time"] for fr in d["frames"]])
    return np.array(d["simplexes"], int), Q, t, d


class Poses:
    """Drawn frames of one champion, as stored in data/figures/champion_poses/<campaign>/<d>D_seed<seed>.npz.

    nodes[k] is the (N, d) array of node positions at recorded frame k (simulator axes, metres);
    meta holds the frame choices of each figure and the whole-episode colour ranges.
    """

    def __init__(self, npz, meta):
        z = np.load(npz, allow_pickle=False)
        self.cells = z["cells"].astype(int)
        self.triangles = z["boundary_triangles"].astype(int)
        self.frame_index = [int(k) for k in z["frame_index"]]
        self.time = {int(k): float(t) for k, t in zip(z["frame_index"], z["time"])}
        self._nodes = {int(k): z["nodes"][i].astype(np.float64) for i, k in enumerate(z["frame_index"])}
        self.meta = meta
        self.dim = int(meta["dim"])
        self.travel = np.array(meta["steady_travel"], float)

    def nodes(self, k):
        """Copy of the (N, d) node positions at recorded frame k."""
        return self._nodes[int(k)].copy()


def load_poses(campaign, dim, seed, root=POSES):
    """Drawn frames of the champion of run <dim>D_seed<seed> of a campaign ('main' or 'rolling_penalised')."""
    stem = Path(root) / campaign / f"{dim}D_seed{seed}"
    if not stem.with_suffix(".npz").is_file():
        raise FileNotFoundError(f"{stem}.npz is missing; build it with analysis/build/champion_poses.py")
    return Poses(stem.with_suffix(".npz"), json.loads(stem.with_suffix(".json").read_text()))


def steady_travel(Q, t, t_start=3.0):
    """Displacement of the node centroid over the steady part of the episode (t >= 3 s)."""
    com = Q.mean(1)
    w = t >= t_start
    return com[w][-1] - com[w][0]


def heading_rotation(q, travel, axes=(0, 1)):
    """Rotate the plane of ``axes`` so that the steady travel points along +axes[0].

    q is (..., d); travel is the d-vector of ``steady_travel``. Returns the rotated copy and the angle (degrees)."""
    i, j = axes
    a = -math.atan2(travel[j], travel[i])
    c, s = math.cos(a), math.sin(a)
    q = np.array(q, float, copy=True)
    x, y = q[..., i].copy(), q[..., j].copy()
    q[..., i] = c * x - s * y
    q[..., j] = s * x + c * y
    return q, math.degrees(-a)


def pick_stride(Q, t, window=(4.0, 6.0), contact=0.2):
    """Frame of greatest length along travel (axis 0) inside the time window while touching the ground.

    Length is smoothed over three neighbouring frames; contact means the lowest node is at most 0.2 m up."""
    up = Q.shape[2] - 1
    ok = (t >= window[0]) & (t <= window[1]) & (Q[:, :, up].min(1) <= contact)
    s = np.ptp(Q[:, :, 0], axis=1)
    s = np.convolve(s, np.ones(3) / 3, mode="same")
    return int(np.argmax(np.where(ok, s, -1)))


def boundary_triangles(cells):
    """Triangles of the boundary facets of a complex of elements (facets that belong to one element only).

    In 3D this is the outer surface. In 4D and 5D the boundary is a 3- or 4-dimensional complex; all of
    its triangles are returned, so that its projection to three axes covers the projected body."""
    fc = Counter()
    for s in cells:
        s = sorted(int(v) for v in s)
        for i in range(len(s)):
            fc[tuple(s[:i] + s[i + 1:])] += 1
    tr = set()
    for f, c in fc.items():
        if c == 1:
            tr.update(itertools.combinations(f, 3))
    return np.array(sorted(tr), int)


# ------------------------------------------------------------------ camera and rasteriser
class Camera:
    """Look-at camera. az = 0 looks along +y (travel runs left to right); az > 0 swings toward the front."""

    def __init__(self, target, az=CAM_AZ, el=CAM_EL, dist=1.0, persp=True):
        self.T = np.asarray(target, float)
        d = np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])
        self.C = self.T + dist * d
        self.f = -d
        self.r = np.cross(self.f, [0, 0, 1.0]); self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)
        self.persp = persp

    def proj(self, P):
        P = np.asarray(P, float) - self.C
        x, y, z = P @ self.r, P @ self.u, P @ self.f
        if self.persp:
            return x / z, y / z, -z
        return x, y, -z

    def rays(self, sx, sy):
        if self.persp:
            d = self.f[None] + sx[..., None] * self.r + sy[..., None] * self.u
            o = np.broadcast_to(self.C, d.shape)
        else:
            d = np.broadcast_to(self.f, sx.shape + (3,))
            o = self.C + sx[..., None] * self.r + sy[..., None] * self.u
        return o, d


def rasterise(sx, sy, dep, tris, win, W, H, attrs=None):
    """z-buffer (larger dep = nearer). Returns triangle id per pixel (-1 = empty), depth, and the per-node
    attributes interpolated with barycentric weights (H, W, A)."""
    x0, x1, y0, y1 = win
    X = (sx - x0) / (x1 - x0) * W
    Y = (y1 - sy) / (y1 - y0) * H
    zb = np.full((H, W), -1e9, np.float32)
    ib = np.full((H, W), -1, np.int32)
    A = 0 if attrs is None else attrs.shape[1]
    ab = np.zeros((H, W, max(A, 1)), np.float32)
    for m, f in enumerate(tris):
        xa, xb, xc = X[f]; ya, yb, yc = Y[f]
        minx = max(int(min(xa, xb, xc)), 0); maxx = min(int(math.ceil(max(xa, xb, xc))), W - 1)
        miny = max(int(min(ya, yb, yc)), 0); maxy = min(int(math.ceil(max(ya, yb, yc))), H - 1)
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
        if A:
            v = (l1[..., None] * attrs[f[0]] + l2[..., None] * attrs[f[1]] + l3[..., None] * attrs[f[2]])
            ab[miny:maxy + 1, minx:maxx + 1][wm] = v[wm]
    return ib, zb, ab


def downsample(img, s):
    """Box filter by an integer factor (the images are drawn s times larger, then reduced)."""
    if s == 1:
        return img
    H, W = img.shape[:2]
    return img.reshape(H // s, s, W // s, s, *img.shape[2:]).mean((1, 3))


def shade_triangles(P3, tris, cam):
    """Brightness of every triangle: key light, weak fill from behind, sky ambient; normals face the camera."""
    a, b, c = P3[tris[:, 0]], P3[tris[:, 1]], P3[tris[:, 2]]
    n = np.cross(b - a, c - a); nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(nl > 1e-12, n / np.maximum(nl, 1e-12), np.array([0, 0, 1.0]))
    ctr = (a + b + c) / 3
    v = (cam.C - ctr) if cam.persp else -cam.f[None]
    n = n * np.sign((n * v).sum(1, keepdims=True) + 1e-12)
    diff = np.clip(n @ KEY_LIGHT, 0, 1); fill = np.clip(n @ FILL_LIGHT, 0, 1)
    sky = 0.5 * (n[:, 2] + 1)
    return np.clip(0.10 + 0.70 * diff + 0.12 * fill + 0.20 * sky, 0, 1)


# ------------------------------------------------------------------ floor
def shadow_points(P3):
    """Points of the body projected onto the floor along the key light."""
    z = np.maximum(P3[:, 2], 0)
    return np.c_[P3[:, :2] - (z / KEY_LIGHT[2])[:, None] * KEY_LIGHT[None, :2], np.zeros(len(P3))]


def natural_shadow(P3, tris, FX, FY, hit, R):
    """Shadow alpha on every floor pixel: the boundary triangles projected along the key light, drawn in
    height bands and blurred more the higher the band (sharp at contact, soft and light under raised parts)."""
    z = np.maximum(P3[:, 2], 0)
    proj = P3[:, :2] - (z / KEY_LIGHT[2])[:, None] * KEY_LIGHT[None, :2]
    zt = z[tris].mean(1)
    lo = proj.min(0) - 2.5 * R; hi = proj.max(0) + 2.5 * R
    n = 900
    cell = float(max(hi - lo) / n)
    nx, ny = int(math.ceil((hi[0] - lo[0]) / cell)) + 1, int(math.ceil((hi[1] - lo[1]) / cell)) + 1
    zmax = max(z.max(), 1e-6)
    edges = np.array([0, 0.06, 0.15, 0.30, 0.50, 0.75, 1.01]) * zmax
    acc = np.zeros((ny, nx))
    for b in range(len(edges) - 1):
        sel = (zt >= edges[b]) & (zt < edges[b + 1])
        if not sel.any():
            continue
        im = Image.new("L", (nx, ny), 0); dr = ImageDraw.Draw(im)
        for tr in tris[sel]:
            pts = [((proj[v, 0] - lo[0]) / cell, (proj[v, 1] - lo[1]) / cell) for v in tr]
            dr.polygon(pts, fill=255)
        m = np.asarray(im, np.float32) / 255.0
        hmid = 0.5 * (edges[b] + edges[b + 1])
        sig = min(0.035 * R + 0.40 * hmid, 0.45 * R) / cell
        dark = 1.0 / (1.0 + 3.0 * hmid / max(R, 1e-6))
        acc = np.maximum(acc, ndimage.gaussian_filter(m, sig) * dark)
    ix = (FY - lo[1]) / cell; iy = (FX - lo[0]) / cell
    inside = hit & (ix >= 0) & (ix < ny - 1) & (iy >= 0) & (iy < nx - 1)
    s = ndimage.map_coordinates(acc, [np.clip(ix, 0, ny - 1).ravel(), np.clip(iy, 0, nx - 1).ravel()],
                                order=1).reshape(FX.shape)
    return np.clip(s, 0, 1) * inside


def floor_rays(cam, win, Wp, Hp):
    """Floor point (x, y) seen by every pixel, and whether the pixel sees the floor at all."""
    gx = (np.arange(Wp) + 0.5) / Wp * (win[1] - win[0]) + win[0]
    gy = win[3] - (np.arange(Hp) + 0.5) / Hp * (win[3] - win[2])
    SX, SY = np.meshgrid(gx, gy)
    o, dr_ = cam.rays(SX, SY)
    dz = dr_[..., 2]; hit = dz < -1e-9
    tt = np.where(hit, -o[..., 2] / np.where(hit, dz, -1), 0.0)
    FX = np.where(hit, o[..., 0] + tt * dr_[..., 0], 0.0); FY = np.where(hit, o[..., 1] + tt * dr_[..., 1], 0.0)
    return FX, FY, hit


def grid_floor(bg, FX, FY, hit, Wp, half_width=0.0022, side_fade=0.12, bottom_fade=None, lateral=None,
               rgb=GRID_RGB, step=1.0):
    """Light grey grid of ``step`` metres on the floor, anti-aliased by the local floor scale, fading toward
    the horizon and at the left and right ends of the image (and at the bottom if ``bottom_fade``).
    ``lateral`` = (half width, centre) keeps only a strip of floor along the walking line."""
    gxx, gxy = np.gradient(FX, axis=1), np.gradient(FX, axis=0); gyx, gyy = np.gradient(FY, axis=1), np.gradient(FY, axis=0)
    fpx, fpy = np.hypot(gxx, gxy) + 1e-9, np.hypot(gyx, gyy) + 1e-9          # floor metres per pixel
    ux, uy = FX / step, FY / step
    dx = np.abs(ux - np.round(ux)) * step / fpx; dy = np.abs(uy - np.round(uy)) * step / fpy
    hw = half_width * Wp
    a = np.maximum(np.clip(0.5 + hw - dx, 0, 1), np.clip(0.5 + hw - dy, 0, 1))
    far = np.clip(1.6 - 0.6 * np.maximum(fpx, fpy) / np.median(np.maximum(fpx, fpy)[hit]), 0, 1)
    px = (np.arange(Wp) + 0.5) / Wp; edge = np.clip(np.minimum(px, 1 - px) / side_fade, 0, 1)[None, :]
    if bottom_fade is not None:
        py = (np.arange(FX.shape[0]) + 0.5) / FX.shape[0]
        edge = edge * np.clip((1 - py) / bottom_fade, 0, 1)[:, None]
    if lateral is not None:
        lat_w, y0 = lateral
        far = far * np.clip(1 - (np.abs(FY - y0) / lat_w) ** 4, 0, 1)
    a = (a * hit * far * edge).astype(np.float32)[..., None]
    return bg * (1 - a) + rgb * a


# ------------------------------------------------------------------ one body (3D and above)
def body_radius(P3):
    """90th percentile of node distance from the node centroid: the size used for the camera and the shading."""
    return float(np.percentile(np.linalg.norm(P3 - P3.mean(0), axis=1), 90))


def body_camera(P3, dist_radius, az=CAM_AZ, el=CAM_EL, dist=CAM_DIST):
    """Camera aimed at the body's centroid (at 45 % of its height, at least 0.3 m) from ``dist`` radii away."""
    com = P3.mean(0)
    target = np.array([com[0], com[1], max(0.45 * P3[:, 2].max(), 0.3)])
    return Camera(target, az, el, dist * dist_radius, persp=True)


def body_window(P3, cam, aspect, body_frac=0.60, ww=None):
    """Image window (x0, x1, y0, y1 in screen units) around the body and its shadow.

    The body takes ``body_frac`` of the width unless the shadow or the height need more room; a fixed
    width ``ww`` (shared by a row of bodies) can be given. Also returns the width this body alone would need."""
    sx, sy, _ = cam.proj(P3)
    fx, fy, _ = cam.proj(shadow_points(P3))
    ux, uy = np.r_[sx, fx], np.r_[sy, fy]
    own = float(max((sx.max() - sx.min()) / body_frac, np.ptp(ux) / 0.90, np.ptp(uy) / 0.82 * aspect))
    ww = own if ww is None else ww
    hh = ww / aspect
    cx, cy = 0.5 * (sx.min() + sx.max()), 0.5 * (uy.min() + uy.max())
    return (cx - ww / 2, cx + ww / 2, cy - hh / 2, cy + hh / 2), own


def shade_body(P3, tris, cam, win, W, H, colour="solid", attrs=None, R=None, ss=2, occlusion_sigma=0.012,
               patch=None, floor=None):
    """Image (H, W, 3, floats in [0, 1]) of a body seen by ``cam`` through ``win``.

    P3: (N, 3) drawn coordinates, the third being up. colour: 'solid' (terracotta), 'ramp' (attrs (N, 1)
    in [0, 1], one hidden axis) or 'red_blue' (attrs (N, 2), two hidden axes). R: size for the occlusion
    and crease thresholds (default: ``body_radius``). patch: boolean per node; triangles whose nodes all
    belong to it are painted dark (a fixed piece of material). floor: None (white), or a dict with
    'shadow' (opacity), 'grid' (keyword arguments of ``grid_floor`` or None) and 'grid_over_shadow' (bool)."""
    sx, sy, dep = cam.proj(P3)
    Wp, Hp = W * ss, H * ss
    if attrs is None:
        attrs = np.zeros((len(P3), 1))
    ib, zb, ab = rasterise(sx, sy, dep, tris, win, Wp, Hp, attrs)
    cov = ib >= 0
    R = body_radius(P3) if R is None else R
    kk = shade_triangles(P3, tris, cam)
    kpix = np.where(cov, kk[np.maximum(ib, 0)], 0.0)[..., None]
    if colour == "solid":
        col = np.clip(HULL_RGB * (0.30 + 0.76 * kpix) + 0.10 * np.clip(kpix - 0.75, 0, 1), 0, 1)
    elif colour == "ramp":
        idx = np.clip((ab[..., 0] * 255).astype(int), 0, 255)
        col = RAMP_LO[idx] + (RAMP_HI[idx] - RAMP_LO[idx]) * kpix
    elif colour == "red_blue":
        base = red_blue(ab[..., 0], ab[..., 1])
        col = base * 0.50 + ((base + (1 - base) * 0.35) - base * 0.50) * kpix
    else:
        raise ValueError(colour)
    if patch is not None:
        ptri = patch[tris % len(patch)].all(1)
        pm = cov & ptri[np.maximum(ib, 0)]
        col = np.where(pm[..., None], np.array([0.11, 0.12, 0.16]) * (0.55 + 0.9 * kpix), col)
    # crease occlusion: darken pixels that lie behind their blurred neighbourhood
    depn = np.where(cov, zb, 0).astype(np.float32); sig = occlusion_sigma * Wp
    avg = ndimage.gaussian_filter(depn, sig) / np.maximum(ndimage.gaussian_filter(cov.astype(np.float32), sig), 1e-4)
    occl = np.clip((avg - zb) / (0.25 * R), 0, 1) * cov
    col = col * (1 - 0.55 * occl)[..., None]
    # faint edges between neighbouring triangles at the same depth (cell edges)
    e = np.zeros_like(cov)
    for dy, dx in ((0, 1), (1, 0)):
        b = np.roll(np.roll(ib, -dy, 0), -dx, 1); zb2 = np.roll(np.roll(zb, -dy, 0), -dx, 1)
        e |= (ib != b) & (ib >= 0) & (b >= 0) & (np.abs(zb - zb2) < 0.06 * R)
    e = ndimage.binary_dilation(e, iterations=1)
    col = np.where(e[..., None], col * (1 - EDGE_DARKENING), col)
    # outline: silhouette and depth creases
    zz = np.where(cov, zb, zb[cov].min() - 10 * R if cov.any() else -1e9)
    crease = ((ndimage.maximum_filter(zz, 3) - ndimage.minimum_filter(zz, 3)) > 0.35 * R) & cov
    sil = cov ^ ndimage.binary_erosion(cov, iterations=1)
    sil = ndimage.binary_dilation(sil, iterations=2); crease = ndimage.binary_dilation(crease, iterations=1)
    line = np.maximum(sil * 0.85, crease * 0.45).astype(np.float32)
    bg = np.ones((Hp, Wp, 3), np.float32)
    if floor is not None:
        FX, FY, hit = floor_rays(cam, win, Wp, Hp)
        sa = natural_shadow(P3, tris, FX, FY, hit, R) * floor.get("shadow", SHADOW_OPACITY)
        grid = floor.get("grid")
        if grid is not None and not floor.get("grid_over_shadow", True):
            bg = grid_floor(bg, FX, FY, hit, Wp, **grid)
        bg = bg * (1 - sa[..., None]) + SHADOW_RGB * sa[..., None]
        if grid is not None and floor.get("grid_over_shadow", True):
            bg = grid_floor(bg, FX, FY, hit, Wp, **grid)
    img = np.where(cov[..., None], col, bg)
    img = img * (1 - line[..., None]) + INK * line[..., None]
    return downsample(np.clip(img, 0, 1), ss)


def to_uint8(img):
    """8-bit image with near-white pixels (shadow tails) snapped to pure white."""
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    a[(a >= 252).all(2)] = 255
    return a


# ------------------------------------------------------------------ one body (2D)
def render_2d(q, cells, W, H, ref=None, body_frac=0.60, height_fit=0.70, floor_frac=None, floor_line=False, ss=2):
    """Image (H, W, 3, uint8) of a 2D body: elements filled and shaded by height, element edges on top,
    a light contact shadow, and (if ``floor_line``) the floor as a grey line.

    ref = dict(L=..., h=...) fixes the window to a reference length and height (one scale for a row).
    floor_frac = None centres the body vertically; a number puts the floor that fraction above the bottom.
    Returns the image and the scale in pixels per metre."""
    tris = np.asarray(cells, int)
    L = float(np.ptp(q[:, 0])); hmax = float(q[:, 1].max())
    Lr, hr = (L, hmax) if ref is None else (ref["L"], ref["h"])
    ww = max(Lr / body_frac, hr / height_fit * W / H); hh = ww * H / W
    cx = 0.5 * (q[:, 0].min() + q[:, 0].max())
    if floor_frac is not None:
        cy = (0.5 - floor_frac) * hh
    else:
        cy = 0.5 * hr if ref else 0.5 * hmax
    win = (cx - ww / 2, cx + ww / 2, cy - hh / 2, cy + hh / 2)
    Wp, Hp = W * ss, H * ss

    def px(p):
        return ((p[0] - win[0]) / ww * Wp, (win[3] - p[1]) / hh * Hp)
    # soft contact shadow under the nodes that touch the floor
    hgt = np.maximum(q[:, 1], 0)
    w = np.exp(-hgt / (0.06 * max(hmax, 0.5)))
    xs = ((q[:, 0] - win[0]) / ww * Wp).astype(int)
    row = np.zeros(Wp); np.add.at(row, np.clip(xs, 0, Wp - 1), w)
    ppu = Wp / ww
    row = ndimage.gaussian_filter1d(row, 0.025 * L * ppu) + 0.35 * ndimage.gaussian_filter1d(row, 0.08 * L * ppu)
    row = row / max(row.max(), 1e-9)
    gy = (win[3] - 0) / hh * Hp
    yy = np.arange(Hp)[:, None] - gy
    prof = np.exp(-0.5 * (yy / (0.007 * Hp)) ** 2)
    a = (np.clip(1.3 * row[None, :] * prof, 0, 1) * 0.28)[..., None]
    bg = (1 - a) * 255 + a * SHADOW_RGB * 255
    if floor_line:
        rows = np.arange(Hp)[:, None].astype(np.float32) - gy
        al = np.clip(0.5 + 0.004 * Wp - np.abs(rows), 0, 1)[..., None] * 0.9
        bg = bg * (1 - al) + LINE_RGB * 255 * al
    im = Image.fromarray(bg.astype(np.uint8)); dr = ImageDraw.Draw(im)
    ylo, yhi = q[:, 1].min(), q[:, 1].max()
    for tr in tris:
        pq = q[tr]
        sh = 0.62 + 0.38 * (pq[:, 1].mean() - ylo) / max(yhi - ylo, 1e-6)
        dr.polygon([px(v) for v in pq], fill=tuple(int(255 * v) for v in np.clip(HULL_RGB * sh, 0, 1)))
    ew = max(1, int(round(1.1 * ss * W / 2400 * 2)))
    for tr in tris:
        pts = [px(v) for v in q[tr]]
        dr.line(pts + [pts[0]], fill=(64, 26, 18), width=ew, joint="curve")
    img = downsample(np.asarray(im).astype(np.float32) / 255.0, ss)
    return to_uint8(img), W / ww


# ------------------------------------------------------------------ choosing what is drawn
def gallery_view(poses, k, colour_rule="episode"):
    """Drawn coordinates of a champion as in Fig. 2 and the Supplementary "Every champion".

    3D: x, y, z (up) after the heading rotation. 4D: geometry x, z, w (up), colour y. 5D: geometry z, w, v
    (up), colour x (red) and y (blue); no heading rotation (travel is not drawn). Returns (P3, colour,
    attrs). colour_rule: 'episode' scales hidden axes by their 2nd-98th percentiles over the whole episode
    (about the body centre); 'frame' (5D only) by the 4th-96th percentiles of the drawn frame."""
    d = poses.dim; q = poses.nodes(k); m = poses.meta
    if d == 3:
        qh, _ = heading_rotation(q, poses.travel, (0, 1))
        return qh[:, [0, 1, 2]], "solid", None
    if d == 4:
        qq = q[:, [0, 2, 1, 3]]                               # geometry x, z; colour y; up w
        qh, _ = heading_rotation(qq, poses.travel[[0, 2, 1, 3]], (0, 1))
        lo, hi = m["colour_range"]["4D_y_about_centre_p2_p98"]
        rel = q[:, 1] - q[:, 1].mean()
        return qh[:, [0, 1, 3]], "ramp", ((rel - lo) / (hi - lo))[:, None]
    if d == 5:
        rel = q[:, 0:2] - q[:, 0:2].mean(0)
        if colour_rule == "episode":
            lo, hi = (np.array(v) for v in m["colour_range"]["5D_xy_about_centre_p2_p98"])
        else:
            lo, hi = np.percentile(rel, 4, axis=0), np.percentile(rel, 96, axis=0)
        return q[:, [2, 3, 4]], "red_blue", np.clip((rel - lo) / (hi - lo), 0, 1)
    raise ValueError(d)


def gallery_2d(poses, k):
    """2D body facing the direction of travel (mirrored if it walked toward -x)."""
    q = poses.nodes(k)
    if poses.meta.get("mirrored_x"):
        q[:, 0] *= -1
    return q
