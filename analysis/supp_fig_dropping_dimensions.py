"""Supplementary Fig. "Dropping dimensions" (Supplementary S3): a 4D and a 5D body with axes dropped.

Each row shows one body at five moments 0.2 s apart (from t = 4.5 s), laid out along travel at a
fixed spacing of 1.12 body lengths (the true advance is larger), under one camera, after the
heading rotation (travel along +x). Dropping an axis means deleting that coordinate (projecting
along it). A fixed patch of the body (16 % of the nodes) is painted dark in every frame, so that
rolling can be followed.
a: 4D champion of the main run 4D seed 7, y dropped (x, z, w drawn, w up).
b: the same, w (up) as colour (absolute height, 0 to its 98th percentile), x, y, z drawn, no floor.
c: 5D champion of the main run 5D seed 42, y dropped and w as colour (about the body centre, 2nd-98th
   percentile over the episode); x, z, v drawn.
d: the same with y and w dropped.

Inputs: data/figures/champion_poses/main/4D_seed7 and main/5D_seed42 (frames "dropping").
Outputs: outputs/supp_fig_dropping_dimensions.{pdf,png}, outputs/supp_fig_dropping_dimensions_values.json.
Run: python analysis/supp_fig_dropping_dimensions.py   (about 4 minutes on a CPU; no simulator)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import draw_body as DB  # noqa: E402
from analysis.common import paths, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

INK = "#222222"
MM = 1 / 25.4
SPACING = 1.12                  # body lengths between neighbouring frames (layout only)
TOPFIT, BOT = 0.84, 0.08        # content height as a share of the row, and the margin kept below it
CAMERA = dict(az=0.24, el=0.24, distf=4.2)
GRID = dict(half_width=0.0011, side_fade=0.06, bottom_fade=0.10, rgb=np.array([0.82, 0.83, 0.85]))
PATCH_SHARE = 0.16
ROW_MM = {"a": 44.0, "b": 61.0, "c": 37.0, "d": 37.0}
TILE_W = 2160                   # px, about 300 dpi over 183 mm


def heading_frames(p):
    """Node positions of the "dropping" frames after the heading rotation (travel along +x)."""
    return {k: DB.heading_rotation(p.nodes(k), p.travel, (0, 1))[0] for k in p.meta["frames"]["dropping"]}


def material_patch(q):
    """Nodes nearest (in all d dimensions) to the node highest above the centre and furthest forward."""
    up = q.shape[1] - 1
    seed = int(np.argmax(q[:, up] - q[:, up].mean() + 0.5 * (q[:, 0] - q[:, 0].mean())))
    dist = np.linalg.norm(q - q[seed], axis=1)
    return dist <= np.quantile(dist, PATCH_SHARE)


def strip(p, Qk, frames, geo, W, H, colour=None, floor=True, win=None, patch=None):
    """One row: the body at ``frames`` drawn side by side with axes ``geo`` (x, across, up on screen).
    colour = None (plain) or ((kind, lo, hi), axis): the hidden axis shown as colour over the range
    lo to hi, measured about the body centre (kind 'rel') or as an absolute coordinate ('abs')."""
    N = p.nodes(frames[0]).shape[0]
    Lx = float(np.median([np.ptp(Qk[k][:, 0]) for k in frames]))

    def lay(j, k):
        q = Qk[k][:, geo].copy(); q[:, 0] += j * SPACING * Lx - Qk[k][:, 0].mean(); return q
    P = np.concatenate([lay(j, k) for j, k in enumerate(frames)])
    tris = np.concatenate([p.triangles + i * N for i in range(len(frames))])
    Rb = float(np.median([DB.body_radius(Qk[k][:, geo]) for k in frames]))
    if colour is None:
        mode, attrs = "solid", None
    else:
        (kind, lo, hi), ax = colour
        vals = [Qk[k][:, ax] - (Qk[k][:, ax].mean() if kind == "rel" else 0.0) for k in frames]
        mode, attrs = "ramp", np.clip(np.concatenate([(v - lo) / (hi - lo) for v in vals])[:, None], 0, 1)
    span = np.ptp(P[:, 0])
    ctr = np.array([0.5 * (P[:, 0].min() + P[:, 0].max()), np.median(P[:, 1]), 0.45 * np.percentile(P[:, 2], 95)])
    cam = DB.Camera(ctr, CAMERA["az"], CAMERA["el"], CAMERA["distf"] * span, persp=True)
    sx, sy, _ = cam.proj(P)
    AR = W / H
    if win is None:
        fx, fy, _ = cam.proj(DB.shadow_points(P)) if floor else (sx, sy, None)
        ux, uy = np.r_[sx, fx], np.r_[sy, fy]
        ww = max(np.ptp(ux) / 0.97, np.ptp(uy) / TOPFIT * AR); hh = ww / AR
        cx = ux.min() - 0.015 * ww + ww / 2
        cy = uy.min() - BOT * hh + hh / 2
        win = (cx - ww / 2, cx + ww / 2, cy - hh / 2, cy + hh / 2)
    fl = dict(shadow=0.50, grid=dict(GRID, lateral=(3.2 * Rb, ctr[1])), grid_over_shadow=False) if floor else None
    img = DB.shade_body(P, tris, cam, win, W, H, colour=mode, attrs=attrs, R=Rb, occlusion_sigma=0.004,
                        patch=patch, floor=fl)
    pos = []
    for i in range(len(frames)):
        s = slice(i * N, (i + 1) * N)
        pos.append(((np.mean(sx[s]) - win[0]) / (win[1] - win[0]) * W, (win[3] - sy[s].min()) / (win[3] - win[2]) * H))
    return DB.to_uint8(img), [float(v) for v in win], pos


def axis_chips(fig, x, y, dim, dropped, colour_ax=None, fs=8.0):
    """Axis letters of the body; dropped axes struck through, the colour axis underlined with the ramp."""
    cx = x; rend = fig.canvas.get_renderer()
    for a in range(dim):
        t = fig.text(cx, y, DB.axis_letter(a), fontsize=fs, color=INK, va="baseline", ha="left", fontweight="bold")
        bb = t.get_window_extent(renderer=rend).transformed(fig.transFigure.inverted())
        if a in dropped:
            ym = y + 0.5 * 0.68 * fs / 72.0 / fig.get_figheight()
            fig.add_artist(plt.Line2D([bb.x0, bb.x1], [ym, ym], transform=fig.transFigure, color=INK, lw=1.2))
        if colour_ax is not None and a == colour_ax:
            cxm = 0.5 * (bb.x0 + bb.x1); n = 24; xs = np.linspace(cxm - 0.009, cxm + 0.009, n + 1)
            for j in range(n):
                fig.add_artist(plt.Line2D(xs[j:j + 2], [bb.y0 - 0.006] * 2, transform=fig.transFigure,
                                          color=0.7 * DB.ramp_at(DB.RAMP_STOPS, np.array(j / (n - 1))) + 0.3, lw=2.6,
                                          solid_capstyle="butt"))
        cx = bb.x1 + 0.018
    return cx


def ramp_key(fig, x, y, w, h, lo, hi, fs=7.5):
    """Colour key of the one-hidden-axis ramp, labelled at both ends."""
    kax = fig.add_axes([x, y, w, h])
    kax.imshow(0.7 * DB.ramp_image() + 0.3, aspect="auto"); kax.set_axis_off()
    fig.text(x - 0.004, y + h / 2, lo, fontsize=fs, color=INK, ha="right", va="center")
    fig.text(x + w + 0.004, y + h / 2, hi, fontsize=fs, color=INK, ha="left", va="center")


def build(out_stem):
    p4 = DB.load_poses("main", 4, 7); p5 = DB.load_poses("main", 5, 42)
    Q4, Q5 = heading_frames(p4), heading_frames(p5)
    fr4, fr5 = p4.meta["frames"]["dropping"], p5.meta["frames"]["dropping"]
    pat4, pat5 = material_patch(Q4[fr4[0]]), material_patch(Q5[fr5[0]])
    w4 = (("abs", 0.0, p4.meta["colour_range"]["4D_w_height_p98"]), 3)
    lo5, hi5 = p5.meta["colour_range"]["5D_w_about_centre_p2_p98"]
    specs = {
        "a": dict(p=p4, Q=Q4, fr=fr4, geo=[0, 2, 3], colour=None, floor=True, patch=pat4),
        "b": dict(p=p4, Q=Q4, fr=fr4, geo=[0, 1, 2], colour=w4, floor=False, patch=pat4),
        "c": dict(p=p5, Q=Q5, fr=fr5, geo=[0, 2, 4], colour=(("rel", lo5, hi5), 3), floor=True, patch=pat5),
        "d": dict(p=p5, Q=Q5, fr=fr5, geo=[0, 2, 4], colour=None, floor=True, patch=pat5),
    }
    Wf, Hf = 183 * MM, sum(ROW_MM.values()) * MM
    rows = [(k, ROW_MM[k] / sum(ROW_MM.values())) for k in "abcd"]
    tiles, win5, vals = {}, None, dict(figure="Supplementary Fig. Dropping dimensions", rows={})
    for key, fh in rows:
        sp = specs[key]; Hpx = int(round(TILE_W * (fh * Hf) / Wf))
        img, win, pos = strip(sp["p"], sp["Q"], sp["fr"], sp["geo"], TILE_W, Hpx, colour=sp["colour"], floor=sp["floor"],
                              win=win5 if key == "d" else None, patch=sp["patch"])
        if key == "c":
            win5 = win
        tiles[key] = (img, Hpx, pos)
        print("drew row", key, flush=True)
    fig = plt.figure(figsize=(Wf, Hf))
    y = 1.0
    for key, fh in rows:
        y -= fh
        sp = specs[key]; img, Hpx, pos = tiles[key]; p = sp["p"]
        ax = fig.add_axes([0, y, 1, fh]); ax.imshow(img, interpolation="lanczos")
        ax.set_xlim(0, TILE_W); ax.set_ylim(Hpx, 0); ax.set_axis_off()
        yrow = min(max(by for _, by in pos) + 0.03 * Hpx, Hpx * 0.985)
        for (bx, _), k in zip(pos, sp["fr"]):
            ax.text(bx, yrow, f"{p.time[k]:.1f} s", ha="center", va="top", fontsize=7, color=INK,
                    path_effects=[pe.withStroke(linewidth=3.2, foreground="white")])
        dim = p.dim
        hx, hy = 0.012, y + fh - 0.022
        fig.text(hx, hy, key, fontsize=9, fontweight="bold", color=INK, va="baseline")
        fig.text(hx + 0.022, hy, f"{dim}D", fontsize=9, fontweight="bold", color=style.DIM_COLOURS[dim], va="baseline")
        cax = sp["colour"][1] if sp["colour"] else None
        dropped = [a for a in range(dim) if a not in sp["geo"] and a != cax]
        x2 = axis_chips(fig, hx + 0.075, hy, dim, dropped, colour_ax=cax)
        title = ", ".join(([" and ".join(DB.axis_letter(a) for a in dropped) + " dropped"] if dropped else [])
                          + ([f"{DB.axis_letter(cax)} as colour"] if cax is not None else []))
        tt = fig.text(x2 + 0.026, hy, title, fontsize=9, fontweight="bold", color=INK, va="baseline")
        if key == "a":
            bb = tt.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            ay = hy + 0.0035
            fig.add_artist(FancyArrowPatch((bb.x1 + 0.03, ay), (bb.x1 + 0.075, ay), arrowstyle="-|>", mutation_scale=8,
                                           lw=1.2, color=INK, transform=fig.transFigure))
            fig.text(bb.x1 + 0.079, hy, "travel", fontsize=7.5, color=INK, va="baseline")
        if cax is not None:
            ramp_key(fig, 0.880, hy - 0.001, 0.070, 0.0075, f"{DB.axis_letter(cax)}: low", "high")
        vals["rows"][key] = dict(champion=f"main/{dim}D_seed{p.meta['seed']}", title=title,
                                 drawn=[DB.axis_letter(a) for a in sp["geo"]],
                                 colour=None if cax is None else DB.axis_letter(cax),
                                 colour_range=None if cax is None else list(sp["colour"][0][1:]),
                                 frames=sp["fr"], times_s=[round(p.time[k], 3) for k in sp["fr"]],
                                 patch_nodes=int(sp["patch"].sum()))
    fig.savefig(str(out_stem) + ".pdf", dpi=300, facecolor="white")
    fig.savefig(str(out_stem) + ".png", dpi=300, facecolor="white")
    plt.close(fig)
    Path(str(out_stem) + "_values.json").write_text(json.dumps(vals, indent=1))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", str(out_stem) + ext)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=paths.output_path("supp_fig_dropping_dimensions"))
    a = ap.parse_args()
    style.apply()
    plt.rcParams.update({"font.size": 7.5, "font.weight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "text.color": "#222222", "axes.unicode_minus": True})
    build(a.out)


if __name__ == "__main__":
    main()
