"""Fig. 2: best fitness against generation in the main runs, and three champions per dimension.

Left: best fitness so far (distance walked in 10 s) at each generation of the 20 main runs, thin
lines for single runs and a thick line for the mean of the five runs of a dimension. Right: the
champions of seeds 42, 7 and 123 in 2D-5D, labelled with seed, fitness and whether they roll
(more than 0.9 net turns in the plane of travel and gravity in a CPU replay).

Nine of the twelve body tiles (2D seeds 42 and 123, 3D and 4D seeds 42, 7 and 123, 5D seed 42) are
stored pictures in data/figures/fig2_evolution/tiles/, placed at their position on the page. The
other three tiles (2D seed 7, 5D seeds 7 and 123) are drawn here from the stored replay frames with
analysis/common/draw_body.py. The curves, labels and colour keys are drawn from data.

Inputs: data/measures/run_metrics.json (curves, champion fitness, rolling),
data/figures/champion_poses/ (three drawn bodies), data/figures/fig2_evolution/tiles/ (stored tiles).
Outputs: outputs/fig2_evolution.{pdf,png}, outputs/fig2_evolution_values.json.
Run: python analysis/fig2_evolution.py   (about 30 s on a CPU; no simulator)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import draw_body as DB  # noqa: E402
from analysis.common import measures, paths, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1b2430"
MM = 1 / 25.4
DATA = paths.FIGURE_DATA / "fig2_evolution"
SEEDS_SHOWN = (42, 7, 123)
DRAWN = {(2, 7), (5, 7), (5, 123)}               # tiles drawn from replay frames; the rest are stored pictures
ROLL_TURNS = 0.9                                  # rolls: more than 0.9 net turns (as rolling.ROLL_THRESHOLD)
FLOOR_DARKEN = 1.5                                # the light floor shadow of a drawn tile is darkened 1.5 times
SHADOW_INK = DB.SHADOW_RGB * 255
MIN_FONT = 7.3                                    # pt: every text smaller than this is raised to it


def darken_floor(a):
    """Darken the floor shadow (pixels that are a pure mix of white and the shadow colour, away from the body)."""
    f = a.astype(np.float32); d = 255 - SHADOW_INK; s = ((255 - f) @ d) / (d @ d)
    res = np.linalg.norm(255 - f - s[..., None] * d, axis=2)
    on = (res < 6) & (s > 0.004) & (s <= 0.45)
    body = ndimage.binary_dilation((res >= 12) & (s > 0.004), iterations=3)
    m = on & ~body
    s2 = np.minimum(s * FLOOR_DARKEN, 1.0)
    out = np.where(m[..., None], 255 - s2[..., None] * d, f)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def crop(a0, aspect, pad):
    """Crop a drawn tile to its ink (plus pad) and pad with white to the cell's aspect ratio."""
    m = (a0 < 248).any(2); ys, xs = np.where(m)
    a = darken_floor(a0)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    ph, pw = int(pad * (y1 - y0)), int(pad * (x1 - x0))
    a = a[max(0, y0 - ph):min(a.shape[0], y1 + ph + 1), max(0, x0 - pw):x1 + pw + 1]; h, w = a.shape[:2]
    if w / h < aspect:
        nw = int(round(h * aspect)); out = np.full((h, nw, 3), 255, np.uint8); o = (nw - w) // 2; out[:, o:o + w] = a
    else:
        nh = int(round(w / aspect)); out = np.full((nh, w, 3), 255, np.uint8); o = (nh - h) // 2; out[o:o + h] = a
    return out


def draw_tile(d, s, W=1200, H=900):
    """A champion drawn alone (body 60 % of the width), at its frame of greatest length between 4 and 6 s."""
    p = DB.load_poses("main", d, s); k = p.meta["frames"]["gallery"]
    assert abs(p.meta["recorded_fitness"] - measures.champion(d, s)["fitness"]) < 1e-3, (d, s)
    if d == 2:
        img, _ = DB.render_2d(DB.gallery_2d(p, k), p.triangles, W, H)
    else:
        P3, colour, attrs = DB.gallery_view(p, k, colour_rule="frame")
        cam = DB.body_camera(P3, DB.body_radius(P3))
        win, _ = DB.body_window(P3, cam, W / H)
        img = DB.to_uint8(DB.shade_body(P3, p.triangles, cam, win, W, H, colour=colour, attrs=attrs,
                                        floor=dict(shadow=DB.SHADOW_OPACITY, grid=None)))
    return img, dict(source="drawn from replay frames", frame=k, time_s=round(p.time[k], 2))


def key_margin(fig, x, y, d, w):
    """Colour key in the left margin of a row: the ramp of y (4D), the red-blue square of x and y (5D)."""
    if d == 4:
        kax = fig.add_axes([x, y, w, 0.010]); kax.imshow(DB.ramp_image(), aspect="auto"); kax.set_axis_off()
        fig.text(x + w / 2, y - 0.004, DB.axis_letter(1), fontsize=6, style="italic", ha="center", va="top", color=INK)
    if d == 5:
        hs = w * fig.get_figwidth() / fig.get_figheight() * 0.6
        kax = fig.add_axes([x + w * 0.2, y, w * 0.6, hs])
        kax.imshow(DB.red_blue_square(), origin="lower", aspect="auto"); kax.set_xticks([]); kax.set_yticks([])
        for sp in kax.spines.values():
            sp.set_linewidth(0.4); sp.set_color("#99a")
        fig.text(x + w / 2, y - 0.004, DB.axis_letter(0), fontsize=6, style="italic", ha="center", va="top", color=INK)
        fig.text(x + w * 0.17, y + hs / 2, DB.axis_letter(1), fontsize=6, style="italic", ha="right", va="center", color=INK)


def curves(ax):
    """Best fitness so far against generation: one thin line per main run, a thick line for the mean of each dimension."""
    info = {}
    for d in paths.DIMENSIONS:
        allc = []
        for s in paths.MAIN_SEEDS:
            r = measures.run_metrics()["main"][measures.run_id(d, s)]
            g = np.array(r["curve_generations"]); b = np.array(r["curve_best_fitness"], float)
            full = np.full(31, np.nan); full[g] = b
            ax.plot(g, b, color=style.DIM_COLOURS[d], lw=0.5, alpha=0.5)
            allc.append(full)
        A = np.array(allc)
        last = min(measures.run_metrics()["main"][measures.run_id(d, s)]["last_generation"] for s in paths.MAIN_SEEDS)
        mean = A.mean(0)
        ax.plot(range(0, last + 1), mean[:last + 1], color=style.DIM_COLOURS[d], lw=1.6)
        info[d] = dict(mean_last_generation=last, mean_best_fitness=[float(v) for v in mean[:last + 1]])
    ax.set_xlim(0, 30); ax.set_ylim(0, None)
    return info


def label(d, s):
    """Label under a tile: seed, fitness and whether the champion rolls."""
    c = measures.champion(d, s)
    rolls = abs(measures.run_metrics()["main_rolling"][measures.run_id(d, s)]["net_rev_watched"]) > ROLL_TURNS
    return f"s{s} · {c['fitness']:.1f}" + (" · rolls" if rolls else ""), rolls


def make(out_stem, W_mm=200, H_mm=88, pad=0.01, lab_h=0.035, gap=0.050, fs=1.08):
    """Draw the figure. Horizontal offsets are given for a 183-mm-wide layout and scaled by 183 / W_mm."""
    place = json.loads((DATA / "tiles" / "placements.json").read_text())["placements"]
    Wf, Hf = W_mm * MM, H_mm * MM
    fig = plt.figure(figsize=(Wf, Hf)); X0 = 0.053 * 183 / W_mm; side = 0.80 * Hf
    ax = fig.add_axes([X0, 0.115, side / Wf, side / Hf])
    info = curves(ax)
    ax.set_ylabel("best fitness so far (distance in 10 s)", fontsize=6.5 * fs); ax.set_xlabel("generation", fontsize=6.5 * fs)
    ax.tick_params(labelsize=7.3)
    for i, d in enumerate(paths.DIMENSIONS):
        ax.text(0.97, 0.05 + 0.075 * (3 - i), f"{d}D", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5 * fs,
                fontweight="bold", color=style.DIM_COLOURS[d])
    gx0 = X0 + side / Wf + gap * 183 / W_mm; gx1, gy0, gy1 = 0.999, 0.0, 1.0
    cw = (gx1 - gx0) / 3; rh = (gy1 - gy0) / 4; cell_aspect = (cw * Wf) / ((rh - lab_h) * Hf)
    tiles, labels = {}, {}
    for ri, d in enumerate(paths.DIMENSIONS):
        y = gy1 - (ri + 1) * rh
        fig.text(gx0 - 0.004, y + rh * 0.80, f"{d}D", fontsize=8.5 * fs, fontweight="bold", color=style.DIM_COLOURS[d],
                 ha="right", va="center")
        if d in (4, 5):
            key_margin(fig, gx0 - 0.036 * 183 / W_mm, y + rh * (0.40 if d == 4 else 0.42), d, w=0.030 * 183 / W_mm)
        for ci, s in enumerate(SEEDS_SHOWN):
            rid = measures.run_id(d, s)
            a = fig.add_axes([gx0 + ci * cw, y + lab_h, cw, rh - lab_h]); a.set_axis_off()
            if (d, s) in DRAWN:
                img, tiles[rid] = draw_tile(d, s)
                a.imshow(crop(img, cell_aspect, pad), interpolation="lanczos")
            else:                       # stored tile at its original printed place, not resampled
                t = np.asarray(Image.open(DATA / "tiles" / f"{rid}.png").convert("RGB"))
                (cx, cy, cw_, ch_), (w_, _, _, h_, _, _) = place[rid]["clip"], place[rid]["cm"]; Wpt, Hpt = Wf * 72, Hf * 72
                ai = fig.add_axes([cx / Wpt, cy / Hpt, cw_ / Wpt, ch_ / Hpt]); ai.set_axis_off()
                ai.imshow(t, interpolation="none", aspect="auto", extent=(0, t.shape[1], t.shape[0], 0))
                ai.set_xlim(0, t.shape[1] * cw_ / w_); ai.set_ylim(t.shape[0], t.shape[0] * (1 - ch_ / h_))
                tiles[rid] = dict(source="baked: pixels of the 8 November version of the figure")
            labels[rid], tiles[rid]["rolls"] = label(d, s)
            fig.text(gx0 + ci * cw + cw / 2, y + lab_h - 0.004, labels[rid], ha="center", va="top", fontsize=5.3 * fs, color=INK)
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_fontsize() < MIN_FONT:
            t.set_fontsize(MIN_FONT)
    fig.savefig(str(out_stem) + ".pdf", facecolor="white", dpi=150)   # 150 dpi keeps the stored tiles unresampled
    fig.savefig(str(out_stem) + ".png", facecolor="white", dpi=300)
    plt.close(fig)
    vals = dict(figure="Fig. 2", curves={str(d): v for d, v in info.items()}, labels=labels, tiles=tiles,
                final_best_fitness={measures.run_id(d, s): measures.run_metrics()["main"][measures.run_id(d, s)]["curve_best_fitness"][-1]
                                    for d in paths.DIMENSIONS for s in paths.MAIN_SEEDS})
    Path(str(out_stem) + "_values.json").write_text(json.dumps(vals, indent=1, ensure_ascii=False))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", str(out_stem) + ext)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=paths.output_path("fig2_evolution"))
    a = ap.parse_args()
    style.apply()
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.titlesize": 7.5, "legend.fontsize": 6})
    make(a.out)


if __name__ == "__main__":
    main()
