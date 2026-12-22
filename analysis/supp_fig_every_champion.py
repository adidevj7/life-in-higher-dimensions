"""Supplementary Fig. "Every champion" (Supplementary S1): the 32 champions drawn at their greatest length along travel.

The top block holds the five main runs (columns: seeds 42,
7, 123, 2026, 2718, labelled once, "Rolling allowed"); the bottom block holds the three
rolling-penalised runs (seeds 42, 7, 123), each under the main run of the same seed. Rows are 2D-5D. Each body is drawn at the recorded frame of
greatest length along travel between 4 and 6 s while touching the ground; all eight bodies of a
dimension share one scale, with a 1 m bar under the dimension label. Under each tile: relative
speed (body lengths per second); a dagger marks a champion that ralks (it rolls: more than 0.9 net
turns of its best-fitting rigid rotation in the plane of travel and gravity; every champion that
rolls also ralks). 4D: y is shown as colour; 5D: geometry z, w, v (up) with x as red and y as blue;
the two colour keys and the key of the dagger fill the empty slots of the bottom block.

Inputs: data/figures/champion_poses/ (drawn frames), data/measures/run_metrics.json (relative
speed), data/figures/supp_fig_every_champion/rigid_turns.json (rolling).
Outputs: outputs/supp_fig_every_champion.{pdf,png}, outputs/supp_fig_every_champion_values.json.
Run: python analysis/supp_fig_every_champion.py   (8 to 20 minutes on a CPU; no simulator)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import draw_body as DB  # noqa: E402
from analysis.common import measures, paths, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1b2430"
MM = 1 / 25.4
DATA = paths.FIGURE_DATA / "supp_fig_every_champion"
GRID = dict(half_width=0.0022, side_fade=0.12)   # grid of the floor in 3D-5D
TILE_W = 1400                                      # tile width in pixels
REF_W = 200                                        # width at which the shared scale of a row is measured


def hull_scale(poses, aspect):
    """Body radius and window width of a champion framed alone (body 86 % of the width)."""
    k = poses.meta["frames"]["gallery"]
    P3, _, _ = DB.gallery_view(poses, k)
    R = DB.body_radius(P3)
    cam = DB.body_camera(P3, R)
    _, own = DB.body_window(P3, cam, aspect, body_frac=0.86)
    return dict(R=R, ww=own)


def draw_tile(poses, W, H, ref):
    """Image of one champion with the row's shared camera distance and window; returns (image, pixels per metre)."""
    k = poses.meta["frames"]["gallery"]
    if poses.dim == 2:
        return DB.render_2d(DB.gallery_2d(poses, k), poses.triangles, W, H, ref=ref, body_frac=0.94,
                            height_fit=0.84, floor_frac=0.12, floor_line=True)
    P3, colour, attrs = DB.gallery_view(poses, k)
    cam = DB.body_camera(P3, ref["R"])
    win, _ = DB.body_window(P3, cam, W / H, ww=ref["ww"])
    img = DB.shade_body(P3, poses.triangles, cam, win, W, H, colour=colour, attrs=attrs,
                        floor=dict(shadow=DB.SHADOW_OPACITY, grid=GRID, grid_over_shadow=True))
    com = P3.mean(0)
    sx, sy, _ = cam.proj(np.array([com, com + [1.0, 0, 0]]))
    ppm = float(np.hypot(sx[1] - sx[0], sy[1] - sy[0])) / (win[1] - win[0]) * W
    return DB.to_uint8(img), ppm


def build(out_stem):
    turns = json.loads((DATA / "rigid_turns.json").read_text())
    thr = turns["threshold_turns"]
    FS_GROUP, FS_SEED, FS_NUM, FS_DIM, FS_KEY = 8.5, 7.5, 7.5, 9.5, 7.5     # pt
    W = 170.0; lab_w = 8.0                                                # mm; 170 mm is the printed text width
    tw = (W - lab_w) / 5
    th = {2: 0.36 * tw, 3: 0.453 * tw, 4: 0.453 * tw, 5: 0.453 * tw}
    vlab = 3.5; hb = 8.5; hb_pen = 5.0; bgap = 2.5                      # hb_pen: the bottom block has no seed labels
    blockH = hb + sum(th.values()) + 4 * vlab
    H = blockH + bgap + hb_pen + sum(th.values()) + 4 * vlab + 0.5
    fig = plt.figure(figsize=(W * MM, H * MM))
    fx = lambda x: x / W; fy = lambda y: 1 - y / H                    # mm from the top left -> figure coordinates
    vals = dict(figure="Supplementary Fig. Every champion",
                layout="main runs in the top block, rolling-penalised runs in the bottom block under the main run of the same seed",
                frame_rule="recorded frame of greatest length along travel between 4 and 6 s while touching the ground",
                scale="one camera distance and window per dimension, shared by its 8 tiles; 1 m bar under the dimension label",
                number_under_tile="relative speed, body lengths per second, one decimal",
                dagger="ralks: |rigid turns in the plane of travel and gravity| > %g" % thr, tiles={})
    xcol = [lab_w + i * tw for i in range(5)]
    blocks = [("main", paths.MAIN_SEEDS, "Rolling allowed", 0.0),
              ("rolling_penalised", paths.ROLLING_PENALISED_SEEDS, "Rolling penalised", blockH + bgap)]
    poses, refs = {}, {}
    for d in paths.DIMENSIONS:                                         # one shared scale over the 8 bodies of a dimension
        h = th[d]
        poses[d] = {(c, s): DB.load_poses(c, d, s) for c, ss, _, _ in blocks for s in ss}
        if d == 2:
            qs = [DB.gallery_2d(p, p.meta["frames"]["gallery"]) for p in poses[d].values()]
            refs[d] = dict(L=max(float(np.ptp(q[:, 0])) for q in qs), h=max(float(q[:, 1].max()) for q in qs))
        else:
            aspect = REF_W / int(round(REF_W * h / tw))
            refs[d] = max((hull_scale(p, aspect) for p in poses[d].values()), key=lambda r: r["ww"])
    for camp, seeds, group, y0 in blocks:
        x1 = xcol[len(seeds) - 1] + tw
        fig.text(fx((xcol[0] + x1) / 2), fy(y0 + 0.6), group, ha="center", va="top", fontsize=FS_GROUP, fontweight="bold", color=INK)
        fig.add_artist(plt.Line2D([fx(xcol[0] + 1.0), fx(x1 - 1.0)], [fy(y0 + 4.6)] * 2, color=INK, lw=0.5))
        if camp == "main":                                            # seed labels once: the bottom columns are the same seeds
            for i, s in enumerate(seeds):
                fig.text(fx(xcol[i] + tw / 2), fy(y0 + 5.3), f"s{s}", ha="center", va="top", fontsize=FS_SEED, color=INK)
        y = y0 + (hb if camp == "main" else hb_pen)
        for d in paths.DIMENSIONS:
            h = th[d]; Hpx = int(round(TILE_W * h / tw))
            fig.text(fx(0.6), fy(y + 0.38 * h), f"{d}D", ha="left", va="center", fontsize=FS_DIM, fontweight="bold",
                     color=style.DIM_COLOURS[d])
            for i, s in enumerate(seeds):
                p = poses[d][(camp, s)]
                ch = measures.champion(d, s, camp)
                assert abs(p.meta["recorded_fitness"] - ch["fitness"]) < 1e-3, (camp, d, s)
                img, ppm = draw_tile(p, TILE_W, Hpx, refs[d])
                ax = fig.add_axes([fx(xcol[i] + 0.3), fy(y + h), fx(tw - 0.6), h / H]); ax.set_axis_off()
                ax.imshow(img, interpolation="lanczos"); ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
                if i == 0:                                            # 1 m bar in the label column, under the dimension label
                    bmm = ppm / img.shape[1] * (tw - 0.6); yb = y + 0.72 * h
                    fig.add_artist(plt.Line2D([fx(0.6), fx(0.6 + bmm)], [fy(yb)] * 2, color=INK, lw=1.0, solid_capstyle="butt"))
                    fig.text(fx(0.6), fy(yb + 0.8), "1 m", fontsize=FS_NUM, color=INK, ha="left", va="top")
                rid = measures.run_id(d, s)
                rolls = abs(turns[camp][rid]) > thr
                txt = f"{ch['body_lengths_per_s']:.1f}" + (" †" if rolls else "")
                fig.text(fx(xcol[i] + tw / 2), fy(y + h + 0.35), txt, ha="center", va="top", fontsize=FS_NUM, color=INK)
                k = p.meta["frames"]["gallery"]
                vals["tiles"][f"{camp}/{rid}"] = dict(body_lengths_per_s=ch["body_lengths_per_s"], shown=txt, rolls=bool(rolls),
                                                      rigid_turns=turns[camp][rid], frame=k, time_s=round(p.time[k], 3),
                                                      px_per_m_tile=round(ppm, 2))
            if camp == "rolling_penalised" and d == 3:                 # key of the dagger, in the empty slot right of 3D
                kxc = xcol[3] + tw; kyc = y + 0.5 * h
                fig.text(fx(kxc - 0.4), fy(kyc), "†", fontsize=FS_KEY, ha="right", va="center", color=INK)
                fig.text(fx(kxc + 0.4), fy(kyc), "ralks", fontsize=FS_KEY, ha="left", va="center", color=INK, fontstyle="italic")
            if camp == "rolling_penalised" and d in (4, 5):            # colour keys in the two empty slots of the bottom block
                kx0 = xcol[3] + 0.5 * tw
                if d == 4:                                            # hidden axis y
                    kw, kh = 22.0, 2.2; ky = y + 0.40 * h
                    ka = fig.add_axes([fx(kx0 - kw / 2 + tw / 2), fy(ky + kh), fx(kw), kh / H])
                    ka.imshow(DB.ramp_image(), aspect="auto"); ka.set_xticks([]); ka.set_yticks([])
                    for sp in ka.spines.values():
                        sp.set_linewidth(0.4); sp.set_color(INK)
                    fig.text(fx(kx0 + tw / 2), fy(ky + kh + 0.8), DB.axis_letter(1), fontsize=FS_KEY, ha="center", va="top", color=INK)
                    fig.text(fx(kx0 + tw / 2), fy(ky - 0.8), "4D colour", fontsize=FS_KEY, ha="center", va="bottom",
                             color=style.DIM_COLOURS[4], fontweight="bold")
                else:                                                 # x (red) and y (blue)
                    ks = 8.0; ky = y + 0.30 * h; kx = kx0 + tw / 2 - ks / 2
                    ka = fig.add_axes([fx(kx), fy(ky + ks), fx(ks), ks / H])
                    ka.imshow(DB.red_blue_square(), origin="lower", aspect="auto"); ka.set_xticks([]); ka.set_yticks([])
                    for sp in ka.spines.values():
                        sp.set_linewidth(0.4); sp.set_color(INK)
                    fig.text(fx(kx + ks / 2), fy(ky + ks + 0.6), DB.axis_letter(0), fontsize=FS_KEY, ha="center", va="top", color=INK)
                    fig.text(fx(kx - 0.8), fy(ky + ks / 2), DB.axis_letter(1), fontsize=FS_KEY, ha="right", va="center", color=INK)
                    fig.text(fx(kx + ks / 2), fy(ky - 0.8), "5D colour", fontsize=FS_KEY, ha="center", va="bottom",
                             color=style.DIM_COLOURS[5], fontweight="bold")
            y += h + vlab
    vals["size_mm"] = [W, round(H, 1)]
    vals["rollers"] = {f"{c}_{d}D": sum(v["rolls"] for kk, v in vals["tiles"].items() if kk.startswith(c + f"/{d}D"))
                       for c in ("main", "rolling_penalised") for d in paths.DIMENSIONS}
    fig.savefig(str(out_stem) + ".pdf", dpi=600, facecolor="white")
    fig.savefig(str(out_stem) + ".png", dpi=300, facecolor="white")
    plt.close(fig)
    Path(str(out_stem) + "_values.json").write_text(json.dumps(vals, indent=1, ensure_ascii=False))
    print("wrote", out_stem, json.dumps(vals["rollers"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=paths.output_path("supp_fig_every_champion"))
    a = ap.parse_args()
    style.apply()
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})
    build(a.out)


if __name__ == "__main__":
    main()
