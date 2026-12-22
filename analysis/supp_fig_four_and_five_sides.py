"""Supplementary Fig. "From four and five sides" (Supplementary S3): a 4D and a 5D champion, each drawn with every
choice of three axes that the figure shows.

Two rolling-penalised champions (they do not roll, so their limbs and lobes are easier to see), each at the frame of
Supplementary Fig. "Every champion" (greatest length along travel between 4 and 6 s while touching the ground), after
the heading rotation (travel along +x), each at its own scale with a 1 m bar.
a-d: the 4D champion of seed 42 drawn with each of the four choices of three of its four axes (the third is drawn up;
     if it is not the true vertical w, the floor is not drawn); the hidden axis is shown as colour on the 4D ramp.
e-i: the 5D champion of seed 7 drawn with five choices of three of its five axes; the two hidden axes are shown as red
     and blue (y red and z blue whenever they are hidden, any other hidden axis in the free channel).
All hidden axes share one colour scale, -1 to +1 m about the body centre. Under each view: the colour key and the
hidden spread of that choice of axes. j: hidden spread of every choice of three axes of both bodies (filled: keeps
up; open: drops up), the least-hiding view at any angle (principal components) and the value for a round body,
(d-3)/d.

Hidden spread of a view = share of the variance of node positions (about the per-frame node centroid, all 253
recorded frames pooled, after the heading rotation) on the axes not drawn. The S3 numbers (the 4D organism hides 23 to
30 % of its spread in the views that keep the vertical axis and 18 % in the view without it; the vertical axis of the
5D organism holds 10 % of its spread; views that keep it hide 42 to 49 %, views without it 30 to 35 %) are written to
the values file under "text_numbers".

Inputs: data/figures/champion_poses/rolling_penalised/{4D_seed42,5D_seed7} (drawn frame and pooled covariance).
Outputs: outputs/supp_fig_four_and_five_sides.{pdf,png}, outputs/supp_fig_four_and_five_sides_values.json.
Run: python analysis/supp_fig_four_and_five_sides.py   (about 10 minutes on a CPU; no simulator)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import draw_body as DB  # noqa: E402
from analysis.common import paths, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHAMPIONS = {4: ("rolling_penalised", 42), 5: ("rolling_penalised", 7)}
VIEWS = {4: [(0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2)],                  # a-d: drawn axes; the third is drawn up
         5: [(0, 3, 4), (0, 1, 4), (0, 2, 4), (0, 2, 3), (1, 2, 3)]}       # e-i
SIZE_PX = {4: (1200, 900), 5: (1500, 1080)}                                 # view size in pixels
COL_M = 1.0                           # m, half range of the colour scale of every hidden axis of both bodies
INK = "#222222"
MM = 1 / 25.4
GRID = dict(half_width=0.0015, side_fade=0.10)


def hidden_spread(C):
    """Hidden spread of every 3-axis view, the least-hiding view at any angle, and the round-body value."""
    C = np.asarray(C, float); D = len(C)
    v = np.diag(C) / np.trace(C)
    ew = np.linalg.eigh(C)[0][::-1]
    return dict(axis_variance_share=v.tolist(),
                views={"".join(str(i + 1) for i in c): float(1 - v[list(c)].sum()) for c in itertools.combinations(range(D), 3)},
                least_hiding_view=float(ew[3:].sum() / ew.sum()), round_body=float((D - 3) / D))


def view_coords(q, c, up):
    """Drawn coordinates; a third axis that is not the vertical is shifted so its lowest node is at 0."""
    P3 = q[:, list(c)].copy()
    if c[2] != up:
        P3[:, 2] -= P3[:, 2].min()
    return P3


def hidden_axes(D, c):
    """Hidden axes in channel order. 4D: the one hidden axis. 5D (red, blue): y is always red and z always blue when
    hidden; the other hidden axis takes the free channel."""
    hid = sorted(i for i in range(D) if i not in c)
    if D == 4:
        return hid
    if 1 in hid and hid[0] != 1:
        hid = [1, hid[0]]
    if 2 in hid and hid[1] != 2:
        hid = [hid[0] if hid[0] != 2 else hid[1], 2]
    return hid


def views(p, k):
    """The views of frame k (one camera distance and image scale for all views of a body), their axes and the pixels
    per metre along the drawn travel axis at the body centre (for the 1 m bar)."""
    D = p.dim; up = D - 1; W, H = SIZE_PX[D]
    q, angle = DB.heading_rotation(p.nodes(k), p.travel, (0, 1))
    relk = q - q.mean(0)
    Ps = [view_coords(q, c, up) for c in VIEWS[D]]
    Rref = max(DB.body_radius(P) for P in Ps)
    cams, spans = [], []
    for P in Ps:
        cam = DB.body_camera(P, Rref)
        sx, sy, _ = cam.proj(P)
        cams.append(cam); spans.append((sx.min(), sx.max(), sy.min(), sy.max()))
    AR = W / H
    ww = max(max((s[1] - s[0]) / 0.90 for s in spans), max((s[3] - s[2]) / 0.88 * AR for s in spans)); hh = ww / AR
    imgs, meta = [], []
    for c, P, cam, s in zip(VIEWS[D], Ps, cams, spans):
        hid = hidden_axes(D, c)
        attrs = np.clip((relk[:, hid] + COL_M) / (2 * COL_M), 0, 1)
        cx, cy = 0.5 * (s[0] + s[1]), 0.5 * (s[2] + s[3]) - 0.02 * hh
        win = (cx - ww / 2, cx + ww / 2, cy - hh / 2, cy + hh / 2)
        floor = dict(shadow=DB.SHADOW_OPACITY, grid=GRID, grid_over_shadow=False) if c[2] == up else None
        imgs.append(DB.shade_body(P, p.triangles, cam, win, W, H, colour="ramp" if D == 4 else "red_blue", attrs=attrs,
                                  floor=floor))
        com = P.mean(0)
        sx, sy, _ = cam.proj(np.array([com, com + [1.0, 0, 0]]))
        meta.append(dict(drawn=[DB.axis_letter(i) for i in c], hidden=[DB.axis_letter(i) for i in hid],
                         keeps_up=bool(c[2] == up), px_per_m=float(np.hypot(sx[1] - sx[0], sy[1] - sy[0])) / ww * W))
        print(f"drew {D}D view", "".join(DB.axis_letter(i) for i in c), flush=True)
    return imgs, meta, angle


def crop_rows(imgs, rows):
    """Crop empty bands, the same for every view of a row."""
    for row in rows:
        ink = np.zeros(imgs[row[0]].shape[0], bool)
        for i in row:
            ink |= (imgs[i].min(2) < 0.985).any(1)
        rr = np.where(ink)[0]; m_ = int(0.03 * len(ink))
        r0, r1 = max(rr[0] - m_, 0), min(rr[-1] + m_, len(ink) - 1)
        for i in row:
            imgs[i] = imgs[i][r0:r1 + 1]


def fade(img):
    """Fade the floor to white at the sides and the bottom."""
    hh_, ww_ = img.shape[:2]
    fx = np.clip(np.minimum(np.arange(ww_), ww_ - 1 - np.arange(ww_)) / (0.09 * ww_), 0, 1)[None, :]
    fy = np.clip((hh_ - 1 - np.arange(hh_)) / (0.12 * hh_), 0, 1)[:, None]
    a_ = (fx * fy)[..., None]
    return img * a_ + (1 - a_)


def key_red_blue(fig, x, y, s, names, fs, Wmm, Hmm):
    ax = fig.add_axes([x / Wmm, y / Hmm, s / Wmm, s / Hmm])
    ax.imshow(DB.red_blue_square(), origin="lower", aspect="auto", interpolation="none", extent=(0, 1, 0, 1))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4); sp.set_color(INK)
    ax.text(0.5, -0.10, names[0], transform=ax.transAxes, ha="center", va="top", fontsize=fs, color=INK)
    ax.text(-0.12, 0.5, names[1], transform=ax.transAxes, ha="right", va="center", fontsize=fs, color=INK)


def key_ramp(fig, x, y, w, h, name, fs, Wmm, Hmm):
    ax = fig.add_axes([x / Wmm, y / Hmm, w / Wmm, h / Hmm])
    ax.imshow(DB.ramp_image(), aspect="auto", extent=(0, 1, 0, 1)); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4); sp.set_color(INK)
    ax.text(0.5, -0.25, name, transform=ax.transAxes, ha="center", va="top", fontsize=fs, color=INK)


def build(out_stem):
    P = {D: DB.load_poses(CHAMPIONS[D][0], D, CHAMPIONS[D][1]) for D in (4, 5)}
    K = {D: P[D].meta["frames"]["gallery"] for D in (4, 5)}
    L = {D: hidden_spread(P[D].meta["pooled_covariance_heading"]) for D in (4, 5)}
    i4, m4, a4 = views(P[4], K[4])
    i5, m5, a5 = views(P[5], K[5])
    crop_rows(i4, [[0, 1, 2, 3]]); crop_rows(i5, [[0, 1, 2], [3, 4]])
    for i in (0, 1, 2):
        i4[i] = fade(i4[i]); i5[i] = fade(i5[i])

    Wmm = 170.0                              # printed text width
    gap = 1.2
    pw4 = (Wmm - 3 * gap) / 4; pw5 = (Wmm - 2 * gap) / 3
    fsL, fs, fss = 10, 8, 7.5
    head, foot = 6.0, 9.0
    ih4 = pw4 * i4[0].shape[0] / i4[0].shape[1]
    ih5 = [pw5 * i5[0].shape[0] / i5[0].shape[1], pw5 * i5[3].shape[0] / i5[3].shape[1]]
    band = 4.6                               # dimension label band above each body
    rowhs = [band + head + ih4 + foot, band + head + ih5[0] + foot, head + ih5[1] + foot]
    Hmm = sum(rowhs) + 0.5
    fig = plt.figure(figsize=(Wmm * MM, Hmm * MM), facecolor="white")
    letters = "abcdefghij"
    panels = {}

    def panel(im, m, xl, ytop, pw, ih, letter, D, bar):
        ax = fig.add_axes([xl / Wmm, (ytop - head - ih) / Hmm, pw / Wmm, ih / Hmm])
        ax.imshow(im, interpolation="lanczos"); ax.axis("off")
        ax.set_xlim(0, im.shape[1]); ax.set_ylim(im.shape[0], 0)
        if bar:                              # 1 m along travel, at the body's depth, in the header band
            bmm = m["px_per_m"] / im.shape[1] * pw; xb1 = xl + pw - 1.5; yb = ytop - 2.6
            fig.add_artist(plt.Line2D([(xb1 - bmm) / Wmm, xb1 / Wmm], [yb / Hmm] * 2, color=INK, lw=1.0, solid_capstyle="butt"))
            fig.text((xb1 - bmm - 1.0) / Wmm, yb / Hmm, "1 m", fontsize=fss, color=INK, ha="right", va="center")
        fig.text((xl + 0.8) / Wmm, (ytop - 1.0) / Hmm, letter, fontsize=fsL, fontweight="bold", va="top", color=INK)
        fig.text((xl + 5.2) / Wmm, (ytop - 1.0) / Hmm, "  ".join(m["drawn"]), fontsize=fs + 0.5, va="top",
                 color=INK, fontweight="bold")
        ks_ = 5.0; kb = ytop - head - ih - 0.6 - ks_
        if D == 5:
            key_red_blue(fig, xl + 7.5, kb, ks_, m["hidden"], fss, Wmm, Hmm); tx = xl + 7.5 + ks_ + 2.0
        else:
            key_ramp(fig, xl + 3.0, kb + 2.2, 9.0, 1.6, m["hidden"][0], fss, Wmm, Hmm); tx = xl + 3.0 + 9.0 + 1.8
        key = "".join(str("xyzwv".index(a.lower()) + 1) for a in m["drawn"])
        hs = L[D]["views"][key]
        fig.text(tx / Wmm, (kb + ks_ * 0.5 + (0.4 if D == 4 else 0)) / Hmm, f"hidden {100 * hs:.0f}%",
                 fontsize=fs, va="center", color=INK, fontweight="bold")
        panels[letter] = dict(dimension=D, drawn=m["drawn"], hidden=m["hidden"], keeps_up=m["keeps_up"], hidden_spread=hs,
                              px_per_m=m["px_per_m"])

    # a-d: 4D
    ytop = Hmm
    fig.text(0.8 / Wmm, (ytop - 0.6) / Hmm, "4D", fontsize=9, fontweight="bold", va="top", color=style.DIM_COLOURS[4])
    ytop -= band
    for i in range(4):
        panel(i4[i], m4[i], i * (pw4 + gap), ytop, pw4, ih4, letters[i], 4, bar=(i == 0))
    # e-i: 5D
    ytop = Hmm - rowhs[0]
    fig.add_artist(plt.Line2D([0.01, 0.99], [(ytop - 0.3) / Hmm] * 2, color="#c8c8c8", lw=0.5))
    fig.text(0.8 / Wmm, (ytop - 0.9) / Hmm, "5D", fontsize=9, fontweight="bold", va="top", color=style.DIM_COLOURS[5])
    ytop -= band
    for i in range(3):
        panel(i5[i], m5[i], i * (pw5 + gap), ytop, pw5, ih5[0], letters[4 + i], 5, bar=(i == 0))
    ytop = Hmm - rowhs[0] - rowhs[1]
    for i in (3, 4):
        panel(i5[i], m5[i], (i - 3) * (pw5 + gap), ytop, pw5, ih5[1], letters[4 + i], 5, bar=False)
    # j: hidden spread of every view of both bodies
    xl = 2 * (pw5 + gap); ih = ih5[1]
    fig.text((xl + 0.8) / Wmm, (ytop - 1.0) / Hmm, "j", fontsize=fsL, fontweight="bold", va="top", color=INK)
    gx0, gw = xl + 13.0, pw5 - 16.0
    gy0, gh = ytop - head - ih + 8.0, ih - 9.0
    gax = fig.add_axes([gx0 / Wmm, gy0 / Hmm, gw / Wmm, gh / Hmm])
    rows_y = {4: 1.45, 5: 0.0}
    labs = {4: {"".join(str(a + 1) for a in c): letters[i] for i, c in enumerate(VIEWS[4])},
            5: {"".join(str(a + 1) for a in c): letters[4 + i] for i, c in enumerate(VIEWS[5])}}
    for D in (4, 5):
        y, col = rows_y[D], style.DIM_COLOURS[D]
        gax.plot([0, 60], [y, y], color=INK, lw=0.4, alpha=0.35, zorder=0)
        for key, val in L[D]["views"].items():
            gax.scatter([100 * val], [y], s=24, marker="o", facecolor=col if str(D) in key else "white", edgecolor=col, lw=1.0,
                        zorder=3)
        gax.scatter([100 * L[D]["least_hiding_view"]], [y - 0.26], s=28, marker="D", facecolor=INK, edgecolor=INK, zorder=4)
        iso = 100 * L[D]["round_body"]
        gax.plot([iso, iso], [y - 0.22, y + 0.22], color=INK, lw=0.9, ls=(0, (2, 1.2)), zorder=2)
        gax.text(iso + 0.8, y - 0.20, "round body", ha="left", va="top", fontsize=fss, color=INK)
        # views within 1 percentage point share one label; labels fan out to the right with angled leaders
        items = sorted((100 * L[D]["views"][k_], l_) for k_, l_ in labs[D].items())
        groups = []
        for x, l_ in items:
            if groups and x - groups[-1][0][-1] < 1.0:
                groups[-1][0].append(x); groups[-1][1].append(l_)
            else:
                groups.append(([x], [l_]))
        r_prev = -99
        for xs, ls in groups:
            lab = ", ".join(sorted(ls)); wl = 1.9 * len(lab)          # label width in x units (about 1.9 per character)
            x = float(np.mean(xs)); lx = max(x, r_prev + 1.2 + wl / 2); r_prev = lx + wl / 2
            gax.text(lx, y + 0.30, lab, ha="center", va="bottom", fontsize=fss, color=INK, fontweight="bold")
            gax.plot([x, lx], [y + 0.08, y + 0.28], color=INK, lw=0.6, zorder=1)
    gax.set_xlim(0, 64); gax.set_ylim(-0.70, 2.0)
    gax.set_yticks([rows_y[4], rows_y[5]]); gax.set_yticklabels(["4D", "5D"], fontsize=fs, color=INK)
    gax.set_xticks([0, 20, 40, 60]); gax.set_xticklabels(["0", "20", "40", "60"], fontsize=fss, color=INK)
    gax.set_xlabel("hidden spread (%)", fontsize=fss, labelpad=1)
    gax.tick_params(axis="both", length=2, width=0.5, colors=INK, pad=1.5)
    gax.tick_params(axis="y", length=0)
    for t_, c_ in zip(gax.get_yticklabels(), (style.DIM_COLOURS[4], style.DIM_COLOURS[5])):
        t_.set_color(c_)
    for sname, sp in gax.spines.items():
        sp.set_visible(sname == "bottom"); sp.set_linewidth(1.0); sp.set_color(INK)
    lx, ly = xl + 4.6, ytop - head - ih - 1.0
    lax = fig.add_axes([lx / Wmm, (ly - 7.0) / Hmm, (pw5 - 5) / Wmm, 7.0 / Hmm]); lax.axis("off")
    lax.set_xlim(0, 1); lax.set_ylim(0, 1)
    for (mk, fc, t_), (x, yl) in zip((("o", INK, "keeps up"), ("o", "white", "drops up"), ("D", INK, "least-hiding view, any angle")),
                                     ((0.03, 0.75), (0.40, 0.75), (0.03, 0.22))):
        lax.scatter([x], [yl], s=22 if mk == "o" else 26, marker=mk, facecolor=fc, edgecolor=INK, lw=1.0)
        lax.text(x + 0.035, yl, t_, va="center", fontsize=fss, color=INK)
    fig.savefig(str(out_stem) + ".pdf", facecolor="white", dpi=450)
    fig.savefig(str(out_stem) + ".png", dpi=300, facecolor="white")
    plt.close(fig)

    def keep(D, up):
        return [v for k, v in L[D]["views"].items() if (str(up) in k)]

    def drop(D, up):
        return [v for k, v in L[D]["views"].items() if (str(up) not in k)]
    text = {"4D_keeps_vertical_pct": [round(100 * min(keep(4, 4)), 2), round(100 * max(keep(4, 4)), 2)],
            "4D_drops_vertical_pct": round(100 * drop(4, 4)[0], 2), "4D_round_body_pct": 100 * L[4]["round_body"],
            "5D_vertical_axis_share_pct": round(100 * L[5]["axis_variance_share"][4], 2),
            "5D_keeps_vertical_pct": [round(100 * min(keep(5, 5)), 2), round(100 * max(keep(5, 5)), 2)],
            "5D_drops_vertical_pct": [round(100 * min(drop(5, 5)), 2), round(100 * max(drop(5, 5)), 2)],
            "5D_round_body_pct": 100 * L[5]["round_body"]}
    vals = dict(figure="Supplementary Fig. From four and five sides", size_mm=[Wmm, round(Hmm, 1)], colour_half_range_m=COL_M,
                champions={f"{D}D": dict(campaign=CHAMPIONS[D][0], run=f"{D}D_seed{CHAMPIONS[D][1]}", frame=K[D],
                                         time_s=round(P[D].time[K[D]], 3), heading_rotation_deg=(a4, a5)[D - 4],
                                         nodes=int(P[D].nodes(K[D]).shape[0])) for D in (4, 5)},
                panels=panels, hidden_spread_4d=L[4], hidden_spread_5d=L[5], text_numbers=text,
                note="view keys list the drawn axes, 1-based (1 = x, 2 = y, 3 = z, 4 = w, 5 = v)")
    Path(str(out_stem) + "_values.json").write_text(json.dumps(vals, indent=1))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", str(out_stem) + ext)
    print(json.dumps(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=paths.output_path("supp_fig_four_and_five_sides"))
    a = ap.parse_args()
    style.apply()
    plt.rcParams.update({"font.size": 7.5, "font.weight": "bold", "axes.labelweight": "bold", "pdf.fonttype": 42,
                         "text.color": "#222222", "axes.unicode_minus": True})
    build(a.out)


if __name__ == "__main__":
    main()
