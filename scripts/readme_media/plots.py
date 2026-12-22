"""The plot and 2D animations of the READMEs, written as GIF files to docs/media/.

Each animation is drawn from the repository's data files (nothing is typed in except labels), one matplotlib
figure per frame, then encoded by common.encode_gif (ffmpeg). The look is the paper's (analysis/common/style.py:
Latin Modern font, one colour per dimension) on the viewers' paper-coloured background.

Animations (--only takes the names on the left):

  evolution_pareto   evolution_pareto_3D_seed42.gif. The outer loop of the main 3D run of seed 42, generation by
                     generation. Left: age against fitness of the population after selection; the first age-fitness
                     Pareto front is the staircase (younger and fitter is better: the organisms it dominates lie
                     below and to the right of it), the other survivors are grey dots. Right: best fitness so far.
                     Generation 0 has no stored survivors (the records start at the first selection), so it shows
                     all 36 newborns that were evaluated, all of age 1.
                     Inputs: data/runs/main/3D_seed42/{history.csv, fronts.jsonl, survivors/gen_<g>.json} and, for
                     generation 0, data/measures/organisms/main/3D_seed42.csv.gz.
  learning_curves    learning_curves_by_dimension.gif. The inner loop: the fitness of newborns at every learning
                     iteration (0 to 399), median and interquartile band per dimension, drawn left to right.
                     Input: large_data/figure_inputs/newborn_curves/newborn_curves.npz (Git LFS; the plain-git
                     files hold only best-so-far curves of a subset, every 5th iteration).
  runs_best          runs_best_fitness.gif. Best fitness so far of all 20 main runs against generation.
                     Input: data/runs/main/<d>D_seed<s>/history.csv.
  mutation_operators mutation_operators.gif. The six mutation operators in turn, a 2D parent and its child
                     (cells added in blue, removed in orange), drawn by analysis/supp_fig_mutation_operators.py.
                     Input: data/figures/supp_fig_mutation_operators/pairs.json.
  dense_replay       dense_replay_2D_seed42.gif. The 2D champion of seed 42 walking, from the dense CPU replay
                     (a stored frame every 8 substeps), in real time, camera following the centre of mass.
                     Input: large_data/dense_replays/main/2D_seed42__replay_B.npz.
  block_drop         block_drop_energy_2D.gif. The passive 2D block dropped from 1 m (slowed 2 times) beside the
                     stacked energy account of analysis/supp_fig_physics_check.py. Only four poses of the block
                     are stored; see block_drop() for how the other frames are made.
                     Input: data/figures/supp_fig_physics_check/drop_2D.npz and drop_split_2D.npz.

Run from the repository root (about 3 minutes in all, no GPU, no simulator):

    python scripts/readme_media/plots.py [--only NAME ...]

Needs ffmpeg on the PATH. The frames are encoded through a temporary folder; set TMPDIR if /tmp is small.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from PIL import Image  # noqa: E402

from analysis.common import style  # noqa: E402
from common import DIM_COLOURS, INK, MEDIA, PAPER, encode_gif  # noqa: E402

RUNS = ROOT / "data" / "runs" / "main"
FIG_DATA = ROOT / "data" / "figures"
LARGE = ROOT / "large_data"
SEEDS = (42, 7, 123, 2026, 2718)
GREY = "#9a9a96"
FS = 17                       # smallest text size (pt) on a 9-inch wide image
W_IN, DPI = 9.0, 100          # 900 px wide

style.apply()
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": INK, "axes.linewidth": 1.4, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
                     "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER})


# ------------------------------------------------------------------ helpers
def new_fig(height_in):
    return plt.figure(figsize=(W_IN, height_in), dpi=DPI, facecolor=PAPER)


def to_image(fig):
    """The drawn figure as a PIL image (and the figure is closed)."""
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return img


def hold(frames, n, at_start=False):
    """Hold the last picture for n frames. at_start: put the hold at the start of the loop, so that a GIF shown
    paused (GitHub pauses animations for visitors who prefer reduced motion) shows the finished plot, not an
    empty one; used for the plots that draw themselves."""
    return [frames[-1]] * n + frames if at_start else frames + [frames[-1]] * n


def read_history(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r["generation"]) for r in rows]), np.array([float(r["best_fitness"]) for r in rows]))


def staircase(points, x_end, y_floor):
    """Outline of the front as horizontal and vertical segments only. points: (age, fitness) pairs of the
    non-dominated organisms. Younger and fitter is better, so the front rises with age; the outline starts on the
    floor at the youngest, goes up to its fitness, then right to the age of the next, up again, and so on, and
    ends with a horizontal run to the right edge. The organisms it dominates lie below and to the right."""
    pts = sorted(points)
    path = [(pts[0][0], y_floor), (pts[0][0], pts[0][1])]
    for (_, f0), (a1, f1) in zip(pts, pts[1:]):
        path += [(a1, f0), (a1, f1)]
    path.append((x_end, pts[-1][1]))
    return np.array(path)


# ------------------------------------------------------------------ 1. evolution of one run
def evolution_pareto(run="3D_seed42", dim=3, gens_per_s=4.5, fps=10, hold_s=1.0):
    """The outer loop of one run: age-fitness population with its Pareto staircase, best fitness so far."""
    folder = RUNS / run
    gen_h, best = read_history(folder / "history.csv")
    fronts = {}
    for line in open(folder / "fronts.jsonl"):
        rec = json.loads(line)
        fronts[rec["gen"]] = rec["front0"]
    pops = {}                  # generation -> list of (uid, age, fitness)
    for g in gen_h:
        if g == 0:
            continue
        s = json.loads((folder / "survivors" / f"gen_{g}.json").read_text())
        pops[g] = [(o["uid"], o["age"], o["fitness"]) for o in s["survivors"]]
    with gzip.open(ROOT / "data" / "measures" / "organisms" / "main" / f"{run}.csv.gz", "rt", newline="") as f:
        gen0 = [(int(r["uid"]), int(r["age"]), float(r["fitness"])) for r in csv.DictReader(f)
                if r["generation_born"] == "0"]
    pops[0] = gen0
    for g, pop in pops.items():                 # every front member must be in the population drawn
        missing = set(fronts[g]) - {u for u, _, _ in pop}
        if missing:
            raise SystemExit(f"generation {g}: front members {sorted(missing)} are not in the population")
    max_age = max(a for pop in pops.values() for _, a, _ in pop)
    ymax = 1.08 * max(f for pop in pops.values() for _, _, f in pop)
    colour = DIM_COLOURS[dim]
    n_gen = len(gen_h)
    n_frames = math.ceil(n_gen / gens_per_s * fps)
    frames = []
    for i in range(n_frames):
        g = min(int(i * gens_per_s / fps), n_gen - 1)
        fig = new_fig(5.0)
        ax = fig.add_axes([0.105, 0.17, 0.50, 0.65])
        ax2 = fig.add_axes([0.745, 0.17, 0.235, 0.65])
        pop = pops[g]
        on = set(fronts[g])
        others = [(a, f) for u, a, f in pop if u not in on]
        front = [(a, f) for u, a, f in pop if u in on]
        if others:
            ax.scatter(*zip(*others), s=70, color=GREY, alpha=0.85, linewidths=0, zorder=3)
        st = staircase(front, max_age + 0.5, 0.0)
        ax.fill(np.r_[st[:, 0], max_age + 0.5], np.r_[st[:, 1], 0.0], color=colour, alpha=0.13, linewidth=0, zorder=1)
        ax.plot(st[:, 0], st[:, 1], color=colour, lw=3.2, solid_joinstyle="miter", zorder=4)
        ax.scatter(*zip(*front), s=110, color=colour, zorder=5, linewidths=0)
        ax.set_xlim(0.5, max_age + 0.5)
        ax.set_ylim(0, ymax)
        ax.set_xticks([1, 5, 10])
        ax.set_yticks([0, 40, 80])
        ax.set_xlabel("age")
        ax.set_ylabel("fitness (m)")
        ax2.plot(gen_h[: g + 1], best[: g + 1], color=colour, lw=3.2, zorder=3)
        ax2.scatter(gen_h[g], best[g], s=90, color=colour, zorder=4, linewidths=0)
        ax2.set_xlim(0, gen_h[-1])
        ax2.set_ylim(0, ymax)
        ax2.set_xticks([0, 15, 30])
        ax2.set_yticks([0, 40, 80])
        ax2.set_xlabel("generation")
        ax2.set_ylabel("best so far (m)")
        fig.text(0.105, 0.90, f"generation {int(gen_h[g])}", fontsize=30, color=INK, ha="left", va="center")
        frames.append(to_image(fig))
    frames = hold(frames, int(hold_s * fps), at_start=True)
    out = encode_gif(frames, MEDIA / f"evolution_pareto_{run}.gif", fps=fps, colours=64)
    print(f"{out.name}: {len(frames)} frames at {fps} fps; final best fitness {best[-1]:.3f} m; "
          f"front size {len(fronts[n_gen - 1])} at generation {n_gen - 1}; max age drawn {max_age}")


# ------------------------------------------------------------------ 2. learning curves of newborns
def learning_curves(fps=15, draw_s=4.0, hold_s=1.0):
    """Median and interquartile band of the newborns' fitness at every learning iteration, per dimension."""
    z = np.load(LARGE / "figure_inputs" / "newborn_curves" / "newborn_curves.npz")
    curve, dims = z["curve"].astype(float), z["dimension"]
    usable = ~np.isnan(curve).all(axis=1)          # 51 newborns have no stored curve (all NaN)
    stats = {}
    for d in (2, 3, 4, 5):
        c = curve[(dims == d) & usable]
        q = np.percentile(c, [25, 50, 75], axis=0)
        stats[d] = (q[0], q[1], q[2], len(c))
    lo = min(s[0].min() for s in stats.values())
    hi = max(s[2].max() for s in stats.values())
    n_it = curve.shape[1]
    n_draw = int(draw_s * fps)
    frames = []
    for i in range(1, n_draw + 1):
        k = max(2, round(n_it * i / n_draw))
        fig = new_fig(5.0)
        ax = fig.add_axes([0.115, 0.17, 0.865, 0.66])
        x = np.arange(k)
        for d in (2, 3, 5, 4):                  # 4D last, so that it stays visible on top of the near-equal 5D
            q1, med, q3, _ = stats[d]
            ax.fill_between(x, q1[:k], q3[:k], color=DIM_COLOURS[d], alpha=0.18, linewidth=0)
            ax.plot(x, med[:k], color=DIM_COLOURS[d], lw=3.2)
        ax.set_xlim(0, n_it - 1)
        ax.set_ylim(min(lo, 0) - 1, hi + 1)
        ax.set_xticks([0, 200, 399])
        ax.set_yticks([0, 10, 20, 30])
        ax.set_xlabel("learning iteration")
        ax.set_ylabel("fitness (m)")
        legend(fig, 0.115, 0.92)
        frames.append(to_image(fig))
    frames = hold(frames, int(hold_s * fps), at_start=True)
    out = encode_gif(frames, MEDIA / "learning_curves_by_dimension.gif", fps=fps, colours=64)
    print(f"{out.name}: {len(frames)} frames at {fps} fps")
    for d in (2, 3, 4, 5):
        q1, med, q3, n = stats[d]
        print(f"  {d}D: {n} curves; median at iteration 0 / 399 = {med[0]:.2f} / {med[-1]:.2f} m; "
              f"quartiles at 399 = {q1[-1]:.2f} to {q3[-1]:.2f} m")


def legend(fig, x, y):
    """One coloured label per dimension in a row at figure position (x, y)."""
    for j, d in enumerate((2, 3, 4, 5)):
        fig.text(x + 0.11 * j, y, f"{d}D", color=DIM_COLOURS[d], fontsize=FS + 5, fontweight="bold", ha="left", va="center")


# ------------------------------------------------------------------ 3. all runs
def runs_best(fps=15, draw_s=4.0, hold_s=1.0):
    """Best fitness so far of the 20 main runs; each run is a line (steps: the value of a generation is held)."""
    runs = []
    for d in (2, 3, 4, 5):
        for s in SEEDS:
            g, b = read_history(RUNS / f"{d}D_seed{s}" / "history.csv")
            runs.append((d, s, g, b))
    ymax = 1.06 * max(b.max() for _, _, _, b in runs)
    n_gen = max(len(g) for _, _, g, _ in runs)
    n_draw = int(draw_s * fps)
    frames = []
    for i in range(1, n_draw + 1):
        xe = (n_gen - 1) * i / n_draw               # generations drawn so far (fractional)
        fig = new_fig(5.0)
        ax = fig.add_axes([0.115, 0.17, 0.865, 0.66])
        for d, _, g, b in runs:
            k = int(math.floor(xe))
            xs = list(g[: k + 1]) + [xe]
            ys = list(b[: k + 1]) + [b[k]]            # the last value is held up to the current position
            ax.plot(xs, ys, color=DIM_COLOURS[d], lw=2.2, alpha=0.9, drawstyle="steps-post")
        ax.set_xlim(0, n_gen - 1)
        ax.set_ylim(0, ymax)
        ax.set_xticks([0, 15, 30])
        ax.set_yticks([0, 40, 80])
        ax.set_xlabel("generation")
        ax.set_ylabel("best so far (m)")
        legend(fig, 0.115, 0.92)
        frames.append(to_image(fig))
    frames = hold(frames, int(hold_s * fps), at_start=True)
    out = encode_gif(frames, MEDIA / "runs_best_fitness.gif", fps=fps, colours=64)
    print(f"{out.name}: {len(frames)} frames at {fps} fps, {len(runs)} runs")
    for d in (2, 3, 4, 5):
        fin = [float(b[-1]) for dd, _, _, b in runs if dd == d]
        print(f"  {d}D final best: " + ", ".join(f"{v:.1f}" for v in fin) + f" m (median {np.median(fin):.1f})")


# ------------------------------------------------------------------ 4. mutation operators
def mutation_operators(dim=2, seconds_each=1.25, fps=10):
    """One slide per operator: the parent and the child, drawn with the code of the supplementary figure."""
    from analysis import supp_fig_mutation_operators as S
    pairs = {p["operator"]: p for p in json.loads((FIG_DATA / "supp_fig_mutation_operators" / "pairs.json")
                                                  .read_text())["pairs"] if p["dim"] == dim}
    ops = list(S.MU.OPERATORS)
    w_mm, h_mm = W_IN * 25.4, 4.7 * 25.4            # a canvas in millimetres, as in the paper's figure
    box_w, box_h, arrow_w = 78.0, 82.0, 36.0
    geo = {}
    for op in ops:
        p = pairs[op]
        pc = [(k, tuple(t)) for k, t in p["parent_cells"]]
        cc = [(k, tuple(t)) for k, t in p["child_cells"]]
        geo[op] = (pc, cc, S.pair_geom(dim, pc, cc)[1])
    scale = min(min(box_w / geo[op][2][0], box_h / geo[op][2][1]) for op in ops)   # one scale for all slides
    x_p = (w_mm - 2 * box_w - arrow_w) / 2
    x_c = x_p + box_w + arrow_w
    y0 = 16.0
    slides = []
    for op in ops:
        c = S.Canvas(w_mm, h_mm)
        c.fig.set_dpi(DPI)
        c.fig.patch.set_facecolor(PAPER)
        pc, cc, _ = geo[op]
        S.put_pair(c, dim, pc, cc, (x_p, y0, box_w, box_h), (x_c, y0, box_w, box_h), scale)
        mid = x_p + box_w + arrow_w / 2
        c.arrow((mid - 10, y0 + box_h / 2), (mid + 10, y0 + box_h / 2), color=INK, lw=2.2, ms=22)
        c.text(w_mm / 2, h_mm - 11.0, S.LABEL[op], size=30, ha="center", va="center", bold=True)
        c.text(x_p + 20, 5.0, "parent", size=FS, ha="center", va="center")
        c.text(x_c + box_w - 20, 5.0, "child", size=FS, ha="center", va="center")
        # key: blue cells are added in the child, orange outlines are the cells it lost
        kx = w_mm / 2 - 36
        c.ax.add_patch(plt.Rectangle((kx, 2.5), 5.0, 5.0, fc=S.ADD, ec="none"))
        c.text(kx + 7.5, 5.0, "added", size=FS, ha="left", va="center")
        c.ax.add_patch(plt.Rectangle((kx + 34, 2.5), 5.0, 5.0, fc="none", ec=S.REM, lw=2.0))
        c.text(kx + 41.5, 5.0, "removed", size=FS, ha="left", va="center")
        slides.append(to_image(c.fig))
    frames = [s for s in slides for _ in range(round(seconds_each * fps))]
    out = encode_gif(frames, MEDIA / "mutation_operators.gif", fps=fps, colours=64)
    print(f"{out.name}: {len(frames)} frames at {fps} fps; {dim}D pairs: "
          + "; ".join(f"{op} {len(geo[op][0])}->{len(geo[op][1])} cells" for op in ops))


# ------------------------------------------------------------------ 5. dense replay of a champion
def dense_replay(t0=4.0, window_s=5.0, fps=30, hold_s=0.5):
    """The 2D champion walking in real time, read from the stored dense replay (frames 8 substeps apart)."""
    z = np.load(LARGE / "dense_replays" / "main" / "2D_seed42__replay_B.npz")
    meta = json.loads(str(z["meta"]))
    pos, mass, tris = z["X"].astype(float), z["w"], z["simp"]
    frame_dt = float(z["dt"])                        # seconds between stored frames (8 substeps)
    step = round(1 / (fps * frame_dt))               # stored frames per GIF frame (6: 180 Hz -> 30 fps)
    assert abs(step * frame_dt * fps - 1) < 1e-6, "the stored frame rate is not a multiple of the GIF rate"
    com = (pos * mass[None, :, None]).sum(1) / mass.sum()
    i0 = round(t0 / frame_dt)
    idx = np.arange(i0, i0 + int(round(window_s / frame_dt)) + 1, step)
    view_w, y_lo, y_hi = 14.0, -1.05, 5.95           # metres shown
    height_in = W_IN * (y_hi - y_lo) / view_w
    colour = DIM_COLOURS[2]
    frames = []
    for i in idx:
        fig = new_fig(height_in)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        cx = com[i, 0]
        x_lo = cx - view_w / 2
        ax.set_xlim(x_lo, x_lo + view_w)
        ax.set_ylim(y_lo, y_hi)
        p = pos[i]
        # solid, in the 2D colour, as the viewer draws a 2D body
        ax.add_collection(PolyCollection(p[tris], facecolors=colour, edgecolors=colour, linewidths=0.6, zorder=3))
        ax.plot([x_lo, x_lo + view_w], [0, 0], color=INK, lw=2.6, zorder=2, solid_capstyle="butt")
        for m in range(int(math.floor(x_lo)), int(math.ceil(x_lo + view_w)) + 1):
            five = m % 5 == 0
            ax.plot([m, m], [0, -0.30 if five else -0.16], color=INK, lw=2.0 if five else 1.4, zorder=2)
            if five:
                ax.text(m, -0.42, f"{m}", fontsize=FS, ha="center", va="top")
        ax.text(x_lo + 0.25, y_hi - 0.25, f"t = {i * frame_dt:.1f} s", fontsize=FS + 3, ha="left", va="top")
        ax.text(x_lo + view_w - 0.25, -0.42, "m", fontsize=FS, ha="right", va="top")
        frames.append(to_image(fig))
    frames = hold(frames, int(hold_s * fps))
    out = encode_gif(frames, MEDIA / "dense_replay_2D_seed42.gif", fps=fps, colours=64)
    print(f"{out.name}: {len(frames)} frames at {fps} fps; stored frames {idx[0]}..{idx[-1]} "
          f"(t = {idx[0] * frame_dt:.2f} to {idx[-1] * frame_dt:.2f} s), real time; "
          f"centre of mass x {com[idx[0], 0]:.1f} to {com[idx[-1], 0]:.1f} m "
          f"(window distance {com[idx[-1], 0] - com[idx[0], 0]:.1f} m); "
          f"replayed distance over the 10-s episode (meta replay_disp) {meta['replay_disp']:.2f} m, "
          f"stored value {meta['stored']:.2f} m")


# ------------------------------------------------------------------ 6. passive block drop and its energy
def band_key(fig, bands):
    """Key of the energy bands: colour swatches and short names in two rows above the plot."""
    cols = {name: col for name, _, col in bands}
    items = [(0.52, 0.915, ["KE_trans", "KE_rot", "KE_def"], 0.625, "motion"), (0.745, 0.915, ["height"], 0.77, "height"),
             (0.52, 0.845, ["elastic"], 0.545, "elastic"), (0.745, 0.845, ["removed"], 0.77, "removed")]
    for x, y, names, xt, label in items:
        for i, n in enumerate(names):
            fig.patches.append(plt.Rectangle((x + 0.022 * i, y - 0.025), 0.02, 0.05, transform=fig.transFigure,
                                             fc=cols[n], ec="none"))
        fig.text(xt, y, label, fontsize=FS, ha="left", va="center")


def block_drop(fps=30, hold_s=1.0):
    """The 2D block dropped from 1 m, slowed 2 times, and its energy account.

    The drop file stores the positions of only four frames (release, first touch, deepest squash, rest) but the
    lowest height of the block at all 181 frames (every 1/60 s). Each GIF frame draws the nearest of the four stored
    poses, translated rigidly (no scaling, no change of shape) so that its lowest point is the stored lowest height
    of that frame. The shape of the block between the stored poses (the squash and the bounce) is therefore not
    resolved; the height of the lowest point and the energy are the data. The energy bands are labelled in a key
    above the plot; the three kinetic bands (motion of the centre, rotation, other motion) share one label."""
    from analysis import supp_fig_physics_check as P
    run, split = P.load("drop", 2), P.load_split("drop", 2)
    frame_t, up_min = run["frame_t"], run["frame_up_min"].astype(float)
    poses, simp = run["frames"].astype(float), run["simplexes"]
    stored_t = frame_t[run["frame_sel"]]
    st = P.stacked(split)
    t = split["t"]
    n_frames = len(frame_t)
    colour = DIM_COLOURS[2]
    t_end = frame_t[-1]
    frames = []
    for k in range(n_frames):
        j = int(np.argmin(np.abs(stored_t - frame_t[k])))           # nearest stored pose
        pose = poses[j].copy()
        y = pose[:, 1]
        pose[:, 1] = y - y.min() + up_min[k]            # rigid translation only
        fig = new_fig(4.8)
        ax = fig.add_axes([0.02, 0.07, 0.38, 0.78])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-2.1, 2.1)
        ax.set_ylim(-0.12, 3.78)
        ax.add_collection(PolyCollection(pose[simp], facecolors=colour, edgecolors=colour, linewidths=0.6, zorder=3))
        ax.plot([-2.1, 2.1], [0, 0], color=INK, lw=2.6, zorder=2, solid_capstyle="butt")
        fig.text(0.02, 0.92, f"t = {frame_t[k]:.2f} s", fontsize=FS + 3, ha="left", va="center")
        ax2 = fig.add_axes([0.52, 0.17, 0.46, 0.58])
        band_key(fig, P.BANDS)
        m = t <= frame_t[k] + 1e-9
        bottoms = np.zeros(m.sum())
        for key, _, col in P.BANDS:
            ax2.fill_between(t[m], bottoms, bottoms + st[key][m], color=col, linewidth=0)
            bottoms = bottoms + st[key][m]
        ax2.axhline(1.0, color=INK, lw=2.0, zorder=5)
        ax2.axvline(frame_t[k], color=INK, lw=1.4, ls=(0, (4, 3)), zorder=5)
        ax2.set_xlim(0, t_end)
        ax2.set_ylim(0, 1.12)
        ax2.set_xticks([0, 1, 2, 3])
        ax2.set_yticks([0, 1])
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("energy / start")
        frames.append(to_image(fig))
    frames = hold(frames, int(hold_s * fps))
    out = encode_gif(frames, MEDIA / "block_drop_energy_2D.gif", fps=fps, colours=64)
    top = st["account"]
    print(f"{out.name}: {len(frames)} frames at {fps} fps (181 data frames 1/60 s apart, so slowed 2 times); "
          f"stored poses at t = {', '.join(f'{v:.3f}' for v in stored_t)} s; "
          f"energy at start {st['E0']:.2f} J; top of the stack minus start energy: "
          f"max abs {np.abs(top - 1).max():.4f}, at the end {top[-1] - 1:+.4f} (units of the start energy)")


ANIMATIONS = {"evolution_pareto": evolution_pareto, "learning_curves": learning_curves, "runs_best": runs_best,
              "mutation_operators": mutation_operators, "dense_replay": dense_replay, "block_drop": block_drop}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=sorted(ANIMATIONS), help="make only these animations")
    args = ap.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    for name in args.only or ANIMATIONS:
        ANIMATIONS[name]()


if __name__ == "__main__":
    main()
