"""Fig. 1: relative speed of the champions against dimension, beside four evolved creatures.

Left: relative speed (body lengths per second) of the champion of each main run, averaged over
the five runs of each dimension, with the p value of the pooled test of 4D against 3D and a
"You are here" arrow rising to the 3D marker from its label below (label 13 pt). Right: one creature per dimension.

The chart on the left is drawn from data. The creatures on the right are a stored picture,
data/figures/fig1_speed_and_creatures/creatures.png.

The p value is read from the output of the pooled test, outputs/table_tests_pooled_values.json,
if that file exists; otherwise from --p (default 0.0187, the stratified exact permutation test
of the 16 main and rolling-penalised runs in 3D and 4D). It is printed with two decimals.

Inputs: data/measures/run_metrics.json, data/figures/fig1_speed_and_creatures/creatures.png.
Outputs: outputs/fig1_speed_and_creatures.{pdf,png}, outputs/fig1_speed_and_creatures_values.json.
Run: python analysis/fig1_speed_and_creatures.py   (a few seconds; no simulator)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import measures, paths, style  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = paths.FIGURE_DATA / "fig1_speed_and_creatures"
POOLED = paths.OUTPUTS / "table_tests_pooled_values.json"
P_DEFAULT = 0.0187
INK = "#222222"; ARROW = "#1b2430"
FIG_W = 7.2                         # in
PAD = 0.04                          # in, white margin above and below the creature picture
INCH_PX = 4.75 / 3242               # in per pixel of the creature picture (its printed scale in the paper's figure)
CHART_BOX = (0.540417, 0.323070, 2.297391, 2.617917)   # in: left, bottom, width, height of the chart, as in the paper's figure
MARKER = 7.5                        # pt
YAH_FS = 13.0                       # pt, the "You are here" label
YAH_X = 0.06                        # in (times YAH_FS / 8): the label starts this far left of the arrow


def pooled_p():
    """p of the stratified exact permutation test of relative speed, 4D against 3D (main and
    rolling-penalised runs), as written by analysis/table_tests_pooled.py; None if not run yet."""
    if not POOLED.is_file():
        return None, None
    v = json.loads(POOLED.read_text())
    try:
        return float(v["4D_vs_3D"]["body_lengths_per_s"]["stratified"]["p"]), \
            f"{POOLED.relative_to(paths.REPO)}: 4D_vs_3D.body_lengths_per_s.stratified.p"
    except (KeyError, TypeError):
        return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--p", type=float, default=None, help=f"p value to print (default: the pooled test's output, else {P_DEFAULT})")
    ap.add_argument("--out", type=Path, default=paths.output_path("fig1_speed_and_creatures"))
    a = ap.parse_args()
    if a.p is not None:
        p, p_source = a.p, "--p"
    else:
        p, p_source = pooled_p()
        if p is None:
            p, p_source = P_DEFAULT, "default (no pooled-test output found)"
            print(f"note: {POOLED.relative_to(paths.REPO)} is absent, so the p value printed in the figure is the "
                  f"typed value {P_DEFAULT} (the paper's), not computed here. To compute it, run "
                  f"python analysis/table_tests_pooled.py (about 4 minutes), then this script again.", flush=True)
    p_computed = a.p is None and p_source != "default (no pooled-test output found)"
    label = "p = %.2f" % p

    style.apply()
    plt.rcParams.update({"font.size": 11.0, "axes.labelsize": 10.0, "axes.titlesize": 11.0, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    means = {}
    for d in paths.DIMENSIONS:
        v = [measures.champion(d, s)["body_lengths_per_s"] for s in paths.MAIN_SEEDS]
        means[d] = float(np.mean(v))

    im = np.asarray(Image.open(DATA / "creatures.png").convert("RGB"))
    ih, iw = im.shape[:2]; img_w, img_h = iw * INCH_PX, ih * INCH_PX
    H = img_h + 2 * PAD; col_w = FIG_W - img_w
    fig = plt.figure(figsize=(FIG_W, H), facecolor="white")
    l, b, w, h = CHART_BOX
    ax = fig.add_axes([l / FIG_W, b / H, w / FIG_W, h / H])
    ms = [means[d] for d in paths.DIMENSIONS]
    ax.plot(paths.DIMENSIONS, ms, color=INK, lw=1.3, zorder=1)
    for d in paths.DIMENSIONS:
        c = style.DIM_COLOURS[d]
        ax.plot(d, means[d], "o", ms=MARKER, color=c, mfc=c, mec=c, mew=1.4, zorder=3)
    ax.text(0.04, 0.985, label, transform=ax.transAxes, fontsize=9.5, va="top", color=INK, fontweight="bold")
    ax.set_xticks(paths.DIMENSIONS); ax.set_xticklabels([f"{d}D" for d in paths.DIMENSIONS]); ax.set_xlim(1.55, 5.45)
    for sp in ax.spines.values():
        sp.set_linewidth(1.8)
    ax.tick_params(width=1.6, length=4.5, labelsize=10.0)
    for lab, d in zip(ax.get_xticklabels(), paths.DIMENSIONS):
        lab.set_fontweight("bold"); lab.set_color(style.DIM_COLOURS[d])
    ax.set_ylabel("Relative speed (body lengths / s)", fontweight="bold")
    top = max(ms) * 1.22
    ax.set_ylim(0, top)
    yt = np.arange(0, top + 1e-9, 0.5); ax.set_yticks(yt); ax.set_yticklabels(["%.1f" % t for t in yt])
    for lab in ax.get_yticklabels():
        lab.set_fontweight("bold")
    # 'You are here': the arrow rises to the 3D marker from the label set below it
    inch = fig.dpi_scale_trans
    mi = inch.inverted().transform(ax.transData.transform((3, means[3])))
    r_in = (MARKER / 2 + 0.7) / 72
    k = YAH_FS / 8.0                # arrow length, width, head and label offset scale with the label (drawn at 8 pt first)
    tip = (mi[0], mi[1] - r_in - 0.045); base = (mi[0], tip[1] - 0.21 * k)
    ax.annotate("", xy=tip, xytext=base, xycoords=inch, textcoords=inch, annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.3 * k, mutation_scale=8 * k, shrinkA=0, shrinkB=0))
    ax.text(mi[0] - YAH_X * k, base[1] - 0.03 * k, "You are here", transform=inch, ha="left", va="top", fontsize=YAH_FS,
            color=ARROW, fontweight="bold", clip_on=False)
    ax2 = fig.add_axes([col_w / FIG_W, PAD / H, img_w / FIG_W, img_h / H]); ax2.axis("off")
    ax2.imshow(im, interpolation="none", aspect="equal"); ax2.set_xlim(0, iw); ax2.set_ylim(ih, 0)
    fig.savefig(str(a.out) + ".pdf", facecolor="white")
    fig.savefig(str(a.out) + ".png", dpi=300, facecolor="white")
    plt.close(fig)
    vals = dict(figure="Fig. 1", relative_speed_mean_of_five_main_runs={str(d): v for d, v in means.items()},
                per_run={measures.run_id(d, s): measures.champion(d, s)["body_lengths_per_s"]
                         for d in paths.DIMENSIONS for s in paths.MAIN_SEEDS},
                ylim=[0.0, float(top)], p=p, p_source=p_source, p_computed=p_computed, p_label=label,
                baked="creature picture: data/figures/fig1_speed_and_creatures/creatures.png")
    Path(str(a.out) + "_values.json").write_text(json.dumps(vals, indent=1))
    for ext in (".pdf", ".png", "_values.json"):
        print("wrote", str(a.out) + ext)
    print(vals["relative_speed_mean_of_five_main_runs"], label,
          "(computed by analysis/table_tests_pooled.py)" if p_computed else f"(p from {p_source})")


if __name__ == "__main__":
    main()
