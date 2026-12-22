"""Redraw a stored recording of a drawing: every path and text of a figure, in page points and drawing order.

Used by the two Methods figures whose drawings are stored:
panels a and b of "A body in any number of dimensions" (analysis/methods_fig_dimensions.py) and the
whole of "How an organism learns and evolves (3D)" (analysis/methods_fig_learning_and_evolution.py).

A recording is a pair ``<stem>.json`` + ``<stem>.npz`` (no pickles). The npz holds one entry per
drawing operation: ``kind`` (0 path, 1 text), ``n`` (number of vertices), ``style`` (index into the
json's ``styles``), ``text`` (index into the json's ``texts``), ``raster`` (drawn rasterised),
``face`` and ``edge`` (RGBA; a NaN face means no fill), and the concatenated path ``verts`` and
``codes``. The json holds the page size, the Matplotlib settings in use, the line styles and the
texts.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.path import Path as MPath
from matplotlib.transforms import Bbox, TransformedBbox


def load(stem):
    """Read a recording: the json header as a dict and the npz arrays (plus ``start``, the first vertex of each operation)."""
    head = json.loads(Path(f"{stem}.json").read_text())
    with np.load(f"{stem}.npz", allow_pickle=False) as npz:
        z = {k: npz[k] for k in npz.files}           # read every array once
    z["start"] = np.concatenate([[0], np.cumsum(z["n"])])
    return head, z


def replay(fig, head, z):
    """Redraw a recording on ``fig``: every path and text in page points, in the recorded order.

    Consecutive paths of one style are drawn as one collection (same order, much faster)."""
    W, H = head["width_pt"], head["height_pt"]
    matplotlib.rcParams.update(head["rc"])
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    V, C, starts = z["verts"].astype(float), z["codes"], z["start"]
    kind, sty, ras = z["kind"], z["style"], z["raster"]

    def finish(art, s, raster):
        if s["clip"] is not None:
            art.set_clip_box(TransformedBbox(Bbox.from_bounds(*s["clip"]), ax.transData))
        if raster:
            art.set_rasterized(True)

    with matplotlib.rc_context({"lines.scale_dashes": False}):
        k = 0
        while k < head["ops"]:
            s = head["styles"][sty[k]]
            if kind[k] == 1:
                t = head["texts"][z["text"][k]]
                fp = matplotlib.font_manager.FontProperties(family=t["family"], weight=t["weight"], style=t["style"],
                                                             size=t["size"], stretch=t["stretch"], variant=t["variant"])
                art = ax.text(t["x"], t["y"], t["s"], fontproperties=fp, color=tuple(z["edge"][k]), rotation=t["angle"],
                              rotation_mode="anchor", ha="left", va="baseline", zorder=k, alpha=s["alpha"],
                              parse_math=t["math"])
                finish(art, s, ras[k]); k += 1
                continue
            j = k
            while j < head["ops"] and kind[j] == 0 and sty[j] == sty[k] and ras[j] == ras[k]:
                j += 1
            paths_, faces, edges = [], [], []
            for i in range(k, j):
                codes = C[starts[i]:starts[i + 1]]
                paths_.append(MPath(V[starts[i]:starts[i + 1]], codes if codes.any() else None))
                f = z["face"][i]; faces.append("none" if np.isnan(f[0]) else tuple(f))
                edges.append(tuple(z["edge"][i]) if s["lw"] > 0 else "none")
            art = PathCollection(paths_, facecolors=faces, edgecolors=edges, linewidths=[s["lw"]], capstyle=s["cap"],
                                 joinstyle=s["join"], alpha=s["alpha"], zorder=k, transform=ax.transData,
                                 linestyles=[(s["dash"][0], s["dash"][1])] if s["dash"] is not None else ["solid"])
            if s["hatch"]:
                art.set_hatch(s["hatch"]); art._hatch_color = tuple(s["hatch_rgba"]); art._hatch_linewidth = s["hatch_lw"]
            ax.add_collection(art, autolim=False)
            finish(art, s, ras[k]); k = j
    return ax
