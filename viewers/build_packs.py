"""Build the data packs of the interactive viewers from the champions' dense CPU replays.

Part of the public viewers (the static site in this folder). Reads the dense replays of the 32
champions of the paper (20 main runs and 12 rolling-penalised runs), one file per champion, and writes
for each a pack, `<id>.json` plus `<id>.bin`, together with `manifest_all32.json` and the small
pictures `assets/img/thumb_<id>.png` used by the site's tabs. CPU only; no simulation is run.

Usage (from the repository root):

    python viewers/build_packs.py                      # all 32 packs, into viewers/lihd/
    python viewers/build_packs.py --only 3d_s42        # one body (repeatable)
    python viewers/build_packs.py --out /some/folder   # write somewhere else (a folder like viewers/lihd)
    python viewers/build_packs.py --no-thumbs

Inputs
    --dense-dir   folder of dense replays, `<campaign>/<d>D_seed<seed>__replay_<A|B>.npz`
                  (default: ../large_data/dense_replays next to this folder; large files, tracked with Git LFS,
                  fetch them with `git lfs pull --include "large_data/dense_replays/**"`).
                  Each file holds X [frames, nodes, D] (positions), w (node masses), simp (the
                  elements, as vertex lists), springs (muscles), dt, and meta (JSON text). Replay set A is
                  used for the main 3D-5D champions, set B for the main 2D champions and for all
                  rolling-penalised champions, which is what the shipped packs were built from.
    --table       champions_table.csv (the paper's champion table), default: next to this script.

Pack format (little-endian; every array starts on a 4-byte boundary)
    pos      int16  [F, N, D]  node positions at 30 frames/s (every 6th dense frame; larger bodies
                               are thinned in time to stay under 2.5 MB). value * pos_scale = metres.
                               Every axis except the last (up) is relative to that frame's centre
                               of mass (the `com` list in the json); the up axis is absolute.
    cells    uint16 [C, D+1]   the top-dimensional elements (simplices)
    tris     uint16 [M, 3]     boundary triangles: all 3-subsets of the (D-1)-faces that belong to
                               exactly one element (the rule of the paper's figures)
    tri_cell uint16 [M]        the element each boundary triangle was taken from (for cell colours)
    edges    uint16 [S, 2]     muscles
    boundary uint8  [N]        1 if the node lies on the boundary surface

`source` in each json is the champion's id, `<campaign>/<d>D_seed<seed>`, and `source_md5` the MD5 of
the dense replay file that was read.
"""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from analysis.common import paths  # noqa: E402
DEFAULT_DENSE = os.path.join(HERE, "..", "large_data", "dense_replays")
DEFAULT_TABLE = os.path.join(HERE, "champions_table.csv")
DEFAULT_OUT = os.path.join(HERE, "lihd")

# The bodies that have a tab on the page keep these ids: (campaign, dimension, seed) -> id.
TAB_BODIES = {
    ("main", 3, 42): "3d_s42", ("main", 4, 123): "4d_walker_s123", ("main", 4, 7): "4d_ralker_s7",
    ("main", 4, 2026): "4d_ralker_s2026", ("main", 5, 42): "5d_ralker_s42",
    ("main", 5, 123): "5d_ralker_s123", ("rolling_penalised", 5, 7): "5d_walker_pen_s7"}
TAB_IDS = set(TAB_BODIES.values())

MAX_BIN = 2.5e6     # bodies without a tab above this size are thinned in time (never in geometry)
THUMB_AXES = {3: [0, 1, 2], 4: [0, 2, 3], 5: [0, 3, 4]}   # as the default views in site.config.js
DIM_COLOUR = {2: "#440154", 3: "#31688e", 4: "#1f9e89", 5: "#5cb83f"}
AXIS_LETTERS = "xyzwv"
STRIDE = 6          # 180 frames/s -> 30 frames/s
QMAX = 32000        # quantisation range, with headroom below 32767


def read_table(path):
    """The 32 champion rows of the paper's table."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            turns = float(r["turns"]) if r["turns"] != "" else float("nan")
            rows.append(dict(
                dim=int(r["dimension"]), seed=int(r["seed"]), campaign=r["campaign"],
                cells=int(r["cells"]), muscles=int(r["muscles"]),
                distance_m=float(r["distance_m"]), speed_ms=float(r["speed_m_per_s"]),
                length_m=float(r["length_m"]), rel_speed=float(r["relative_speed_L_per_s"]),
                fr=float(r["froude_L"]), turns=turns, replay_m=float(r["cpu_replay_m"])))
    assert len(rows) == 32, len(rows)
    return rows


def body_id(r):
    k = (r["campaign"], r["dim"], r["seed"])
    if k in TAB_BODIES:
        return TAB_BODIES[k]
    return "%dd_%ss%d" % (r["dim"], "pen_" if r["campaign"] == "rolling_penalised" else "", r["seed"])


def champion_id(r):
    return "%s/%dD_seed%d" % (r["campaign"], r["dim"], r["seed"])


def replay_path(dense_dir, r):
    """Replay set A for main 3D-5D, set B for main 2D and the rolling-penalised champions."""
    a_set = r["campaign"] == "main" and r["dim"] >= 3
    return os.path.join(dense_dir, r["campaign"],
                        "%dD_seed%d__replay_%s.npz" % (r["dim"], r["seed"], "A" if a_set else "B"))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def boundary_tris(simp):
    """Boundary triangles of a simplicial complex and, for each, one owning element.
    A (D-1)-face is on the boundary if exactly one element has it; the triangles drawn are all
    3-subsets of boundary faces."""
    face_count, owner = Counter(), {}
    for ci, s in enumerate(simp):
        s = sorted(int(v) for v in s)
        for i in range(len(s)):
            f = tuple(s[:i] + s[i + 1:])
            face_count[f] += 1
            owner[f] = ci
    tri_owner = {}
    for f, c in face_count.items():
        if c == 1:
            for t in itertools.combinations(f, 3):
                tri_owner.setdefault(t, owner[f])
    tris = sorted(tri_owner)
    return np.array(tris, np.int64).reshape(-1, 3), np.array([tri_owner[t] for t in tris], np.int64)


def build_at(row, pid, src, out, stride, thumbs=True, write=True):
    z = np.load(src, allow_pickle=False)
    X = z["X"].astype(np.float64)                       # [T, N, D]
    w = z["w"].astype(np.float64)
    simp = z["simp"].astype(np.int64)
    springs = z["springs"].astype(np.int64)
    dt = float(z["dt"])
    meta = json.loads(str(z["meta"]))
    D = row["dim"]
    assert len(springs) == row["muscles"], (pid, "muscles", len(springs), row["muscles"])
    if D == 2:
        assert len(simp) == row["cells"], (pid, "2D cells", len(simp), row["cells"])
    T, N, Dx = X.shape
    assert Dx == D, (pid, Dx, D)
    assert N < 65535 and len(simp) < 65535

    fps = 180 / stride if abs(dt - 1 / 180) < 1e-9 else round(1 / (dt * stride), 4)
    Xs = X[::stride]                                    # [F, N, D]
    F = Xs.shape[0]
    com = (Xs * w[None, :, None]).sum(1) / w.sum()      # [F, D]
    rel = Xs.copy()
    rel[:, :, :D - 1] -= com[:, None, :D - 1]           # the up axis stays absolute
    scale = float(np.abs(rel).max()) / QMAX
    q = np.round(rel / scale).astype(np.int16)
    err = float(np.abs(q.astype(np.float64) * scale - rel).max())

    if D == 2:
        # the drawn surface is the elements themselves; boundary nodes lie on edges owned by one element
        tris, tri_cell = simp.copy(), np.arange(len(simp), dtype=np.int64)
        edge_count = Counter()
        for s_ in simp:
            s_ = sorted(int(v) for v in s_)
            for e in itertools.combinations(s_, 2):
                edge_count[e] += 1
        bflag = np.zeros(N, np.uint8)
        for e, c in edge_count.items():
            if c == 1:
                bflag[list(e)] = 1
    else:
        tris, tri_cell = boundary_tris(simp)
        bflag = np.zeros(N, np.uint8)
        bflag[np.unique(tris)] = 1

    # summary numbers for the viewer (framing, colour ranges, floor)
    full_rel = Xs - com[:, None, :]
    radius = float(np.sqrt((full_rel ** 2).sum(2)).max())
    rng = [[float(rel[:, :, a].min()), float(rel[:, :, a].max())] for a in range(D)]
    floor_h = float(np.percentile(X[:, :, D - 1].min(1), 5))
    body_len = float(np.median(rel[:, :, 0].max(1) - rel[:, :, 0].min(1)))

    arrays = [("pos", q), ("cells", simp.astype(np.uint16)), ("tris", tris.astype(np.uint16)),
              ("tri_cell", tri_cell.astype(np.uint16)), ("edges", springs.astype(np.uint16)),
              ("boundary", bflag)]
    blob, layout = bytearray(), {}
    for name, a in arrays:
        while len(blob) % 4:
            blob.append(0)
        a = np.ascontiguousarray(a)
        layout[name] = {"offset": len(blob), "dtype": str(a.dtype), "shape": list(a.shape),
                        "bytes": int(a.nbytes)}
        blob += a.astype(a.dtype.newbyteorder("<")).tobytes()

    info = {
        "id": pid, "dim": D, "axes": list(AXIS_LETTERS[:D]), "up_axis": D - 1,
        "frames": F, "fps": fps, "dt": dt * stride, "dense_dt": dt, "dense_frames": T,
        "duration": (F - 1) * dt * stride,
        "nodes": N, "cells": int(len(simp)), "tris": int(len(tris)), "edges": int(len(springs)),
        "boundary_nodes": int(bflag.sum()),
        "pos_scale": scale, "pos_relative_axes": list(range(D - 1)),
        "quant_step_m": scale, "quant_max_err_m": err,
        "com": np.round(com, 5).tolist(),
        "radius": radius, "range": rng, "floor": floor_h, "body_length_x": body_len,
        "colour": DIM_COLOUR[D],
        "source": champion_id(row), "source_md5": md5(src),
        "table": {k: (None if row[k] != row[k] else row[k])
                  for k in ("cells", "muscles", "distance_m", "turns", "replay_m")},
        "table_cells_note": "table 'cells' are A_n cells; 'cells' above are the simplices (equal in 2D)",
        "replay_disp": meta.get("replay_disp"), "stored": meta.get("stored"),
        "bin": pid + ".bin", "bin_bytes": len(blob), "arrays": layout,
    }
    js = json.dumps(info, separators=(",", ":"))
    if write:
        os.makedirs(os.path.join(out, "data"), exist_ok=True)
        with open(os.path.join(out, "data", pid + ".bin"), "wb") as f:
            f.write(blob)
        with open(os.path.join(out, "data", pid + ".json"), "w") as f:
            f.write(js)
        if thumbs and D >= 3:
            thumb(out, pid, Xs, com, tris, D)
    return {"fps": fps, "stride": stride, "frames": F, "replay_disp": meta.get("replay_disp"),
            "id": pid, "D": D, "N": N, "C": len(simp), "M": len(tris), "S": len(springs),
            "bin": len(blob), "bin_gz": len(gzip.compress(bytes(blob), 6)),
            "json": len(js), "json_gz": len(gzip.compress(js.encode(), 6)),
            "step_mm": scale * 1000, "err_mm": err * 1000}


def build(row, pid, src, out, thumbs=True):
    """Bodies with a tab: 30 frames/s always. The others are thinned in time (15, then 10 frames/s)
    while the .bin is above MAX_BIN."""
    if pid in TAB_IDS:
        return build_at(row, pid, src, out, STRIDE, thumbs)
    for st in (6, 12, 18):
        r = build_at(row, pid, src, out, st, thumbs, write=False)
        if r["bin"] <= MAX_BIN or st == 18:
            break
    return build_at(row, pid, src, out, st, thumbs and pid in TAB_IDS)


def thumb(out, pid, Xs, com, tris, D, px=120):
    """Small side-on shaded picture with a transparent background, in the dimension's colour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb

    f = Xs.shape[0] // 2
    P = (Xs[f] - com[f])[:, THUMB_AXES[D]]              # (right, depth, up)
    az, el = np.radians(28), np.radians(14)             # same convention as the viewer camera
    r = np.array([np.cos(az), np.sin(az), 0.0])
    c = np.array([-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), -np.sin(el)])  # into the screen
    u = np.cross(r, c)
    u /= np.linalg.norm(u)
    sx, sy, sz = P @ r, P @ u, P @ c
    A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    n = np.cross(B - A, C - A)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.35, -0.55, 0.75])
    light /= np.linalg.norm(light)
    lam = np.abs(n @ light)
    base = np.array(to_rgb(DIM_COLOUR[D]))
    col = np.clip(base[None] * (0.5 + 0.6 * lam[:, None]) + 0.08 * lam[:, None] ** 8, 0, 1)
    order = np.argsort(-sz[tris].mean(1))               # far first
    polys = np.stack([sx[tris], sy[tris]], -1)[order]
    fig = plt.figure(figsize=(1, 1), dpi=px)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.add_collection(PolyCollection(polys, facecolors=col[order], edgecolors=col[order], linewidths=0.15))
    cx, cy = (sx.max() + sx.min()) / 2, (sy.max() + sy.min()) / 2
    h = max(sx.max() - sx.min(), sy.max() - sy.min()) * 0.54
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy - h, cy + h)
    ax.set_aspect("equal")
    path = os.path.join(out, "assets", "img", "thumb_%s.png" % pid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, transparent=True, dpi=px)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dense-dir", default=DEFAULT_DENSE)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    ap.add_argument("--out", default=DEFAULT_OUT, help="site folder that holds data/ and assets/img/")
    ap.add_argument("--only", action="append", help="body id (repeatable)")
    ap.add_argument("--no-thumbs", action="store_true")
    a = ap.parse_args()

    rows = read_table(a.table)
    by_id = {body_id(r): r for r in rows}
    ids = a.only or [body_id(r) for r in rows]
    for i in ids:
        if i not in by_id:
            sys.exit("unknown id %s; known: %s" % (i, ", ".join(by_id)))
    # stop with one message if a dense replay is missing or still a Git LFS pointer
    paths.require_large([replay_path(a.dense_dir, by_id[i]) for i in ids], "dense_replays")
    built = [build(by_id[i], i, replay_path(a.dense_dir, by_id[i]), a.out, thumbs=not a.no_thumbs) for i in ids]

    print("%-18s %2s %5s %6s %6s %5s %9s %9s %7s %7s %7s %7s %4s" % (
        "id", "D", "N", "C", "tris", "S", "bin", "bin.gz", "json", "json.gz", "step_mm", "err_mm", "fps"))
    for r in built:
        print("%-18s %2d %5d %6d %6d %5d %9d %9d %7d %7d %7.3f %7.3f %4g" % (
            r["id"], r["D"], r["N"], r["C"], r["M"], r["S"], r["bin"], r["bin_gz"],
            r["json"], r["json_gz"], r["step_mm"], r["err_mm"], r["fps"]))
    if not a.only:
        manifest = []
        for r in rows:
            pid = body_id(r)
            x = next(q for q in built if q["id"] == pid)
            turns = None if r["turns"] != r["turns"] else r["turns"]
            manifest.append({
                "id": pid, "dim": r["dim"], "seed": r["seed"], "campaign": "pen" if r["campaign"] == "rolling_penalised" else "main",
                "gait": "ralker" if (r["campaign"] == "main" and turns is not None and turns > 0.9) else "walker",
                "turns": turns, "distance_m": r["distance_m"], "speed_ms": r["speed_ms"],
                "length_m": r["length_m"], "rel_speed": r["rel_speed"], "cells": r["cells"],
                "muscles": r["muscles"], "replay_m": r["replay_m"],
                "replay_m_pack": x["replay_disp"], "simplices": x["C"],
                "pack": "lihd/data/%s.json" % pid, "bin_bytes": x["bin"],
                "bin_gz_bytes": x["bin_gz"], "fps": x["fps"]})
        with open(os.path.join(a.out, "data", "manifest_all32.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        print("wrote manifest_all32.json")
    print("total bin %.2f MB, gz %.2f MB" % (sum(r["bin"] for r in built) / 1e6,
                                             sum(r["bin_gz"] for r in built) / 1e6))


if __name__ == "__main__":
    main()
