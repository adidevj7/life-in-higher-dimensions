"""Build data/figures/champion_poses/ from the recorded replay frames of the 32 champions.

Serves Fig. 2, Fig. 3 (method illustration) and the Supplementary figures "Every champion",
"From four and five sides" and "Dropping dimensions". Each replay records 253 frames of 10 s; the figures
draw only one to five of them. This script keeps, for every champion, the drawn frames (node
positions, float32, exactly as recorded), the elements (stored under the name `cells`) and the triangles of the boundary
facets, plus the few whole-episode numbers the drawings need (direction of steady travel,
colour ranges of the hidden axes, pooled covariance of node positions).

Input: ``--frames-dir`` (default ``large_data/figure_replays``, large files tracked with Git LFS; see
large_data/README.md) holding
``<campaign>/<d>D_seed<seed>/gait_frames.json.gz`` and ``meta.json`` for campaign ``main``
(5 seeds) and ``rolling_penalised`` (3 seeds) in 2D-5D.
Output: ``data/figures/champion_poses/<campaign>/<d>D_seed<seed>.{npz,json}``.
Run: ``python analysis/build/champion_poses.py`` (about 3 minutes, CPU, no simulator).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.common import draw_body as DB  # noqa: E402
from analysis.common import paths  # noqa: E402

GALLERY_WINDOW = (4.0, 6.0)        # s: the drawn frame is the longest along travel in this window
SLICING = ("main", 5, 42, 155)     # the 5D frame of the method illustration of Fig. 3 (t = 6.14 s)
DROPPING = {("main", 4, 7), ("main", 5, 42)}
DROPPING_T0, DROPPING_STEP, DROPPING_N = 4.5, 5, 5   # five frames, five recorded frames (0.198 s) apart


def recorded_fitness(folder):
    m = json.loads((folder / "meta.json").read_text())
    for key in ("stored", "champion_fitness", "fitness"):
        if key in m:
            return float(m[key])
    return None


def recorded_sha256(folder):
    """SHA-256 of the replay file as recorded. The copy in large_data has its paths removed, so meta.json carries the original's."""
    m = json.loads((folder / "meta.json").read_text())
    return m.get("source_sha256") or hashlib.sha256((folder / "gait_frames.json.gz").read_bytes()).hexdigest()


def build_one(src, campaign, d, s, out):
    cells, Q, t, raw = DB.load_gait_frames(src / "gait_frames.json.gz")
    meta = dict(campaign=campaign, dim=d, seed=s, n_frames_recorded=int(len(t)),
                frame_interval_s=float(t[1] - t[0]), record_every=int(raw["meta"]["record_every"]),
                recorded_fitness=recorded_fitness(src),
                replay_distance=float(raw["distance"]),
                source_sha256=recorded_sha256(src))
    travel = DB.steady_travel(Q, t)
    meta["steady_travel"] = [float(v) for v in travel]
    frames = {}
    if d == 2:
        mirrored = bool(Q[-1, :, 0].mean() < Q[0, :, 0].mean())
        meta["mirrored_x"] = mirrored
        Qm = Q.copy()
        if mirrored:
            Qm[..., 0] *= -1
        frames["gallery"] = DB.pick_stride(Qm, t, GALLERY_WINDOW)
    else:
        Qh, _ = DB.heading_rotation(Q, travel, (0, 1))
        frames["gallery"] = DB.pick_stride(Qh, t, GALLERY_WINDOW)
        rel = Qh - Qh.mean(1, keepdims=True)
        M = rel.reshape(-1, d)
        meta["pooled_covariance_heading"] = (M.T @ M / len(M)).tolist()
        cr = {}
        if d == 4:
            r = Q[:, :, 1] - Q[:, :, 1].mean(1, keepdims=True)
            cr["4D_y_about_centre_p2_p98"] = [float(v) for v in np.percentile(r, [2, 98])]
            cr["4D_w_height_p98"] = float(np.percentile(Q[:, :, 3], 98))
        if d == 5:
            r = (Q[:, :, 0:2] - Q[:, :, 0:2].mean(1, keepdims=True)).reshape(-1, 2)
            cr["5D_xy_about_centre_p2_p98"] = [np.percentile(r, 2, axis=0).tolist(), np.percentile(r, 98, axis=0).tolist()]
            r = Qh[:, :, 3] - Qh[:, :, 3].mean(1, keepdims=True)
            cr["5D_w_about_centre_p2_p98"] = [float(v) for v in np.percentile(r, [2, 98])]
        meta["colour_range"] = cr
        if (campaign, d, s) in DROPPING:
            i0 = int(np.argmin(np.abs(t - DROPPING_T0)))
            frames["dropping"] = [i0 + j * DROPPING_STEP for j in range(DROPPING_N)]
        if (campaign, d, s) == SLICING[:3]:
            frames["slicing"] = SLICING[3]
    meta["frames"] = frames
    ks = sorted({k for v in frames.values() for k in (v if isinstance(v, list) else [v])})
    tris = cells if d == 2 else DB.boundary_triangles(cells)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), cells=cells.astype(np.int32), boundary_triangles=tris.astype(np.int32),
                        frame_index=np.array(ks, np.int32), time=t[ks].astype(np.float32),
                        nodes=Q[ks].astype(np.float32))
    assert np.array_equal(Q[ks].astype(np.float32).astype(np.float64), Q[ks]), "positions are not float32 values"
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames-dir", type=Path, default=paths.LARGE_DATA / "figure_replays")
    ap.add_argument("--out", type=Path, default=paths.FIGURE_DATA / "champion_poses")
    a = ap.parse_args()
    paths.require_large(a.frames_dir, "figure_replays")     # stops if missing or not fetched
    for campaign, seeds in (("main", paths.MAIN_SEEDS), ("rolling_penalised", paths.ROLLING_PENALISED_SEEDS)):
        for d in paths.DIMENSIONS:
            for s in seeds:
                m = build_one(a.frames_dir / campaign / f"{d}D_seed{s}", campaign, d, s, a.out / campaign / f"{d}D_seed{s}")
                stem = a.out / campaign / f"{d}D_seed{s}"
                print(campaign, d, s, m["frames"], "wrote", f"{stem}.npz", "and", f"{stem}.json", flush=True)


if __name__ == "__main__":
    main()
