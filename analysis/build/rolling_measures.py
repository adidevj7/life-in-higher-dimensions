"""Build the rolling and ralking measures of every champion from its dense CPU replays.

Methods, Ralking; Supplementary S13; Supplementary Fig. "Rolling and ralking"; "Turns" column of
the Supplementary Table of champions. The measures are defined in analysis/common/rolling.py.

Inputs:  large_data/dense_replays/<campaign>/<d>D_seed<seed>__replay_<A|B|C>.npz (large files, Git LFS, about
         450 MB; replay sets A, B and C are independent CPU replays of the same champion; C exists only for
         the three 5D rolling-penalised champions).
Outputs: data/measures/rolling/<campaign>/<d>D_seed<seed>__replay_<A|B|C>.json, one per replay, and
         data/figures/supp_fig_rolling_ralking/ralker_4D_seed7.npz (time series drawn in panel b).
Run:     python analysis/build/rolling_measures.py [--only 4D_seed7 5D_seed42] [--campaign main]
Run time: about 30 s per 3D replay to several minutes per 5D replay on one CPU core; all 45
         replays take about an hour.
Needs the simulator: no.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.common import paths  # noqa: E402
from analysis.common import rolling  # noqa: E402

DENSE = paths.LARGE_DATA / "dense_replays"
OUT = paths.DATA / "measures" / "rolling"
FIGDATA = paths.FIGURE_DATA / "supp_fig_rolling_ralking"
PANEL_B = ("main", "4D_seed7", "A")      # the 4D ralker drawn over two turns


def measure(path):
    z = rolling.load_dense(path)
    meta = z["meta"]
    X, w, dt = z["X"], z["w"], z["dt"]
    d = X.shape[2]
    rigid = rolling.rigid_rotation(X, w, dt, distance=meta["replay_disp"])
    rigid.pop("cumulative_travel_gravity")
    split, series = rolling.contact_split(X, w, dt)
    out = {
        "campaign": meta["campaign"], "dimension": d, "seed": meta["seed"], "replay_set": meta["replay_set"],
        "frames": int(X.shape[0]), "frame_dt_s": dt, "nodes": int(X.shape[1]),
        "replay_distance_m": meta["replay_disp"], "stored_fitness_m": meta["stored"],
        "travel_gravity_plane": f"0{d - 1}",
        "rigid_rotation": rigid,
        "winding_every_step": meta["dense_net"],
        "contact_split": split,
        "circulation": rolling.circulation(X, w, dt),
    }
    return out, series


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", help="run ids such as 4D_seed7 (default: all)")
    ap.add_argument("--campaign", choices=("main", "rolling_penalised"))
    ap.add_argument("--set", choices=("A", "B", "C"))
    a = ap.parse_args()
    files = []
    for p in sorted(DENSE.glob("*/*.npz")):
        campaign = p.parent.name
        run_id, rset = p.stem.split("__replay_")
        if (a.only and run_id not in a.only) or (a.campaign and campaign != a.campaign) or (a.set and rset != a.set):
            continue
        files.append((p, campaign, run_id, rset))
    paths.require_large([f[0] for f in files] or [DENSE], "dense_replays")   # stops if missing or not fetched
    for p, campaign, run_id, rset in files:
        t0 = time.time()
        res, series = measure(p)
        (OUT / campaign).mkdir(parents=True, exist_ok=True)
        (OUT / campaign / f"{p.stem}.json").write_text(json.dumps(res, indent=1))
        if (campaign, run_id, rset) == PANEL_B:
            FIGDATA.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(FIGDATA / "ralker_4D_seed7.npz", dt=series["dt"],
                                **{k: np.asarray(series[k], np.float64) for k in
                                   ("roll_angle", "roll_travel_gravity", "shape_change", "forward_speed")},
                                feet_down=series["feet_down"])
        print("wrote", str(OUT / campaign / f"{p.stem}.json")
              + ("" if (campaign, run_id, rset) != PANEL_B else f" and {FIGDATA / 'ralker_4D_seed7.npz'}"))
        up = f"0{res['dimension'] - 1}"
        print(f"{campaign}/{p.stem}: turns {res['rigid_rotation']['turns'][up]:+.2f}, "
              f"rolling share {res['contact_split']['split_share']['roll']:.2f}, "
              f"mass > 1 turn {res['circulation']['share_mass_gt1_turn']:.2f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
