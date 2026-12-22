"""Build the per-organism tables data/measures/organisms/<campaign>/<d>D_seed<seed>.csv.gz.

Serves Fig. 4, Supplementary Figs. "Length, speed and Froude number", "Mobile newborns and
lineages", "Mobility against degrees of freedom", Supplementary Tables "Every run's champion" and
"Tests between dimensions", and the in-text numbers on mobile newborns and lineages.

Inputs, made from the full run folders and given on the command line:
  --cache-main     folder of per-run tables of the main runs, one pickle per run
  --cache-penalised  the same for the rolling-penalised runs
  --muscle-counts  JSON of the muscle and node counts of the stored body plan of every main-run organism
                   ("<d>_<seed>_<uid>" keys)
  --newborn-curves pickle of the learning curves of every main-run newborn
Also read: data/runs/rolling_penalised/<d>D_seed<seed>/lineage.jsonl, to correct the generation of
birth (see data/measures/README.md).
Outputs: the CSV tables, and the full newborn learning curves as one .npz (float32) in
large_data/figure_inputs/newborn_curves/ (a large file, tracked with Git LFS; see large_data/README.md).

Run time: about a minute on one CPU. Does not need the simulator.
"""
import argparse
import csv
import gzip
import io
import json
import math
import pickle
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DIMS = (2, 3, 4, 5)
MAIN_SEEDS = (42, 7, 123, 2026, 2718)
PEN_SEEDS = (42, 7, 123)
N_ITER = 400
MOBILE = 0.16
MUTATION_NAMES = {None: "", "limb": "limb", "strong_add": "add", "strong_remove": "remove",
                  "strong_remodel": "remodel", "graft_prune": "graft_and_prune", "amputate": "amputate"}


def finite(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def cell(v):
    """CSV text of a value: empty if missing, repr for floats so that no digit is lost."""
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


def first_mobile_iteration(row, rec):
    """First learning iteration at which a newborn counts as mobile (see README.md)."""
    fr = finite(row.get("Fr_L"))
    mobile = fr is not None and fr >= MOBILE
    if not rec["curve"]:
        return None
    c = np.array(rec["curve"], float)
    assert len(c) == N_ITER
    bi = rec["best_iter"] if rec["best_iter"] is not None else int(np.nanargmax(c))
    c = c - (c[bi] - rec["fitness"])            # constant offset so that the curve ends at the recorded fitness
    running_best = np.fmax.accumulate(np.nan_to_num(c, nan=-1e9))
    if not mobile:
        return -1
    hit = running_best >= rec["fitness"] * math.sqrt(MOBILE / fr) - 1e-9
    assert hit[-1]
    return int(np.argmax(hit))


def write_table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([cell(r.get(h)) for h in header])
    with gzip.GzipFile(path, "wb", mtime=0) as f:     # mtime 0: identical bytes on every rebuild
        f.write(buf.getvalue().encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-main", required=True)
    ap.add_argument("--cache-penalised", required=True)
    ap.add_argument("--muscle-counts", required=True)
    ap.add_argument("--newborn-curves", required=True)
    ap.add_argument("--out", default=str(REPO / "data/measures/organisms"))
    a = ap.parse_args()
    out = Path(a.out)

    counts = json.loads(Path(a.muscle_counts).read_text())
    curves = {(d, s): o for d, s, o in pickle.load(open(a.newborn_curves, "rb"))}
    report = {"node_count_mismatch": 0, "newborns_without_curve": 0}

    header = ["uid", "parent", "lineage", "generation_born", "kind", "mutation", "age", "cells", "nodes", "plan_nodes", "muscles",
              "fitness", "speed", "length", "height", "froude", "froude_h", "first_mobile_iteration"]
    cv_uid, cv_dim, cv_seed, cv_curve, cv_best, cv_fit = [], [], [], [], [], []
    for d in DIMS:
        for s in MAIN_SEEDS:
            run = pickle.load(open(f"{a.cache_main}/{d}D_s{s}.pkl", "rb"))
            rows = []
            for uid in run["rows"]:             # the order of the frozen tables, so that jittered points land where they did
                r = run["rows"][uid]
                c = counts[f"{d}_{s}_{uid}"]
                report["node_count_mismatch"] += int(c["nodes"] != r["body_nodes"])
                newborn = r["parent_id"] is None
                assert newborn == (r["warm"] == 0) == (r["op"] is None)
                row = dict(uid=uid, parent=r["parent_id"], lineage=r["founder_id"], generation_born=r["gen_born"],
                           kind="newborn" if newborn else "child", mutation=MUTATION_NAMES[r["op"]], age=r["age"],
                           cells=r["n_cells"], nodes=r["body_nodes"], plan_nodes=c["nodes"], muscles=c["springs"], fitness=r["fitness"],
                           speed=finite(r.get("steady_speed")), length=finite(r.get("L_dir")), height=finite(r.get("h_com")),
                           froude=finite(r.get("Fr_L")), froude_h=finite(r.get("Fr_h")))
                if newborn:
                    rec = curves[(d, s)][uid]
                    row["first_mobile_iteration"] = first_mobile_iteration(r, rec)
                    report["newborns_without_curve"] += int(not rec["curve"])
                    cv_uid.append(uid); cv_dim.append(d); cv_seed.append(s); cv_fit.append(rec["fitness"])
                    cv_best.append(-1 if rec["best_iter"] is None else rec["best_iter"])
                    cv_curve.append(np.array(rec["curve"], np.float32) if rec["curve"] else np.full(N_ITER, np.nan, np.float32))
                rows.append(row)
            assert sum(1 for r in rows if r["kind"] == "newborn") == len(curves[(d, s)])
            write_table(out / "main" / f"{d}D_seed{s}.csv.gz", header, rows)

    pen_header = ["uid", "parent", "lineage", "generation_born", "kind", "age", "fitness", "speed", "length", "height",
                  "froude", "froude_h", "net_turns", "generation_born_uncorrected"]
    report["penalised_generation_born_corrected"] = {}
    for d in DIMS:
        for s in PEN_SEEDS:
            run = pickle.load(open(f"{a.cache_penalised}/{d}D_s{s}.pkl", "rb"))
            born = {}
            lineage = REPO / "data/runs/rolling_penalised" / f"{d}D_seed{s}" / "lineage.jsonl"
            for line in open(lineage):
                if line.strip():
                    j = json.loads(line)
                    u = int(j["uid"])
                    born[u] = min(born.get(u, 10**9), j["gen_born"])
            assert born, lineage
            rows, n_fixed = [], 0
            for uid in run["rows"]:             # the order of the frozen tables, so that jittered points land where they did
                r = run["rows"][uid]
                g = born.get(uid, r["gen_born"])
                n_fixed += int(g != r["gen_born"])
                rows.append(dict(uid=uid, parent=r["parent_id"], lineage=r["founder_id"], generation_born=g,
                                 kind="newborn" if r["parent_id"] is None else "child", age=r["age"], fitness=r["fitness"],
                                 speed=finite(r.get("steady_speed")), length=finite(r.get("L_dir")), height=finite(r.get("h_com")),
                                 froude=finite(r.get("Fr_L")), froude_h=finite(r.get("Fr_h")),
                                 net_turns=finite(r.get("net_revolutions")), generation_born_uncorrected=r["gen_born"]))
            report["penalised_generation_born_corrected"][f"{d}D_seed{s}"] = n_fixed
            write_table(out / "rolling_penalised" / f"{d}D_seed{s}.csv.gz", pen_header, rows)

    cdir = REPO / "large_data" / "figure_inputs" / "newborn_curves"
    cdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cdir / "newborn_curves.npz", dimension=np.array(cv_dim, np.int8), seed=np.array(cv_seed, np.int16),
                        uid=np.array(cv_uid, np.int32), best_iteration=np.array(cv_best, np.int16),
                        fitness=np.array(cv_fit, np.float64), curve=np.stack(cv_curve))
    print(json.dumps(report, indent=1))
    print("wrote", out / "main", "and", out / "rolling_penalised", "(one table per run) and",
          cdir / "newborn_curves.npz")


if __name__ == "__main__":
    main()
