"""In-text numbers on rolling and ralking (Methods, Ralking; Supplementary S13; "Turns" column of the
Supplementary Table of champions).

Every number is computed from the per-champion measures in data/measures/rolling/ (written by
analysis/build/rolling_measures.py from the dense CPU replays). Which replay is used:
  main runs, 3D-5D: replay set A (the replays the paper's rolling measures were made from);
  main runs, 2D, and rolling-penalised runs: replay set B, except the "Turns" of the 5D
  rolling-penalised champions, which the paper took from a third replay (set C) when it is present.
Set B of the 3D-5D main champions, a second independent replay, is reported beside set A as a check.

Output: outputs/text_numbers_rolling.json and outputs/table_turns.csv (the "Turns" column);
        a short printed summary with the sentence each number belongs to.
Run:    python analysis/text_numbers_rolling.py      (a second; no simulator needed)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import paths  # noqa: E402
from analysis.common.rolling import ROLL_THRESHOLD  # noqa: E402

MEASURES = paths.DATA / "measures" / "rolling"


def load(campaign, d, seed, rset):
    p = MEASURES / campaign / f"{d}D_seed{seed}__replay_{rset}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main_replay(d, seed):
    """The replay a main-run champion's measures are taken from."""
    return load("main", d, seed, "B" if d == 2 else "A")


def tg_turns(m):
    return m["rigid_rotation"]["turns"][m["travel_gravity_plane"]]


def is_ralker(m):
    """More than one full turn, and more than half of the forward speed from change of shape."""
    return abs(tg_turns(m)) > 1.0 and m["contact_split"]["split_share"]["deformation"] > 0.5


def rng(xs):
    return [float(min(xs)), float(max(xs))]


def main():
    V = {"roll_threshold_turns": ROLL_THRESHOLD}
    champs = {(d, s): main_replay(d, s) for d in paths.DIMENSIONS for s in paths.MAIN_SEEDS}
    missing = [k for k, m in champs.items() if m is None]
    if missing:
        raise SystemExit(f"missing measures for {missing}: run analysis/build/rolling_measures.py")
    # Rollers: more than 0.9 turns in the plane of travel and gravity (rigid-rotation fit).
    V["rollers_per_dimension"] = {f"{d}D": sum(abs(tg_turns(champs[d, s])) > ROLL_THRESHOLD for s in paths.MAIN_SEEDS)
                                  for d in paths.DIMENSIONS}
    rollers = [k for k, m in champs.items() if abs(tg_turns(m)) > ROLL_THRESHOLD]
    others = [k for k in champs if k not in rollers]
    ralkers = [k for k, m in champs.items() if is_ralker(m)]
    V["rollers"] = [f"{d}D_seed{s}" for d, s in rollers]
    V["ralkers"] = [f"{d}D_seed{s}" for d, s in ralkers]
    V["n_ralkers"] = len(ralkers)
    # "they turn over 8 to 13 times in 10 s"
    V["roller_turns_abs_range"] = rng([abs(tg_turns(champs[k])) for k in rollers])
    # "less than half a turn in any plane at right angles to it": planes that share no axis with the
    # plane of travel and gravity; planes that share one axis with it are reported beside them
    def other_planes(k, share_axis):
        d = k[0]
        return [abs(v) for p, v in champs[k]["rigid_rotation"]["turns"].items()
                if p != champs[k]["travel_gravity_plane"] and (("0" in p or str(d - 1) in p) == share_axis)]
    V["roller_max_abs_turns_planes_at_right_angles"] = max(max(other_planes(k, False) or [0.0]) for k in rollers)
    V["roller_max_abs_turns_planes_sharing_one_axis"] = max(max(other_planes(k, True)) for k in rollers)
    V["roller_principal_plane_vs_travel_gravity_deg_range"] = rng(
        [champs[k]["rigid_rotation"]["principal_plane_vs_travel_gravity_deg"][1] for k in rollers])
    # "about nine tenths of the body's mass goes round its centre more than once ... at most an eighth does"
    V["ralker_share_mass_gt1_turn_range"] = rng([champs[k]["circulation"]["share_mass_gt1_turn"] for k in ralkers])
    V["others_share_mass_gt1_turn_max"] = max(champs[k]["circulation"]["share_mass_gt1_turn"] for k in others)
    V["others_share_mass_gt1_turn_max_champion"] = "%dD_seed%d" % max(
        others, key=lambda k: champs[k]["circulation"]["share_mass_gt1_turn"])
    # "two fifths of their distance comes from rolling and three fifths from change of shape"
    sh = {f"{d}D_seed{s}": champs[d, s]["contact_split"]["split_share"] for d, s in rollers}
    V["roller_split_rolling_range"] = rng([x["roll"] for x in sh.values()])
    V["roller_split_shape_change_range"] = rng([x["deformation"] for x in sh.values()])
    V["roller_split_rolling_mean"] = float(np.mean([x["roll"] for x in sh.values()]))
    V["roller_split_shape_change_mean"] = float(np.mean([x["deformation"] for x in sh.values()]))
    # "a rougher estimate, rolling without slip on a point below the centre of mass, credits rolling with about half"
    V["roller_wheel_share_range"] = rng([champs[k]["rigid_rotation"]["wheel"]["share_com_height"] for k in rollers])
    # "Ralkers are almost never in the air (under 4 % of the time)"
    V["roller_airborne_frac_range"] = rng([champs[k]["contact_split"]["split_of_distance"]["flight_frac_time"] for k in rollers])
    pen = {(d, s): load("rolling_penalised", d, s, "B") for d in paths.DIMENSIONS for s in paths.ROLLING_PENALISED_SEEDS}
    V["airborne_frac_range_others"] = {
        "main_2D_3D": rng([champs[d, s]["contact_split"]["split_of_distance"]["flight_frac_time"]
                           for d in (2, 3) for s in paths.MAIN_SEEDS]),
        "main_4D_walkers": rng([champs[k]["contact_split"]["split_of_distance"]["flight_frac_time"] for k in others if k[0] == 4]),
        "rolling_penalised": rng([m["contact_split"]["split_of_distance"]["flight_frac_time"] for m in pen.values()])}
    # "in 4D their feet slip as much as the walkers' do"
    V["stance_slip_over_speed_4D"] = {
        "ralkers": rng([champs[k]["contact_split"]["stance_slip_over_com_speed"] for k in rollers if k[0] == 4]),
        "walkers": rng([champs[k]["contact_split"]["stance_slip_over_com_speed"] for k in others if k[0] == 4])}
    # "four-dimensional ralkers travel about a sixth farther than four-dimensional walkers"
    d4r = [champs[k]["contact_split"]["distance"] for k in rollers if k[0] == 4]
    d4w = [champs[k]["contact_split"]["distance"] for k in others if k[0] == 4]
    V["distance_4D_ralkers_mean"], V["distance_4D_walkers_mean"] = float(np.mean(d4r)), float(np.mean(d4w))
    V["gain_4D_ralkers_over_walkers"] = V["distance_4D_ralkers_mean"] / V["distance_4D_walkers_mean"] - 1
    # "five-dimensional champions lose about a quarter of their distance when turning is penalised"
    d5 = [champs[5, s]["contact_split"]["distance"] for s in paths.MAIN_SEEDS]
    d5p = [pen[5, s]["contact_split"]["distance"] for s in paths.ROLLING_PENALISED_SEEDS]
    V["distance_5D_main_mean"], V["distance_5D_rolling_penalised_mean"] = float(np.mean(d5)), float(np.mean(d5p))
    V["loss_5D_when_penalised"] = 1 - V["distance_5D_rolling_penalised_mean"] / V["distance_5D_main_mean"]
    # "A cruder measure ... counts 3D seed 123 as turning once"
    m = champs[3, 123]
    V["winding_3D_seed123"] = {"every_step": m["winding_every_step"][m["travel_gravity_plane"]],
                               "every_frame": m["rigid_rotation"]["winding_turns"][m["travel_gravity_plane"]],
                               "rigid": tg_turns(m)}
    # Replay-to-replay check: set B against set A for the 3D-5D main champions.
    diffs = []
    for d in (3, 4, 5):
        for s in paths.MAIN_SEEDS:
            b = load("main", d, s, "B")
            if b is not None:
                diffs.append(abs(tg_turns(b) - tg_turns(champs[d, s])))
    V["second_replay_max_abs_turn_difference"] = max(diffs) if diffs else None
    V["second_replay_n"] = len(diffs)
    # The "Turns" column: rigid-fit turns in the plane of travel and gravity (2D main champions not shown in the paper).
    rows = []
    for d in paths.DIMENSIONS:
        for s in paths.MAIN_SEEDS:
            m = champs[d, s]
            rows.append(("main", d, s, m["replay_set"], round(abs(tg_turns(m)), 2), round(m["replay_distance_m"], 1)))
    for d in paths.DIMENSIONS:
        for s in paths.ROLLING_PENALISED_SEEDS:
            # the paper's turns of the 5D rolling-penalised champions come from a third replay (set C) when present
            m = load("rolling_penalised", d, s, "C") or pen[d, s]
            rows.append(("rolling_penalised", d, s, m["replay_set"], round(abs(tg_turns(m)), 2), round(m["replay_distance_m"], 1)))
    with open(paths.output_path("table_turns.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["campaign", "dimension", "seed", "replay_set", "turns_abs", "replay_distance_m"])
        w.writerows(rows)
    paths.output_path("text_numbers_rolling.json").write_text(json.dumps(V, indent=1))
    for name in ("table_turns.csv", "text_numbers_rolling.json"):
        print("wrote", paths.output_path(name))
    for k, v in V.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
