"""In-text numbers on the physics checks (Supplementary S2, S11 and S12).

S2   "Energy is conserved to about 1 % in both tests once the energy removed by the floor,
      friction, drag and damping is counted": the largest drift of the energy account over the
      block drops and flicks in 2D-5D.
     The same gap as drawn in the figure (top of the stack against the energy at the start, from the split runs)
     is reported as well.
S2   "in free fall the block's momentum follows gravity and drag to one part in a million": in the free fall of
      each block drop (until the floor first pushes on a node) the momentum P(t+1) - P(t) must equal
      dt (-drag P(t) - M g e_up), so the residual of every step is a net internal force; reported per step against
      dt M g, and as the error of the momentum at first contact against gravity and drag alone. Also, for drops and
      flicks, the largest sum of the internal forces against M g and against the sum of their magnitudes.
S11  "a node carrying only its own weight sinks 0.40 mm": the floor penalty law solved for a node
      that carries its own weight, g = k_g (delta + delta^2 / delta_0).
S11  "In passive drops this shortens 0 to 4 % of steps": share of steps in which the self-contact
      safeguard scales the position step, in the champion drops with muscles off.
S12  "Evolved champions dropped like the block ... keep the energy account to within 4 % of the
      energy at release, and almost all of the gain comes in steps that the self-contact safeguard
      shortens": final and largest drift of the account in the champion drops, and the energy
      gained in shortened steps against all other steps.

Inputs:  data/figures/supp_fig_physics_check/{drop,flick,champion}_{2..5}D.{npz,json} and
         {drop,flick}_split_{2..5}D.{npz,json} (momentum series)
         (compact copies of the passive runs made for the paper; validation/block_drop.py repeats
         the runs, see validation/README.md).
Output:  outputs/text_numbers_physics.json and a printed summary.
Run:     python analysis/text_numbers_physics.py      (a second; no simulator needed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.common import paths  # noqa: E402
from analysis.supp_fig_physics_check import components, load, stacked  # noqa: E402

G = 9.8
GROUND_K = 24000.0     # s^-2, floor stiffness per unit node mass
FLOOR = 0.014          # m, delta_0


def momentum_check():
    """Momentum in free fall (drops) and the sum of the internal forces (drops and flicks)."""
    out = {}
    for kind in ("drop", "flick"):
        for d in paths.DIMENSIONS:
            r = load(f"{kind}_split", d)
            m = r["meta"]
            M, dt, drag = m["total_mass_kg"], m["dt_s"], m["drag"]
            Fs, Fa = r["internal_force_sum_norm"], r["internal_force_abs_sum"]
            v = {"internal_force_sum_max_over_Mg": float(np.nanmax(Fs) / (M * G)),
                 "internal_force_sum_max_over_abs": float(np.nanmax(Fs / np.maximum(Fa, 1e-12)))}
            if kind == "drop":
                P, air = r["P"], r["airborne"]
                T = len(P) - 1
                n_air = int(np.argmin(air[:T] == 1))                   # first step with any floor force
                assert n_air > 10 and (air[:n_air] == 1).all()
                rr = r["momentum_residual_norm"][:n_air - 1] / (dt * M * G)
                up = np.zeros(d); up[d - 1] = 1.0
                Pp = P[0].copy()
                for _ in range(n_air):                                  # gravity and drag alone, the simulator's update
                    Pp = Pp + dt * (-drag * Pp - M * G * up)
                v.update(free_fall_s=n_air * dt, step_residual_max_over_dtMg=float(rr.max()),
                         step_residual_mean_over_dtMg=float(rr.mean()),
                         momentum_at_first_contact_rel_err=float(np.linalg.norm(P[n_air] - Pp) / np.linalg.norm(Pp)))
            out[f"{kind}_{d}D"] = v
    return out


def main():
    V = {"S2": {}, "S11": {}, "S12": {}}
    drifts = {}
    for kind in ("drop", "flick"):
        for d in paths.DIMENSIONS:
            c = components(load(kind, d))
            drift = c["account"] - c["account"][0]
            drifts[f"{kind}_{d}D"] = 100 * float(np.nanmax(np.abs(drift)))
    V["S2"]["drift_max_abs_pct_of_start_energy"] = drifts
    V["S2"]["largest"] = max(drifts.values())
    # the same check as the figure draws it (split runs; height from the lowest centre-of-mass height): the gap
    # between the top of the stack (total energy + energy removed) and the energy at the start
    V["S2"]["figure_gap_max_abs_pct_of_start_energy"] = {
        f"{kind}_{d}D": 100 * float(np.max(np.abs(stacked(load(f"{kind}_split", d))["account"] - 1.0)))
        for kind in ("drop", "flick") for d in paths.DIMENSIONS}
    V["S2"]["momentum"] = momentum_check()
    V["S2"]["momentum_largest_relative_error"] = max(
        max(v.get("momentum_at_first_contact_rel_err", 0.0), v["internal_force_sum_max_over_Mg"]) for v in V["S2"]["momentum"].values())
    # floor sink of a node carrying its own weight: delta + delta^2/delta_0 = g / k_g
    q = G / GROUND_K
    delta = (-1 + np.sqrt(1 + 4 * q / FLOOR)) / (2 / FLOOR)
    V["S11"]["sink_own_weight_mm"] = 1000 * float(delta)
    shortened, champ = {}, {}
    for d in paths.DIMENSIONS:
        run = load("champion", d)
        m = run["meta"]
        n_steps = len(run["t"]) - 1
        shortened[f"{d}D"] = 100 * m["budget"]["n_capped_steps"] / n_steps
        c = components(run)
        err = c["account"] - c["account"][0]
        fin = np.isfinite(err)
        champ[f"{d}D"] = {"cells": m["body"]["cells"], "drift_final_pct_E0": 100 * float(err[fin][-1]),
                          "drift_max_abs_pct_E0": 100 * float(np.nanmax(np.abs(err))),
                          "gained_in_shortened_steps_pct_Mgh": 100 * m["budget"]["injected_in_capped_steps_over_Mgh"],
                          "change_in_other_steps_pct_Mgh": 100 * m["budget"]["residual_other_steps_over_Mgh"],
                          "self_contact_share_of_steps": float((run["self_contact"] > 0).mean())}
    V["S11"]["shortened_steps_pct_champion_drops"] = shortened
    V["S11"]["shortened_steps_pct_block_runs"] = {f"{k}_{d}D": 100 * load(k, d)["meta"]["budget"]["n_capped_steps"]
                                                  / (len(load(k, d)["t"]) - 1) for k in ("drop", "flick")
                                                  for d in paths.DIMENSIONS}
    V["S12"]["champion_drops"] = champ
    V["S12"]["largest_abs_final_drift_pct"] = max(abs(v["drift_final_pct_E0"]) for v in champ.values())
    paths.output_path("text_numbers_physics.json").write_text(json.dumps(V, indent=1))
    print("wrote", paths.output_path("text_numbers_physics.json"))
    print(f"S2: largest drift of the energy account {V['S2']['largest']:.2f} % of the energy at the start")
    print(f"S2: momentum in free fall, error at first contact at most "
          f"{max(v.get('momentum_at_first_contact_rel_err', 0) for v in V['S2']['momentum'].values()):.1e}; internal forces "
          f"sum to at most {max(v['internal_force_sum_max_over_Mg'] for v in V['S2']['momentum'].values()):.1e} of M g")
    print(f"S11: sink under own weight {V['S11']['sink_own_weight_mm']:.3f} mm; shortened steps in champion drops "
          + ", ".join(f"{k} {v:.1f} %" for k, v in shortened.items()))
    print("S12: champion drops, final drift " + ", ".join(f"{k} {v['drift_final_pct_E0']:+.2f} %" for k, v in champ.items()))


if __name__ == "__main__":
    main()
