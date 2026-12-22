"""Supplementary Table "The six mutation operators" (Supplementary S6): names, sizes and probabilities.

Reads the operators from the body model (``lihd.body.mutation``): their order, the probability with
which each child draws it, its nominal size max(a, b m) on a parent of m cells, the share of
additions in the single-cell steps of Add, Remove and Remodel, and the 80-320 cell range. The
range is also checked against the 32 recorded configurations (configs/recorded/).

The paper's table is typed below as the expected values; the script stops with an error if the
code gives anything else.

Inputs: lihd.body.mutation; configs/recorded/*.json (cell range).
Outputs: outputs/table_mutation_operators.tex (table body), outputs/table_mutation_operators.csv,
outputs/table_mutation_operators_values.json.
Run: python analysis/table_mutation_operators.py   (about a second; no simulator)
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import paths  # noqa: E402
from lihd.body import mutation as MU  # noqa: E402

NAME = "table_mutation_operators"
RECORDED = paths.REPO / "configs" / "recorded"

# Operator names in the code -> in the paper.
PAPER_NAMES = {"limb": "Limb", "add": "Add", "remove": "Remove", "remodel": "Remodel",
               "graft_prune": "Graft and prune", "amputate": "Amputate"}
# What each operator does, as the paper's table words it (written to the .tex unchanged).
WHAT = {
    "limb": "Grows one limb from a random boundary cell, adding at each step the outermost cell next to the limb.",
    "add": r"Single-cell steps at scattered boundary sites: 90\% add the outermost free cell, 10\% remove a boundary cell.",
    "remove": r"As Add, with 10\% additions and 90\% removals of boundary cells whose loss keeps the body connected.",
    "remodel": "As Add, with half additions and half removals.",
    "graft_prune": "Grows a limb at one site and removes as many cells in one block around the boundary cell farthest from the limb.",
    "amputate": "Removes one connected block of the boundary cells nearest a random boundary cell.",
}

# Expected values: Supplementary Table "The six mutation operators".
# (No., operator, cells changed, probability)
PAPER = [
    (1, "Limb", "max(4, 0.10 m)", "0.18"),
    (2, "Add", "max(3, 0.08 m)", "0.18"),
    (3, "Remove", "max(3, 0.08 m)", "0.18"),
    (4, "Remodel", "max(4, 0.13 m)", "0.14"),
    (5, "Graft and prune", "max(3, 0.10 m) each way", "0.14"),
    (6, "Amputate", "max(4, 0.10 m)", "0.18"),
]
PAPER_ADD_SHARE = {"add": 0.9, "remove": 0.1, "remodel": 0.5}   # "90% add", "10% additions", "half additions"
PAPER_RANGE = (80, 320)                                          # caption: "the 80-320 cell range"


def rows():
    out = []
    for i, op in enumerate(MU.OPERATORS):
        floor, frac = MU.OPERATOR_SIZES[op]
        size = f"max({floor}, {frac:.2f} m)" + (" each way" if op == "graft_prune" else "")
        out.append(dict(no=i + 1, code_name=op, operator=PAPER_NAMES[op], size=size, size_floor=floor,
                        size_fraction=frac, probability=float(MU.OPERATOR_PROBABILITIES[i]),
                        probability_printed=f"{MU.OPERATOR_PROBABILITIES[i]:.2f}",
                        add_share=MU.SCATTER_P_ADD.get(op)))
    return out


def recorded_range():
    lo, hi = set(), set()
    for f in sorted(RECORDED.glob("*D_seed*.json")):
        cfg = json.loads(f.read_text())["config"]
        lo.add(int(cfg["min_cells"])); hi.add(int(cfg["evo_max_cells"]))
    return lo, hi


def check(found):
    bad = []
    for p, r in zip(PAPER, found):
        got = (r["no"], r["operator"], r["size"], r["probability_printed"])
        ok = got == p
        print(f"{'OK' if ok else 'MISMATCH':8s} paper {p}\n         code  {got}   (lihd.body.mutation.{r['code_name']})")
        if not ok:
            bad.append(f"paper {p}, code {got}")
    if len(found) != len(PAPER):
        bad.append(f"number of operators: paper {len(PAPER)}, code {len(found)}")
    total = float(MU.OPERATOR_PROBABILITIES.sum())
    print(f"{'OK' if abs(total - 1) < 1e-12 else 'MISMATCH':8s} probabilities sum to {total}")
    if abs(total - 1) > 1e-12:
        bad.append(f"probabilities sum to {total}")
    for op, share in PAPER_ADD_SHARE.items():
        ok = MU.SCATTER_P_ADD.get(op) == share
        print(f"{'OK' if ok else 'MISMATCH':8s} share of additions in {op}: paper {share}, code {MU.SCATTER_P_ADD.get(op)} (SCATTER_P_ADD)")
        if not ok:
            bad.append(f"share of additions in {op}: paper {share}, code {MU.SCATTER_P_ADD.get(op)}")
    code_range = (MU.MIN_CELLS, MU.MAX_CELLS)
    lo, hi = recorded_range()
    ok = code_range == PAPER_RANGE and lo == {PAPER_RANGE[0]} and hi == {PAPER_RANGE[1]}
    print(f"{'OK' if ok else 'MISMATCH':8s} cell range: paper {PAPER_RANGE}, code {code_range} (MIN_CELLS, MAX_CELLS), "
          f"recorded min_cells {sorted(lo)}, evo_max_cells {sorted(hi)}")
    if not ok:
        bad.append(f"cell range: paper {PAPER_RANGE}, code {code_range}, recorded {sorted(lo)} {sorted(hi)}")
    return bad


def write(found):
    body = []
    for r in found:
        floor, frac = r["size_floor"], r["size_fraction"]
        size = f"$\\max({floor}, {frac:.2f}\\,m)$" + (" each way" if r["code_name"] == "graft_prune" else "")
        body.append(f"{r['no']} & {r['operator']} & {WHAT[r['code_name']]} & {size} & {r['probability_printed']} \\\\")
    paths.output_path(f"{NAME}.tex").write_text("\n".join(body) + "\n")
    with open(paths.output_path(f"{NAME}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["no", "operator", "code_name", "size_floor", "size_fraction", "probability", "share_of_additions"])
        for r in found:
            w.writerow([r["no"], r["operator"], r["code_name"], r["size_floor"], r["size_fraction"], r["probability"],
                        "" if r["add_share"] is None else r["add_share"]])
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(
        dict(table="Supplementary Table The six mutation operators", min_cells=MU.MIN_CELLS, max_cells=MU.MAX_CELLS,
             rows=found), indent=1))


def main():
    found = rows()
    write(found)
    bad = check(found)
    if bad:
        raise SystemExit("MISMATCH between the code and the paper's table:\n  " + "\n  ".join(bad))
    print(f"all {len(found)} operators equal the paper's table; wrote outputs/{NAME}.tex, .csv and _values.json")


if __name__ == "__main__":
    main()
