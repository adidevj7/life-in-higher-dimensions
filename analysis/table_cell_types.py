"""Supplementary Table "The cell types" (Supplementary S7): vertices, edges, elements, volume and mass of every cell type.

For every cell type of 2D-5D (types k and d+1-k are mirror images, so each pair is one row) the
script computes, from the body model ``lihd.body``: the number of vertices (nodes), edges (muscles),
elements (the simplices a cell is split into), the volume at a cell edge of 0.48 m, and the mass
per cell, density (18) x volume x the mass scale of the dimension. The mass scales are read from
the 32 recorded configurations (configs/recorded/), which must agree within each dimension.

The values printed in the paper's table are typed below as the expected values; the script stops
with an error if the code gives anything else (numbers compared as printed, to three significant
figures).

Inputs: lihd.body; configs/recorded/*.json (mass scale).
Outputs: outputs/table_cell_types.tex (table body), outputs/table_cell_types.csv, outputs/table_cell_types_values.json.
Run: python analysis/table_cell_types.py   (a few seconds; body model only, no simulator)
"""
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import paths  # noqa: E402
from lihd.body import lattice as L  # noqa: E402
from lihd.body import mesh as M  # noqa: E402

NAME = "table_cell_types"
RECORDED = paths.REPO / "configs" / "recorded"

# Expected values: the rows of Supplementary Table "The cell types", as printed.
# (d, types, cell, vertices, edges, elements, volume in m^d, mass per cell)
PAPER = [
    (2, "1, 2", "triangle", 3, 3, 1, "0.0998", "0.171"),
    (3, "1, 3", "tetrahedron", 4, 6, 1, "0.0130", "0.0868"),
    (3, "2", "octahedron", 6, 12, 4, "0.0521", "0.347"),
    (4, "1, 4", "5-cell", 5, 10, 1, "0.00124", "0.0223"),
    (4, "2, 3", "rectified 5-cell", 10, 30, 11, "0.0136", "0.245"),
    (5, "1, 5", "5-simplex", 6, 15, 1, "0.0000919", "0.00745"),
    (5, "2, 4", "rectified 5-simplex", 15, 60, 26, "0.00239", "0.194"),
    (5, "3", "birectified 5-simplex", 20, 90, 66, "0.00607", "0.492"),
]
PAPER_MASS_SCALES = {2: 0.095, 3: 0.37, 4: 1.0, 5: 4.5}   # given in the table's caption
PAPER_DENSITY = 18.0                                      # caption: "18 x volume x the mass scale"
PAPER_EDGE = 0.48                                         # caption: "muscles of rest length 0.48 m"


def sig3(x):
    """x to three significant figures, written without an exponent, as in the paper's table."""
    decimals = max(0, 2 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{decimals}f}"


def recorded_mass_scales():
    """Mass scale of each dimension from the 32 recorded configurations (all runs of a dimension must agree)."""
    found = {}
    for f in sorted(RECORDED.glob("*D_seed*.json")):
        cfg = json.loads(f.read_text())["config"]
        found.setdefault(int(cfg["dim"]), set()).add(float(cfg["mass_scale"]))
    for d, v in found.items():
        if len(v) != 1:
            raise SystemExit(f"runs of {d}D disagree on the mass scale: {sorted(v)}")
    return {d: v.pop() for d, v in found.items()}


def rows():
    """One row per mirror pair of cell types, computed from the body model."""
    scales = recorded_mass_scales()
    out = []
    for d in (2, 3, 4, 5):
        for k in range(1, (d + 1) // 2 + 1):
            ct = L.cell_type(d, k)
            vol = L.cell_volume(d, k, M.CELL_EDGE)
            mass = M.cell_mass(d, k, M.CELL_EDGE, M.DENSITY, scales[d])
            mirror = d + 1 - k
            # the mirror type must give the same counts and volume (the table lists each pair once)
            cm = L.cell_type(d, mirror)
            assert (len(cm["verts_int"]), len(cm["edges"]), len(cm["simplices"])) == \
                   (len(ct["verts_int"]), len(ct["edges"]), len(ct["simplices"])), (d, k)
            assert math.isclose(L.cell_volume(d, mirror, M.CELL_EDGE), vol, rel_tol=1e-9), (d, k)
            # every edge of the cell is one muscle of rest length CELL_EDGE
            Vg = ct["verts_geo"] * M.CELL_EDGE
            for a, b in ct["edges"]:
                assert math.isclose(float(((Vg[a] - Vg[b]) ** 2).sum()) ** 0.5, M.CELL_EDGE, rel_tol=1e-9)
            types = f"{k}" if mirror == k else f"{k}, {mirror}"
            out.append(dict(d=d, types=types, cell=L.CELL_NAMES[(d, k)], vertices=len(ct["verts_int"]),
                            edges=len(ct["edges"]), elements=len(ct["simplices"]), volume=vol, mass=mass,
                            volume_printed=sig3(vol), mass_printed=sig3(mass), mass_scale=scales[d]))
    return out, scales


def check(found, scales):
    """Compare with the paper's table; return a list of mismatches."""
    bad = []
    if M.DENSITY != PAPER_DENSITY:
        bad.append(f"density: paper {PAPER_DENSITY}, code {M.DENSITY} (lihd.body.mesh.DENSITY)")
    if M.CELL_EDGE != PAPER_EDGE:
        bad.append(f"cell edge: paper {PAPER_EDGE}, code {M.CELL_EDGE} (lihd.body.mesh.CELL_EDGE)")
    for d, v in PAPER_MASS_SCALES.items():
        if scales.get(d) != v:
            bad.append(f"mass scale {d}D: paper {v}, recorded {scales.get(d)}")
    if len(found) != len(PAPER):
        bad.append(f"number of rows: paper {len(PAPER)}, code {len(found)}")
    for p, r in zip(PAPER, found):
        got = (r["d"], r["types"], r["cell"], r["vertices"], r["edges"], r["elements"], r["volume_printed"], r["mass_printed"])
        status = "OK" if got == p else "MISMATCH"
        print(f"{status:8s} paper {p}\n         code  {got}")
        if got != p:
            bad.append(f"row {p[0]}D {p[1]}: paper {p}, code {got}")
    return bad


def write(found):
    body = []
    last_d = None
    for r in found:
        if last_d is not None and r["d"] != last_d:
            body.append(r"\addlinespace[2pt]")
        d = str(r["d"]) if r["d"] != last_d else ""
        body.append(f"{d} & {r['types']} & {r['cell']} & {r['vertices']} & {r['edges']} & {r['elements']} & "
                    f"{r['volume_printed']} & {r['mass_printed']} \\\\")
        last_d = r["d"]
    paths.output_path(f"{NAME}.tex").write_text("\n".join(body) + "\n")
    with open(paths.output_path(f"{NAME}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["d", "types", "cell", "vertices", "edges", "elements", "volume_m^d", "mass_per_cell", "mass_scale"])
        for r in found:
            w.writerow([r["d"], r["types"], r["cell"], r["vertices"], r["edges"], r["elements"],
                        repr(r["volume"]), repr(r["mass"]), r["mass_scale"]])
    paths.output_path(f"{NAME}_values.json").write_text(json.dumps(
        dict(table="Supplementary Table The cell types", cell_edge_m=M.CELL_EDGE, density=M.DENSITY, rows=found), indent=1))


def main():
    found, scales = rows()
    write(found)
    bad = check(found, scales)
    if bad:
        raise SystemExit("MISMATCH between the code and the paper's table:\n  " + "\n  ".join(bad))
    print(f"all {len(found)} rows equal the paper's table; wrote outputs/{NAME}.tex, .csv and _values.json")


if __name__ == "__main__":
    main()
