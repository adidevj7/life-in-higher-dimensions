"""List and check the large files: large_data/MANIFEST.tsv (path, bytes, SHA-256, part).

`python scripts/make_manifest.py` writes the manifest
for every file under large_data/ except the two small text files kept in plain git (README.md and MANIFEST.tsv);
`--verify` compares the files on disk with the manifest instead. The part is the first folder
under large_data/ (champion_brains, dense_replays, organisms, figure_replays, figure_inputs). `fetch_large_data.py`
uses the functions of this file for its checks.
"""
import argparse
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LARGE = REPO / "large_data"
MANIFEST = LARGE / "MANIFEST.tsv"
PLAIN_GIT = {"README.md", "MANIFEST.tsv"}     # not tracked with LFS (see .gitattributes)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_lfs_pointer(path):
    """True for a Git LFS pointer file (the large file itself has not been fetched)."""
    with open(path, "rb") as f:
        return f.read(23) == b"version https://git-lfs"


def large_files():
    return sorted(p for p in LARGE.rglob("*") if p.is_file() and not (p.parent == LARGE and p.name in PLAIN_GIT))


def write_manifest():
    with open(MANIFEST, "w") as f:
        f.write("path\tbytes\tsha256\tpart\n")
        for p in large_files():
            rel = p.relative_to(LARGE)
            f.write(f"{rel.as_posix()}\t{p.stat().st_size}\t{sha256_file(p)}\t{rel.parts[0]}\n")
    return MANIFEST


def read_manifest():
    rows = [line.rstrip("\n").split("\t") for line in open(MANIFEST)][1:]
    return [dict(path=r[0], bytes=int(r[1]), sha256=r[2], part=r[3]) for r in rows]


def verify(parts=None):
    """Check size and SHA-256 of the manifest's files (of the given parts, default all). Returns (n_ok, problems)."""
    ok, problems = 0, []
    for r in read_manifest():
        if parts and r["part"] not in parts:
            continue
        p = LARGE / r["path"]
        if not p.is_file():
            problems.append(f"missing: {r['path']}")
        elif is_lfs_pointer(p):
            problems.append(f"pointer, not fetched (Git LFS): {r['path']}")
        elif p.stat().st_size != r["bytes"]:
            problems.append(f"wrong size ({p.stat().st_size} bytes, expected {r['bytes']}): {r['path']}")
        elif sha256_file(p) != r["sha256"]:
            problems.append(f"wrong SHA-256: {r['path']}")
        else:
            ok += 1
    return ok, problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", action="store_true", help="check the files against the manifest instead of writing it")
    a = ap.parse_args()
    if a.verify:
        n, bad = verify()
        print(f"{n} files verified, {len(bad)} problems")
        print("\n".join(bad[:20]))
        sys.exit(1 if bad else 0)
    print("wrote", write_manifest().relative_to(REPO))
