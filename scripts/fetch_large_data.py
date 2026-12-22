#!/usr/bin/env python3
"""Fetch the large files (Git LFS) of one part or all, then verify them against large_data/MANIFEST.tsv.

Usage: python scripts/fetch_large_data.py champions|replays|organisms|figures|all [--verify-only]

  champions   large_data/champion_brains/    brains of the 32 champions (replay, validation/replay_champions.py --all)
  replays     large_data/dense_replays/      dense CPU replays (rolling and ralking measures, viewers/build_packs.py)
  organisms   large_data/organisms/          per-organism records, one tar per run (analysis/common/organisms.py)
  figures     large_data/figure_replays/ and large_data/figure_inputs/   (analysis/build/champion_poses.py, the newborn learning curves)

Needs git-lfs (https://git-lfs.com). If the repository was cloned with GIT_LFS_SKIP_SMUDGE=1 the large files are
pointer files of about 130 bytes until they are pulled; this script pulls them with `git lfs pull --include ...`,
which downloads them from the Git LFS storage of the repository's remote. It prints the command and the size
first. `--verify-only` does not pull: it reports,
per file, whether it is missing, still a pointer ("pointer, not fetched") or fails its size or SHA-256 check.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_manifest as M  # noqa: E402

PARTS = {"champions": ["champion_brains"], "replays": ["dense_replays"], "organisms": ["organisms"],
         "figures": ["figure_replays", "figure_inputs"]}
PARTS["all"] = [p for v in list(PARTS.values()) for p in v]


def lfs_installed():
    try:
        return subprocess.run(["git", "lfs", "version"], capture_output=True, cwd=M.REPO).returncode == 0
    except FileNotFoundError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--verify-only", action="store_true", help="do not pull, only check sizes and SHA-256")
    a = ap.parse_args()
    folders = PARTS[a.part]
    if not a.verify_only:
        if not lfs_installed():
            sys.exit("git-lfs is not installed. Install it from https://git-lfs.com, run `git lfs install` once, then run this "
                     "script again (or run `git lfs pull --include \"" + ",".join(f"large_data/{f}/**" for f in folders) + "\"` yourself).")
        include = ",".join(f"large_data/{f}/**" for f in folders)
        rows = [r for r in M.read_manifest() if r["part"] in folders]
        print(f"Downloading {len(rows)} files ({sum(r['bytes'] for r in rows) / 1e6:,.0f} MB) of part '{a.part}' from "
              "the Git LFS storage of this repository's remote:", flush=True)
        print("  git lfs pull --include", include, flush=True)
        if subprocess.run(["git", "lfs", "pull", "--include", include], cwd=M.REPO).returncode:
            sys.exit("git lfs pull failed")
    n, bad = M.verify(set(folders))
    print(f"{n} files verified against large_data/MANIFEST.tsv, {len(bad)} problems")
    for b in bad[:20]:
        print("  ", b)
    if len(bad) > 20:
        print(f"   ... and {len(bad) - 20} more")
    if bad and a.verify_only:
        print(f"To fetch them: python scripts/fetch_large_data.py {a.part}")
    # 2: only files not fetched (missing or pointers); 1: a file fails its size or SHA-256 check
    sys.exit(0 if not bad else 2 if all(b.startswith(("missing", "pointer")) for b in bad) else 1)


if __name__ == "__main__":
    main()
