"""Build data/measures/genome_hashes/<campaign>/<d>D_seed<seed>.csv.gz: a short hash of every stored body.

Serves the check, in Supplementary Table "Tests between dimensions, main and rolling-penalised runs"
(Supplementary S14), that a main run and the rolling-penalised run with the same seed start from the
same newborns (so the two campaigns are not independent samples of newborns). Only seeds 42, 7 and
123, which both campaigns share, are hashed.

Input: the per-organism records in large_data/organisms/<campaign>/<d>D_seed<seed>.tar (large files,
tracked with Git LFS; see large_data/README.md). Needs no raw run folder.
Output: one gzip CSV per run with columns uid, genome_hash (the first 16 hex digits of the SHA-1 of the
stored genome written as JSON with sorted keys).
Run: python analysis/build/measures_genome_hashes.py   (about a minute)
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from analysis.common import organisms  # noqa: E402

SEEDS = (42, 7, 123)


def genome_hash(record):
    return hashlib.sha1(json.dumps(record["genome"], sort_keys=True).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/measures/genome_hashes"))
    a = ap.parse_args()
    for campaign in ("main", "rolling_penalised"):
        for d, s in [(d, s) for d in (2, 3, 4, 5) for s in SEEDS]:
            rows = sorted((uid, genome_hash(rec)) for uid, rec in organisms.iter_organisms(campaign, (d, s)))
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(["uid", "genome_hash"])
            w.writerows(rows)
            out = Path(a.out) / campaign / f"{d}D_seed{s}.csv.gz"
            out.parent.mkdir(parents=True, exist_ok=True)
            with gzip.GzipFile(out, "wb", mtime=0) as f:
                f.write(buf.getvalue().encode())
            print("wrote", out, f"({len(rows)} organisms)")


if __name__ == "__main__":
    main()
