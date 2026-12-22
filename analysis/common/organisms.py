"""Read the per-organism records of the runs from the packed archives in large_data/organisms/.

Large files (Git LFS, see large_data/README.md). Used by analysis/build/measures_genome_hashes.py and
by anyone who wants the genome, learning curve or parentage of any of the 47,232 organisms recorded
in all 32 runs (20 main and 12 rolling-penalised).

Layout: large_data/organisms/<campaign>/<d>D_seed<seed>.tar, an uncompressed tar whose members are
``<uid>.json.gz`` (one gzip-compressed JSON record per organism, sorted by uid).
"""
import gzip
import json
import tarfile

from analysis.common import paths

def run_name(run):
    """Accept "3D_seed42" or a pair (3, 42)."""
    return run if isinstance(run, str) else f"{run[0]}D_seed{run[1]}"


def tar_path(campaign, run):
    """Path of the packed archive of one run."""
    return paths.LARGE_DATA / "organisms" / campaign / f"{run_name(run)}.tar"


def _open(campaign, run):
    """Open a run's archive, or stop with a hint if the large file has not been pulled."""
    p = paths.require_large(tar_path(campaign, run), "organisms")
    return tarfile.open(p, "r:")


def iter_organism_files(campaign, run):
    """Yield (uid, bytes of the .json.gz member) in uid order."""
    with _open(campaign, run) as tf:
        for m in tf:
            if m.isfile():
                yield int(m.name.split(".")[0]), tf.extractfile(m).read()


def iter_organisms(campaign, run):
    """Yield (uid, record dict) for every organism of a run, in uid order."""
    for uid, raw in iter_organism_files(campaign, run):
        yield uid, json.loads(gzip.decompress(raw))
