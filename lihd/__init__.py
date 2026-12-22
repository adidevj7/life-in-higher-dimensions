"""Life in Higher Dimensions: soft organisms evolved and trained to walk in 2 to 5 dimensions.

The package holds the code of the paper's runs: ``lihd.body`` (cells on the lattice, newborns,
repairs and the six mutation operators), ``lihd.simulator`` (the N-dimensional differentiable
soft-body simulator, written in Taichi), ``lihd.learning`` (the brain and the inner loop, which
trains it by gradient descent through the simulation), ``lihd.evolution`` (the outer loop:
age-fitness Pareto selection, inheritance of brains, the run archive and resuming) and
``lihd.replay`` (replaying a stored champion on a CPU).
"""
import os
import sys

__version__ = "1.0"

# Skip Taichi's daily version check; set TI_SKIP_VERSION_CHECK=OFF in the environment to allow it.
os.environ.setdefault("TI_SKIP_VERSION_CHECK", "ON")

if sys.version_info < (3, 13):
    raise ImportError(f"lihd was written and tested with Python 3.13 (this is {sys.version.split()[0]}); "
                      "see docs/reproduce.md, section 1")


def user_cache_dir(name):
    """Default cache folder ``$XDG_CACHE_HOME/lihd/<name>`` (else ``~/.cache/lihd/<name>``), used when no
    folder is given: compiled Taichi kernels ("taichi") and generated kernel sources ("kernels"). It is
    the only place the package writes by default outside the folders a user names."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lihd", name)
