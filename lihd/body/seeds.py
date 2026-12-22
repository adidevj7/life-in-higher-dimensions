"""Per-organism random streams derived from the run seed.

Body model and outer loop (Supplementary S6: "Bodies, parents and mutations follow the
run seed").

Each newborn and each mutation draws from its own ``numpy.random.Generator``, seeded by the
first 8 bytes (little-endian) of sha256("[namespace:]seed:generation:index"). The namespace
is "" for the mutation of child ``index`` and "newborn" for newborn ``index``. Because the
seed is a pure function of these numbers, a body is the same whichever process builds it and
in whatever order.
"""
from __future__ import annotations

import hashlib

import numpy as np


def derive_seed(seed, gen: int, idx: int, namespace: str = ""):
    """64-bit seed for organism ``idx`` of generation ``gen``; None if ``seed`` is None."""
    if seed is None:
        return None
    tag = f"{namespace}:{seed}:{gen}:{idx}" if namespace else f"{seed}:{gen}:{idx}"
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")


def seeded_rng(seed, gen: int, idx: int, namespace: str = ""):
    """``numpy.random.default_rng(derive_seed(...))``, or None if ``seed`` is None."""
    s = derive_seed(seed, gen, idx, namespace)
    return None if s is None else np.random.default_rng(s)


def as_generator(rng):
    """Accept a Generator, an integer seed, or None (a fresh unseeded Generator)."""
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(int(rng))
