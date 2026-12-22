"""Bodies as the simulator sees them: the mesh arrays of one genome, built in parallel.

Methods, One cell in every dimension; Supplementary S7-S8. The mesh itself (nodes, muscles,
elements, masses, after the build-time repairs) comes from ``lihd.body.build_mesh``; this
module turns it into flat NumPy arrays, computes each element's rest shape, and offers a
process pool and a small cache so that a batch of bodies is meshed once, in parallel, before
the simulator is built.

Units: metres, the simulator's mass unit (before the mass scale), seconds. Axis 0 is the direction of travel;
the last axis is up.
"""
import copy
import json
import logging
import math
import os
import time
from collections import Counter

import numpy as np

log = logging.getLogger(__name__)

CELL_EDGE = 0.48          # m; rest length of every muscle (spacing of the lattice)


def _build_mesh(genome):
    from lihd.body import build_mesh
    return build_mesh(genome["dim"], list(genome["cells"]), spacing=CELL_EDGE, lift=True)


class Body:
    """Mesh arrays of one genome in ``dim`` dimensions.

    Attributes: ``x0`` rest node positions (N, D) and ``mass`` node masses (N,) before the mass
    scale; ``rest_rel`` rest positions relative to the mass centre; muscles ``sa``, ``sb``
    (end nodes), ``srest`` (rest length), ``sstiff``, ``sdamp``, ``act_mask`` (1 if driven by
    the brain); elements ``tn`` (K, D+1) node indices, ``dm_inv`` (inverse rest edge matrix)
    and ``rest_vol`` (rest volume, |det D_m| / D!); ``node_radius``; ``node_meta`` and
    ``spring_meta`` (lattice coordinates, used to carry a parent's brain over to a child).
    Floating arrays are float32 and index arrays int64, as in the reported runs."""

    def __init__(self, genome: dict, dim: int):
        nodes, springs, simplexes = _build_mesh(genome)
        n, s, k = len(nodes), len(springs), len(simplexes)
        if n < dim + 1:
            raise ValueError(f"body has {n} nodes (<{dim + 1}) for dim {dim}")

        f32 = lambda a: np.asarray(a, dtype=np.float32)
        i64 = lambda a: np.asarray(a, dtype=np.int64)

        q = np.array([nd.q for nd in nodes], dtype=np.float64)
        m = np.array([nd.mass for nd in nodes], dtype=np.float64)
        com = np.average(q, axis=0, weights=m)
        self.n_nodes, self.n_springs, self.n_simplexes = n, s, k
        self.n_actuators = sum(1 for sp in springs if sp["actuated"])

        self.x0 = f32(q)
        self.mass = f32(m)
        self.rest_rel = f32(q - com)

        self.sa = i64([sp["a"] for sp in springs])
        self.sb = i64([sp["b"] for sp in springs])
        self.srest = f32([sp["rest"] for sp in springs])
        self.sstiff = f32([sp["stiffness"] for sp in springs])
        self.sdamp = f32([sp["damping"] for sp in springs])
        self.act_mask = f32([1.0 if sp["actuated"] else 0.0 for sp in springs])

        self.genome = genome
        self.node_radius = [float(nd.radius) for nd in nodes]
        self.node_meta = [{"coord": nd.coord, "latticeIndex": nd.latticeIndex,
                           "material": nd.material} for nd in nodes]
        self.spring_meta = [{"a": sp["a"], "b": sp["b"], "actuated": sp["actuated"],
                             "rigid": sp.get("rigid", False)} for sp in springs]

        # rest edge matrix D_m[:, c] = q[node_{c+1}] - q[node_0]; degenerate elements keep
        # zero volume and are skipped by the kernels
        tn = np.array([list(sp["nodes"]) for sp in simplexes], dtype=np.int64)
        dm_inv = np.zeros((k, dim, dim), dtype=np.float64)
        vol = np.zeros(k, dtype=np.float64)
        fact = math.factorial(dim)
        for i, idx in enumerate(tn):
            dm = np.stack([q[idx[c + 1]] - q[idx[0]] for c in range(dim)], axis=1)
            det = float(np.linalg.det(dm))
            if abs(det) > 1e-12:
                dm_inv[i] = np.linalg.inv(dm)
                vol[i] = abs(det) / fact
        self.tn = i64(tn)
        self.dm_inv = f32(dm_inv)
        self.rest_vol = f32(vol)


def body_arrays(body):
    """The mesh arrays of ``body`` with the dtypes the simulator loads."""
    return {
        "x0":       np.asarray(body.x0).astype(np.float32),
        "mass":     np.asarray(body.mass).astype(np.float32),
        "rest_rel": np.asarray(body.rest_rel).astype(np.float32),
        "sa":       np.asarray(body.sa).astype(np.int32),
        "sb":       np.asarray(body.sb).astype(np.int32),
        "srest":    np.asarray(body.srest).astype(np.float32),
        "sstiff":   np.asarray(body.sstiff).astype(np.float32),
        "sdamp":    np.asarray(body.sdamp).astype(np.float32),
        "act_mask": np.asarray(body.act_mask).astype(np.float32),
        "tn":       np.asarray(body.tn).astype(np.int32),
        "dm_inv":   np.asarray(body.dm_inv).astype(np.float32),
        "rest_vol": np.asarray(body.rest_vol).astype(np.float32),
    }


def boundary_facets(tn, D):
    """Boundary facets of an element mesh: the (D-1)-faces (sorted D-tuples of node indices)
    that belong to exactly one element. Edges in 2D, triangles in 3D, tetrahedra in 4D."""
    counts = Counter()
    for simp in np.asarray(tn, dtype=np.int64):
        vs = sorted(int(v) for v in simp)
        for drop in range(D + 1):
            counts[tuple(vs[:drop] + vs[drop + 1:])] += 1
    return [f for f, c in counts.items() if c == 1]


# --------------------------------------------------------------------------- parallel build
# A batch of bodies can be meshed across a pool of forked worker processes. The pool must be
# created before this process initialises Taichi, so that the workers hold no device state.
# Meshing is a pure function of (genome, dim), so cached and pooled results equal a fresh
# build; results come back in input order, which fixes each body's slot in the batch.

_POOL = [None]
_POOL_PID = [None]
_POOL_N = [0]
_CACHE: dict = {}
_CACHE_MAX = 256
POOL_TIMEOUT_S = float(os.environ.get("LIHD_MESH_POOL_TIMEOUT", "1800"))


def _build_task(task):
    genome, dim = task
    try:
        return True, Body(genome, dim)
    except Exception as exc:          # reported to the caller, who rebuilds serially
        return False, f"{type(exc).__name__}: {exc}"


def _key(genome, dim):
    return int(dim), json.dumps(genome, sort_keys=True, separators=(",", ":"))


def _cache_put(key, body):
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[key] = body


def init_mesh_pool(nproc: int) -> int:
    """Start a pool of ``nproc`` forked workers for meshing (call before Taichi starts).
    Returns the number of workers (0 means meshing stays serial)."""
    import multiprocessing as mp
    nproc = int(nproc)
    if nproc <= 1:
        return 0
    if _POOL[0] is not None and _POOL_PID[0] == os.getpid():
        return _POOL_N[0]
    try:
        _POOL[0] = mp.get_context("fork").Pool(processes=nproc)
        _POOL_PID[0] = os.getpid()
        _POOL_N[0] = nproc
        import atexit
        atexit.register(shutdown_mesh_pool)
        return nproc
    except Exception as exc:
        log.warning("mesh pool could not be started (%s); meshing serially", exc)
        _POOL[0], _POOL_PID[0], _POOL_N[0] = None, None, 0
        return 0


def shutdown_mesh_pool() -> None:
    """Stop the mesh pool (if this process owns one)."""
    if _POOL[0] is not None and _POOL_PID[0] == os.getpid():
        try:
            _POOL[0].terminate()
            _POOL[0].join()
        except Exception:
            pass
    _POOL[0], _POOL_PID[0], _POOL_N[0] = None, None, 0


def _pool_usable() -> bool:
    # a forked child inherits the pool object but not its workers
    return _POOL[0] is not None and _POOL_PID[0] == os.getpid()


def _pool_map(tasks):
    return _POOL[0].map_async(_build_task, tasks, chunksize=1).get(POOL_TIMEOUT_S)


def validate_bodies(genomes, dim):
    """Mesh every genome once (in the pool if there is one) and return a list of flags,
    True where the genome makes a valid body. Valid bodies are kept in a cache so that the
    following ``build_bodies`` call for the same genomes does not mesh them again."""
    keys = [_key(g, dim) for g in genomes]
    keep = set(keys)
    for k in [k for k in list(_CACHE) if k not in keep]:
        _CACHE.pop(k, None)
    tasks = [(g, dim) for g in genomes]
    t0 = time.time()
    miss = [i for i, k in enumerate(keys) if k not in _CACHE]
    res_by_i = {}
    if miss:
        mtasks = [tasks[i] for i in miss]
        if _pool_usable() and len(mtasks) > 1:
            try:
                res = _pool_map(mtasks)
            except Exception as exc:
                log.warning("pooled meshing failed (%s); meshing serially from now on", exc)
                shutdown_mesh_pool()
                res = [_build_task(t) for t in mtasks]
        else:
            res = [_build_task(t) for t in mtasks]
        res_by_i = dict(zip(miss, res))
    flags = []
    for i in range(len(tasks)):
        if i in res_by_i:
            ok, body = res_by_i[i]
            flags.append(bool(ok))
            if ok:
                _cache_put(keys[i], body)
        else:
            flags.append(True)
    log.info("validated %d/%d bodies (%d meshed) in %.2f s", sum(flags), len(flags),
             len(miss), time.time() - t0)
    return flags


def build_bodies(genomes, dim):
    """The ``Body`` of every genome, in input order: from the cache, else the pool, else a
    serial build (which raises for an invalid genome). Every returned object is a fresh
    copy, so two slots never share arrays."""
    keys = [_key(g, dim) for g in genomes]
    bodies = [None] * len(genomes)
    missing = []
    for i, k in enumerate(keys):
        cached = _CACHE.get(k)
        if cached is not None:
            bodies[i] = copy.deepcopy(cached)
        else:
            missing.append(i)
    if missing and _pool_usable() and len(missing) > 1:
        try:
            res = _pool_map([(genomes[i], dim) for i in missing])
            for i, (ok, body) in zip(missing, res):
                if ok:
                    bodies[i] = body
                    _cache_put(keys[i], copy.deepcopy(body))
        except Exception as exc:
            log.warning("pooled meshing failed (%s); building the rest serially", exc)
            shutdown_mesh_pool()
    for i, b in enumerate(bodies):
        if b is None:
            bodies[i] = Body(genomes[i], dim)
    return bodies
