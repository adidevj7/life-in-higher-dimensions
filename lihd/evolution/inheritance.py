"""A child starts from its parent's trained brain.

Methods, Outer loop: evolution ("it inherits its parent's brain and trains it again");
Supplementary S5-S6 and Supplementary Fig. "Learning with and without inheritance".

Parent and child bodies differ by a few cells, so their brains differ in size: the brain
has one block of input weights per node (for 2d inputs in d dimensions: the node's
velocity and displacement, both relative to the centre of mass) and one output row per
muscle. Weights are carried over by identity on the lattice. A node is known by its integer lattice vertex, a muscle by the pair
of its end nodes. Every input block of a node the child shares with its parent, every
output row of a shared muscle, and all weights that do not belong to a node or muscle (the
internal-clock inputs, the hidden biases, the further hidden layers) are copied from the
parent; the weights of new nodes and new muscles keep their fresh starting values. Because a
mutation changes only a small part of the body, most of the child's weights come from the
parent. The paper's "a median child keeps the parent's weights for nine in ten of its
muscles" counts output rows: the share of the child's muscles whose key is also a muscle of
the parent (the matched rows of ``W2``), median over children. The run archive records a
different share, ``coverage`` (archive field ``warm_cov``): copied weights over all of the
child's weights, which also counts the layers that are always copied and is therefore
higher.

This happens after the batch's fresh starting weights have been drawn (``init_weights``),
so the fresh weights of the other bodies in the batch are unaffected.
"""
from __future__ import annotations

import io
import logging

import numpy as np

from lihd.body import CELL_EDGE, build_mesh
from lihd.learning.brain import N_CLOCK

log = logging.getLogger(__name__)


def load_brain_blob(blob: bytes) -> dict:
    """The weights stored by ``Simulator.brain_blob`` (``torch.save`` bytes) as a dict. The blob
    holds only tensors, numbers, strings and lists, so it is read with ``weights_only=True``
    (no arbitrary objects are unpickled, also when a resumed run reads its archive)."""
    import torch
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def mesh_keys(genome: dict):
    """(node keys, muscle keys) of a genome's body, in the simulator's order: a node's key
    is its integer lattice vertex, a muscle's the sorted pair of its end-node keys."""
    nodes, springs, _ = build_mesh(genome["dim"], list(genome["cells"]),
                                   spacing=CELL_EDGE, lift=True)
    nk = [tuple(int(x) for x in nd.coord) for nd in nodes]
    sk = [tuple(sorted((nk[sp["a"]], nk[sp["b"]]))) for sp in springs]
    return nk, sk


def copy_parent_weights(blob: dict, parent_genome: dict, dim: int, arch: tuple,
                        child_node_keys: list, child_muscle_keys: list,
                        W1_b, b1_b, W2_b, b2_b, W1x_b, b1x_b):
    """Overwrite one child's fresh weights in place with its parent's, matched by lattice
    identity. ``W1_b`` ... are NumPy views of the child's rows of the padded batch arrays.
    ``arch`` = (first hidden width, hidden sizes, last hidden width, further layers).

    Returns (ok, reason, copied weights, child weights). A parent whose brain does not fit
    its own body or the child's architecture is refused (the child keeps fresh weights)."""
    H, hs, h_out, n_extra = arch
    b_hs = [int(v) for v in (blob.get("hidden_sizes") or [blob.get("hidden", H)])]
    if b_hs != [int(v) for v in hs]:
        return False, f"hidden sizes differ: parent {b_hs}, child {list(hs)}", 0, 0
    if str(blob.get("act_fn", "tanh")) != "sin":
        return False, f"parent brain is not a sine network ({blob.get('act_fn')})", 0, 0
    if float(blob.get("slow_clock_mult", 0.0) or 0.0) > 0.0:
        return False, "parent brain has a second clock input", 0, 0
    nclock = N_CLOCK
    pW1 = np.asarray(blob["W1"], dtype=np.float32)
    pb1 = np.asarray(blob["b1"], dtype=np.float32)
    pW2 = np.asarray(blob["W2"], dtype=np.float32)
    pb2 = np.asarray(blob["b2"], dtype=np.float32)
    pW1x = blob.get("W1x", []) or []
    pb1x = blob.get("b1x", []) or []
    if len(pW1x) != n_extra:
        return False, f"further hidden layers differ: parent {len(pW1x)}, child {n_extra}", 0, 0
    if pW1.shape[0] != H or pW2.shape[1] != h_out:
        return False, f"widths differ: W1 {pW1.shape}, W2 {pW2.shape}, H {H}, H_out {h_out}", 0, 0

    nk_p, sk_p = mesh_keys(parent_genome)
    if pW1.shape[1] != nclock + 2 * dim * len(nk_p):
        return False, (f"parent brain has {pW1.shape[1]} inputs, its body implies "
                       f"{nclock + 2 * dim * len(nk_p)}"), 0, 0
    if pW2.shape[0] != len(sk_p):
        return False, (f"parent brain has {pW2.shape[0]} outputs, its body "
                       f"{len(sk_p)} muscles"), 0, 0
    pb2 = pb2[:len(sk_p)]

    # weights that belong to no node or muscle
    W1_b[:, :nclock] = pW1[:, :nclock]
    b1_b[:] = pb1
    copied = H * nclock + H
    for i in range(n_extra):
        W1x_b[i][...] = np.asarray(pW1x[i], dtype=np.float32)
        b1x_b[i][...] = np.asarray(pb1x[i], dtype=np.float32)
        copied += W1x_b[i].size + b1x_b[i].size

    # input blocks of shared nodes (2 * dim columns per node)
    w = 2 * dim
    pidx = {k: i for i, k in enumerate(nk_p)}
    for j, k in enumerate(child_node_keys):
        i = pidx.get(k)
        if i is not None:
            W1_b[:, nclock + w * j: nclock + w * j + w] = pW1[:, nclock + w * i: nclock + w * i + w]
            copied += H * w

    # output rows of shared muscles
    sidx = {k: i for i, k in enumerate(sk_p)}
    for t, k in enumerate(child_muscle_keys):
        i = sidx.get(k)
        if i is not None:
            W2_b[t, :] = pW2[i]
            b2_b[t] = pb2[i]
            copied += h_out + 1

    total = (H * (nclock + w * len(child_node_keys)) + H
             + len(child_muscle_keys) * (h_out + 1)
             + sum(Wx.size + bx.size for Wx, bx in zip(W1x_b, b1x_b)))
    return True, "", copied, total


def apply_inherited_brains(sim, batch, inherit):
    """Give every child in ``batch`` that inherits a brain its parent's weights.

    ``batch`` = list of (index, genome) in the simulator's body order; ``inherit`` = {index:
    (parent genome, parent brain bytes, parent fitness)}. Returns (slots that received the
    parent's weights, {slot: coverage}). A child whose parent has no stored brain, or whose
    parent's brain cannot be matched, keeps its fresh weights and is not counted."""
    targets = [(j, batch[j][0]) for j in range(len(batch)) if batch[j][0] in inherit]
    if not targets:
        return [], {}
    arch = (sim.hidden, list(sim.hidden_sizes), sim.h_out, sim.n_extra)
    W1 = sim.W1.to_numpy(); b1 = sim.b1.to_numpy()
    W2 = sim.W2.to_numpy(); b2 = sim.b2.to_numpy()
    W1x = [f.to_numpy() for f in sim.W1x] if sim.n_extra else []
    b1x = [f.to_numpy() for f in sim.b1x] if sim.n_extra else []
    done, coverage, n_fresh = [], {}, 0
    for j, gi in targets:
        pg, blob_bytes = inherit[gi][0], inherit[gi][1]
        if blob_bytes is None or not (isinstance(pg, dict) and "cells" in pg):
            n_fresh += 1
            continue
        try:
            blob = load_brain_blob(blob_bytes)
            body = sim.bodies[j]
            nk_c = [tuple(int(x) for x in m["coord"]) for m in body.node_meta]
            sk_c = [tuple(sorted((nk_c[m["a"]], nk_c[m["b"]]))) for m in body.spring_meta]
            ok, why, copied, total = copy_parent_weights(
                blob, pg, sim.D, arch, nk_c, sk_c, W1[j], b1[j], W2[j], b2[j],
                [W1x[i][j] for i in range(sim.n_extra)],
                [b1x[i][j] for i in range(sim.n_extra)])
        except Exception as exc:
            ok, why = False, f"error: {exc}"
        if ok:
            done.append(j)
            coverage[j] = copied / max(total, 1)
        else:
            n_fresh += 1
            log.warning("body %d keeps fresh weights (%s)", gi, why)
    if done:
        sim.W1.from_numpy(W1); sim.b1.from_numpy(b1)
        sim.W2.from_numpy(W2); sim.b2.from_numpy(b2)
        for i in range(sim.n_extra):
            sim.W1x[i].from_numpy(W1x[i])
            sim.b1x[i].from_numpy(b1x[i])
    cov = sum(coverage.values()) / len(coverage) if coverage else float("nan")
    log.info("inherited brains: %d of %d (mean coverage %.3f), %d fresh",
             len(done), len(targets), cov, n_fresh)
    return done, coverage
