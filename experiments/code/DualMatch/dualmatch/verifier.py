"""Independent certificate checker: no optimizer or producer cost imports."""
from __future__ import annotations
import numpy as np

MAX_PIXEL_COST = 4096 * 255**2


def verify(certificate):
    # Normalize checked integer arrays locally, without mutating the supplied proof.
    # Arithmetic in an untrusted int8/int16/int32 dtype can wrap and make an
    # infeasible dual appear feasible, even if every scalar is in its legal range.
    c = dict(certificate)
    required = {"a", "b", "lower", "known", "values", "assignment", "u", "v", "block_size", "schema"}
    if not required <= set(c) or int(c["schema"]) != 1:
        raise ValueError("Missing fields or unsupported certificate schema")
    a, b = np.asarray(c["a"]), np.asarray(c["b"])
    if a.dtype != np.uint8 or b.dtype != np.uint8 or a.ndim != 3 or a.shape[1:] != (64, 64) or a.shape != b.shape:
        raise ValueError("Invalid canonical pixel arrays")
    n = len(a); block = int(c["block_size"])
    if not n or block < 1 or 64 % block:
        raise ValueError("Invalid size/block")
    # Every accepted potential has magnitude <= n * MAX_PIXEL_COST.  Check the
    # pairwise-addition bound in Python integers BEFORE any int64 conversion.
    # Aggregated objectives below use Python integers as n potential terms need
    # not have the same safe bound as a single pairwise addition.
    if n > int(np.iinfo(np.int64).max) // (2 * MAX_PIXEL_COST):
        raise ValueError("Certificate too large for safe int64 pairwise arithmetic")
    for key in ["lower", "values"]:
        if np.asarray(c[key]).shape != (n, n) or not np.issubdtype(c[key].dtype, np.integer):
            raise ValueError(f"Invalid {key}")
    if c["known"].shape != (n, n) or c["known"].dtype != bool:
        raise ValueError("Invalid known mask")
    p = np.asarray(c["assignment"])
    if p.shape != (n,) or not np.issubdtype(p.dtype, np.integer) or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("Assignment is not a permutation")
    for key in ["u", "v"]:
        if c[key].shape != (n,) or not np.issubdtype(c[key].dtype, np.integer):
            raise ValueError(f"Invalid {key}")
        if any(abs(int(x)) > n * MAX_PIXEL_COST for x in c[key]):
            raise ValueError("Dual potential exceeds protocol integer range")
        c[key] = c[key].astype(np.int64, copy=False)
    for key in ["lower", "values"]:
        if np.any(c[key] < 0) or np.any(c[key] > MAX_PIXEL_COST):
            raise ValueError("Cost exceeds canonical pixel range")
        c[key] = c[key].astype(np.int64, copy=False)
    p = p.astype(np.int64, copy=False)
    # Independently accumulate block inequalities; use integer ceiling division.
    base = np.zeros((n, n), dtype=np.int64)
    for x in range(0, 64, block):
        for y in range(0, 64, block):
            aa = a[:, x:x + block, y:y + block].sum((1, 2), dtype=np.int64)
            bb = b[:, x:x + block, y:y + block].sum((1, 2), dtype=np.int64)
            dd = aa[:, None] - bb[None, :]
            base += (dd * dd + block * block - 1) // (block * block)
    rr, cc = np.nonzero(c["known"])
    for start in range(0, len(rr), 64):
        r, s = rr[start:start + 64], cc[start:start + 64]
        d = a[r].astype(np.int64) - b[s].astype(np.int64)
        exact = (d * d).sum((1, 2), dtype=np.int64)
        if not np.array_equal(exact, c["values"][r, s]):
            raise ValueError("Incorrect claimed exact edge cost")
        if np.any(base[r, s] > exact):
            raise ValueError("Block lower-bound violation")
        base[r, s] = exact
    if not np.array_equal(base, c["lower"]):
        raise ValueError("Lower matrix does not match available evidence")
    if not c["known"][np.arange(n), p].all():
        raise ValueError("Selected edges are not all exact")
    if np.any(c["u"][:, None] + c["v"][None, :] > base):
        raise ValueError("Infeasible dual potentials")
    selected = c["values"][np.arange(n), p]
    if not np.array_equal(c["u"] + c["v"][p], selected):
        raise ValueError("Complementary slackness failure")
    primal = sum(int(x) for x in selected)
    dual = sum(int(x) for x in c["u"]) + sum(int(x) for x in c["v"])
    if primal != dual:
        raise ValueError("Nonzero primal-dual gap")
    return {"verified": True, "n": n, "objective": primal, "duality_gap": 0,
            "checked_exact_edges": len(rr), "claim": "optimal objective; matching identity need not be unique"}


def verify_file(path):
    with np.load(path, allow_pickle=False) as z:
        return verify({k: z[k] for k in z.files})
