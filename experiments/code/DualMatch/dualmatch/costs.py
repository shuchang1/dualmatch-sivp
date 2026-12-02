"""Canonical integer costs and the real, counted distance computation oracle."""
from __future__ import annotations
import time
import numpy as np


def canonical(patches):
    x = np.asarray(patches)
    if x.dtype != np.uint8 or x.ndim != 3 or x.shape[1:] not in [(65, 65), (64, 64)]:
        raise ValueError("Expected uint8 N x 65 x 65 or canonical N x 64 x 64 patches")
    # floor((65-64)/2)=0: fixed integer-centred crop, not a learned transform.
    return np.ascontiguousarray(x[:, :64, :64])


def block_sums(x, block=8):
    if 64 % block:
        raise ValueError("block must divide 64")
    z = canonical(x).astype(np.int64)
    return z.reshape(len(z), 64 // block, block, 64 // block, block).sum((2, 4)).reshape(len(z), -1)


def lower_bounds(a, b, block=8):
    sa, sb = block_sums(a, block), block_sums(b, block)
    d = sa[:, None, :] - sb[None, :, :]
    k = block * block
    return ((d * d + k - 1) // k).sum(axis=2, dtype=np.int64)


def dense_cost(a, b):
    """Float64 GEMM is exact here: all integer sums are below 2**53."""
    x, y = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    c = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * (x @ y.T)
    if not np.all(c == np.rint(c)) or np.any(c < 0):
        raise ArithmeticError("Unexpected noninteger/negative canonical SSE")
    return c.astype(np.int64)


def paired_cost(a, b, rows, cols):
    rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    result = np.empty(len(rows), dtype=np.int64)
    for start in range(0, len(rows), 128):
        rr, cc = rows[start:start + 128], cols[start:start + 128]
        d = a[rr].reshape(len(rr), -1).astype(np.int32) - b[cc].reshape(len(cc), -1).astype(np.int32)
        result[start:start + len(rr)] = np.einsum("ij,ij->i", d, d, dtype=np.int64)
    return result


class CostOracle:
    def __init__(self, a, b, block=8, full=False):
        self.a, self.b = canonical(a), canonical(b)
        if len(a) != len(b) or not len(a):
            raise ValueError("Only nonempty square assignment is supported")
        self.n = len(a)
        self.known = np.zeros((self.n, self.n), dtype=bool)
        self.values = np.zeros((self.n, self.n), dtype=np.int64)
        self.base = None if full else lower_bounds(a, b, block)
        self.lower = np.zeros_like(self.values) if full else self.base.copy()
        self.block = block
        self.pair_evaluations = 0
        self.edge_calls = 0
        self.row_calls = 0
        self.evaluation_seconds = 0.0

    def edges(self, rows, cols):
        rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
        keep = ~self.known[rows, cols]
        rows, cols = rows[keep], cols[keep]
        if not len(rows):
            return
        start = time.perf_counter()
        val = paired_cost(self.a, self.b, rows, cols)
        self.values[rows, cols] = val
        self.lower[rows, cols] = val
        self.known[rows, cols] = True
        self.pair_evaluations += len(rows)
        self.edge_calls += 1
        self.evaluation_seconds += time.perf_counter() - start

    def rows(self, rows):
        rows = np.unique(np.asarray(rows, dtype=int))
        if not len(rows):
            return
        start = time.perf_counter()
        val = dense_cost(self.a[rows], self.b)
        # A dense row call recomputes already known edges; charge those too.
        self.values[rows] = val
        self.lower[rows] = val
        self.known[rows] = True
        self.pair_evaluations += len(rows) * self.n
        self.row_calls += 1
        self.evaluation_seconds += time.perf_counter() - start


def profile_costs(a, b, repeats=5):
    """Real development-input timings, frozen before the test matrix."""
    n = len(a)
    table = {"n": n, "edge": {}, "rows": {}, "repeats": repeats}
    for k in sorted(set([1, min(4, n), min(16, n), n])):
        rr = np.arange(k); cc = (rr * 7 + 3) % n
        paired_cost(a, b, rr, cc)
        dense_cost(a[:k], b)
        edge, row = [], []
        for _ in range(repeats):
            t = time.perf_counter(); paired_cost(a, b, rr, cc); edge.append(time.perf_counter() - t)
            t = time.perf_counter(); dense_cost(a[:k], b); row.append(time.perf_counter() - t)
        table["edge"][str(k)] = float(np.median(edge))
        table["rows"][str(k)] = float(np.median(row))
    return table


def estimated_cost(table, kind, count):
    if count <= 0:
        return 0.0
    points = sorted((int(k), float(v)) for k, v in table[kind].items())
    if count > points[-1][0]:
        return points[-1][1] * count / points[-1][0]
    return float(np.interp(count, [p[0] for p in points], [p[1] for p in points]))
