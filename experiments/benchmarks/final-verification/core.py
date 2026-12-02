"""Exact checker bindings and shared certificate producers."""
import ctypes
from hashlib import sha256
from math import isqrt
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.extend((str(ROOT / "code/DualMatch"), str(ROOT / "research/DualMatch")))
from dualmatch.costs import dense_cost
from dualmatch.solver import dual_from_assignment
from threshold import MAX_COST, ThresholdVerifier

PRODUCERS = ("gram_scipy", "simd_scipy", "gram_integer", "simd_integer")
CHECKERS = ("full", "published256", "fixed256", "fixed512", "group", "staged")
METHODS = (*CHECKERS, "cached", "producer_only")
CANDIDATES = ("staged", "group")
BASELINES = CHECKERS[:4]
MAX_N = isqrt((2**63 - 1) // 4096)
POINTER = ctypes.c_void_p
CHECK_ARGS = (POINTER, POINTER, ctypes.c_int, POINTER, POINTER, POINTER, ctypes.c_int)
STATS = ("zero_edges", "group_edges", "full_read_off_edges", "reductions")
SOURCE_PATHS = (
    "benchmarks/final-verification/kernels.cpp",
    "benchmarks/final-verification/core.py",
    "benchmarks/final-verification/cases.py",
    "benchmarks/final-verification/run.py",
    "benchmarks/final-verification/report.py",
    "benchmarks/final-verification/config.json",
    "benchmarks/optimized-full-sse/checker.cpp",
    "code/DualMatch/dualmatch/__init__.py",
    "code/DualMatch/dualmatch/costs.py",
    "code/DualMatch/dualmatch/solver.py",
    "research/DualMatch/threshold.py",
    "reports/dualmatch-certificate-supplement/reference.cpp",
)


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def array_digest(*arrays):
    hash_value = sha256()
    for array in arrays:
        hash_value.update(np.ascontiguousarray(array).view(np.uint8))
    return hash_value.hexdigest()


def bind(library, symbol, arguments, result):
    function = getattr(library, symbol)
    function.argtypes = arguments
    function.restype = result
    return function


def compile_library(source, path, *flags):
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        subprocess.run(["g++", "-std=c++17", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
                        *flags, str(source), "-o", str(tmp)], check=True, timeout=60)
        tmp.replace(path)
    return ctypes.CDLL(str(path))


class CheckedKernel(ThresholdVerifier):
    def __init__(self, native):
        self.native = native

    def verify(self, cert, *, partial=True, strict=False):
        if np.ndim(cert["a"]) and len(cert["a"]) > MAX_N:
            raise ValueError("Native pixel-pair count would overflow")
        return super().verify(cert, partial=partial, strict=strict)


class Kernels:
    def __init__(self, build_dir, variant):
        build_dir.mkdir(parents=True, exist_ok=True)
        archived = ROOT / "benchmarks/optimized-full-sse/checker.cpp"
        source = HERE / "kernels.cpp"
        reference = ROOT / "reports/dualmatch-certificate-supplement/reference.cpp"
        tags = {"O3": ("-O3",), "O2": ("-O2",),
                "ubsan": ("-O2", "-fsanitize=undefined", "-fno-sanitize-recover=undefined")}
        self.binary = build_dir / f"kernels-{variant}-{digest(source)[:12]}-{digest(archived)[:12]}.so"
        self.scalar_binary = build_dir / f"scalar-{digest(reference)[:12]}.so"
        library = compile_library(source, self.binary, *tags[variant], "-mavx2")
        scalar = compile_library(reference, self.scalar_binary, "-O2", "-fno-tree-vectorize")
        self.checkers = {}
        self.tracers = {}
        names = {"full": "check_optimized", "published256": "check_threshold_256"}
        for method in CHECKERS:
            self.checkers[method] = CheckedKernel(
                bind(library, names.get(method, f"check_final_{method}"), CHECK_ARGS, ctypes.c_int64)
            )
            if method not in names:
                self.tracers[method] = bind(library, f"trace_final_{method}", (*CHECK_ARGS, POINTER), ctypes.c_int64)
        self.bound = bind(library, "check_group_bound", (POINTER, POINTER), ctypes.c_int)
        self.simd_cost = bind(library, "optimized_costs", (POINTER, POINTER, ctypes.c_int, POINTER), None)
        self.scalar_cost = bind(scalar, "integer_costs", (POINTER, POINTER, ctypes.c_int, POINTER, POINTER), None)
        self.integer_solve = bind(scalar, "integer_assignment", (POINTER, ctypes.c_int, POINTER, POINTER, POINTER), None)

    def costs(self, a, b, style):
        if style == "gram":
            return dense_cost(a, b)
        n = len(a)
        matrix = np.empty((n, n), dtype=np.int64)
        if style == "simd":
            self.simd_cost(a.ctypes.data, b.ctypes.data, n, matrix.ctypes.data)
        elif style == "scalar":
            self.scalar_cost(a.ctypes.data, b.ctypes.data, n, None, matrix.ctypes.data)
        else:
            raise ValueError(style)
        return matrix

    def solve(self, costs, style):
        if style == "scipy":
            _, p = linear_sum_assignment(costs)
            u, v = dual_from_assignment(costs, p)
        elif style == "integer":
            n = len(costs)
            p, u, v = [np.empty(n, dtype=np.int64) for _ in range(3)]
            self.integer_solve(costs.ctypes.data, n, p.ctypes.data, u.ctypes.data, v.ctypes.data)
        else:
            raise ValueError(style)
        return p, u, v

    def produce(self, a, b, producer):
        style, solver = producer.split("_")
        start = perf_counter_ns()
        costs = self.costs(a, b, style)
        formed = perf_counter_ns()
        p, u, v = self.solve(costs, solver)
        cert = {"a": a, "b": b, "assignment": p, "u": u, "v": v, "schema": 2}
        return cert, costs, formed - start, perf_counter_ns() - formed

    def trace(self, cert, method):
        if method not in self.tracers:
            return {}
        a, b, p, u, v = (cert[name].ctypes.data for name in ("a", "b", "assignment", "u", "v"))
        stats = np.zeros(len(STATS), dtype=np.int64)
        pairs = self.tracers[method](a, b, len(cert["a"]), p, u, v, 1, stats.ctypes.data)
        assert pairs == self.checkers[method].verify(cert)["pixel_pairs"]
        return dict(zip(STATS, map(int, stats))) | {"pixel_pairs": pairs}


def check_against_matrix(cert, costs):
    n = len(costs)
    row = np.arange(n)
    p, u, v = (cert[key] for key in ("assignment", "u", "v"))
    if not np.array_equal(np.sort(p), row):
        raise ValueError("Nonpermutation")
    threshold = u[:, None] + v[None, :]
    if np.any(threshold > costs) or np.any(threshold[row, p] != costs[row, p]):
        raise ValueError("Exact matrix rejected the witness")
    return int(costs[row, p].sum())


def independent_audit(kernels, a, b):
    exact = kernels.costs(a, b, "scalar")
    assert all(np.array_equal(exact, kernels.costs(a, b, method)) for method in ("gram", "simd"))
    rows, p = linear_sum_assignment(exact)
    integer_p, u, v = kernels.solve(exact, "integer")
    objective = check_against_matrix({"assignment": integer_p, "u": u, "v": v}, exact)
    assert objective == int(exact[rows, p].sum())
    return exact, objective
