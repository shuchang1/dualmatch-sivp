"""Full integer reference, uninstrumented product checker, and per-edge replay."""
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np

from common import HERE, MAX_COST, PROTOCOL, RESEARCH, ROOT, sha256

sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(ROOT / "code" / "DualMatch"))
from matrix import fit
from threshold import ThresholdVerifier


def compile_library(source, library):
    library = library.with_name(f"{library.stem}-{sha256(source)[:16]}{library.suffix}")
    if not library.exists():
        subprocess.run(["g++", "-std=c++17", "-O3", "-mavx2", "-shared", "-fPIC",
                        str(source), "-o", str(library)], check=True, timeout=60)
    return ctypes.CDLL(str(library))


def bind(library, name, argtypes, result):
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = result
    return function


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"The frozen native implementation changed at {old}")
    return source.replace(old, new)


class Checkers:
    def __init__(self, blocks, cache, trace=False):
        self.verifiers = {}
        self.tracers = {}
        source = (RESEARCH / "threshold.cpp").read_text()
        wrapper = (RESEARCH / "threshold.py").read_text()
        for block in blocks:
            block_source = replace_once(source, "constexpr int stripe = 256;",
                                        f"constexpr int stripe = {block};")
            variant = cache / f"block-{block}"
            variant.mkdir(parents=True, exist_ok=True)
            if block == 256:
                self.verifiers[block] = ThresholdVerifier(cache)
            else:
                (variant / "threshold.cpp").write_text(block_source)
                (variant / "threshold.py").write_text(wrapper)
                spec = importlib.util.spec_from_file_location(f"threshold_{block}", variant / "threshold.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.verifiers[block] = module.ThresholdVerifier(cache)
            if trace:
                traced = replace_once(block_source, "int allow_partial) {",
                                      "int allow_partial, int32_t* edge_pixels) {")
                traced = replace_once(
                    traced, "            if (!selected && allow_partial && threshold <= 0) continue;",
                    """            auto& read = edge_pixels[int64_t(i) * n + j];
            read = 0;
            if (!selected && allow_partial && threshold <= 0) continue;""",
                )
                traced = replace_once(traced, "comparisons += stripe;", "comparisons += stripe;\n                read += stripe;")
                trace_source = variant / "trace.cpp"
                trace_source.write_text(traced)
                library = compile_library(trace_source, variant / "trace.so")
                pointer = ctypes.c_void_p
                self.tracers[block] = bind(library, "check_thresholds",
                                           (pointer, pointer, ctypes.c_int, pointer, pointer, pointer,
                                            ctypes.c_int, pointer),
                                           ctypes.c_int64)

    def trace(self, cert, block):
        n = len(cert["a"])
        reads = np.full((n, n), -1, dtype=np.int32)
        a, b = (np.ascontiguousarray(cert[key], dtype=np.uint8) for key in ("a", "b"))
        assignment, u, v = (np.ascontiguousarray(cert[key], dtype=np.int64) for key in ("assignment", "u", "v"))
        work = self.tracers[block](a.ctypes.data, b.ctypes.data, n, assignment.ctypes.data,
                                   u.ctypes.data, v.ctypes.data, 1, reads.ctypes.data)
        if work < 0 or np.any(reads < 0) or int(reads.sum()) != work:
            raise AssertionError("Invalid native exit trace")
        return reads


class IntegerReference:
    def __init__(self, cache):
        cache.mkdir(parents=True, exist_ok=True)
        library = compile_library(HERE / "reference.cpp", cache / "integer-reference.so")
        pointer = ctypes.c_void_p
        self.native_cost = bind(library, "integer_costs", (pointer, pointer, ctypes.c_int, pointer, pointer), None)
        self.native_assignment = bind(library, "integer_assignment", (pointer, ctypes.c_int, pointer, pointer, pointer), None)

    def costs(self, a, b, *, trace=False):
        n = len(a)
        costs = np.empty((n, n), dtype=np.int64)
        prefixes = np.empty((n, n, 64), dtype=np.int32) if trace else None
        self.native_cost(a.ctypes.data, b.ctypes.data, n, prefixes.ctypes.data if trace else None, costs.ctypes.data)
        return costs, prefixes

    def optimal(self, costs):
        n = len(costs)
        assignment, u, v = [np.empty(n, dtype=np.int64) for _ in range(3)]
        self.native_assignment(costs.ctypes.data, n, assignment.ctypes.data, u.ctypes.data, v.ctypes.data)
        rows = np.arange(n)
        if not np.array_equal(np.sort(assignment), rows):
            raise AssertionError("Integer reference produced a non-permutation")
        slack = costs - u[:, None] - v[None, :]
        if np.any(slack < 0) or np.any(slack[rows, assignment] != 0):
            raise AssertionError("Integer reference's primal/dual pair is inconsistent")

        # An alternate optimal permutation exists exactly when the unmatched
        # equality edges, directed toward each column's owner, contain a cycle.
        adjacency = slack[:, assignment] == 0
        adjacency[rows, rows] = False
        remaining = adjacency.sum(axis=0)
        ready = list(np.flatnonzero(remaining == 0))
        visited = 0
        while ready:
            row = ready.pop()
            visited += 1
            successors = np.flatnonzero(adjacency[row])
            remaining[successors] -= 1
            ready.extend(successors[remaining[successors] == 0])
        return assignment, int(costs[rows, assignment].sum()), visited < n


def reference_verdict(cert, costs):
    """Decide acceptance using full integer costs and independent input validation."""
    a, b = cert["a"], cert["b"]
    n = len(a)
    if int(cert["schema"]) != 2:
        return {"accepted": False, "reason": "schema"}
    if a.shape != b.shape or a.shape != (n, 64, 64) or a.dtype != np.uint8 or b.dtype != np.uint8 or not n:
        return {"accepted": False, "reason": "patch_shape_or_dtype"}
    assignment = cert["assignment"]
    if (assignment.shape != (n,) or assignment.dtype.kind not in "iu" or
            set(map(int, assignment)) != set(range(n))):
        return {"accepted": False, "reason": "permutation"}
    for potential in (cert["u"], cert["v"]):
        if potential.shape != (n,) or potential.dtype.kind not in "iu" or any(
            abs(int(value)) > n * MAX_COST for value in potential
        ):
            return {"accepted": False, "reason": "potential"}
    if costs is None or costs.shape != (n, n):
        raise AssertionError("Full integer reference matrix is missing")

    rows = np.arange(n)
    threshold = cert["u"].astype(np.int64)[:, None] + cert["v"].astype(np.int64)[None, :]
    slack = costs - threshold
    selected_slack = slack[rows, assignment]
    objective = int(costs[rows, assignment].sum(dtype=np.int64))
    result = {
        "claimed_objective": sum(map(int, cert["u"])) + sum(map(int, cert["v"])),
        "matching_cost": objective,
        "min_slack": int(slack.min()),
        "max_selected_abs_slack": int(np.abs(selected_slack).max()),
    }
    if np.any(selected_slack):
        return result | {"accepted": False, "reason": "matched_edge_equality"}
    if np.any(slack < 0):
        return result | {"accepted": False, "reason": "off_assignment_inequality"}
    return result | {"accepted": True, "reason": "valid", "objective": objective}


def native_verdict(verifier, cert, partial):
    try:
        result = verifier.verify(cert, partial=partial)
    except ValueError as error:
        return {"accepted": False, "reason": str(error)}
    return {"accepted": True, "objective": result["objective"], "pixel_pairs": result["pixel_pairs"]}


def expected_reads(prefixes, threshold, assigned, block):
    block_step = block // PROTOCOL["reference_block_pixels"]
    checkpoints = prefixes[:, :, block_step - 1::block_step]
    active = (checkpoints[:, :, :-1] < threshold[:, :, None]).sum(axis=2)
    return np.where(assigned, 4096, np.where(threshold <= 0, 0, (active + 1) * block))


def describe_exits(case, cert, costs, prefixes, checkers, block):
    n = len(costs)
    assigned = np.arange(n)[None, :] == cert["assignment"][:, None]
    threshold = cert["u"][:, None] + cert["v"][None, :]
    reads = checkers.trace(cert, block)
    expected = expected_reads(prefixes, threshold, assigned, block)
    if not np.array_equal(reads, expected):
        raise AssertionError((case, block, "independent integer vs native per-edge exits"))
    off = ~assigned
    positive = off & (threshold > 0)
    slack = (costs - threshold)[off]
    off_costs, off_reads = costs[off], reads[off]
    bands = np.select(
        [slack == 0, 16 * slack <= off_costs, 4 * slack <= off_costs,
         2 * slack <= off_costs, 4 * slack <= 3 * off_costs, slack < off_costs],
        list(range(6)), default=6,
    )
    base = {key: case[key] for key in ("case", "corpus", "unit", "n")}
    hist = [
        base | {"block": block, "edge_type": label, "exit_pixel": pixels, "edge_count": int(count)}
        for label, pixels, count in (
            ("selected", 4096, n),
            ("negative", 0, np.count_nonzero(off & (threshold < 0))),
            ("zero", 0, np.count_nonzero(off & (threshold == 0))),
            *(("positive", i, np.count_nonzero(positive & (reads == i))) for i in range(block, 4097, block)),
        )
    ]
    strata = []
    for i, label in enumerate(PROTOCOL["slack_ratio_strata"]):
        for sign, sign_name in ((-1, "negative"), (0, "zero"), (1, "positive")):
            mask = (bands == i) & (np.sign(threshold[off]) == sign)
            exits = off_reads[mask]
            strata.append(base | {"block": block, "slack_over_cost": label, "threshold_sign": sign_name,
                                  "edge_count": len(exits), "pixel_pairs": int(exits.sum()),
                                  "full_edges": int(np.count_nonzero(exits == 4096))})
    return int(reads.sum()), hist, strata


def produce(a, b):
    return fit(a, b, "dense_threshold", None)
