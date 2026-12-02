"""Lazy lower-bound assignment; solver receives pixels, never correspondence labels."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from .costs import CostOracle, estimated_cost, lower_bounds

METHODS = ["full_dense", "lazy_edges", "fixed_rows", "fixed_batch", "dualmatch", "dualmatch_v2", "full_dense_fast", "no_gate", "no_row_sharing"]


def dual_from_assignment(lower, assignment):
    """Integer Bellman-Ford potentials, not fictional SciPy dual output."""
    n = len(assignment)
    edges = np.empty_like(lower)
    edges[assignment, :] = lower - lower[np.arange(n), assignment][:, None]
    v = np.zeros(n, dtype=np.int64)
    for _ in range(n):
        new = np.minimum(v, (v[:, None] + edges).min(axis=0))
        if np.array_equal(new, v):
            u = lower[np.arange(n), assignment] - v[assignment]
            if np.any(u[:, None] + v[None, :] > lower):
                raise ArithmeticError("Dual feasibility failure")
            return u, v
        v = new
    raise ArithmeticError("Negative cycle: matching was not lower-bound optimal")


def choose_rows(oracle, pending, visits, profile, cfg, gated):
    maximum = min(int(cfg.get("max_row_batch", 8)), len(pending))
    if not maximum:
        return np.array([], dtype=int)
    if not gated:
        return pending[:maximum]
    if not len(pending) or visits[pending].max(initial=0) < int(cfg.get("min_row_visits", 2)):
        return np.array([], dtype=int)
    # Require evidence of repeated assignment changes before resolving a whole row.
    candidates = []
    for i in pending:
        if visits[i] < int(cfg.get("min_row_visits", 2)):
            continue
        known_values = oracle.values[i, oracle.known[i]]
        if not len(known_values):
            continue
        alternatives = np.count_nonzero(~oracle.known[i] & (oracle.lower[i] <= known_values.min()))
        # An explicit heuristic estimate, not an admissible probability bound.
        pressure = min(alternatives, max(1, int(visits[i])))
        candidates.append((pressure, int(i)))
    candidates.sort(reverse=True)
    best, gain = [], 0.0
    gate = float(cfg.get("cost_gate_multiplier", 1.25))
    for k in sorted(set([1, 2, 4, maximum])):
        chosen = candidates[:min(k, maximum)]
        if not chosen:
            continue
        potential_pairs = sum(x[0] for x in chosen)
        saved = estimated_cost(profile, "edge", potential_pairs)
        cost = estimated_cost(profile, "rows", len(chosen)) * gate
        if saved - cost > gain:
            best, gain = [x[1] for x in chosen], saved - cost
    return np.asarray(best, dtype=int)


def _solve_v2(a, b, method, profile, cfg, deadline=None):
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    start = time.perf_counter()
    oracle = CostOracle(a, b, int(cfg.get("block_size", 8)), full=method == "full_dense")
    n = oracle.n
    bound_seconds = time.perf_counter() - start
    visits = np.zeros(n, dtype=int)
    calls = 0; planning_seconds = 0.0; assignment_seconds = 0.0; fallback = False
    if method == "full_dense":
        oracle.rows(np.arange(n))
    for _ in range(n * n + 2):
        t = time.perf_counter()
        ii, jj = linear_sum_assignment(oracle.lower)
        assignment = np.empty(n, dtype=int); assignment[ii] = jj
        assignment_seconds += time.perf_counter() - t
        calls += 1
        pending = np.flatnonzero(~oracle.known[np.arange(n), assignment])
        if not len(pending):
            break
        if deadline is not None and time.monotonic() >= deadline:
            oracle.rows(np.flatnonzero(~oracle.known.all(axis=1)))
            fallback = True
            continue
        visits[pending] += 1
        t = time.perf_counter()
        rows = np.array([], dtype=int)
        if method == "fixed_rows":
            rows = pending[:int(cfg.get("fixed_row_batch", 4))]
            edge_rows = np.array([], dtype=int)
        elif method == "fixed_batch":
            edge_rows = pending[:int(cfg.get("fixed_edge_batch", 16))]
        elif method in ["dualmatch", "no_gate"]:
            rows = choose_rows(oracle, pending, visits, profile, cfg, method == "dualmatch")
            edge_rows = pending[~np.isin(pending, rows)] if len(rows) else pending
        else:
            edge_rows = pending
        planning_seconds += time.perf_counter() - t
        oracle.rows(rows)
        oracle.edges(edge_rows, assignment[edge_rows])
    else:
        raise RuntimeError("Finite lazy solver failed to terminate")
    search_seconds = time.perf_counter() - start
    t = time.perf_counter(); u, v = dual_from_assignment(oracle.lower, assignment)
    dual_seconds = time.perf_counter() - t
    t = time.perf_counter()
    certificate_block = int(cfg.get("certificate_block_size", oracle.block))
    rebound_start = time.perf_counter()
    base = oracle.base if oracle.base is not None and certificate_block == oracle.block else lower_bounds(oracle.a, oracle.b, certificate_block)
    rebound_seconds = time.perf_counter() - rebound_start
    keep = oracle.known & (base < u[:, None] + v[None, :])
    keep[np.arange(n), assignment] = True
    proof_lower = base.copy(); proof_lower[keep] = oracle.values[keep]
    proof_values = np.zeros_like(oracle.values); proof_values[keep] = oracle.values[keep]
    compact_seconds = time.perf_counter() - t
    objective = int(oracle.values[np.arange(n), assignment].sum(dtype=np.int64))
    result = {
        "method": method, "n": n, "objective": objective,
        "producer_ms": 1000 * (time.perf_counter() - start),
        "search_ms": 1000 * search_seconds, "dual_ms": 1000 * dual_seconds,
        "certificate_compaction_ms": 1000 * compact_seconds, "certificate_edges": int(keep.sum()),
        "certificate_rebound_ms": 1000 * rebound_seconds, "search_block_size": oracle.block,
        "certificate_block_size": certificate_block,
        "bound_ms": 1000 * bound_seconds, "assignment_ms": 1000 * assignment_seconds,
        "planning_ms": 1000 * planning_seconds, "distance_ms": 1000 * oracle.evaluation_seconds,
        "evaluated_pairs": oracle.pair_evaluations, "unique_pairs": int(oracle.known.sum()),
        "edge_calls": oracle.edge_calls, "row_calls": oracle.row_calls,
        "assignment_calls": calls, "budget_fallback": fallback,
    }
    certificate = {"a": oracle.a, "b": oracle.b, "lower": proof_lower,
                   "known": keep, "values": proof_values,
                   "assignment": assignment, "u": u, "v": v,
                   "block_size": np.array(certificate_block), "schema": np.array(1)}
    return result, certificate


def solve(a, b, method, profile, cfg, deadline=None):
    """V3: safe row-minimum witnesses, then bounded work and dense fallback.

    This is adaptive exact computation, not a new assignment objective or solver.
    The v2 method and an equally compact-proof dense baseline remain explicit.
    """
    if method != "dualmatch":
        selected = "dualmatch" if method == "dualmatch_v2" else method
        local = dict(cfg)
        if method == "full_dense_fast":
            selected = "full_dense"
            local["block_size"] = int(cfg.get("adaptive_block_size", 16))
        result, cert = _solve_v2(a, b, selected, profile, local, deadline)
        result["method"] = method
        result["route"] = "v2" if method == "dualmatch_v2" else "baseline"
        result["adaptive_fallback"] = False
        return result, cert
    start = time.perf_counter()
    oracle = CostOracle(a, b, int(cfg.get("adaptive_block_size", 16)))
    n = oracle.n; rr = np.arange(n)
    bound_seconds = time.perf_counter() - start
    planning = 0.; assignment_seconds = 0.; calls = 0
    budget_fallback = deadline is not None and time.monotonic() >= deadline
    assignment = None; route = "dense_fallback"
    # Every row has an exact minimum only when its witness is no larger than
    # every still-unknown edge lower bound. Distinct witnesses prove a matching.
    for _ in range(0 if budget_fallback else int(cfg.get("witness_rounds", 1))):
        t = time.perf_counter(); candidate = np.argmin(oracle.lower, axis=1)
        unique = len(np.unique(candidate)) == n
        planning += time.perf_counter() - t
        if not unique:
            break  # A one-round row witness cannot produce a permutation.
        probe = np.unique(np.linspace(0,n-1,min(4,n),dtype=int))
        oracle.edges(probe, candidate[probe])
        t = time.perf_counter()
        probe_exact = oracle.values[probe,candidate[probe]]
        viable = np.all(oracle.lower[probe] >= probe_exact[:,None])
        planning += time.perf_counter() - t
        if not viable:
            break  # Same one-round decision; skip provably unhelpful remaining probes.
        oracle.edges(rr, candidate)
        t = time.perf_counter()
        exact = oracle.values[rr, candidate]
        proven = np.all(oracle.lower >= exact[:, None], axis=1)
        planning += time.perf_counter() - t
        if np.all(proven):
            assignment = candidate; u = exact.copy(); v = np.zeros(n, np.int64)
            route = "row_witness"; break
        if deadline is not None and time.monotonic() >= deadline:
            budget_fallback = True; break
        # Never spend an unbounded number of repeated assignment solves.
        # Fixed bounded rounds require no hardware profile. The adaptive branch
        # depends only on current lower bounds and actually evaluated pixels.
    if assignment is None:
        budget_fallback = budget_fallback or (deadline is not None and time.monotonic() >= deadline)
        oracle.rows(rr)
        t = time.perf_counter(); ii, jj = linear_sum_assignment(oracle.values)
        assignment = np.empty(n, int); assignment[ii] = jj
        assignment_seconds = time.perf_counter() - t; calls = 1
        t = time.perf_counter(); u, v = dual_from_assignment(oracle.values, assignment)
        dual_seconds = time.perf_counter() - t
    else:
        dual_seconds = 0.
    search_seconds = time.perf_counter() - start
    t = time.perf_counter()
    certificate_block = int(cfg.get("certificate_block_size", oracle.block))
    rebound_start = time.perf_counter()
    base = oracle.base if certificate_block == oracle.block else lower_bounds(oracle.a, oracle.b, certificate_block)
    rebound_seconds = time.perf_counter() - rebound_start
    keep = oracle.known & (base < u[:, None] + v[None, :])
    keep[rr, assignment] = True
    proof_lower = base.copy(); proof_lower[keep] = oracle.values[keep]
    proof_values = np.zeros_like(oracle.values); proof_values[keep] = oracle.values[keep]
    compact = time.perf_counter() - t
    result = dict(method=method, n=n, objective=int(oracle.values[rr, assignment].sum(dtype=np.int64)),
        producer_ms=1000*(time.perf_counter()-start), search_ms=1000*search_seconds,
        dual_ms=1000*dual_seconds, certificate_compaction_ms=1000*compact,
        certificate_edges=int(keep.sum()), certificate_rebound_ms=1000*rebound_seconds,
        search_block_size=oracle.block, certificate_block_size=certificate_block, bound_ms=1000*bound_seconds,
        assignment_ms=1000*assignment_seconds, planning_ms=1000*planning,
        distance_ms=1000*oracle.evaluation_seconds, evaluated_pairs=oracle.pair_evaluations,
        unique_pairs=int(oracle.known.sum()), edge_calls=oracle.edge_calls,
        row_calls=oracle.row_calls, assignment_calls=calls, budget_fallback=budget_fallback,
        adaptive_fallback=route == "dense_fallback", route=route)
    certificate = dict(a=oracle.a,b=oracle.b,lower=proof_lower,known=keep,values=proof_values,
        assignment=assignment,u=u,v=v,block_size=np.array(certificate_block),schema=np.array(1))
    return result, certificate
