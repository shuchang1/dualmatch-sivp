"""Replay accepted DualMatch certificates with independent, counterbalanced measurements."""

import argparse
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_info

from replay import (
    Archive, BLOCKS, CONFIG, HERE, Kernels, METHODS, PIXELS, Rows, ScalarReference, audit_cases,
    audit_controls, base_row, build, check_equal, exact_and_trace, now, ordered, prepare, produce,
    read_plan, save_json, sha256, stable_rng, validate_build, validate_result, wanted_pairs,
)
from run import cpu_ticks


class CoreLoad:
    def __init__(self, cpu):
        self.cpu = cpu
        self.topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        siblings = (self.topology / "thread_siblings_list").read_text().strip()
        self.sibling, = set(map(int, siblings.split(","))) - {cpu}
        self.tick_hz = os.sysconf("SC_CLK_TCK")
        self.limit = CONFIG["max_observed_background_fraction"]
        self.started = None
        self.flagged_windows = 0

    def snapshot(self):
        return time.monotonic(), cpu_ticks(self.cpu), cpu_ticks(self.sibling), time.process_time()

    def wait_until_quiet(self):
        for _ in range(15):
            start = self.snapshot()
            time.sleep(2)
            _, target, sibling, _ = self.snapshot()
            target_fraction = (target[0] - start[1][0]) / max(1, target[1] - start[1][1])
            sibling_fraction = (sibling[0] - start[2][0]) / max(1, sibling[1] - start[2][1])
            if max(target_fraction, sibling_fraction) <= self.limit:
                self.initial = {"target_active_fraction": target_fraction, "sibling_active_fraction": sibling_fraction}
                self.last = self.snapshot()
                self.started = self.last[0]
                print(f"CPU {self.cpu}, sibling {self.sibling}, quiet before timing: "
                      f"target={target_fraction:.1%}, sibling={sibling_fraction:.1%}", flush=True)
                return
            print(f"Waiting for CPU {self.cpu} and sibling {self.sibling} to be quiet: "
                  f"target={target_fraction:.1%}, sibling={sibling_fraction:.1%}", flush=True)
        raise RuntimeError(f"CPU {self.cpu} or its sibling stayed busy")

    def sample(self, log, index, *, force=False):
        if not force and time.monotonic() - self.last[0] < CONFIG["load_window_s"]:
            return
        current = self.snapshot()
        before, target_before, sibling_before, process_before = self.last
        timestamp, target, sibling, process = current
        span = timestamp - before
        target_seconds = (target[0] - target_before[0]) / self.tick_hz
        worker_seconds = process - process_before
        sibling_ticks = sibling[1] - sibling_before[1]
        sibling_fraction = (sibling[0] - sibling_before[0]) / sibling_ticks if sibling_ticks else 0.0
        other_fraction = max(0, target_seconds - worker_seconds) / span
        flagged = span >= 1 and max(sibling_fraction, other_fraction) > self.limit
        self.flagged_windows += flagged
        log.append({"cpu": self.cpu, "sibling": self.sibling, "start_s": before - self.started,
                    "duration_s": span, "through_case": index, "sibling_active_fraction": sibling_fraction,
                    "target_active_s": target_seconds, "worker_cpu_s": worker_seconds,
                    "estimated_other_fraction": other_fraction, "above_background_limit": int(flagged)})
        self.last = current

    def metadata(self):
        return {
            "cpu": self.cpu, "sibling": self.sibling,
            "socket": int((self.topology / "physical_package_id").read_text()),
            "core": int((self.topology / "core_id").read_text()),
            "pre_start_load": self.initial,
            "flagged_windows": self.flagged_windows,
            "flag_threshold": self.limit,
        }


def affinity(expected_cpu):
    assert os.sched_getaffinity(0) == {expected_cpu}, os.sched_getaffinity(0)
    pools = threadpool_info()
    assert all(pool["num_threads"] == 1 for pool in pools), pools
    with Path("/proc/cpuinfo").open() as info:
        model = next(line.split(":", 1)[1].strip() for line in info if line.startswith("model name"))
        assert "avx2" in next(line.split(":", 1)[1].split() for line in info if line.startswith("flags"))
    return {
        "cpu_model": model, "threadpools": pools, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "host": platform.node(),
        "platform": platform.platform(), "timer": "time.perf_counter_ns",
    }


def timed_verify(checker, cert):
    start = time.perf_counter_ns()
    verdict = checker.verify(cert)
    elapsed = time.perf_counter_ns() - start
    return verdict, elapsed


def timed_pipeline(checker, cert, context):
    start = time.perf_counter_ns()
    report, made = produce(cert["a"], cert["b"])
    produced = time.perf_counter_ns()
    verdict = checker.verify(made)
    stop = time.perf_counter_ns()
    n = len(cert["a"])
    assert report["objective"] == verdict["objective"] and report["evaluated_pairs"] == n * n
    assert report["assignment_calls"] == 1
    assert made["a"] is cert["a"] and made["b"] is cert["b"]
    check_equal(made, cert, context)
    return verdict, {
        "total_ns": stop - start, "producer_ns": produced - start, "pipeline_verify_ns": stop - produced,
        "dense_sse_ms": report["distance_ms"], "assignment_ms": report["assignment_ms"], "dual_ms": report["dual_ms"],
    }


def paired_measurement(output, archive, keys, kernels, cpu, repeats):
    output.mkdir()
    metadata = affinity(cpu)
    mono_start, started = time.monotonic(), now()
    load = CoreLoad(cpu)
    load.wait_until_quiet()
    checkers = kernels.main_checkers()
    with Rows(output / "paired_timings.csv") as log, Rows(output / "core_load.csv") as windows:
        for index, key in enumerate(keys, 1):
            case, saved, cert = archive.load(key)
            needs = wanted_pairs(cert, saved)
            objective, n = saved["objective"], case["n"]
            sample = base_row(case, saved) | {"cpu": cpu}
            method_order = {}
            for scope in ("verification_only", "production_inclusive"):
                method_order[scope] = ordered(METHODS, "p0-mode-order", cpu, key, scope)
                for _ in range(CONFIG["warmups_per_method"]):
                    for method in method_order[scope]:
                        checker = checkers[method]
                        context = (key, "warmup", scope, method)
                        if scope == "verification_only":
                            verdict = checker.verify(cert)
                        else:
                            verdict, _ = timed_pipeline(checker, cert, context)
                        validate_result(verdict, objective, needs[method], n, context)

            for repeat in range(repeats):
                by_method = {method: {} for method in METHODS}
                for scope, base_order in method_order.items():
                    order = base_order if repeat % 2 == 0 else base_order[::-1]
                    for rank, method in enumerate(order):
                        checker = checkers[method]
                        context = (key, repeat, scope, method)
                        if scope == "verification_only":
                            verdict, elapsed = timed_verify(checker, cert)
                            by_method[method].update(verify_ns=elapsed, verify_order=rank)
                        else:
                            verdict, latency = timed_pipeline(checker, cert, context)
                            by_method[method].update(latency, total_order=rank, produced_certificate_matches=1)
                        validate_result(verdict, objective, needs[method], n, context)

                row = sample | {"repeat": repeat}
                for method in METHODS:
                    reads = needs[method]
                    metrics = by_method[method] | {"verify_pixel_pairs": reads, "verify_input_byte_reads": reads * 2}
                    row.update({f"{method}_{name}": value for name, value in metrics.items()})
                log.append(row)

            load.sample(windows, index, force=index == len(keys))
            if index % 50 == 0 or index == len(keys):
                print(f"P0 CPU {cpu}: {index}/{len(keys)} accepted cases, {index * repeats} timed pairs", flush=True)

    save_json(output / "complete.json", metadata | load.metadata() | {
        "start": started, "end": now(), "elapsed_s": time.monotonic() - mono_start,
        "cases": len(keys), "repeats": repeats, "paired_rows": len(keys) * repeats, "violations": 0,
        "binary_sha256": sha256(HERE / "build" / "checker.so"),
        "timings_sha256": sha256(output / "paired_timings.csv"), "load_sha256": sha256(output / "core_load.csv"),
    })


def block_measurement(output, archive, keys, kernels, scalar, cpu, repeats):
    output.mkdir()
    traces = output / "traces"
    traces.mkdir()
    metadata = affinity(cpu)
    mono_start, started = time.monotonic(), now()
    load = CoreLoad(cpu)
    load.wait_until_quiet()
    with Rows(output / "block_timings.csv") as log, Rows(output / "core_load.csv") as windows:
        for index, key in enumerate(keys, 1):
            case, saved, cert = archive.load(key)
            assigned, threshold, first, traced = exact_and_trace(cert, kernels, scalar)
            counts = {block: int(traced[block].sum()) for block in BLOCKS}
            assert counts[256] == saved["work"]["256"], key
            assert [counts[block] for block in BLOCKS] == sorted(counts.values()), key
            data = {"first_positive_crossing": first, "assigned": assigned, "threshold": threshold}
            data.update({f"checked_pixels_{block}": traced[block] for block in BLOCKS})
            path = traces / f"{key}.npz"
            np.savez_compressed(path, **data)
            sample = base_row(case, saved) | {"cpu": cpu, "trace_sha256": sha256(path)}
            objective, n = saved["objective"], case["n"]
            initial_order = ordered(BLOCKS, "p1-mode-order", cpu, key)
            for _ in range(CONFIG["warmups_per_method"]):
                for block in initial_order:
                    result = kernels.threshold[block].verify(cert)
                    validate_result(result, objective, counts[block], n, (key, block, "warmup"))

            for repeat in range(repeats):
                offset = repeat % len(BLOCKS)
                order = initial_order[offset:] + initial_order[:offset]
                rows = []
                for rank, block in enumerate(order):
                    checker = kernels.threshold[block]
                    verdict, elapsed = timed_verify(checker, cert)
                    validate_result(verdict, objective, counts[block], n, (key, block, repeat))
                    rows.append(sample | {"repeat": repeat, "block": block, "order": rank, "verify_ns": elapsed,
                                          "verify_pixel_pairs": counts[block]})
                for row in rows:
                    log.append(row)
            load.sample(windows, index, force=index == len(keys))
    save_json(output / "complete.json", metadata | load.metadata() | {
        "start": started, "end": now(), "elapsed_s": time.monotonic() - mono_start,
        "cases": len(keys), "repeats": repeats, "records": len(keys) * repeats * len(BLOCKS), "violations": 0,
        "binary_sha256": sha256(HERE / "build" / "checker.so"),
        "timings_sha256": sha256(output / "block_timings.csv"), "load_sha256": sha256(output / "core_load.csv"),
    })
    print(f"P1 CPU {cpu}: {len(keys)} accepted cases, {repeats} repeats at each of {len(BLOCKS)} checkpoints",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "audit", "p0", "p1"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu", type=int, choices=CONFIG["server_cpus"], default=CONFIG["sensitivity_cpu"])
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare":
        build()
        prepare(args.output)
        return

    affinity(args.cpu)
    validate_build()
    archive = Archive()
    plan = read_plan(HERE / "case-plan.json", archive)
    kernels = Kernels()
    keys = plan["pilot"] if args.pilot else plan["p0"][str(args.cpu)]
    if args.phase == "audit":
        args.output.mkdir()
        scalar = ScalarReference()
        audit_controls(args.output / "controls", kernels, scalar)
        audit_cases(args.output, archive, keys, plan, kernels, scalar)
    elif args.phase == "p0":
        repeats = CONFIG["pilot_repeats"] if args.pilot else CONFIG["paired_repeats"]
        paired_measurement(args.output, archive, keys, kernels, args.cpu, repeats)
    else:
        assert args.cpu == CONFIG["sensitivity_cpu"]
        repeats = CONFIG["pilot_repeats"] if args.pilot else CONFIG["block_repeats"]
        block_measurement(args.output, archive, plan["pilot"] if args.pilot else plan["p1"],
                          kernels, ScalarReference(), args.cpu, repeats)


if __name__ == "__main__":
    main()

