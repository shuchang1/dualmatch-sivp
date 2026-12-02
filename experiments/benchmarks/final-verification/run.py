"""Run complete CPU-pinned paired batches into a fresh output directory."""
import argparse
import csv
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import monotonic, perf_counter_ns, process_time, sleep
import traceback

import numpy as np
import scipy
from PIL import __version__ as pillow_version
from threadpoolctl import threadpool_info

from cases import confirmation, development, fixture, fixtures, read_stereo, rng
from core import (
    BASELINES, CANDIDATES, CHECKERS, HERE, MAX_COST, MAX_N, METHODS, PRODUCERS, ROOT, SOURCE_PATHS,
    Kernels, array_digest, check_against_matrix, digest, independent_audit,
)

CONFIG = json.loads((HERE / "config.json").read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def read_cpu(cpu):
    for line in Path("/proc/stat").read_text().splitlines():
        label, *fields = line.split()
        if label == f"cpu{cpu}":
            user, nice, system, idle, wait, irq, softirq, steal = map(int, fields[:8])
            active = user + nice + system + irq + softirq + steal
            return active, active + idle + wait
    raise ValueError(f"Missing kernel stats for CPU {cpu}")


class Load:
    def __init__(self, cpu):
        self.cpu = cpu
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        sibling, = set(map(int, (topology / "thread_siblings_list").read_text().split(","))) - {cpu}
        self.sibling = sibling
        self.socket = int((topology / "physical_package_id").read_text())
        self.frequency = topology.parent / "cpufreq" / "scaling_cur_freq"
        self.tick_hz = os.sysconf("SC_CLK_TCK")
        self.windows = []
        self.previous = None

    def snapshot(self):
        return monotonic(), process_time(), read_cpu(self.cpu), read_cpu(self.sibling)

    @staticmethod
    def fraction(before, after):
        return (after[0] - before[0]) / max(1, after[1] - before[1])

    def wait(self):
        for _ in range(12):
            before = self.snapshot()
            sleep(2)
            after = self.snapshot()
            active = [self.fraction(before[i], after[i]) for i in (2, 3)]
            if max(active) <= CONFIG["load_limit"]:
                self.previous = after
                return active
        raise RuntimeError(f"CPU {self.cpu}/{self.sibling} did not settle")

    def record(self, case, flush=False):
        current = self.snapshot()
        age = current[0] - self.previous[0]
        if age < 2 and not flush:
            return
        worker = current[1] - self.previous[1]
        active = (current[2][0] - self.previous[2][0]) / self.tick_hz
        other = max(0, active - worker) / max(age, 1e-9)
        sibling = self.fraction(self.previous[3], current[3])
        frequency = int(self.frequency.read_text()) if self.frequency.exists() else None
        self.windows.append({"through_case": case, "seconds": age, "frequency_khz": frequency,
                             "worker_cpu_seconds": worker, "target_other_fraction": other,
                             "sibling_active_fraction": sibling,
                             "flagged": age >= 1 and max(other, sibling) > CONFIG["load_limit"]})
        self.previous = current


def order(members, key, cycle, scope):
    base = list(members)
    rng(CONFIG["order_seed"], key, scope).shuffle(base)
    offset = cycle % len(base)
    return base[offset:] + base[:offset]


def timer(kernels, a, b, locations, method, producer):
    start = perf_counter_ns()
    cert, costs, form_ns, solve_ns = kernels.produce(a, b, producer)
    produced = perf_counter_ns()
    verdict = None
    if method in CHECKERS:
        verdict = kernels.checkers[method].verify(cert)
    elif method == "cached":
        verdict = {"objective": check_against_matrix(cert, costs)}
    elif method != "producer_only":
        raise ValueError(method)
    verified = perf_counter_ns()
    if locations is not None:
        coordinates = np.column_stack((locations[0], locations[1][cert["assignment"]]))
        assert len(coordinates) == len(a)
    consumed = perf_counter_ns()
    return cert, costs, verdict, {"form_ns": form_ns, "solve_ns": solve_ns,
                                   "producer_ns": produced - start,
                                   "pipeline_verify_ns": verified - produced,
                                   "total_ns": verified - start, "consumer_ns": consumed - verified}


def fixture_checks(kernels):
    rows = []
    identity = np.arange(2)
    a = np.zeros((2, 64, 64), dtype=np.uint8)
    b = np.full_like(a, 255)
    p = {"a": a, "b": b, "assignment": identity, "u": np.full(2, MAX_COST, dtype=np.int64),
         "v": np.zeros(2, dtype=np.int64), "schema": 2}
    peak_u = np.full(2, 2 * MAX_COST, dtype=np.int64)
    low_v = np.full(2, -MAX_COST, dtype=np.int64)
    variants = {
        "max_sse": (p, True, False),
        "max_valid_shift": (p | {"u": peak_u, "v": low_v}, True, False),
        "max_sse_strict_tie": (p, False, True),
        "max_sse_selected_one_low": (p | {"u": p["u"] - 1}, False, False),
        "max_sse_selected_one_high": (p | {"u": p["u"] + 1}, False, False),
        "oversized_int64": (p | {"u": np.full(2, np.iinfo(np.int64).max)}, False, False),
        "oversized_uint64": (p | {"v": np.full(2, np.iinfo(np.uint64).max, dtype=np.uint64)}, False, False),
        "float_potentials": (p | {"u": p["u"].astype(float)}, False, False),
        "permutation_duplicate": (p | {"assignment": np.zeros(2, dtype=np.int64)}, False, False),
        "permutation_out_of_range": (p | {"assignment": identity + 1}, False, False),
        "bad_schema": (p | {"schema": 1}, False, False),
        "bad_image_shape": (p | {"a": a[:, :, :63]}, False, False),
        "bad_image_dtype": (p | {"a": a.astype(np.int16)}, False, False),
    }
    for kind in ("near_equal", "positive_all_tie", "balanced_all_tie", "zero_tie"):
        xa, xb, _ = fixture(kind, 2)
        proof, _, _, _ = kernels.produce(xa, xb, "simd_integer")
        variants[kind] = (proof, True, False)
        strict_pass = kind == "near_equal"
        variants[kind + "_strict"] = (proof, strict_pass, True)
        exact, objective = independent_audit(kernels, xa, xb)
        assert check_against_matrix(proof, exact) == objective
    # A single off-assignment inequality fails by one while the matched
    # equalities stay exact. A pixel change at the end tests completion.
    pixel = a.copy()
    pixel[0, -1, -1], pixel[1, -1, -1] = 3, 4
    proof, _, _, _ = kernels.produce(pixel, pixel.copy(), "simd_integer")
    variants["one_above_off_edge"] = (proof | {"u": np.array([2, 0]), "v": np.array([-2, 0])}, False, False)
    variants["exact_off_edge_equality"] = (proof | {"u": np.array([1, 0]), "v": np.array([-1, 0])}, True, False)

    for name, (cert, wanted, strict) in variants.items():
        for method, checker in kernels.checkers.items():
            try:
                actual = checker.verify(cert, strict=strict)
            except ValueError:
                actual = None
            assert (actual is not None) == wanted, (name, method, wanted)
            rows.append({"fixture": name, "method": method, "strict": strict, "accept": wanted,
                         "pairs": None if actual is None else actual["pixel_pairs"]})

    subtle = a[0].copy()
    subtle[-1, -1] = 1
    staggered = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
    for name, x, y in (("ceil", a[0], subtle), ("ceiling_width", a[0], b[0]),
                       ("equal_sum", *fixture("balanced_all_tie", 1)[:2]),
                       ("varied_tiles", staggered, np.ascontiguousarray(staggered.T))):
        x, y = x.reshape(64, 64), y.reshape(64, 64)
        delta = x.astype(np.int64) - y
        sums = delta.reshape(8, 8, 8, 8).sum(axis=(1, 3))
        scalar = (int(np.square(sums).sum()) + 63) // 64
        assert kernels.bound(x.ctypes.data, y.ctypes.data) == scalar <= int(np.square(delta).sum()), name
        rows.append({"fixture": name, "group_bound": scalar})
    assert MAX_N**2 * 4096 <= 2**63 - 1 < (MAX_N + 1)**2 * 4096
    return rows


def locked_inputs(args):
    if args.phase not in {"confirm", "memory"}:
        return args.producer, None
    path = ROOT / "finalization/PROTOCOL_LOCK.json"
    if not args.protocol_sha256 or digest(path) != args.protocol_sha256:
        raise ValueError("Confirm the SHA-256 of the frozen protocol before opening the stereo archive")
    lock = json.loads(path.read_bytes())
    assert digest(path.with_suffix(".md")) == lock["prose_sha256"]
    assert {name: digest(ROOT / name) for name in SOURCE_PATHS} == lock["source_sha256"]
    assert lock["candidate"] in CANDIDATES and lock["baseline"] in BASELINES
    assert tuple(lock["methods"]) == METHODS and lock["producer"] in PRODUCERS
    return lock["producer"], lock


def load_cases(args, output):
    if args.phase in {"producers", "develop"}:
        cases = list(development(args.data, CONFIG))
        assert len(cases) == 108
    elif args.phase == "ties":
        cases = list(fixtures())
    else:
        images, sources = read_stereo(args.data, CONFIG)
        save(output / "sources.json", sources)
        cases = list(confirmation(images, sources, CONFIG))
        assert len(cases) == 189
        if args.build == "O2":
            cases = [case for case in cases if case.seed == CONFIG["band_seeds"][0]]
            assert len(cases) == 63
    keys = {case.key for case in cases}
    assert len(keys) == len(cases)
    rng(CONFIG["order_seed"], args.phase, args.build).shuffle(cases)
    return cases


def timed_case(kernels, case, phase, producer, writer):
    a, b, locations = case.extract()
    n = len(a)
    assert n == case.n and a.shape == b.shape == (n, 64, 64) and a.dtype == b.dtype == np.uint8
    assert a.flags.c_contiguous and b.flags.c_contiguous
    exact, optimum = independent_audit(kernels, a, b)
    cert, produced_costs, _, _ = kernels.produce(a, b, producer)
    assert np.array_equal(exact, produced_costs) and check_against_matrix(cert, exact) == optimum
    p = cert["assignment"]
    witness_hash = array_digest(p, cert["u"], cert["v"])
    info = {"case": case.key, "scene": case.scene, "family": case.family, "n": n, "seed": case.seed,
            "input_sha256": array_digest(a, b) if locations is None else array_digest(a, b, *locations),
            "witness_sha256": witness_hash, "objective": optimum}
    if phase == "producers":
        for name in PRODUCERS:
            trial, costs, _, _ = kernels.produce(a, b, name)
            assert np.array_equal(exact, costs) and check_against_matrix(trial, exact) == optimum
        for cycle in range(CONFIG["cycles"]):
            for rank, name in enumerate(order(PRODUCERS, case.key, cycle, "produce")):
                start = perf_counter_ns()
                trial, costs, form_ns, solve_ns = kernels.produce(a, b, name)
                elapsed = perf_counter_ns() - start
                assert np.array_equal(exact, costs) and check_against_matrix(trial, exact) == optimum
                writer.writerow(info | {"cycle": cycle, "rank": rank, "method": name, "producer": name,
                                        "total_ns": elapsed, "form_ns": form_ns, "solve_ns": solve_ns})
        return info

    reads = {}
    for method in CHECKERS:
        verdict = kernels.checkers[method].verify(cert)
        assert verdict["objective"] == optimum
        reads[method] = verdict["pixel_pairs"]
    for method in METHODS:
        warm, _, _, _ = timer(kernels, a, b, locations, method, producer)
        assert np.array_equal(warm["assignment"], p)
    trace = {method: kernels.trace(cert, method) for method in CHECKERS}
    if locations is not None:
        info["geometry"] = case.geometry(locations, p)
    for cycle in range(CONFIG["cycles"]):
        extraction_ns = 0
        if locations is not None:
            start = perf_counter_ns()
            fresh_a, fresh_b, fresh_locations = case.extract()
            extraction_ns = perf_counter_ns() - start
            assert np.array_equal(a, fresh_a) and np.array_equal(b, fresh_b)
            assert all(np.array_equal(x, y) for x, y in zip(locations, fresh_locations))
            a, b, locations = fresh_a, fresh_b, fresh_locations
            cert = cert | {"a": a, "b": b}
        verifier = {}
        for rank, method in enumerate(order(CHECKERS, case.key, cycle, "verify")):
            start = perf_counter_ns()
            observed = kernels.checkers[method].verify(cert)
            elapsed = perf_counter_ns() - start
            assert observed["objective"] == optimum and observed["pixel_pairs"] == reads[method]
            verifier[method] = {"verify_ns": elapsed, "verify_rank": rank, "pixel_pairs": reads[method]}

        for rank, method in enumerate(order(METHODS, case.key, cycle, "pipeline")):
            trial, costs, verdict, times = timer(kernels, a, b, locations, method, producer)
            assert np.array_equal(exact, costs)
            assert array_digest(trial["assignment"], trial["u"], trial["v"]) == witness_hash
            if verdict is not None:
                assert verdict["objective"] == optimum
            row = {k: v for k, v in info.items() if k != "geometry"} | {
                "producer": producer, "method": method, "rank": rank, "cycle": cycle,
                "extract_ns": extraction_ns,
                "workflow_ns": extraction_ns + times["total_ns"] + times["consumer_ns"],
            }
            writer.writerow(row | times | verifier.get(method, {}))
    return info | {"work": trace, "pixel_pairs": reads}


COMMON = ("case", "scene", "family", "n", "seed", "input_sha256", "witness_sha256", "objective",
          "cycle", "rank", "method", "producer", "total_ns", "form_ns", "solve_ns")
TIMING = COMMON + ("producer_ns", "pipeline_verify_ns", "consumer_ns", "extract_ns", "workflow_ns",
                   "verify_rank", "verify_ns", "pixel_pairs")


def memory(args, kernels, cases, producer):
    # Fresh process per method. Reset this process's Linux RSS high-water
    # mark after input preparation to measure the incremental footprint.
    sample = next(case for case in cases if case.key == "Aloe-n128-s1019")
    a, b, locations = sample.extract()
    timer(kernels, a, b, locations, "producer_only", producer)
    status = Path("/proc/self/status")
    rss_before = int(next(line.split()[1] for line in status.read_text().splitlines() if line.startswith("VmRSS:")))
    Path("/proc/self/clear_refs").write_text("5\n")
    timer(kernels, a, b, locations, args.method, producer)
    ns = {line.split()[0][:-1]: int(line.split()[1]) for line in status.read_text().splitlines()
          if line.startswith(("VmRSS:", "VmHWM:"))}
    return {"case": sample.key, "method": args.method, "unit": "KiB", "rss_before": rss_before,
            "rss_after": ns["VmRSS"], "rss_peak": ns["VmHWM"], "projection_scratch_bytes":
            256 * len(a) if args.method == "group" else 0}


def batch(args, output, producer, lock, receipt):
    kernels = Kernels(args.build_dir, args.build)
    receipt.update(binary_sha256=digest(kernels.binary), scalar_sha256=digest(kernels.scalar_binary))
    if args.phase == "audit":
        save(output / "fixtures.json", fixture_checks(kernels))
        return
    cases = load_cases(args, output)
    if args.phase == "memory":
        save(output / "memory.json", memory(args, kernels, cases, producer))
        return

    assert os.sched_getaffinity(0) == {args.cpu}, os.sched_getaffinity(0)
    pools = threadpool_info()
    assert all(pool["num_threads"] == 1 for pool in pools), pools
    if lock:
        assert args.cpu in lock["cpus"] and args.build in {"O3", "O2"}
        if args.build == "O2":
            assert args.cpu == lock["cpus"][0]
    load = Load(args.cpu)
    quiet = load.wait()
    start = monotonic()
    receipt.update(threadpools=pools, cpu=args.cpu, sibling=load.sibling, socket=load.socket,
                   prestart_load=quiet, producer=producer, cases_planned=len(cases), cycles=CONFIG["cycles"])
    cases_done = 0
    with (output / "timings.csv").open("x", newline="", buffering=1) as file, (
        output / "case_audit.jsonl"
    ).open("x", buffering=1) as audit:
        writer = csv.DictWriter(file, fieldnames=COMMON if args.phase == "producers" else TIMING)
        writer.writeheader()
        try:
            for case in cases:
                info = timed_case(kernels, case, args.phase, producer, writer)
                audit.write(json.dumps(info, sort_keys=True) + "\n")
                cases_done += 1
                load.record(case.key, flush=cases_done == len(cases))
                if cases_done % 25 == 0 or cases_done == len(cases):
                    receipt.update(heartbeat=now(), cases_complete=cases_done, through_case=case.key)
                    save(output / "status.json", receipt)
                    print(f"{args.phase} {args.build} CPU {args.cpu}: {cases_done}/{len(cases)}", flush=True)
        except BaseException:
            receipt.update(cases_complete=cases_done, stopped_at_case=case.key)
            raise
        finally:
            save(output / "load.json", load.windows)
            receipt.update(batch_seconds=monotonic() - start, flagged_windows=sum(x["flagged"] for x in load.windows))
    assert receipt["cases_complete"] == len(cases)
    if receipt["flagged_windows"]:
        raise RuntimeError("Timing contention in complete batch. Preserve this batch and rerun unchanged.")
    receipt.update(timings_sha256=digest(output / "timings.csv"), audit_sha256=digest(output / "case_audit.jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "producers", "develop", "ties", "confirm", "memory"))
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--build", default="O3", choices=("O3", "O2", "ubsan"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--producer", choices=PRODUCERS, default="gram_scipy")
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    args.out.mkdir()
    receipt = {"status": "running", "phase": args.phase, "pid": os.getpid(), "start": now(), "argv": sys.argv,
               "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
               "build": args.build, "python": platform.python_version(), "numpy": np.__version__,
               "scipy": scipy.__version__, "pillow": pillow_version, "platform": platform.platform(),
               "run_root": str(args.out.parent)}
    save(args.out / "status.json", receipt)
    try:
        producer, lock = locked_inputs(args)
        if lock:
            receipt["protocol_sha256"] = args.protocol_sha256
        batch(args, args.out, producer, lock, receipt)
    except BaseException as error:
        receipt.update(status="failed", exit_code=1, error=str(error))
        (args.out / "error.txt").write_text(traceback.format_exc())
        raise
    else:
        receipt.update(status="complete", exit_code=0)
    finally:
        receipt["end"] = now()
        save(args.out / "status.json", receipt)


if __name__ == "__main__":
    main()
