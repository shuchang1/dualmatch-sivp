"""Certify frozen cases, measure paired timings, and freeze the development choice."""
import argparse
import csv
from datetime import datetime, timezone
from itertools import product
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_info

from common import HERE, MAX_COST, PROTOCOL, RESEARCH, ROOT, hash_pixels, read_json, save_json, seed, sha256
from audit import Checkers, IntegerReference, describe_exits, native_verdict, produce, reference_verdict


PROOF_KEYS = ("schema", "assignment", "u", "v")


class Rows:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.file = self.path.open("x", newline="", buffering=1)
        self.writer = None
        return self

    def append(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)

    def __exit__(self, *_):
        self.file.close()


def now():
    return datetime.now(timezone.utc).astimezone().isoformat()


def code_hashes():
    paths = [HERE / file for file in ("protocol.json", "common.py", "prepare.py", "reference.cpp", "audit.py", "run.py")]
    paths += [RESEARCH / file for file in ("matrix.py", "threshold.py", "threshold.cpp")]
    paths += [ROOT / "code" / "DualMatch" / "dualmatch" / file for file in ("costs.py", "solver.py", "data.py")]
    paths += [ROOT / "reports" / file for file in ("FREEZE_DualMatch.md", "FREEZE_DualMatch.sha256",
                                                   "PAPER_DRAFT_REVISED.md", "REPRODUCE.md")]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def manifest_for(out, phase):
    path = out / phase / "case_manifest.json"
    manifest = read_json(path)
    assert manifest["phase"] == phase and manifest["protocol_sha256"] == sha256(HERE / "protocol.json")
    assert manifest["prepare_sha256"] == sha256(HERE / "prepare.py")
    selection = None
    if phase == "confirmation":
        selection_path = out / "selection.json"
        selection = read_json(selection_path)
        assert manifest["selection_sha256"] == sha256(selection_path)
        assert selection["code_sha256"] == code_hashes()
    return manifest, selection


def load_input(run, case):
    path = run / case["input"]
    assert sha256(path) == case["input_sha256"]
    with np.load(path, allow_pickle=False) as data:
        a, b = data["a"], data["b"]
        assert hash_pixels(a) == case["a_sha256"] and hash_pixels(b) == case["b_sha256"]
        assert data["ids_a"].tolist() == case["ids_a"] and data["ids_b"].tolist() == case["ids_b"]
    return a, b


def choice_blocks(selection):
    if selection is None:
        return PROTOCOL["development_blocks"]
    return sorted({PROTOCOL["primary_block_pixels"], selection["selected_block_pixels"]})


def affinity():
    cpu, = os.sched_getaffinity(0)
    assert cpu in PROTOCOL["confirmation_cpus"]
    pools = threadpool_info()
    assert all(pool["num_threads"] == 1 for pool in pools), pools
    return cpu, pools


def check_objective(verifier, cert, partial, objective, pixels):
    verdict = verifier.verify(cert, partial=partial)
    if (not verdict["verified"] or verdict["objective"] != objective or verdict["pixel_pairs"] != pixels or
            verdict["full_pixel_pairs"] != 4096 * len(cert["a"]) ** 2):
        raise AssertionError(("Checker mismatch", objective, pixels, verdict))


def fixture_controls(run, cases, reference, checkers, blocks, cache):
    fixtures = run / "controls"
    fixtures.mkdir()
    tests = []

    def register(name, cert, costs, expected, reason, optimum):
        independently = reference_verdict(cert, costs)
        assert independently["accepted"] == expected and independently["reason"] == reason, (name, independently)
        if expected:
            assert independently["objective"] == optimum
        outcomes = {}
        for block, early in product(blocks, (False, True)):
            native = native_verdict(checkers.verifiers[block], cert, early)
            assert native["accepted"] == expected, (name, block, early, native)
            if expected:
                assert native["objective"] == optimum
            outcomes[f"{'threshold' if early else 'full'}_{block}"] = native
        path = fixtures / f"{name}.npz"
        np.savez(path, **cert)
        tests.append({"fixture": name, "expected_accept": expected, "reference": independently,
                      "reference_optimum": optimum, "native": outcomes, "proof": str(path.relative_to(run)),
                      "proof_sha256": sha256(path)})

    def fixture(name):
        return cache[name]

    near, near_cost, near_optimum = fixture("sy-near_equal-n032")
    wrong = near["assignment"].copy()
    wrong[0] = wrong[1]
    register("duplicate_column", near | {"assignment": wrong}, near_cost, False, "permutation", near_optimum)

    wrong = near["assignment"].copy()
    wrong[0] = len(wrong)
    register("out_of_range_column", near | {"assignment": wrong}, near_cost, False, "permutation", near_optimum)

    wrong = near["assignment"].copy()
    wrong[:2] = wrong[1::-1]
    register("nonoptimal_swapped_matching", near | {"assignment": wrong}, near_cost, False,
             "matched_edge_equality", near_optimum)

    u = near["u"].copy()
    u[0] -= 1
    register("matched_threshold_lower_by_one", near | {"u": u}, near_cost, False,
             "matched_edge_equality", near_optimum)

    u, v = near["u"].copy(), near["v"].copy()
    col = int((near["assignment"][0] + 1) % len(u))
    owner = int(np.flatnonzero(near["assignment"] == col)[0])
    shift = int(near_cost[0, col] - u[0] - v[col]) + 1
    v[col] += shift
    u[owner] -= shift
    register("unmatched_threshold_higher_by_one", near | {"u": u, "v": v}, near_cost, False,
             "off_assignment_inequality", near_optimum)

    u = near["u"].copy()
    u[0] = np.iinfo(np.int64).max
    register("oversized_integer_potential", near | {"u": u}, near_cost, False, "potential", near_optimum)
    register("floating_potential", near | {"u": near["u"].astype(np.float64)}, near_cost, False,
             "potential", near_optimum)
    register("patch_dtype", near | {"a": near["a"].astype(np.int16)}, None, False, "patch_shape_or_dtype", None)
    register("patch_shape", near | {"b": near["b"][:, :-1]}, None, False, "patch_shape_or_dtype", None)
    register("wrong_schema", near | {"schema": np.array(3)}, near_cost, False, "schema", near_optimum)

    zero, zero_cost, zero_optimum = fixture("sy-zero_threshold-n032")
    u = np.arange(len(zero["a"]), dtype=np.int64) % 2
    v = np.empty_like(u)
    v[zero["assignment"]] = -u
    register("valid_negative_zero_and_positive_thresholds", zero | {"u": u, "v": v}, zero_cost,
             True, "valid", zero_optimum)
    u = zero["u"].copy()
    u[0] -= 1
    register("negative_threshold_on_selected_zero_edge", zero | {"u": u}, zero_cost,
             False, "matched_edge_equality", zero_optimum)

    for n in PROTOCOL["sizes"]:
        tied, tied_cost, tied_optimum = fixture(f"sy-multiple_optima-n{n:03}")
        alternate = np.roll(tied["assignment"], 1)
        assert not np.array_equal(alternate, tied["assignment"])
        register(f"valid_alternate_optimum_n{n}", tied | {"assignment": alternate}, tied_cost,
                 True, "valid", tied_optimum)
    a = np.zeros((2, 64, 64), dtype=np.uint8)
    b = np.full_like(a, 255)
    maximum_costs, _ = reference.costs(a, b)
    assert np.all(maximum_costs == MAX_COST)
    _, maximum = produce(a, b)
    register("valid_maximum_sse", maximum, maximum_costs, True, "valid", 2 * MAX_COST)
    save_json(run / "controls.json", tests)
    return len(tests)


def certify(out, phase):
    cpu, _ = affinity()
    manifest, selection = manifest_for(out, phase)
    cases = manifest["cases"]
    run = out / phase
    proofs = run / "certificates"
    proofs.mkdir()
    blocks = choice_blocks(selection)
    checkers = Checkers(blocks, out / "build", trace=True)
    reference = IntegerReference(out / "build")
    control_cache = {}
    proof_index = {}
    with Rows(run / "certificate_review.csv") as review, Rows(run / "exits_per_case.csv") as exits, \
            Rows(run / "slack_per_case.csv") as slack:
        for index, case in enumerate(cases, 1):
            case_id = case["case"]
            a, b = load_input(run, case)
            n = len(a)
            report, cert = produce(a, b)
            costs, prefixes = reference.costs(a, b, trace=True)
            alternative, objective, has_tie = reference.optimal(costs)
            independent = reference_verdict(cert, costs)
            assert independent["accepted"] and independent["objective"] == report["objective"] == objective
            same_reference = np.array_equal(cert["assignment"], alternative)
            assert same_reference or has_tie
            fixture = case["unit"]
            if fixture in ("near_equal", "multiple_optima"):
                selected = np.arange(n)[None, :] == cert["assignment"][:, None]
                assert np.all(costs[selected] == 4096)
                assert np.all(costs[~selected] == (4098 if fixture == "near_equal" else 4096))
                assert has_tie == (fixture == "multiple_optima")
            if case_id in ("sy-near_equal-n032", "sy-zero_threshold-n032") or case_id.startswith("sy-multiple_optima-"):
                control_cache[case_id] = (cert, costs, objective)

            proof_path = proofs / f"{case_id}.npz"
            np.savez(proof_path, **{key: cert[key] for key in PROOF_KEYS}, reference_assignment=alternative)
            digest = sha256(proof_path)
            proof_index[case_id] = {"proof_sha256": digest, "objective": objective, "work": {}}
            for block in blocks:
                read, hist_rows, slack_rows = describe_exits(case, cert, costs, prefixes, checkers, block)
                check_objective(checkers.verifiers[block], cert, True, objective, read)
                check_objective(checkers.verifiers[block], cert, False, objective, n * n * 4096)
                proof_index[case_id]["work"][str(block)] = read
                for row in hist_rows:
                    exits.append(row)
                for row in slack_rows:
                    slack.append(row)
            ids_a, ids_b = np.array(case["ids_a"]), np.array(case["ids_b"])
            review.append({"case": case_id, "corpus": case["corpus"], "unit": case["unit"], "n": n,
                           "objective": objective, "assignment_sha256": hash_pixels(cert["assignment"]),
                           "reference_assignment_sha256": hash_pixels(alternative),
                           "reference_cost_matrix_sha256": hash_pixels(costs), "certificate_sha256": digest,
                           "reference_accepted": 1, "native_full_accepted": 1, "native_threshold_accepted": 1,
                           "has_multiple_optima": int(has_tie), "same_reference_indices": int(same_reference),
                           "min_slack": independent["min_slack"], "max_selected_abs_slack": independent["max_selected_abs_slack"],
                           "matched_ids": int(np.count_nonzero(ids_a == ids_b[cert["assignment"]])),
                           "certificate_metadata_bytes": sum(cert[key].nbytes for key in PROOF_KEYS),
                           "certificate_with_pixels_bytes": sum(value.nbytes for value in cert.values())})
            if index % 60 == 0 or index == len(cases):
                print(f"Certified {phase}: {index}/{len(cases)}", flush=True)
    controls = fixture_controls(run, cases, reference, checkers, blocks, control_cache) if phase == "confirmation" else 0
    save_json(run / "proof_manifest.json", {"frozen_at": now(), "cpu": cpu, "cases": proof_index,
                                           "case_manifest_sha256": sha256(run / "case_manifest.json"),
                                           "code_sha256": code_hashes(),
                                           "controls": controls,
                                           "controls_sha256": sha256(run / "controls.json") if controls else None,
                                           "violations": 0})


def cpu_ticks(cpu):
    label = f"cpu{cpu}"
    for row in Path("/proc/stat").read_text().splitlines():
        name, *fields = row.split()
        if name == label:
            vals = list(map(int, fields[:8]))
            return sum(vals) - vals[3] - vals[4], sum(vals)
    raise RuntimeError(f"CPU {cpu} missing from /proc/stat")


def rotate(items, first):
    return items[first:] + items[:first]


def repeat_controls(run, output, proof_manifest, checkers, blocks):
    path = run / "controls.json"
    assert sha256(path) == proof_manifest["controls_sha256"]
    out = []
    for test in read_json(path):
        path = run / test["proof"]
        assert sha256(path) == test["proof_sha256"]
        with np.load(path, allow_pickle=False) as data:
            cert = {key: data[key] for key in data.files}
        for block, early in product(blocks, (False, True)):
            mode = f"{'threshold' if early else 'full'}_{block}"
            verdict = native_verdict(checkers.verifiers[block], cert, early)
            assert verdict == test["native"][mode], (test["fixture"], mode, verdict)
            out.append({"fixture": test["fixture"], "mode": mode, **verdict})
    save_json(output / "control_replay.json", out)


def measure(out, phase):
    cpu, pools = affinity()
    manifest, selection = manifest_for(out, phase)
    run = out / phase
    proof_manifest = read_json(run / "proof_manifest.json")
    assert proof_manifest["case_manifest_sha256"] == sha256(run / "case_manifest.json")
    assert proof_manifest["code_sha256"] == code_hashes()
    cases = sorted(manifest["cases"], key=lambda case: seed("timing-order", case["case"]))
    blocks = choice_blocks(selection)
    checkers = Checkers(blocks, out / "build")
    modes = list(product(blocks, (False, True)))
    repeats = PROTOCOL[f"{phase}_repeats"]
    output = run / f"cpu-{cpu}"
    output.mkdir()
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    cpu_siblings = (topology / "thread_siblings_list").read_text().strip()
    sibling, = set(map(int, cpu_siblings.split(","))) - {cpu}
    start_clock = time.monotonic()
    window_start = start_clock
    activity = cpu_ticks(sibling)
    target_activity = cpu_ticks(cpu)
    worker_cpu = time.process_time()
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    started_at = now()

    with Rows(output / "timings.csv") as writer, Rows(output / "sibling_load.csv") as windows:
        for index, case in enumerate(cases, 1):
            a, b = load_input(run, case)
            n = len(a)
            case_id = case["case"]
            saved = proof_manifest["cases"][case_id]
            proof = run / "certificates" / f"{case_id}.npz"
            assert sha256(proof) == saved["proof_sha256"]
            with np.load(proof, allow_pickle=False) as data:
                cert = {"a": a, "b": b, **{key: data[key] for key in PROOF_KEYS}}
            want = {(block, early): saved["work"][str(block)] if early else n*n*4096
                    for block, early in modes}
            objective = saved["objective"]
            offset = seed("mode-order", case_id) % len(modes)
            warmed_report, warmed_proof = produce(a, b)
            assert warmed_report["objective"] == objective
            assert all(np.array_equal(warmed_proof[key], cert[key]) for key in PROOF_KEYS)
            for block, early in rotate(modes, offset):
                check_objective(checkers.verifiers[block], cert, early, objective, want[block, early])

            for rep in range(repeats):
                order = rotate(modes, (offset + rep) % len(modes))
                measures = {}
                for rank, (block, early) in enumerate(order):
                    verifier = checkers.verifiers[block]
                    start = time.perf_counter_ns()
                    verdict = verifier.verify(cert, partial=early)
                    stop = time.perf_counter_ns()
                    assert verdict["verified"] and verdict["objective"] == objective
                    assert verdict["pixel_pairs"] == want[block, early]
                    measures[block, early] = {"verify_ns": stop - start, "verify_order": rank,
                                              "verify_pixel_pairs": verdict["pixel_pairs"]}
                if phase == "confirmation":
                    for rank, (block, early) in enumerate(rotate(order, 1)):
                        verifier = checkers.verifiers[block]
                        start = time.perf_counter_ns()
                        report, made = produce(a, b)
                        midpoint = time.perf_counter_ns()
                        verdict = verifier.verify(made, partial=early)
                        stop = time.perf_counter_ns()
                        assert report["objective"] == verdict["objective"] == objective and verdict["verified"]
                        assert verdict["pixel_pairs"] == want[block, early] and report["evaluated_pairs"] == n*n
                        assert made["a"] is a and made["b"] is b
                        assert all(np.array_equal(made[key], cert[key]) for key in PROOF_KEYS)
                        measures[block, early].update(
                            total_ns=stop - start, producer_ns=midpoint - start, pipeline_verify_ns=stop - midpoint,
                            dense_sse_ms=report["distance_ms"], assignment_ms=report["assignment_ms"],
                            dual_ms=report["dual_ms"], total_order=rank, total_input_pixel_reads=2*n*4096 + 2*verdict["pixel_pairs"],
                        )
                for (block, early), row in measures.items():
                    writer.append(
                        {key: case[key] for key in ("case", "corpus", "unit", "n", "condition", "draw")} |
                        {"cpu": cpu, "repeat": rep, "block": block, "mode": "threshold" if early else "full",
                         "objective": objective, "certificate_sha256": saved["proof_sha256"],
                         "certificate_metadata_bytes": sum(cert[key].nbytes for key in PROOF_KEYS),
                         "certificate_with_pixels_bytes": sum(value.nbytes for value in cert.values()),
                         "verify_input_pixel_reads": 2 * row["verify_pixel_pairs"], **row})
            if time.monotonic() - window_start >= 2.0 or index == len(cases):
                ticks = cpu_ticks(sibling)
                target_ticks = cpu_ticks(cpu)
                worker_now = time.process_time()
                delta = ticks[1] - activity[1]
                stamp = time.monotonic()
                duration = stamp - window_start
                target_active_s = (target_ticks[0] - target_activity[0]) / ticks_per_second
                worker_s = worker_now - worker_cpu
                windows.append({"cpu": cpu, "sibling": sibling, "start_s": window_start-start_clock,
                                "duration_s": duration, "through_case": index, "total_ticks": delta,
                                "sibling_active_fraction": (ticks[0]-activity[0])/delta if delta else "",
                                "target_cpu_active_s": target_active_s, "worker_cpu_s": worker_s,
                                "estimated_other_fraction": max(0, target_active_s - worker_s)/duration})
                activity, window_start = ticks, stamp
                target_activity, worker_cpu = target_ticks, worker_now
            if index % 60 == 0 or index == len(cases):
                print(f"Measured {phase} CPU {cpu}: {index}/{len(cases)}", flush=True)

    if phase == "confirmation":
        repeat_controls(run, output, proof_manifest, checkers, blocks)
    save_json(output / "complete.json", {
        "start": started_at, "end": now(), "cpu": cpu, "physical_socket": int((topology / "physical_package_id").read_text()),
        "core": int((topology / "core_id").read_text()), "sibling": sibling,
        "host": platform.node(), "platform": platform.platform(), "cpu_model": next(
            line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pools": pools,
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "verifier_binaries": {str(block): sha256(Path(checkers.verifiers[block].library)) for block in blocks},
        "cases": len(cases), "records": len(cases) * len(modes) * repeats, "repeats": repeats,
        "proof_manifest_sha256": sha256(run / "proof_manifest.json"),
        "timings_sha256": sha256(output / "timings.csv"), "violations": 0,
    })


def select(out):
    run = out / "development"
    cpu = PROTOCOL["confirmation_cpus"][0]
    path = run / f"cpu-{cpu}" / "timings.csv"
    done = read_json(path.with_name("complete.json"))
    assert sha256(path) == done["timings_sha256"]
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == done["records"]
    table = {}
    for block in PROTOCOL["development_blocks"]:
        for mode in ("full", "threshold"):
            ms = np.array([int(row["verify_ns"]) for row in rows if int(row["block"]) == block and row["mode"] == mode])/1e6
            assert len(ms) == done["cases"]*done["repeats"]
            table[block, mode] = {"block": block, "mode": mode, "samples": len(ms), "mean_ms": float(ms.mean()),
                                  "p95_ms": float(np.quantile(ms, .95))}
    main = PROTOCOL["primary_block_pixels"]
    baseline = table[main, "threshold"]
    best = min(PROTOCOL["development_blocks"], key=lambda b: table[b, "threshold"]["mean_ms"])
    winner = table[best, "threshold"]
    material = baseline["mean_ms"] - winner["mean_ms"] >= max(.02, .02 * baseline["mean_ms"])
    tail = winner["p95_ms"] <= PROTOCOL["p95_ratio_max"] * baseline["p95_ms"]
    selected = best if material and tail else main
    selection = out / "selection.json"
    if selection.exists():
        raise FileExistsError(selection)
    save_json(selection, {
        "frozen_at": now(), "primary_block_pixels": main, "selected_block_pixels": selected,
        "rule": "Keep 256 primary. Add the fastest development block only if at least 2% and 0.02 ms "
                "faster than threshold-256 and P95 at most 105% of threshold-256. Otherwise retain 256 alone.",
        "fastest_development_block": best, "relative_and_absolute_guard": material, "tail_guard": tail,
        "development_case_manifest_sha256": sha256(run / "case_manifest.json"),
        "development_timings_sha256": sha256(path), "development_table": list(table.values()),
        "code_sha256": code_hashes(),
    })
    print(f"Froze main block {main}, development choice {selected}, fastest development block {best}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("certify", "measure", "select"))
    parser.add_argument("phase", choices=("development", "confirmation"))
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    if args.action == "select":
        assert args.phase == "development"
        select(args.out)
    else:
        {"certify": certify, "measure": measure}[args.action](args.out, args.phase)


if __name__ == "__main__":
    main()
