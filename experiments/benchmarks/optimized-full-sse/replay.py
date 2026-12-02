"""Build and audit the AVX2 checker against the read-only confirmation archive."""

import csv
import ctypes
import hashlib
import itertools
import json
import os
import platform
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
archive_path = os.environ.get("DUALMATCH_ARCHIVE")
if not archive_path:
    raise SystemExit("Set DUALMATCH_ARCHIVE to the frozen run directory described in REPRODUCE.md.")
ARCHIVE = Path(archive_path).expanduser().resolve()
FROZEN = ARCHIVE / "reports" / "dualmatch-certificate-supplement"
EVIDENCE = FROZEN / "evidence" / "confirmation"
if not EVIDENCE.is_dir():
    raise SystemExit(f"Frozen confirmation evidence is missing at {EVIDENCE}")
BUILD = HERE / "build"
PIXELS = CONFIG["patch_width"] ** 2
assert PIXELS == 4096

sys.dont_write_bytecode = True
sys.path.insert(0, str(FROZEN))
from run import PROOF_KEYS, Rows, code_hashes, load_input, now
from audit import IntegerReference, bind, native_verdict, produce, reference_verdict
from common import PROTOCOL, hash_pixels, read_json, save_json, sha256
from threshold import ThresholdVerifier

METHODS = tuple(CONFIG["methods"])
BLOCKS = tuple(CONFIG["blocks"])
SIZES = tuple(PROTOCOL["sizes"])
SCENES = tuple(PROTOCOL["photo_scenes"])
CASE_FIELDS = ("case", "corpus", "unit", "n", "condition", "draw")
POINTER = ctypes.c_void_p
CHECK_ARGS = (POINTER, POINTER, ctypes.c_int, POINTER, POINTER, POINTER, ctypes.c_int)


def stable_rng(*parts):
    identity = "|".join(str(p) for p in (CONFIG["seed"], *parts))
    return random.Random(int.from_bytes(hashlib.sha256(identity.encode()).digest(), "big"))


def ordered(rows, *parts):
    items = list(rows)
    stable_rng(*parts).shuffle(items)
    return items


def check_equal(left, right, identity):
    assert all(np.array_equal(left[key], right[key]) for key in PROOF_KEYS), identity


def identity(case):
    return {key: case[key] for key in CASE_FIELDS}


def base_row(case, saved):
    return identity(case) | {
        "input_sha256": case["input_sha256"],
        "certificate_sha256": saved["proof_sha256"],
        "objective": saved["objective"],
    }


class Archive:
    def __init__(self):
        manifest = read_json(EVIDENCE / "case_manifest.json")
        assert manifest["phase"] == "confirmation"
        assert manifest["protocol_sha256"] == sha256(FROZEN / "protocol.json")
        assert manifest["prepare_sha256"] == sha256(FROZEN / "prepare.py")
        selection_path = EVIDENCE.parent / "selection.json"
        assert manifest["selection_sha256"] == sha256(selection_path)
        selection = read_json(selection_path)
        self.cases = {case["case"]: case for case in manifest["cases"]}
        self.proof = read_json(EVIDENCE / "proof_manifest.json")
        self.proofs = self.proof["cases"]
        assert len(self.cases) == len(manifest["cases"]) == 788
        assert self.cases.keys() == self.proofs.keys()
        archived_hashes = self.proof["code_sha256"]
        current_hashes = code_hashes()
        assert archived_hashes == selection["code_sha256"] and archived_hashes.keys() == current_hashes.keys()
        self.document_changes = {
            path: {"frozen": digest, "current": current_hashes[path]}
            for path, digest in archived_hashes.items() if digest != current_hashes[path]
        }
        # The post-freeze manuscript draft is prose and is never executed or used as evidence here.
        assert set(self.document_changes) <= {"reports/PAPER_DRAFT_REVISED.md"}, self.document_changes
        assert self.proof["case_manifest_sha256"] == sha256(EVIDENCE / "case_manifest.json")
        assert self.proof["controls_sha256"] == sha256(EVIDENCE / "controls.json")
        inputs = {path.name for path in (EVIDENCE / "inputs").glob("*.npz")}
        proofs = {path.stem for path in (EVIDENCE / "certificates").glob("*.npz")}
        assert inputs == {Path(case["input"]).name for case in self.cases.values()}
        assert proofs == self.cases.keys()

    def load(self, key):
        case = self.cases[key]
        saved = self.proofs[key]
        a, b = load_input(EVIDENCE, case)
        assert a.shape == b.shape == (case["n"], 64, 64)
        assert a.dtype == b.dtype == np.uint8 and a.flags.c_contiguous and b.flags.c_contiguous
        path = EVIDENCE / "certificates" / f"{key}.npz"
        assert sha256(path) == saved["proof_sha256"], key
        with np.load(path, allow_pickle=False) as proof:
            cert = {"a": a, "b": b, **{field: proof[field] for field in PROOF_KEYS}}
        return case, saved, cert

    def historical_timings(self, cpu):
        prior = EVIDENCE / f"cpu-{cpu}"
        complete = read_json(prior / "complete.json")
        assert complete["violations"] == 0
        assert complete["proof_manifest_sha256"] == sha256(EVIDENCE / "proof_manifest.json")
        assert complete["timings_sha256"] == sha256(prior / "timings.csv")
        assert complete["cpu"] == cpu and complete["cases"] == len(self.cases)
        with (prior / "timings.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        ids = set()
        for row in rows:
            key = row["case"]
            case = self.cases[key]
            saved = self.proofs[key]
            assert all(row[field] == str(case[field]) for field in CASE_FIELDS)
            assert row["certificate_sha256"] == saved["proof_sha256"]
            assert int(row["objective"]) == saved["objective"]
            assert int(row["cpu"]) == cpu and int(row["block"]) == 256
            mode = row["mode"]
            reads = PIXELS * case["n"] ** 2 if mode == "full" else saved["work"]["256"]
            assert int(row["verify_pixel_pairs"]) == reads
            ids.add((key, int(row["repeat"]), mode))
        assert len(rows) == complete["records"] == len(ids)
        assert ids == set(itertools.product(self.cases, range(complete["repeats"]), ("full", "threshold")))
        return complete


def build():
    BUILD.mkdir(exist_ok=True)
    flags = [CONFIG["compiler"], *CONFIG["flags"]]
    commands = [
        [*flags, str(HERE / "checker.cpp"), "-o", str(BUILD / "checker.so")],
        [*flags, *CONFIG["scalar_flags"], str(FROZEN / "reference.cpp"), str(HERE / "crossings.cpp"),
         "-o", str(BUILD / "reference-scalar.so")],
    ]
    for cmd in commands:
        subprocess.run(cmd, check=True, timeout=60)
    frozen_checker = ThresholdVerifier(BUILD)
    for binary in ("checker.so", "reference-scalar.so"):
        assembly = subprocess.check_output(["objdump", "-drwC", str(BUILD / binary)], text=True)
        (BUILD / f"{binary}.asm").write_text(assembly)
    full_assembly = subprocess.check_output(
        ["objdump", "-d", "--disassemble=optimized_sse", str(BUILD / "checker.so")], text=True
    )
    (BUILD / "optimized_sse.asm").write_text(full_assembly)
    save_json(BUILD / "build.json", {
        "at": now(),
        "compiler": subprocess.check_output([CONFIG["compiler"], "--version"], text=True).splitlines()[0],
        "commands": commands,
        "source_sha256": {str(path): sha256(path) for path in
                          (HERE / "checker.cpp", HERE / "crossings.cpp", FROZEN / "reference.cpp")},
        "binary_sha256": {path.name: sha256(path) for path in
                          (BUILD / "checker.so", BUILD / "reference-scalar.so", Path(frozen_checker.library))},
    })


def validate_build():
    provenance = read_json(BUILD / "build.json")
    for name, value in provenance["binary_sha256"].items():
        assert sha256(BUILD / name) == value, name
    for path, value in provenance["source_sha256"].items():
        assert sha256(Path(path)) == value, path
    return provenance


class Checker(ThresholdVerifier):
    def __init__(self, library, symbol):
        self.native = bind(library, symbol, CHECK_ARGS, ctypes.c_int64)


def native_arguments(cert):
    assert all(cert[key].flags.c_contiguous and cert[key].dtype == np.uint8 for key in ("a", "b"))
    vectors = tuple(np.ascontiguousarray(cert[key], dtype=np.int64) for key in ("assignment", "u", "v"))
    return vectors, (cert["a"].ctypes.data, cert["b"].ctypes.data, len(cert["a"]),
                     *(value.ctypes.data for value in vectors))


class Kernels:
    def __init__(self):
        library = ctypes.CDLL(str(BUILD / "checker.so"))
        self.full = Checker(library, "check_optimized")
        self.threshold = {block: Checker(library, f"check_threshold_{block}") for block in BLOCKS}
        self.historical = Checker(library, "check_historical")
        self.frozen = ThresholdVerifier(BUILD)
        self.pair_cost = bind(library, "optimized_sse", (POINTER, POINTER), ctypes.c_int)
        self.native_costs = bind(library, "optimized_costs", (POINTER, POINTER, ctypes.c_int, POINTER), None)
        self.tracers = {block: bind(library, f"trace_threshold_{block}", (*CHECK_ARGS, POINTER), ctypes.c_int64)
                        for block in BLOCKS}

    def costs(self, a, b):
        n = len(a)
        output = np.empty((n, n), dtype=np.int64)
        self.native_costs(a.ctypes.data, b.ctypes.data, n, output.ctypes.data)
        return output

    def main_checkers(self):
        return {METHODS[0]: self.full, METHODS[1]: self.threshold[256]}

    def trace(self, cert, block):
        vectors, args = native_arguments(cert)
        n = len(vectors[0])
        output = np.empty((n, n), dtype=np.int32)
        work = self.tracers[block](*args, 1, output.ctypes.data)
        assert work >= 0 and work == output.sum()
        return output


class ScalarReference(IntegerReference):
    def __init__(self):
        library = ctypes.CDLL(str(BUILD / "reference-scalar.so"))
        self.native_cost = bind(library, "integer_costs", (POINTER, POINTER, ctypes.c_int, POINTER, POINTER), None)
        self.native_assignment = bind(library, "integer_assignment", (POINTER, ctypes.c_int, POINTER, POINTER, POINTER), None)
        self.native_crossings = bind(library, "exact_crossings", (*CHECK_ARGS[:-1], POINTER), None)

    def crossings(self, cert):
        vectors, args = native_arguments(cert)
        n = len(vectors[0])
        first = np.empty((n, n), dtype=np.int32)
        self.native_crossings(*args, first.ctypes.data)
        return first


def prepare(output):
    archive = Archive()
    historical = {str(cpu): archive.historical_timings(cpu) for cpu in PROTOCOL["confirmation_cpus"]}
    cases = list(archive.cases.values())
    hp_units = sorted({case["unit"] for case in cases if case["corpus"] == "HPatches"})
    hp_i = ordered([unit for unit in hp_units if unit.startswith("i_")], "sensitivity", "illumination")[:2]
    hp_v = ordered([unit for unit in hp_units if unit.startswith("v_")], "sensitivity", "viewpoint")[:2]

    def pick(unit, n, count):
        candidates = [case["case"] for case in cases if (case["unit"], case["n"]) == (unit, n)]
        assert len(candidates) >= count
        return ordered(candidates, "sensitivity", unit, n)[:count]

    sensitivity = [
        key for unit in (*hp_i, *hp_v, *SCENES) for n in SIZES for key in pick(unit, n, 1 if unit in hp_units else 2)
    ]
    pilot = [pick(unit, n, 1)[0] for unit, n in zip(hp_i + hp_v, (64, 128, 256, 256))]
    pilot += [pick(unit, n, 1)[0] for unit, n in (("trevi", 64), ("notredame", 128), ("halfdome", 256), ("trevi", 256))]
    assert len(set(sensitivity)) == 40 and len(set(pilot)) == 8 and set(pilot) <= set(sensitivity)

    save_json(output, {
        "created_at": now(),
        "config_sha256": sha256(HERE / "config.json"),
        "case_manifest_sha256": archive.proof["case_manifest_sha256"],
        "proof_manifest_sha256": sha256(EVIDENCE / "proof_manifest.json"),
        "archive_review_sha256": sha256(EVIDENCE / "certificate_review.csv"),
        "post_freeze_document_changes": archive.document_changes,
        "historical": historical,
        "p0": {str(cpu): ordered(sorted(archive.cases), "p0-order", cpu) for cpu in CONFIG["server_cpus"]},
        "p1": ordered(sensitivity, "p1-order"),
        "pilot": ordered(pilot, "pilot-order"),
        "p1_selection": {"illumination_sequences": hp_i, "viewpoint_sequences": hp_v, "photo_scenes": SCENES,
                         "sizes": SIZES, "per_hpatches_sequence_size": 1, "per_photo_scene_size": 2},
    })
    print(f"{len(cases)} frozen cases and both historical timing logs verified; pilot {len(pilot)}, P1 {len(sensitivity)}",
          flush=True)


def read_plan(path, archive):
    plan = read_json(path)
    assert plan["config_sha256"] == sha256(HERE / "config.json"), path
    assert plan["case_manifest_sha256"] == archive.proof["case_manifest_sha256"]
    assert plan["proof_manifest_sha256"] == sha256(EVIDENCE / "proof_manifest.json")
    assert plan["archive_review_sha256"] == sha256(EVIDENCE / "certificate_review.csv")
    assert plan["post_freeze_document_changes"] == archive.document_changes
    return plan


def edge_masks(cert):
    n = len(cert["a"])
    assigned = np.arange(n)[None, :] == cert["assignment"][:, None]
    threshold = cert["u"][:, None] + cert["v"][None, :]
    return assigned, threshold


def wanted_pairs(cert, saved):
    assigned, threshold = edge_masks(cert)
    full = PIXELS * np.count_nonzero(assigned | (threshold > 0))
    return {METHODS[0]: int(full), METHODS[1]: saved["work"]["256"]}


def exact_and_trace(cert, kernels, reference, blocks=BLOCKS):
    assigned, threshold = edge_masks(cert)
    positive = ~assigned & (threshold > 0)
    exact = reference.crossings(cert)
    assert np.array_equal(exact > 0, positive)
    actual = {}
    for block in blocks:
        expected = np.where(assigned, PIXELS, ((exact + block - 1) // block) * block)
        read = kernels.trace(cert, block)
        assert np.array_equal(read, expected), block
        actual[block] = read
    return assigned, threshold, exact, actual


def validate_result(result, objective, count, n, context):
    assert result["verified"] and result["objective"] == objective, (context, result)
    assert result["pixel_pairs"] == count and result["full_pixel_pairs"] == n * n * PIXELS, (context, result)


def control_fixtures():
    a = np.zeros((2, 64, 64), dtype=np.uint8)
    for first in (128, PIXELS):
        pixels = a.copy()
        pixels[1].flat[first - 1] = 1
        valid = {"a": pixels, "b": pixels.copy(), "schema": np.array(2), "assignment": np.arange(2),
                 "u": np.array([1, 0]), "v": np.array([-1, 0])}
        yield f"exact_threshold_at_{first}", valid, True, "valid", first
        if first == 128:
            yield "never_reaches_positive_threshold", valid | {"u": np.array([2, 0]), "v": np.array([-2, 0])}, \
                False, "off_assignment_inequality", None


def audit_controls(output, kernels, scalar):
    output.mkdir()
    tests = read_json(EVIDENCE / "controls.json")
    fixtures = []
    for test in tests:
        path = EVIDENCE / test["proof"]
        digest = sha256(path)
        assert digest == test["proof_sha256"], path
        with np.load(path, allow_pickle=False) as data:
            cert = {key: data[key] for key in data.files}
        fixtures.append((test["fixture"], cert, test["expected_accept"], test["reference"]["reason"], None, digest))
    for name, cert, accept, reason, first in control_fixtures():
        path = output / f"{name}.npz"
        np.savez(path, **cert)
        fixtures.append((name, cert, accept, reason, first, sha256(path)))

    with Rows(output / "controls.csv") as log:
        for name, cert, accept, reason, first, digest in fixtures:
            a, b = cert["a"], cert["b"]
            n = len(a)
            well_formed = a.shape == b.shape == (n, 64, 64) and a.dtype == b.dtype == np.uint8
            costs = scalar.costs(a, b)[0] if well_formed else None
            verdict = reference_verdict(cert, costs)
            assert (verdict["accepted"], verdict["reason"]) == (accept, reason), (name, verdict)
            if well_formed:
                assert np.array_equal(costs, kernels.costs(a, b)), name
            native = {"optimized_full_sse": (kernels.full, True),
                      "historical_same_block": (kernels.frozen, False)}
            native.update({f"dualmatch_{block}": (kernels.threshold[block], True) for block in BLOCKS})
            counts = {}
            if accept:
                assigned, threshold, exact, traced = exact_and_trace(cert, kernels, scalar)
                if first is not None:
                    assert exact[0, 1] == first and threshold[1, 0] < 0 and threshold[0, 1] == costs[0, 1]
                counts["optimized_full_sse"] = PIXELS * int(np.count_nonzero(assigned | (threshold > 0)))
                counts["historical_same_block"] = PIXELS * n ** 2
                counts.update({f"dualmatch_{block}": int(read.sum()) for block, read in traced.items()})
            for method, (checker, partial) in native.items():
                result = native_verdict(checker, cert, partial)
                assert result["accepted"] == accept, (name, method, result)
                if accept:
                    assert result["objective"] == verdict["objective"] and result["pixel_pairs"] == counts[method]
                log.append({"fixture": name, "certificate_sha256": digest, "method": method,
                            "expected_accept": int(accept), "accepted": int(result["accepted"]),
                            "reference_reason": reason, "reason": result.get("reason", ""),
                            "objective": result.get("objective", ""), "pixel_pairs": result.get("pixel_pairs", ""),
                            "known_first_crossing": first if first is not None else ""})

    rng = np.random.default_rng(CONFIG["seed"])
    a = np.concatenate([np.zeros((1, PIXELS), dtype=np.uint8),
                        np.full((1, PIXELS), 255, dtype=np.uint8),
                        rng.integers(0, 256, size=(7, PIXELS), dtype=np.uint8)])
    costs, _ = scalar.costs(a, a)
    for i, j in itertools.product(range(len(a)), repeat=2):
        result = kernels.pair_cost(a[i].ctypes.data, a[j].ctypes.data)
        delta = a[i].astype(np.int32) - a[j].astype(np.int32)
        assert result == costs[i, j] == int(np.dot(delta, delta)), (i, j)
    assert costs[0, 1] == costs[1, 0] == 266342400 and costs[0, 0] == costs[1, 1] == 0
    save_json(output / "complete.json", {"fixtures": len(fixtures), "accepted": sum(row[2] for row in fixtures),
                                         "rejected": sum(not row[2] for row in fixtures), "kernel_pairs": costs.size,
                                         "maximum_4096_pixel_sse": int(costs.max()), "violations": 0})
    print(f"Audit: {len(fixtures)} control certificates and {costs.size} exact SIMD/scalar costs passed", flush=True)


def audit_cases(output, archive, cases, plan, kernels, scalar):
    started = time.monotonic()
    assert sha256(EVIDENCE / "certificate_review.csv") == plan["archive_review_sha256"]
    with (EVIDENCE / "certificate_review.csv").open(newline="") as stream:
        reviews = {row["case"]: row for row in csv.DictReader(stream)}
    assert reviews.keys() == archive.cases.keys()
    with Rows(output / "audit.csv") as log:
        for index, key in enumerate(cases, 1):
            case, saved, cert = archive.load(key)
            review = reviews[key]
            n = case["n"]
            a, b = cert["a"], cert["b"]
            costs, _ = scalar.costs(a, b)
            reference = reference_verdict(cert, costs)
            digest = hash_pixels(costs)
            assert review["reference_accepted"] == "1" and reference["accepted"], (key, reference)
            assert reference["objective"] == int(review["objective"]) == saved["objective"], key
            assert digest == review["reference_cost_matrix_sha256"] and np.array_equal(costs, kernels.costs(a, b)), key
            assert hash_pixels(cert["assignment"]) == review["assignment_sha256"], key
            assert review["certificate_sha256"] == saved["proof_sha256"], key
            needs = wanted_pairs(cert, saved)
            for method, checker in kernels.main_checkers().items():
                validate_result(checker.verify(cert), saved["objective"], needs[method], n, (key, method))
            frozen_threshold = kernels.frozen.verify(cert)
            validate_result(frozen_threshold, saved["objective"], needs[METHODS[1]], n, key)
            if key in plan["pilot"]:
                legacy = kernels.historical.verify(cert, partial=False)
                validate_result(legacy, saved["objective"], n * n * PIXELS, n, key)
                assert legacy == kernels.frozen.verify(cert, partial=False), key
            if key in plan["p1"]:
                _, _, _, traces = exact_and_trace(cert, kernels, scalar)
                for block, trace in traces.items():
                    validate_result(kernels.threshold[block].verify(cert), saved["objective"], int(trace.sum()), n,
                                    (key, block))
            log.append(base_row(case, saved) | {"cost_matrix_sha256": digest,
                       "all_integer_costs_equal": 1, "matched_edge_max_abs_slack": reference["max_selected_abs_slack"],
                       "min_dual_slack": reference["min_slack"], "optimized_pixel_pairs": needs[METHODS[0]],
                       "dualmatch_pixel_pairs": needs[METHODS[1]], "historical_pixel_pairs": n * n * PIXELS})
            if index % 100 == 0 or index == len(cases):
                print(f"Audited {index}/{len(cases)} accepted cases", flush=True)
    save_json(output / "complete.json", {"cases": len(cases), "violations": 0,
                                         "elapsed_s": time.monotonic() - started, "platform": platform.platform()})

