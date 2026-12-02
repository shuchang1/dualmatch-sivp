"""Verify the published timing logs and their links to the frozen case records."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results" / "optimized-full-sse"
SUPPLEMENT = ROOT / "paper" / "supplementary"
AUDIT = json.loads((RESULTS / "pairing-audit.json").read_text())
CONFIG = json.loads((HERE / "config.json").read_text())
IDENTITY = ("case", "corpus", "unit", "n", "condition", "draw", "input_sha256", "certificate_sha256", "objective")
SCOPES = {"verification_only": "verify", "production_inclusive": "total"}


def rows(path, expected_sha=None):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    if expected_sha:
        assert hashlib.sha256(data).hexdigest() == expected_sha, path
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def equal_metadata(reference, row):
    assert all(reference[key] == row[key] for key in IDENTITY), row["case"]


def verify_assets():
    for entry in (RESULTS / "SHA256SUMS").read_text().splitlines():
        digest, name = entry.split("  ", 1)
        assert hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() == digest, name
    tables = ["p0-paired-strata.csv", "p0-case-medians.csv", "p1-block-sensitivity.csv", "p1-case-medians.csv"]
    for n, table in enumerate(tables, start=4):
        digest = hashlib.sha256((SUPPLEMENT / f"ESM_{n}.csv").read_bytes()).hexdigest()
        assert digest == AUDIT["reproduced_table_sha256"][table], table


def verified_integer_cases():
    cases = json.loads((ROOT / "provenance/case_manifest.json").read_text())["cases"]
    proofs = json.loads((ROOT / "provenance/proof_manifest.json").read_text())["cases"]
    certified = rows(RESULTS / "integer-audit.csv.gz", AUDIT["integer_audit"]["audit_csv_sha256"])
    by_case = {record["case"]: record for record in certified}
    assert len(by_case) == len(cases) == len(certified) == AUDIT["integer_audit"]["cases"]
    frozen_review = {record["case"]: record for record in rows(ROOT / "results/certificate_review.csv")}
    for case in cases:
        key = case["case"]
        proof, result = proofs[key], by_case[key]
        reference = case | {"objective": proof["objective"], "certificate_sha256": proof["proof_sha256"]}
        equal_metadata({field: str(reference[field]) for field in IDENTITY}, result)
        assert result["cost_matrix_sha256"] == frozen_review[key]["reference_cost_matrix_sha256"]
        assert result["all_integer_costs_equal"] == "1" and result["matched_edge_max_abs_slack"] == "0"
        assert int(result["min_dual_slack"]) >= 0 and int(result["dualmatch_pixel_pairs"]) == proof["work"]["256"]
    return by_case


def verify_paired_timings(integer_cases):
    table = rows(SUPPLEMENT / "ESM_5.csv")
    medians = {(row["cpu"], row["case"]): row for row in table}
    expected_keys = {(cpu, key) for cpu in AUDIT["p0"] for key in integer_cases}
    assert medians.keys() == expected_keys and len(medians) == len(table)
    pairs = 0
    for cpu, stats in AUDIT["p0"].items():
        folder = RESULTS / f"cpu-{cpu}"
        rows(folder / "core_load.csv", stats["load_sha256"])
        measurements = rows(folder / "paired_timings.csv.gz", stats["timings_sha256"])
        assert len(measurements) == stats["pairs"] and stats["repeats"] == CONFIG["paired_repeats"]
        groups = defaultdict(list)
        for row in measurements:
            case = row["case"]
            equal_metadata(integer_cases[case], row)
            assert row["cpu"] == cpu
            groups[case].append(row)
        assert groups.keys() == integer_cases.keys()
        repeats = stats["repeats"]
        for case, group in groups.items():
            assert sorted(int(row["repeat"]) for row in group) == list(range(repeats))
            summary = medians[cpu, case]
            equal_metadata(integer_cases[case], summary)
            for timing in SCOPES.values():
                assert all({row[f"{method}_{timing}_order"] for method in CONFIG["methods"]} == {"0", "1"}
                           for row in group)
            for method, field in zip(CONFIG["methods"], ("optimized_pixel_pairs", "dualmatch_pixel_pairs")):
                expected_reads = int(integer_cases[case][field])
                assert int(summary[method + "_pixel_pairs"]) == expected_reads
                for row in group:
                    assert row[method + "_produced_certificate_matches"] == "1"
                    assert int(row[method + "_verify_pixel_pairs"]) == expected_reads
                    total, production, verification = (int(row[f"{method}_{name}_ns"])
                                                        for name in ("total", "producer", "pipeline_verify"))
                    assert total == production + verification and production > 0 and verification > 0
                for scope, timing in SCOPES.items():
                    ranks = [row[f"{method}_{timing}_order"] for row in group]
                    assert Counter(ranks) == {"0": repeats // 2, "1": repeats // 2}
                    measured = median(int(row[f"{method}_{timing}_ns"]) for row in group) / 1e6
                    assert measured > 0 and math.isclose(measured, float(summary[f"{method}_{scope}_median_ms"]))
        pairs += len(measurements)
    return pairs


def verify_checkpoint_timings(integer_cases):
    stats = AUDIT["p1"]
    folder = RESULTS / "checkpoint-sensitivity"
    rows(folder / "core_load.csv", stats["load_sha256"])
    measurements = rows(folder / "block_timings.csv.gz", stats["timings_sha256"])
    assert len(measurements) == stats["records"]
    table = rows(SUPPLEMENT / "ESM_7.csv")
    medians = {(row["case"], int(row["block"])): row for row in table}
    assert len(medians) == len(table)
    histograms = defaultdict(Counter)
    for row in rows(folder / "first-crossing-histograms.csv.gz"):
        case = row["case"]
        pixel, count = int(row["first_crossing_pixel"]), int(row["positive_unassigned_edges"])
        assert 1 <= pixel <= 4096 and count > 0 and pixel not in histograms[case]
        histograms[case][pixel] = count

    groups = defaultdict(list)
    by_repeat = defaultdict(list)
    for row in measurements:
        case, block = row["case"], int(row["block"])
        equal_metadata(integer_cases[case], row)
        assert int(row["cpu"]) == stats["cpu"]
        groups[case, block].append(row)
        by_repeat[case, int(row["repeat"])].append(row)
    blocks = set(CONFIG["blocks"])
    repeats = stats["repeats_per_block"]
    assert groups.keys() == medians.keys() == {(case, block) for case in histograms for block in blocks}
    assert by_repeat.keys() == {(case, repeat) for case in histograms for repeat in range(repeats)}
    assert len(histograms) == stats["cases"]
    assert sum(sum(hist.values()) for hist in histograms.values()) == stats["positive_unassigned_edges"]
    for group in by_repeat.values():
        assert len(group) == len(blocks)
        assert {int(row["block"]) for row in group} == blocks
        assert {int(row["order"]) for row in group} == set(range(len(blocks)))

    for (case, block), group in groups.items():
        summary = medians[case, block]
        equal_metadata(integer_cases[case], summary)
        assert len(group) == repeats and int(summary["repeats"]) == repeats
        assert Counter(int(row["order"]) for row in group) == dict.fromkeys(range(len(blocks)), repeats // len(blocks))
        counts = histograms[case]
        reads = 4096 * int(summary["n"]) + sum(((pixel + block - 1) // block) * block * n for pixel, n in counts.items())
        assert reads == int(summary["pixel_pairs"])
        if block == 256:
            assert reads == int(integer_cases[case]["dualmatch_pixel_pairs"])
        assert all(int(row["verify_pixel_pairs"]) == reads and row["trace_sha256"] == summary["trace_sha256"]
                   for row in group)
        value = median(int(row["verify_ns"]) for row in group) / 1e6
        assert value > 0 and math.isclose(value, float(summary["median_verify_ms"]))
    return len(measurements)


def main():
    verify_assets()
    integer = verified_integer_cases()
    pairs = verify_paired_timings(integer)
    block_records = verify_checkpoint_timings(integer)
    controls = rows(RESULTS / "certificate-controls.csv", AUDIT["controls"]["csv_sha256"])
    assert all(row["accepted"] == row["expected_accept"] for row in controls)
    assert len({row["fixture"] for row in controls if row["accepted"] == "0"}) == AUDIT["controls"]["rejected"]
    print(f"Verified {len(integer)} cases, {pairs} paired repetitions, and {block_records} checkpoint timings.")


if __name__ == "__main__":
    main()

