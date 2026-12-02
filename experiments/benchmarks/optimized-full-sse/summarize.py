"""Validate the paired logs and export case, stratum, tail, and block tables."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from replay import (
    Archive, BLOCKS, CONFIG, HERE, METHODS, PIXELS, Rows, base_row, read_json, read_plan, save_json,
    sha256, stable_rng,
)

SCOPES = {"verification_only": "verify_ns", "production_inclusive": "total_ns"}


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with Rows(path) as file:
        for row in rows:
            file.append(row)


def metrics(rows, name, scale=1):
    return np.array([int(row[name]) / scale for row in rows])


def p95(array):
    return float(np.quantile(array, .95))


def verify_file(path, stats):
    assert stats["violations"] == 0 and sha256(path) == stats["timings_sha256"]
    assert sha256(HERE / "build" / "checker.so") == stats["binary_sha256"]
    assert sha256(path.parent / "core_load.csv") == stats["load_sha256"]


def case_expect(archive, key, rows, audit, cpu):
    case = archive.cases[key]
    saved = archive.proofs[key]
    expected = base_row(case, saved) | {"cpu": cpu}
    for row in rows:
        assert all(row[label] == str(value) for label, value in expected.items()), (key, row)
    assert audit["certificate_sha256"] == saved["proof_sha256"]
    return expected


def read_paired(path, archive, audit, keys, cpu, repeats):
    complete = read_json(path.parent / "complete.json")
    verify_file(path, complete)
    assert (complete["cases"], complete["repeats"], complete["cpu"]) == (len(keys), repeats, cpu)
    by_case = defaultdict(list)
    for row in read_rows(path):
        by_case[row["case"]].append(row)
    assert by_case.keys() == set(keys)
    assert sum(map(len, by_case.values())) == complete["paired_rows"] == len(keys) * repeats
    records = []
    for key, rows in by_case.items():
        expected = case_expect(archive, key, rows, audit[key], cpu)
        assert sorted(int(row["repeat"]) for row in rows) == list(range(repeats))
        for metric in ("verify_order", "total_order"):
            for row in rows:
                assert {row[f"{method}_{metric}"] for method in METHODS} == {"0", "1"}
            expected_order_counts = ["0"] * (repeats // 2) + ["1"] * (repeats // 2)
            for method in METHODS:
                assert sorted(row[f"{method}_{metric}"] for row in rows) == expected_order_counts
        record = expected | {"repeats": repeats}
        for method, audit_name in zip(METHODS, ("optimized_pixel_pairs", "dualmatch_pixel_pairs")):
            reads = int(audit[key][audit_name])
            assert all(int(row[f"{method}_verify_pixel_pairs"]) == reads and
                       int(row[f"{method}_verify_input_byte_reads"]) == 2 * reads and
                       row[f"{method}_produced_certificate_matches"] == "1" for row in rows), key
            producer = metrics(rows, f"{method}_producer_ns", 1e6)
            pipeline = metrics(rows, f"{method}_pipeline_verify_ns", 1e6)
            total = metrics(rows, f"{method}_total_ns", 1e6)
            assert np.allclose(producer + pipeline, total, rtol=0, atol=1e-9)
            assert np.all(producer > 0) and np.all(pipeline > 0)
            record[f"{method}_producer_median_ms"] = float(np.median(producer))
            record[f"{method}_producer_share_pct"] = float(np.median(100 * producer / total))
            record[f"{method}_pixel_pairs"] = reads
            for scope, column in SCOPES.items():
                series = metrics(rows, f"{method}_{column}", 1e6)
                assert np.all(series > 0)
                record[f"{method}_{scope}_median_ms"] = float(np.median(series))
        records.append(record)
    return records, by_case


def stratified_interval(records, metric, *seed):
    corpus = records[0]["corpus"]
    if corpus == "Synthetic":
        return "", ""
    units = defaultdict(list)
    for row in records:
        stratum, unit = ((row["unit"][0], row["unit"]) if corpus == "HPatches"
                         else (row["unit"], row["case"]))
        units[stratum, unit].append(row[metric])
    strata = defaultdict(list)
    for (stratum, _), samples in units.items():
        strata[stratum].append(np.mean(samples))
    if not any(len(values) >= 2 for values in strata.values()):
        return "", ""
    rng = np.random.default_rng(stable_rng("p0-bootstrap", *seed).getrandbits(64))
    reps = CONFIG["bootstrap_replicates"]
    simulations = np.zeros(reps)
    for values in strata.values():
        array = np.array(values)
        draws = rng.integers(0, len(array), size=(reps, len(array)))
        simulations += array[draws].sum(axis=1) / len(units)
    return tuple(float(value) for value in np.quantile(simulations, [.025, .975]))


def p0_groups(records):
    groups = defaultdict(list)
    for row in records:
        prefix = (row["cpu"], row["corpus"], row["n"])
        groups[prefix + ("all",)].append(row)
        groups[prefix + (row["unit"],)].append(row)
        if row["corpus"] == "HPatches":
            variation = "illumination" if row["unit"].startswith("i_") else "viewpoint"
            groups[prefix + (variation,)].append(row)
    return groups


def paired_summary(records, raw):
    full, threshold = METHODS
    for group, cases in sorted(p0_groups(records).items()):
        cpu, corpus, n, unit = group
        for scope, field in SCOPES.items():
            pair = np.array([[row[f"{method}_{scope}_median_ms"] for method in METHODS] for row in cases])
            difference = pair[:, 1] - pair[:, 0]
            case_metric = [{**row, "delta": delta} for row, delta in zip(cases, difference)]
            lower, upper = stratified_interval(case_metric, "delta", cpu, corpus, n, unit, scope)
            calls = [row for case in cases for row in raw[cpu][case["case"]]]
            baseline, alternative = pair.mean(axis=0)
            mean_reads = [float(np.mean([row[f"{method}_pixel_pairs"] for row in cases])) for method in METHODS]
            shares = [float(np.mean([row[f"{method}_producer_share_pct"] for row in cases])) for method in METHODS]
            yield {"cpu": cpu, "corpus": corpus, "n": n, "stratum": unit, "scope": scope,
                   "cases": len(cases), "sequences_or_scenes": len({row["unit"] for row in cases}),
                   "calls_per_method": len(calls), "optimized_mean_case_ms": float(baseline),
                   "dualmatch_mean_case_ms": float(alternative), "paired_mean_delta_ms": float(difference.mean()),
                   "paired_delta_ci95_low_ms": lower, "paired_delta_ci95_high_ms": upper,
                   "relative_latency_change_pct": float(100 * (alternative / baseline - 1)),
                   "cases_with_slower_dualmatch": int(np.count_nonzero(difference > 0)),
                   "optimized_p95_case_ms": p95(pair[:, 0]), "dualmatch_p95_case_ms": p95(pair[:, 1]),
                   "optimized_p95_call_ms": p95(metrics(calls, f"{full}_{field}", 1e6)),
                   "dualmatch_p95_call_ms": p95(metrics(calls, f"{threshold}_{field}", 1e6)),
                   "optimized_mean_pixel_pairs": mean_reads[0], "dualmatch_mean_pixel_pairs": mean_reads[1],
                   "dualmatch_read_pct_of_optimized": 100 * mean_reads[1] / mean_reads[0],
                   "optimized_producer_share_pct": shares[0] if scope == "production_inclusive" else "",
                   "dualmatch_producer_share_pct": shares[1] if scope == "production_inclusive" else ""}


def sensitive_rows(folder, keys, archive, audit, repeats):
    path = folder / "block_timings.csv"
    complete = read_json(folder / "complete.json")
    verify_file(path, complete)
    cpu = CONFIG["sensitivity_cpu"]
    assert (complete["cases"], complete["repeats"], complete["cpu"]) == (len(keys), repeats, cpu)
    cases = defaultdict(list)
    for row in read_rows(path):
        cases[row["case"]].append(row)
    assert cases.keys() == set(keys)
    assert sum(map(len, cases.values())) == complete["records"] == len(keys) * len(BLOCKS) * repeats
    for key, rows in cases.items():
        expected = case_expect(archive, key, rows, audit[key], cpu)
        path = folder / "traces" / f"{key}.npz"
        digest = sha256(path)
        assert {row["trace_sha256"] for row in rows} == {digest}
        for repeat in range(repeats):
            matched = [row for row in rows if int(row["repeat"]) == repeat]
            assert {int(row["block"]) for row in matched} == set(BLOCKS)
            assert len(matched) == len(BLOCKS) and {int(row["order"]) for row in matched} == set(range(len(BLOCKS)))
        with np.load(path, allow_pickle=False) as trace:
            exact = trace["first_positive_crossing"]
            assigned, threshold = trace["assigned"], trace["threshold"]
            positive = (threshold > 0) & ~assigned
            assert np.array_equal(exact > 0, positive)
            for block in BLOCKS:
                samples = [row for row in rows if int(row["block"]) == block]
                assert set(int(row["order"]) for row in samples) == set(range(len(BLOCKS)))
                require = np.where(assigned, PIXELS, ((exact + block - 1) // block) * block)
                checked = trace[f"checked_pixels_{block}"]
                assert np.array_equal(checked, require), (key, block)
                reads = int(checked.sum())
                assert all(int(row["verify_pixel_pairs"]) == reads for row in samples), (key, block)
                yield expected | {"block": block, "repeats": repeats, "trace_sha256": digest,
                                  "median_verify_ms": float(np.median(metrics(samples, "verify_ns", 1e6))),
                                  "pixel_pairs": reads, "positive_unassigned_edges": int(np.count_nonzero(positive)),
                                  "nonpositive_unassigned_edges": int(np.count_nonzero(~assigned & (threshold <= 0))),
                                  "exact_histogram": np.bincount(exact[positive], minlength=PIXELS + 1),
                                  "checkpoint_histogram": np.bincount(checked[positive], minlength=PIXELS + 1)}


def histogram_p95(histogram):
    count = histogram.sum()
    return int(np.searchsorted(histogram.cumsum(), .95 * count)) if count else ""


def p1_summary(records):
    groups = defaultdict(list)
    for row in records:
        base = (row["cpu"], row["block"])
        groups[base + ("all", "all", 0)].append(row)
        groups[base + (row["corpus"], "all", row["n"])].append(row)
        if row["corpus"] == "Photo Tourism":
            groups[base + (row["corpus"], row["unit"], row["n"])].append(row)
    for group, cases in sorted(groups.items()):
        cpu, block, corpus, unit, n = group
        latency = [row["median_verify_ms"] for row in cases]
        pixel_pairs = sum(row["pixel_pairs"] for row in cases)
        exact = sum(row["exact_histogram"] for row in cases)
        checkpoint = sum(row["checkpoint_histogram"] for row in cases)
        reference = groups[(cpu, 256, corpus, unit, n)]
        reference_by_case = {row["case"]: row["median_verify_ms"] for row in reference}
        paired_delta = [row["median_verify_ms"] - reference_by_case[row["case"]] for row in cases]
        median_ms = float(np.median(latency))
        reference_ms = float(np.median([row["median_verify_ms"] for row in reference]))
        reference_reads = sum(row["pixel_pairs"] for row in reference)
        yield {"cpu": cpu, "corpus": corpus, "unit": unit, "n": n or "all", "block": block, "cases": len(cases),
               "mean_case_verify_ms": float(np.mean(latency)), "median_case_verify_ms": median_ms,
               "p95_case_verify_ms": p95(latency), "mean_paired_change_vs_256_ms": float(np.mean(paired_delta)),
               "median_relative_change_vs_256_pct": 100 * (median_ms / reference_ms - 1),
               "pixel_pairs": pixel_pairs, "read_pct_of_256": 100 * pixel_pairs / reference_reads,
               "read_pct_of_all_edges": 100 * pixel_pairs / sum(PIXELS * row["n"] ** 2 for row in cases),
               "positive_unassigned_edges": int(exact.sum()), "p95_exact_crossing_pixel": histogram_p95(exact),
               "p95_checkpoint_pixel": histogram_p95(checkpoint), "positive_edges_read_full": int(checkpoint[-1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.results
    archive = Archive()
    plan = read_plan(HERE / "case-plan.json", archive)
    audits = read_rows(root / "audit" / "audit.csv")
    audit = {row["case"]: row for row in audits}
    expect = plan["pilot"] if args.pilot else archive.cases
    assert set(audit) == set(expect) and len(audit) == len(audits)
    assert all(row["all_integer_costs_equal"] == "1" and row["matched_edge_max_abs_slack"] == "0" and
               int(row["min_dual_slack"]) >= 0 for row in audit.values())
    assert read_json(root / "audit" / "controls" / "complete.json")["violations"] == 0
    tables = root / "tables"
    tables.mkdir()
    raw = {}
    cases = []
    repeats = CONFIG["pilot_repeats"] if args.pilot else CONFIG["paired_repeats"]
    for cpu in CONFIG["server_cpus"]:
        path = root / f"p0-cpu-{cpu}" / "paired_timings.csv"
        p0_cases = plan["pilot"] if args.pilot else plan["p0"][str(cpu)]
        records, raw[cpu] = read_paired(path, archive, audit, p0_cases, cpu, repeats)
        cases.extend(records)
    write_rows(tables / "p0-case-medians.csv", cases)
    write_rows(tables / "p0-paired-strata.csv", paired_summary(cases, raw))
    p1_cases = plan["pilot"] if args.pilot else plan["p1"]
    block_repeats = CONFIG["pilot_repeats"] if args.pilot else CONFIG["block_repeats"]
    sensitivity = list(sensitive_rows(root / "p1", p1_cases, archive, audit, block_repeats))
    write_rows(tables / "p1-block-sensitivity.csv", p1_summary(sensitivity))
    write_rows(tables / "p1-case-medians.csv", (
        {key: value for key, value in row.items() if not key.endswith("_histogram")} for row in sensitivity
    ))
    save_json(tables / "complete.json", {"audited_cases": len(audit), "p0_cpu_case_pairs": len(cases),
                                        "p1_cases": len(p1_cases),
                                        "csv_sha256": {path.name: sha256(path) for path in sorted(tables.glob("*.csv"))}})
    print(f"Exported paired tables: {len(cases)} CPU/case pairs and {len(p1_cases)} sensitivity cases", flush=True)


if __name__ == "__main__":
    main()

