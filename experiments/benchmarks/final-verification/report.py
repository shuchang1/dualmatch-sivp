"""Verify paired-log completeness and derive development choices and frozen summaries."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from cases import rng
from core import BASELINES, CANDIDATES, CHECKERS, METHODS, PRODUCERS, ROOT, SOURCE_PATHS, digest
from run import CONFIG, save


MEASURES = ("total_ns", "verify_ns", "workflow_ns", "producer_ns", "consumer_ns", "extract_ns",
            "pipeline_verify_ns", "form_ns", "solve_ns", "pixel_pairs")
IDENTITY = ("case", "scene", "family", "n", "seed", "input_sha256", "witness_sha256", "objective")


def read_batch(directory, phase):
    status = json.loads((directory / "status.json").read_bytes())
    assert status["phase"] == phase and status["status"] == "complete" and status["exit_code"] == 0, directory
    assert status["flagged_windows"] == 0
    path = directory / "timings.csv"
    audit_path = directory / "case_audit.jsonl"
    assert digest(path) == status["timings_sha256"] and digest(audit_path) == status["audit_sha256"]
    audits = {}
    for line in audit_path.read_text().splitlines():
        record = json.loads(line)
        key = record["case"]
        assert key not in audits, key
        audits[key] = record
    rows = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key, method, cycle = row["case"], row["method"], int(row["cycle"])
            assert (method, cycle) not in rows[key], row
            assert all(row[k] == str(audits[key][k]) for k in IDENTITY), (directory, key)
            assert int(row["total_ns"]) > 0
            if phase != "producers":
                assert row["producer"] == status["producer"]
                assert int(row["total_ns"]) == int(row["producer_ns"]) + int(row["pipeline_verify_ns"])
                if method in CHECKERS:
                    assert int(row["pixel_pairs"]) == audits[key]["pixel_pairs"][method]
                    assert int(row["verify_ns"]) > 0
            rows[key][method, cycle] = row
    cycles = range(CONFIG["cycles"])
    methods = PRODUCERS if phase == "producers" else METHODS
    expected = set(product(methods, cycles))
    assert status["cases_complete"] == status["cases_planned"] == len(rows) == len(audits)
    assert status["cycles"] == len(cycles)
    for key, observed in rows.items():
        assert set(observed) == expected, (directory, key)
        for cycle in cycles:
            assert {int(observed[m, cycle]["rank"]) for m in methods} == set(range(len(methods)))
            if phase != "producers":
                assert {int(observed[m, cycle]["verify_rank"]) for m in CHECKERS} == set(range(len(CHECKERS)))
        for method in methods:
            for position in range(len(methods)):
                assert sum(int(observed[method, t]["rank"]) == position for t in cycles) == len(cycles) // len(methods)
    medians = {key: {m: {metric: median(int(r[m, t][metric]) for t in cycles)
                         for metric in MEASURES if r[m, 0].get(metric)} for m in methods} for key, r in rows.items()}
    return {"status": status, "cases": audits, "medians": medians, "timing_rows": len(rows) * len(expected)}


def equal_units(batch, method, metric="total_ns"):
    groups = defaultdict(list)
    for key, case in batch["cases"].items():
        groups[case["family"]].append(batch["medians"][key][method][metric])
    return mean(map(mean, groups.values()))


def development_selection(run):
    recipes = read_batch(run / "producers", "producers")
    development = read_batch(run / "develop", "develop")
    assert recipes["cases"].keys() == development["cases"].keys()
    for key, case in recipes["cases"].items():
        assert all(case[field] == development["cases"][key][field]
                   for field in ("case", "scene", "family", "n", "seed", "input_sha256", "objective"))
    producer_means = {m: equal_units(recipes, m) for m in PRODUCERS}
    producer = min(PRODUCERS, key=producer_means.get)
    assert producer == development["status"]["producer"]
    means = {m: equal_units(development, m) for m in METHODS}
    candidate = min(CANDIDATES, key=means.get)
    baseline = min(BASELINES, key=means.get)
    return {
        "candidate": candidate, "baseline": baseline, "producer": producer,
        "producer_dev_mean_ns": producer_means, "checker_dev_mean_ns": means,
        "checker_dev_verify_mean_ns": {m: equal_units(development, m, "verify_ns") for m in CHECKERS},
        "producer_dev_timing_sha256": recipes["status"]["timings_sha256"],
        "checker_dev_timing_sha256": development["status"]["timings_sha256"],
        "development_cases": len(development["cases"]),
    }


def contrast(batches, candidate, baseline, metric, keys, context):
    groups = defaultdict(list)
    case_base = []
    case_cand = []
    for key in keys:
        old, new = (mean(batch["medians"][key][method][metric] for batch in batches) / 1e6
                    for method in (baseline, candidate))
        family = batches[0]["cases"][key]["family"]
        groups[family].append((old, new))
        case_base.append(old)
        case_cand.append(new)
    family_means = {family: tuple(map(mean, zip(*values))) for family, values in sorted(groups.items())}
    baseline_ms, candidate_ms = map(mean, zip(*family_means.values()))
    delta = np.array([new - old for old, new in family_means.values()])
    n = len(delta)
    rng_boot = rng(CONFIG["bootstrap_seed"], context, candidate, baseline, metric)
    samples = rng_boot.choice(delta, (CONFIG["bootstrap_draws"], n), replace=True).mean(axis=1)
    lower, upper = np.percentile(samples, [2.5, 97.5])
    leave_one_out = [(float(delta.sum()) - term) / (n - 1) for term in delta] if n > 1 else list(delta)
    return {
        "cases": len(keys), "families": n, "baseline_ms": baseline_ms, "candidate_ms": candidate_ms,
        "delta_ms": candidate_ms - baseline_ms, "percent_slower": 100 * (candidate_ms / baseline_ms - 1),
        "ci95_ms": [float(lower), float(upper)],
        "family_delta_ms": {key: new - old for key, (old, new) in family_means.items()},
        "leave_one_family_delta_ms": [float(min(leave_one_out)), float(max(leave_one_out))],
        "cases_slower": int(np.sum(np.asarray(case_cand) > np.asarray(case_base))),
        "families_slower": int(np.sum(delta > 0)),
        "baseline_case_p95_ms": float(np.percentile(case_base, 95)),
        "candidate_case_p95_ms": float(np.percentile(case_cand, 95)),
    }


def export_medians(target, batches):
    with target.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("phase", "build", "cpu", "case", "scene", "family", "n", "seed", "objective",
                         "method", *MEASURES, "zero_edges", "group_edges", "full_read_off_edges", "reductions",
                         "scorable", "candidate_covered_3px", "assigned_3px"))
        for batch in batches:
            status = batch["status"]
            for key, rec in sorted(batch["cases"].items()):
                for name, row in batch["medians"][key].items():
                    work = rec.get("work", {}).get(name, {})
                    geom = rec.get("geometry", {})
                    writer.writerow((status["phase"], status["build"], status["cpu"], key, rec["scene"],
                                     rec["family"], rec["n"], rec["seed"], rec["objective"], name,
                                     *(row.get(m, "") for m in MEASURES),
                                     *(work.get(m, "") for m in ("zero_edges", "group_edges",
                                                                 "full_read_off_edges", "reductions")),
                                     *(geom.get(m, "") for m in ("scorable", "candidate_covered_3px", "assigned_3px"))))


def final_summary(run, output, tie_dirs, confirm_dirs, paper_csv):
    protocol = ROOT / "finalization/PROTOCOL_LOCK.json"
    lock = json.loads(protocol.read_bytes())
    assert lock["prose_sha256"] == digest(protocol.with_suffix(".md"))
    assert lock["source_sha256"] == {name: digest(ROOT / name) for name in SOURCE_PATHS}
    outputs = [read_batch(run / name, "confirm") for name in confirm_dirs]
    first, second, sensitivity = outputs
    assert [b["status"]["build"] for b in outputs] == ["O3", "O3", "O2"]
    assert [b["status"]["cpu"] for b in outputs] == [*lock["cpus"], lock["cpus"][0]]
    assert all(b["status"]["protocol_sha256"] == digest(protocol) for b in outputs)
    assert all(b["status"]["producer"] == lock["producer"] for b in outputs)
    assert len(first["cases"]) == 189 and first["cases"] == second["cases"]
    assert first["status"]["binary_sha256"] == second["status"]["binary_sha256"]
    assert sensitivity["cases"] == {key: item for key, item in first["cases"].items()
                                    if item["seed"] == CONFIG["band_seeds"][0]}
    for name in confirm_dirs[1:]:
        assert digest(run / name / "sources.json") == digest(run / confirm_dirs[0] / "sources.json")
    candidate, baseline = (lock[name] for name in ("candidate", "baseline"))
    keys = sorted(first["cases"])
    groups = {"both_O3": [first, second], "CPU3_O3": [first], "CPU14_O3": [second], "CPU3_O2": [sensitivity],
              "CPU3_O3_seed1019": [first]}
    result = {}
    for label, group in groups.items():
        available = set(group[0]["cases"])
        if label == "CPU3_O3_seed1019":
            available = set(sensitivity["cases"])
        result[label] = {}
        for scope, selected in (
            ("all", sorted(available)),
            *((f"n{n}", [key for key in keys if key in available and first["cases"][key]["n"] == n])
              for n in CONFIG["confirmation_sizes"]),
            *((f"s{seed}", [key for key in keys if key in available and first["cases"][key]["seed"] == seed])
              for seed in CONFIG["band_seeds"] if label == "both_O3"),
        ):
            result[label][scope] = {
                competitor: {metric: contrast(group, candidate, competitor, metric, selected, (label, scope))
                             for metric in ("total_ns", "verify_ns", "workflow_ns")}
                for competitor in BASELINES
            }
    ties = [read_batch(run / name, "ties") for name in tie_dirs]
    assert [b["status"]["cpu"] for b in ties] == lock["cpus"]
    assert len(ties[0]["cases"]) == 16 and ties[0]["cases"] == ties[1]["cases"]
    assert all(b["status"]["producer"] == lock["producer"] for b in ties)
    geometry = {field: sum(c["geometry"][field] for c in first["cases"].values())
                for field in ("scorable", "candidate_covered_3px", "assigned_3px")}

    output.mkdir(exist_ok=True)
    export_medians(paper_csv, [*outputs, *ties])
    export_medians(output / "development.csv", [read_batch(run / "producers", "producers"),
                                                read_batch(run / "develop", "develop")])
    save(output / "confirmation_sources.json", json.loads((run / confirm_dirs[0] / "sources.json").read_bytes()))
    save(output / "confirmation_cases.json", first["cases"])
    save(output / "summary.json", {"candidate": candidate, "baseline": baseline, "producer": lock["producer"],
                                   "geometry": geometry, "contrasts": result})
    batches = {}
    for name, batch in zip([*confirm_dirs, *tie_dirs], [*outputs, *ties]):
        batches[name] = batch["status"] | {"timing_rows": batch["timing_rows"]}
    save(output / "batches.json", batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("select", "report"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--confirm", nargs=3, default=("confirm-3", "confirm-14", "confirm-o2"))
    parser.add_argument("--ties", nargs=2, default=("ties-3", "ties-14"))
    parser.add_argument("--paper-csv", type=Path, default=ROOT / "paper/supplementary/ESM_9.csv")
    args = parser.parse_args()
    if args.operation == "select":
        selection = development_selection(args.run)
        save(args.out, selection)
        print(json.dumps(selection, indent=2))
    else:
        final_summary(args.run, args.out, args.ties, args.confirm, args.paper_csv)


if __name__ == "__main__":
    main()
