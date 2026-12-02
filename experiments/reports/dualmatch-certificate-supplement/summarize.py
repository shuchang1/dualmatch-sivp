"""Validate the sealed matrix and aggregate paired timing and reference diagnostics."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path

import numpy as np

from common import HERE, PROTOCOL, read_json, save_json, seed, sha256
from run import Rows, choice_blocks


def records(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    with Rows(path) as csv_file:
        for row in rows:
            csv_file.append(row)


def paired_timings(run, phase, cpu, cases, blocks):
    path = run / f"cpu-{cpu}" / "timings.csv"
    done = read_json(path.with_name("complete.json"))
    proofs = read_json(run / "proof_manifest.json")
    assert done["cpu"] == cpu and done["violations"] == proofs["violations"] == 0
    assert done["timings_sha256"] == sha256(path)
    assert done["proof_manifest_sha256"] == sha256(run / "proof_manifest.json")
    assert done["cases"] == len(cases) == len(proofs["cases"])
    rows = records(path)
    assert len(rows) == done["records"] == len(cases) * done["repeats"] * len(blocks) * 2
    expected_modes = set(product(blocks, ("full", "threshold")))
    data = defaultdict(dict)
    for row in rows:
        case = cases[row["case"]]
        block = int(row["block"])
        key = (block, row["mode"])
        n = case["n"]
        proof = proofs["cases"][case["case"]]
        assert key in expected_modes and key not in data[row["case"], int(row["repeat"])]
        assert int(row["cpu"]) == cpu and int(row["n"]) == n
        assert row["corpus"] == case["corpus"] and row["unit"] == case["unit"]
        assert int(row["objective"]) == proof["objective"] and row["certificate_sha256"] == proof["proof_sha256"]
        pixels = n*n*4096 if row["mode"] == "full" else proof["work"][str(block)]
        assert int(row["verify_pixel_pairs"]) == pixels
        assert int(row["verify_input_pixel_reads"]) == 2*pixels
        assert int(row["certificate_metadata_bytes"]) == 24*n + 8
        assert int(row["certificate_with_pixels_bytes"]) == (24 + 8192)*n + 8
        if phase == "confirmation":
            assert int(row["total_input_pixel_reads"]) == 2*pixels + 2*n*4096
            assert int(row["total_ns"]) == int(row["producer_ns"]) + int(row["pipeline_verify_ns"])
        data[row["case"], int(row["repeat"])][key] = row
    assert set(data) == set(product(cases, range(done["repeats"])))
    assert all(set(value) == expected_modes for value in data.values())
    for value in data.values():
        assert {int(row["verify_order"]) for row in value.values()} == set(range(len(value)))
        if phase == "confirmation":
            assert {int(row["total_order"]) for row in value.values()} == set(range(len(value)))
    return data, done


def group_keys(case):
    unit = case["unit"]
    n = str(case["n"])
    corpus = case["corpus"]
    if corpus == "HPatches":
        groups = [("hpatches", "all", n), ("hpatches-sequence", unit, n)]
        if n in ("32", "64", "128"):
            groups.extend([("hpatches", "all", "32/64/128"), ("hpatches-sequence", unit, "32/64/128")])
        return groups
    return [("photo" if corpus == "Photo Tourism" else "synthetic", unit, n)]


def basic_stats(samples):
    return float(np.mean(samples)), float(np.quantile(samples, 0.95))


def practical(full, threshold):
    base_mean, base_tail = basic_stats(full)
    mean, tail = basic_stats(threshold)
    improvement = base_mean - mean
    relative = 100 * improvement / base_mean
    p95_ratio = tail / base_tail
    return {
        "full_mean_ms": base_mean, "threshold_mean_ms": mean, "improvement_ms": improvement,
        "improvement_pct": relative, "full_p95_ms": base_tail, "threshold_p95_ms": tail, "p95_ratio": p95_ratio,
        "pass_mean_pct": int(relative >= PROTOCOL["mean_improvement_min_pct"]),
        "pass_mean_ms": int(improvement >= PROTOCOL["mean_improvement_min_ms"]),
        "pass_p95": int(p95_ratio <= PROTOCOL["p95_ratio_max"]),
    }


def aggregate_timing(cases, data, cpu, block):
    groups = defaultdict(list)
    for (case_id, _), modes in data.items():
        case = cases[case_id]
        for group in group_keys(case):
            groups[group].append((case, modes[block, "full"], modes[block, "threshold"]))

    timings, counts = [], []
    for (scope, unit, scale), rows in sorted(groups.items()):
        head = {"scope": scope, "unit": unit, "scale": scale, "cpu": cpu, "block": block,
                "cases": len({case["case"] for case, _, _ in rows}), "timed_pairs": len(rows)}
        for metric in ("verify", "total"):
            full = np.array([int(baseline[metric + "_ns"]) for _, baseline, _ in rows]) / 1e6
            early = np.array([int(result[metric + "_ns"]) for _, _, result in rows]) / 1e6
            evaluations = practical(full, early)
            unit_diff = defaultdict(list)
            for (case, _, _), diff in zip(rows, early - full):
                # Repeat calls are nested inside sequence for HPatches and inside case elsewhere.
                key = case["unit"] if scope.startswith("hpatches") else case["case"]
                unit_diff[key].append(diff)
            differences = np.array([np.mean(unit_diff[k]) for k in sorted(unit_diff)])
            assert np.isclose(differences.mean(), -evaluations["improvement_ms"])
            rng = np.random.default_rng(seed("bootstrap", scope, unit, scale, metric))
            ci_low, ci_high = None, None
            if len(differences) > 1:
                bootstrap = rng.choice(differences, (PROTOCOL["bootstrap_replicates"], len(differences))).mean(axis=1)
                ci_low, ci_high = map(float, np.quantile(bootstrap, [0.025, 0.975]))
            timings.append(head | {"metric": metric, **evaluations,
                                   "pass": int(all(evaluations[k] for k in ("pass_mean_pct", "pass_mean_ms", "pass_p95"))),
                                   "paired_units": len(differences), "units_improved": int(np.count_nonzero(differences < 0)),
                                   "paired_delta_ms": float(differences.mean()),
                                   "paired_delta_ci95_low_ms": ci_low, "paired_delta_ci95_high_ms": ci_high})
        row = head.copy()
        for arm, idx in (("full", 1), ("threshold", 2)):
            for metric in ("verify_pixel_pairs", "verify_input_pixel_reads", "total_input_pixel_reads",
                           "certificate_metadata_bytes", "certificate_with_pixels_bytes", "dual_ms"):
                mean, tail = basic_stats([float(e[idx][metric]) for e in rows])
                row[f"{arm}_{metric}_mean"] = mean
                row[f"{arm}_{metric}_p95"] = tail
        counts.append(row)
    return timings, counts


def development_sweep(run, cases, cpu, blocks):
    data, _ = paired_timings(run, "development", cpu, cases, blocks)
    result = []
    for scope in ["all", *map(str, PROTOCOL["sizes"])]:
        for block, early in product(blocks, ("full", "threshold")):
            rows = [modes[block, early] for (case, _), modes in data.items()
                    if scope == "all" or cases[case]["n"] == int(scope)]
            ns = np.array([int(row["verify_ns"]) for row in rows])
            sse_reads = [int(row["verify_pixel_pairs"]) for row in rows]
            ratios = [int(row["verify_pixel_pairs"]) / (4096 * int(row["n"])**2) for row in rows]
            mean, tail = basic_stats(ns/1e6)
            result.append({"scale": scope, "block": block, "mode": early, "samples": len(rows),
                           "verify_mean_ms": mean, "verify_p95_ms": tail,
                           "pixel_pairs_mean": float(np.mean(sse_reads)), "per_case_pixel_fraction_mean": float(np.mean(ratios))})
    return result


def summarize_exits(run, cases):
    groups = defaultdict(Counter)
    per_case = Counter()
    for row in records(run / "exits_per_case.csv"):
        case = cases[row["case"]]
        block, pixel, count = int(row["block"]), int(row["exit_pixel"]), int(row["edge_count"])
        per_case[case["case"], block, "edges"] += count
        per_case[case["case"], block, "pixels"] += count * pixel
        for group in group_keys(case):
            groups[group, block][row["edge_type"], pixel] += count
    proofs = read_json(run / "proof_manifest.json")["cases"]
    for case, data in proofs.items():
        for block, pixels in data["work"].items():
            assert per_case[case, int(block), "edges"] == cases[case]["n"]**2
            assert per_case[case, int(block), "pixels"] == pixels

    detailed, summary = [], []
    for ((scope, unit, scale), block), histogram in sorted(groups.items()):
        head = {"scope": scope, "unit": unit, "scale": scale, "block": block}
        n_edges = histogram.total()
        selected = histogram["selected", 4096]
        n_off = n_edges - selected
        negative = histogram["negative", 0]
        zeros = histogram["zero", 0]
        positive = n_off - negative - zeros
        full_positive = histogram["positive", 4096]
        crossed = 0
        p50, p95 = None, None
        for (kind, pixel), count in sorted(histogram.items(), key=lambda e: (e[0][1], e[0][0])):
            if kind == "positive":
                crossed += count
                if positive and p50 is None and crossed/positive >= 0.50:
                    p50 = pixel
                if positive and p95 is None and crossed/positive >= 0.95:
                    p95 = pixel
            detailed.append(head | {
                "edge_type": kind, "exit_pixel": pixel, "edge_count": count,
                "percent_all_edges": 100*count/n_edges,
                "percent_unmatched_edges": 100*count/n_off if kind != "selected" else None,
                "percent_positive_unmatched_edges": 100*count/positive if kind == "positive" and positive else None,
                "cumulative_percent_positive_unmatched_edges": 100*crossed/positive if kind == "positive" and positive else None,
            })
        assert crossed == positive
        summary.append(head | {
            "all_edges": n_edges, "selected_edges": selected, "unmatched_edges": n_off,
            "unmatched_negative_threshold_skips": negative, "unmatched_zero_threshold_skips": zeros,
            "unmatched_nonpositive_skip_pct": 100*(negative+zeros)/n_off,
            "unmatched_positive_edges": positive,
            "unmatched_positive_first_block_pct": 100*histogram["positive", block]/positive if positive else None,
            "unmatched_positive_exit_p50_pixel": p50, "unmatched_positive_exit_p95_pixel": p95,
            "unmatched_positive_full_count": full_positive,
            "unmatched_positive_full_pct": 100*full_positive/positive if positive else None,
            "all_edges_full_read_pct": 100*(full_positive+selected)/n_edges,
            "threshold_pixel_pairs": sum(n * px for (_, px), n in histogram.items()),
            "full_pixel_pairs": n_edges * 4096,
            "threshold_pixel_pct": 100*sum(n * px for (_, px), n in histogram.items())/(n_edges*4096),
        })
    return detailed, summary


def summarize_slack(run, cases):
    groups = defaultdict(Counter)
    denom = Counter()
    saved = Counter()
    for row in records(run / "slack_per_case.csv"):
        case = cases[row["case"]]
        block = int(row["block"])
        n, pixels, full = (int(row[k]) for k in ("edge_count", "pixel_pairs", "full_edges"))
        for group in group_keys(case):
            key = group, block
            denom[key] += n
            saved[key] += 4096*n - pixels
            groups[key, row["slack_over_cost"], row["threshold_sign"]].update(n=n, reads=pixels, full=full)

    result = []
    for (((scope, unit, scale), block), band, sign), counts in sorted(groups.items()):
        n, pixels, full = counts["n"], counts["reads"], counts["full"]
        key = (scope, unit, scale), block
        savings = 4096*n - pixels
        result.append({"scope": scope, "unit": unit, "scale": scale, "block": block,
                       "slack_over_cost": band, "threshold_sign": sign, "edge_count": n,
                       "percent_unmatched_edges": 100*n/denom[key], "pixel_pairs": pixels,
                       "mean_read_pixels_per_edge": pixels/n if n else None,
                       "full_read_edges": full, "full_read_pct": 100*full/n if n else None,
                       "saved_pixel_pairs": savings,
                       "share_of_saved_pixel_pairs_pct": 100*savings/saved[key] if saved[key] else None})
    return result


def audit_controls(run, cpus):
    tests = read_json(run / "controls.json")
    results = []
    for cpu in cpus:
        replay = read_json(run / f"cpu-{cpu}" / "control_replay.json")
        by_fixture = {(row["fixture"], row["mode"]): row for row in replay}
        expected = {(test["fixture"], method) for test in tests for method in test["native"]}
        assert set(by_fixture) == expected and len(replay) == len(expected)
        for test in tests:
            assert test["proof_sha256"] == sha256(run / test["proof"])
            assert test["reference"]["accepted"] == test["expected_accept"]
            for method, native in test["native"].items():
                assert by_fixture[test["fixture"], method] == {"fixture": test["fixture"], "mode": method, **native}
                assert native["accepted"] == test["expected_accept"]
                results.append({
                    "cpu": cpu, "fixture": test["fixture"], "method": method, "expected_accept": int(test["expected_accept"]),
                    "integer_reference_accepted": int(test["reference"]["accepted"]),
                    "native_accepted": int(native["accepted"]), "integer_reference_reason": test["reference"]["reason"],
                    "integer_optimum": test["reference_optimum"], "native_objective": native.get("objective"),
                    "native_pixel_pairs_on_accept": native.get("pixel_pairs"),
                    "minimum_slack": test["reference"].get("min_slack"),
                    "max_selected_abs_slack": test["reference"].get("max_selected_abs_slack"),
                })
    return results


def audit_datasets(manifest):
    used = manifest["sources"]["HPatches"]["historical_sequences"]
    hp = {c["unit"] for c in manifest["cases"] if c["corpus"] == "HPatches"}
    assert not set(used) & hp
    photo_points = defaultdict(set)
    photo_cases = Counter()
    for case in manifest["cases"]:
        if case["corpus"] != "Photo Tourism":
            continue
        scene, n = case["unit"], case["n"]
        scene_meta = manifest["sources"]["Photo Tourism"]["scenes"][scene]
        key = scene if scene_meta["disjoint_across_sizes"] else (scene, n)
        aa = dict(zip(case["ids_a"], zip(case["patch_ids_a"], case["image_ids_a"])))
        bb = dict(zip(case["ids_b"], zip(case["patch_ids_b"], case["image_ids_b"])))
        assert len(aa) == len(bb) == len(case["ids_a"]) == len(case["ids_b"]) == n
        assert aa.keys() == bb.keys() and not (set(aa) & photo_points[key])
        assert all(aa[key][0] != bb[key][0] and aa[key][1] != bb[key][1] for key in aa)
        photo_points[key].update(aa)
        photo_cases[scene, n] += 1
    assert len(photo_cases) == len(PROTOCOL["photo_scenes"]) * len(PROTOCOL["sizes"])
    assert set(photo_cases.values()) == {PROTOCOL["photo_cases_per_scene_size"]}


def monitor(run, phase, cpu):
    path = run / f"cpu-{cpu}" / "sibling_load.csv"
    windows = records(path)
    sibling = [float(r["sibling_active_fraction"]) for r in windows if r["sibling_active_fraction"]]
    assert sibling
    return {"phase": phase, "cpu": cpu, "sibling": int(windows[0]["sibling"]), "windows": len(windows),
            "valid_sibling_windows": len(sibling), "sibling_gt_10pct_windows": sum(v > .1 for v in sibling),
            "sibling_peak_fraction": max(sibling),
            "other_on_target_gt_10pct_windows": sum(float(r["estimated_other_fraction"]) > .1 for r in windows),
            "other_on_target_peak_estimated_fraction": max(float(r["estimated_other_fraction"]) for r in windows)}


def plot_exits(histogram, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        ("photo", "trevi", "Trevi", "#245d8f", "-"),
        ("photo", "notredame", "Notre Dame", "#b45027", "--"),
        ("photo", "halfdome", "Half Dome", "#207768", "-."),
        ("hpatches", "all", "HPatches", "#534880", ":"),
    ]
    block = PROTOCOL["primary_block_pixels"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.8), sharex=True, sharey=True)
    for n, ax in zip(PROTOCOL["sizes"], axes.flat):
        for scope, unit, label, color, line in groups:
            rows = [r for r in histogram if r["scope"] == scope and r["unit"] == unit and r["scale"] == str(n)
                    and r["block"] == block and r["edge_type"] == "positive"]
            ax.step([0, *(r["exit_pixel"] for r in rows)],
                    [0, *(r["cumulative_percent_positive_unmatched_edges"] for r in rows)],
                    where="post", label=label, color=color, linestyle=line, linewidth=2)
        ax.set_title(f"{n} patches per side")
        ax.grid(axis="y", alpha=.2)
        ax.set_xlim(0, 4140)
        ax.set_ylim(0, 103)
        ax.set_xticks([0, 1024, 2048, 3072, 4096])
        ax.set_yticks([0, 25, 50, 75, 100])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=4, frameon=False, bbox_to_anchor=(.52, .99))
    fig.supxlabel("Pixels read per edge", y=.04)
    fig.supylabel("Positive-threshold unmatched edges exited (%)", x=.035)
    fig.subplots_adjust(left=.12, right=.97, bottom=.12, top=.87, wspace=.17, hspace=.28)
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"evidence", help="Input and timing files")
    parser.add_argument("--tables", type=Path, default=HERE/"tables", help="New output directory")
    args = parser.parse_args()
    selection = read_json(args.out/"selection.json")
    blocks = choice_blocks(selection)
    cpus = PROTOCOL["confirmation_cpus"]
    dev, run = args.out/"development", args.out/"confirmation"
    manifest = read_json(run/"case_manifest.json")
    audit_datasets(manifest)
    cases = {case["case"]: case for case in manifest["cases"]}
    proofs = read_json(run/"proof_manifest.json")
    review = {row["case"]: row for row in records(run/"certificate_review.csv")}
    assert set(cases) == set(proofs["cases"]) == set(review)
    for case_id, row in review.items():
        assert row["reference_accepted"] == row["native_full_accepted"] == row["native_threshold_accepted"] == "1"
        assert row["same_reference_indices"] == "1" or row["has_multiple_optima"] == "1"
        assert row["max_selected_abs_slack"] == "0" and row["min_slack"] == "0"
        assert row["certificate_sha256"] == proofs["cases"][case_id]["proof_sha256"]
    timings, counts, devices = [], [], []
    for cpu in cpus:
        data, device = paired_timings(run, "confirmation", cpu, cases, blocks)
        devices.append(device)
        for block in blocks:
            t, c = aggregate_timing(cases, data, cpu, block)
            timings.extend(t)
            counts.extend(c)
    assert len({d["physical_socket"] for d in devices}) == len(devices) == 2
    assert devices[0]["verifier_binaries"] == devices[1]["verifier_binaries"]
    control_rows = audit_controls(run, cpus)
    hist, hist_summary = summarize_exits(run, cases)
    strata = summarize_slack(run, cases)

    args.tables.mkdir(parents=True)
    dev_cases = {case["case"]: case for case in read_json(dev/"case_manifest.json")["cases"]}
    write_rows(args.tables/"development_sweep.csv", development_sweep(dev, dev_cases, cpus[0], PROTOCOL["development_blocks"]))
    write_rows(args.tables/"scene_scale.csv", [r for r in timings if r["scope"] != "hpatches-sequence"])
    write_rows(args.tables/"hpatches_sequence_pairs.csv", [r for r in timings if r["scope"] == "hpatches-sequence"])
    write_rows(args.tables/"reads_and_certificate_overhead.csv", counts)
    write_rows(args.tables/"exit_positions.csv", hist)
    write_rows(args.tables/"exit_summary.csv", hist_summary)
    write_rows(args.tables/"slack_strata.csv", strata)
    write_rows(args.tables/"adversarial_outcomes.csv", control_rows)
    load = [monitor(dev, "development", cpus[0]), *(monitor(run, "confirmation", cpu) for cpu in cpus)]
    write_rows(args.tables/"cpu_load.csv", load)
    plot_exits(hist, args.tables/"positive_exit_cdf.png")
    decisions = defaultdict(dict)
    for row in timings:
        if row["scope"] in ("photo", "hpatches"):
            key = (row["scope"], row["unit"], row["scale"], row["block"], row["metric"])
            decisions[key][row["cpu"]] = row["pass"]
    write_rows(args.tables/"practical_gates.csv", [
        {"scope": scope, "unit": unit, "scale": scale, "block": block, "metric": metric,
         **{f"cpu_{cpu}_pass": by_cpu[cpu] for cpu in cpus}, "both_sockets_pass": int(all(by_cpu.values()))}
        for (scope, unit, scale, block, metric), by_cpu in sorted(decisions.items())
    ])
    save_json(args.tables/"audit_summary.json", {
        "cases_by_corpus": dict(Counter(case["corpus"] for case in cases.values())),
        "unique_optimum_cases": sum(row["has_multiple_optima"] == "0" for row in review.values()),
        "tied_optimum_cases": sum(row["has_multiple_optima"] == "1" for row in review.values()),
        "reference_index_differences_on_tied_optima": sum(row["same_reference_indices"] == "0" for row in review.values()),
        "same_producer_objective_or_index_differences": 0,
        "verdict_differences": 0,
        "control_cases": proofs["controls"],
        "expected_invalid_cases": len({r["fixture"] for r in control_rows if not r["expected_accept"]}),
        "expected_valid_control_cases": len({r["fixture"] for r in control_rows if r["expected_accept"]}),
        "development_cases": len(dev_cases),
        "devices": devices,
        "confirmation_timed_pairs_per_block_metric_across_cpus": len(cases) * PROTOCOL["confirmation_repeats"] * len(cpus),
    })
    print(f"Validated and summarized {len(cases)} confirmation cases across {len(cpus)} sockets.", flush=True)


if __name__ == "__main__":
    main()
