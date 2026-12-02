from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def report(out, rows, methods):
    success = [r for r in rows if r.get("status") == "complete"]
    uses = {}
    for r in success:
        uses[(r["method"], r["n"])] = uses.get((r["method"], r["n"]), 0) + 1
    for r in success:
        amortized = r.get("profile_setup_ms", 0.0)/uses[(r["method"], r["n"])]
        r["amortized_profile_ms"] = amortized
        r["producer_with_profile_ms"] = r["producer_ms"] + amortized
        r["cold_start_with_profile_ms"] = r["producer_ms"] + r.get("profile_setup_ms", 0.0)
    write_csv(out / "runs.csv", rows)
    by_case = {}
    for r in success:
        by_case.setdefault(r["case_id"], {})[r["method"]] = r
    all_common = [group for group in by_case.values() if all(m in group for m in methods)]
    fallback_ids = {r["case_id"] for r in success if r.get("budget_fallback", False)}
    # A deadline-induced dense fallback changes the policy being timed.  Retain
    # every raw record, but remove its whole paired case from the primary table,
    # including baseline rows that did not themselves fall back.
    common = [group for group in all_common
              if not any(r.get("budget_fallback", False) for r in group.values())]
    fallback_rows = [dict(r, case_excluded_from_primary=True) for r in rows
                     if r.get("case_id") in fallback_ids]
    write_csv(out / "budget_fallback_cases.csv", fallback_rows)
    excluded_common = len(all_common) - len(common)
    summaries = []
    for m in methods:
        vals = [g[m] for g in common]
        if not vals:
            continue
        summaries.append({"method": m, "common_cases": len(vals),
                          "producer_ms_mean": float(np.mean([r["producer_ms"] for r in vals])),
                          "producer_with_profile_ms_mean": float(np.mean([r["producer_with_profile_ms"] for r in vals])),
                          "producer_ms_p95": float(np.percentile([r["producer_ms"] for r in vals], 95)),
                          "verify_ms_mean": float(np.mean([r["verify_ms"] for r in vals])),
                          "end_to_end_ms_mean": float(np.mean([r["producer_ms"] + r["verify_ms"] for r in vals])),
                          "end_to_end_with_profile_ms_mean": float(np.mean([r["producer_with_profile_ms"] + r["verify_ms"] for r in vals])),
                          "unique_pair_fraction_mean": float(np.mean([r["unique_pairs"] / r["n"]**2 for r in vals])),
                          "matching_accuracy_mean": float(np.mean([r["matching_accuracy"] for r in vals])),
                          "objective_mismatches": sum(r["objective_mismatch"] for r in vals),
                          "assignment_disagreements": sum(r["assignment_disagreement"] for r in vals),
                          "budget_fallbacks": sum(r["budget_fallback"] for r in vals)})
    write_csv(out / "summary.csv", summaries)
    paired = []
    if "dualmatch" in methods:
        for g in common:
            main = g["dualmatch"]
            for baseline in [m for m in methods if m != "dualmatch"]:
                other = g[baseline]
                paired.append({"case_id": main["case_id"], "sequence": main["sequence"], "n": main["n"], "target": main["target"],
                               "subset_seed": main["subset_seed"], "baseline": baseline,
                               "producer_ms_difference": main["producer_ms"] - other["producer_ms"],
                               "producer_with_profile_ms_difference": main["producer_with_profile_ms"] - other["producer_with_profile_ms"],
                               "producer_speedup_baseline_over_main": other["producer_ms"] / max(main["producer_ms"], 1e-12),
                               "end_to_end_ms_difference": main["producer_ms"] + main["verify_ms"] - other["producer_ms"] - other["verify_ms"],
                               "unique_pairs_difference": main["unique_pairs"] - other["unique_pairs"]})
    write_csv(out / "paired.csv", paired)
    intervals = []
    rng = np.random.default_rng(2026)
    for baseline in sorted(set(r["baseline"] for r in paired)):
        values = {}
        for r in paired:
            if r["baseline"] == baseline:
                values.setdefault(r["sequence"], []).append(r["producer_ms_difference"])
        clusters = np.array([np.mean(v) for v in values.values()])
        item = {"baseline": baseline, "independent_sequence_count": len(clusters), "mean_paired_ms": float(clusters.mean()),
                "interval_scope": "descriptive sequence-cluster bootstrap, subsets/views are dependent"}
        if len(clusters) >= 3:
            boot = rng.choice(clusters, (1000, len(clusters)), replace=True).mean(1)
            item.update(ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)))
        intervals.append(item)
    write_csv(out / "paired_sequence_intervals.csv", intervals)
    text = ["# Actual run summary", "", f"Primary paired cases without budget fallback: {len(common)}. All common complete cases: {len(all_common)}. Failed/incomplete rows: {len(rows)-len(success)}.",
            f"Budget-fallback cases: {len(fallback_ids)}; {excluded_common} otherwise complete paired cases excluded for every method. All affected method rows are retained in budget_fallback_cases.csv and the original runs.csv.", "",
            "Results concern canonical integer pixel-SSE assignment, not SIFT/learned-descriptor SOTA.",
            "Producer time includes lower bounds, planning, all exact computations, assignment solves and dual construction. Independent verification is reported separately and in end-to-end columns.", "",
            "| Method | Producer mean ms | Producer + profile amortized ms | Producer P95 ms | Verify mean ms | Exact pair fraction |", "|---|---:|---:|---:|---:|---:|"]
    for r in summaries:
        text.append(f"| {r['method']} | {r['producer_ms_mean']:.4f} | {r['producer_with_profile_ms_mean']:.4f} | {r['producer_ms_p95']:.4f} | {r['verify_ms_mean']:.4f} | {r['unique_pair_fraction_mean']:.4f} |")
    text += ["", "Lower pair counts do not imply a wall-clock speedup. Equal optimal objectives do not imply identical assignments under ties."]
    (out / "SUMMARY.md").write_text("\n".join(text), encoding="utf-8")
    if summaries:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        names = [r["method"] for r in summaries]
        axes[0].bar(names, [r["producer_ms_mean"] for r in summaries], color="#2b7a8f")
        axes[0].bar(names, [r["producer_with_profile_ms_mean"]-r["producer_ms_mean"] for r in summaries],
                    bottom=[r["producer_ms_mean"] for r in summaries], color="#aacbd1", label="Profile amortization")
        axes[0].set_ylabel("Producer + amortized profile, mean ms")
        axes[0].legend(fontsize=8)
        axes[1].bar(names, [r["unique_pair_fraction_mean"] for r in summaries], color="#c87a45")
        axes[1].set_ylabel("Unique exact pairs / all pairs")
        for ax in axes:
            ax.tick_params(axis="x", rotation=40); ax.grid(axis="y", alpha=.2)
        fig.suptitle(f"DualMatch: {len(common)} common complete paired cases")
        fig.tight_layout(); fig.savefig(out / "cost_comparison.png", dpi=160); plt.close(fig)
    return {"common_complete_cases": len(common), "all_common_complete_cases": len(all_common),
            "excluded_budget_fallback_cases": excluded_common,
            "all_budget_fallback_cases": len(fallback_ids),
            "budget_fallback_method_rows": sum(bool(r.get("budget_fallback", False)) for r in success),
            "completed_method_rows": len(success), "failed_method_rows": len(rows)-len(success)}
