"""Rebuild manuscript table values and the latency figure from the frozen summaries."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RESULTS = ROOT / "results"
SUPPLEMENT = PAPER / "supplementary"
SCOPES = ("verification_only", "production_inclusive")
GROUPS = (
    ("HPatches", "HPatches", "all"),
    ("Trevi", "Photo Tourism", "trevi"),
    ("Notre Dame", "Photo Tourism", "notredame"),
    ("Half Dome", "Photo Tourism", "halfdome"),
)
SIZES = (32, 64, 128, 256)


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def extent(values, digits=1):
    values = list(values)
    return f"{min(values):.{digits}f}--{max(values):.{digits}f}"


def table_rows(cells):
    return "\n".join(" & ".join(map(str, row)) + r" \\" for row in cells)


def comparison_values(macros):
    strata = rows(SUPPLEMENT / "ESM_4.csv")
    real_keys = {(corpus, unit) for _, corpus, unit in GROUPS}
    real = [row for row in strata if (row["corpus"], row["stratum"]) in real_keys]
    large = [row for row in real if int(row["n"]) >= 64]
    assert len(real) == len(GROUPS) * len(SIZES) * 2 * len(SCOPES)
    real_cases = [row for row in rows(SUPPLEMENT / "ESM_5.csv") if row["corpus"] != "Synthetic"]
    assert len(real_cases) == 1536
    assert all(float(row[f"dualmatch_p95_{kind}_ms"]) < float(row[f"optimized_p95_{kind}_ms"])
               for row in real for kind in ("case", "call"))

    for scope, label in zip(SCOPES, ("Verify", "Total")):
        blocks = [row for row in large if row["scope"] == scope]
        macros[label + "Savings"] = extent(-float(row["relative_latency_change_pct"]) for row in blocks)
        macros[label + "Absolute"] = extent((-float(row["paired_mean_delta_ms"]) for row in blocks), 2)
        macros[label + "Small"] = extent((-float(row["paired_mean_delta_ms"]) for row in real
                                          if row["n"] == "32" and row["scope"] == scope), 3)

        table = []
        for name, corpus, unit in GROUPS:
            group = [row for row in blocks if (row["corpus"], row["stratum"]) == (corpus, unit)]
            assert len(group) == 6
            example, = (row for row in group if row["cpu"] == "3" and row["n"] == "128")
            change = extent(-float(row["relative_latency_change_pct"]) for row in group)
            cells = [f"{float(example[field]):.3f}" for field in
                     ("optimized_mean_case_ms", "dualmatch_mean_case_ms")]
            delta = float(example["paired_mean_delta_ms"])
            table.append([name, change, *cells, rf"\({delta:.3f}\)"])
        macros[label + "Rows"] = table_rows(table)

        suffix = f"_{scope}_median_ms"
        slower = [row for row in real_cases if float(row["dualmatch_256" + suffix]) >
                  float(row["optimized_full_sse" + suffix])]
        assert all(row["n"] in ("32", "64") for row in slower)
        macros[label + "SlowerCases"] = len(slower)

    for method, label in (("optimized", "Full"), ("dualmatch", "Threshold")):
        macros[label + "ProducerShare"] = extent(float(row[f"{method}_producer_share_pct"])
                                                   for row in large if row["scope"] == SCOPES[1])
    macros["ThresholdReadShare"] = extent(float(row["dualmatch_read_pct_of_optimized"]) for row in large)

    diagnostics = []
    for case, label in (("near_equal", "Near-equal"), ("multiple_optima", "All-tied")):
        results = []
        for scope in SCOPES:
            group = [row for row in strata if row["corpus"] == "Synthetic" and row["stratum"] == case
                     and row["scope"] == scope]
            assert len(group) == 8 and all(float(row["dualmatch_read_pct_of_optimized"]) == 100 for row in group)
            assert all(float(row["dualmatch_mean_pixel_pairs"]) == int(row["n"])**2 * 4096 for row in group)
            slower = sum(float(row["paired_mean_delta_ms"]) > 0 for row in group)
            peak = max(float(row["relative_latency_change_pct"]) for row in group)
            results.extend((f"{slower}/8", f"{peak:.1f}"))
        diagnostics.append([label, *results])
    macros["TieRows"] = table_rows(diagnostics)
    return real


def correctness_values(macros):
    reviews = rows(RESULTS / "certificate_review.csv")
    assert len({r["case"] for r in reviews}) == len(reviews) == 788
    assert all(r["reference_accepted"] == r["native_full_accepted"] == r["native_threshold_accepted"] == "1"
               for r in reviews)
    for corpus, count in Counter(r["corpus"] for r in reviews).items():
        macros[{"HPatches": "AuditHPatches", "Photo Tourism": "AuditPhoto", "Synthetic": "AuditSynthetic"}[corpus]] = count
    tied = [r for r in reviews if r["has_multiple_optima"] == "1"]
    assert all(r["has_multiple_optima"] == "1" for r in reviews if r["same_reference_indices"] == "0")
    macros["AuditTotal"] = len(reviews)
    macros["AuditTied"] = len(tied)
    macros["AuditAlternate"] = sum(r["same_reference_indices"] == "0" for r in tied)

    controls = rows(RESULTS / "optimized-full-sse" / "certificate-controls.csv")
    assert all(r["accepted"] == r["expected_accept"] for r in controls)
    fixture_sets = [{r["fixture"] for r in controls if r["accepted"] == value} for value in ("1", "0")]
    assert not fixture_sets[0] & fixture_sets[1]
    assert all(sum(r["fixture"] == fixture for r in controls) == 6 for fixture in set.union(*fixture_sets))
    macros["ControlsAccepted"], macros["ControlsRejected"] = map(len, fixture_sets)


def sensitivity_values(macros):
    aggregate = sorted((row for row in rows(SUPPLEMENT / "ESM_6.csv") if row["corpus"] == "all"),
                       key=lambda row: int(row["block"]))
    small, reference, large, largest = aggregate
    assert [int(row["block"]) for row in aggregate] == [128, 256, 512, 1024]
    assert all(row["p95_exact_crossing_pixel"] == "3372" for row in aggregate)
    macros["CheckpointRows"] = table_rows([
        [row["block"], f"{float(row['read_pct_of_256']):.1f}", f"{float(row['mean_case_verify_ms']):.3f}",
         f"{float(row['p95_case_verify_ms']):.3f}", row["p95_checkpoint_pixel"]] for row in aggregate
    ])
    ref = float(reference["mean_case_verify_ms"])
    macros["CheckpointSavings"] = f"{100*(1-float(large['mean_case_verify_ms'])/ref):.1f}"
    macros["CheckpointTime"] = f"{ref-float(large['mean_case_verify_ms']):.3f}"
    macros["CheckpointExtraReads"] = f"{float(large['read_pct_of_256'])-100:.1f}"
    macros["CheckpointFewerReductions"] = f"{100*(1-float(large['read_pct_of_256'])/200):.1f}"
    medians = rows(SUPPLEMENT / "ESM_7.csv")
    by_case = {}
    for row in medians:
        by_case.setdefault(row["case"], []).append(row)
    assert len(by_case) == 40 and all(len(values) == 4 for values in by_case.values())
    for row in (small, reference, large, largest):
        cut = [r for r in medians if r["block"] == row["block"]]
        assert abs(mean(float(r["median_verify_ms"]) for r in cut)-float(row["mean_case_verify_ms"])) < 1e-12
        assert sum(int(r["pixel_pairs"]) for r in cut) == int(row["pixel_pairs"])
    macros["CheckpointWins"] = sum(min(case, key=lambda r: float(r["median_verify_ms"]))["block"] == "512"
                                  for case in by_case.values())


def latency_figure(real):
    import matplotlib.pyplot as plt

    lookup = {(r["corpus"], r["stratum"], int(r["n"]), r["scope"]): r for r in real if r["cpu"] == "3"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.1), layout="constrained",
                             sharex=True, sharey=True)
    for ax, (title, corpus, unit) in zip(axes.flat, GROUPS):
        for scope, color, symbol in zip(SCOPES, ("#15507b", "#9d3a19"), ("o", "^")):
            for method, linestyle in (("optimized", "--"), ("dualmatch", "-")):
                series = [float(lookup[corpus, unit, n, scope][f"{method}_mean_case_ms"]) for n in SIZES]
                ax.plot(range(len(SIZES)), series, color=color, marker=symbol, linestyle=linestyle,
                        linewidth=1.0, markersize=3.2)
        ax.set_title(title, loc="left", fontsize=8.5, weight="bold")
        ax.set_yscale("log")
        ax.set_yticks([0.25, 1, 4, 16, 64], labels=["0.25", "1", "4", "16", "64"])
        ax.set_xticks(range(len(SIZES)), labels=SIZES)
        ax.grid(axis="y", which="major", color="0.85", linewidth=0.5)
        ax.tick_params(axis="both", length=2.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Latency (ms)")
    for ax in axes[-1, :]:
        ax.set_xlabel("Patches per side")
    fig.savefig(PAPER / "figures/Fig4.pdf", metadata={"Creator": "scripts/summarize_manuscript.py",
                                                     "CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true", help="also regenerate Fig4.pdf with Matplotlib")
    args = parser.parse_args()
    macros = {}
    real = comparison_values(macros)
    correctness_values(macros)
    sensitivity_values(macros)
    body = "\n".join(r"\newcommand{\DM" + name + "}{" + str(value) + "}" for name, value in macros.items())
    (PAPER / "evidence_values.tex").write_text("% Generated by scripts/summarize_manuscript.py.\n" + body + "\n",
                                             encoding="utf-8")
    if args.figure:
        latency_figure(real)


if __name__ == "__main__":
    main()
