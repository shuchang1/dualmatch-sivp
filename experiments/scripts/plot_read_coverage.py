"""Plot read counts for the archived example edges without reproducing source images."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("pt-trevi-n128-c00", "(a) Photo Tourism, Trevi"),
    ("hp-i_ajuntament-e1-n128-s631", "(b) HPatches, i_ajuntament"),
)
SIDE = 64
STRIPE_ROWS = 4
PIXELS = SIDE**2
INK = "#172c3b"
MASK = "#38576a"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def threshold_read(a, b, threshold, assigned):
    if assigned:
        return PIXELS
    if threshold <= 0:
        return 0
    prefix = 0
    for start in range(0, SIDE, STRIPE_ROWS):
        end = start + STRIPE_ROWS
        delta = a[start:end].astype(np.int32) - b[start:end].astype(np.int32)
        prefix += int(np.sum(delta * delta, dtype=np.int64))
        if prefix >= threshold:
            return end * SIDE
    raise ValueError("Archived positive threshold exceeds the displayed edge cost")


def load_cases(confirmation):
    manifest_path = confirmation / "case_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    proofs = json.loads((confirmation / "proof_manifest.json").read_text())
    assert manifest["phase"] == "confirmation"
    assert proofs["case_manifest_sha256"] == digest(manifest_path)
    cases = {row["case"]: row for row in manifest["cases"]}
    with (confirmation / "certificate_review.csv").open(newline="") as stream:
        reviews = {row["case"]: row for row in csv.DictReader(stream)}
    with (confirmation / "exits_per_case.csv").open(newline="") as stream:
        counts = {
            (row["case"], row["edge_type"], int(row["exit_pixel"])): int(row["edge_count"])
            for row in csv.DictReader(stream) if row["block"] == "256"
        }

    for case_id, title in CASES:
        case, proof, review = cases[case_id], proofs["cases"][case_id], reviews[case_id]
        assert case["n"] == 128
        assert all(review[key] == "1" for key in
                   ("reference_accepted", "native_full_accepted", "native_threshold_accepted"))
        source = confirmation / case["input"]
        cert = confirmation / "certificates" / f"{case_id}.npz"
        assert digest(source) == case["input_sha256"]
        assert digest(cert) == proof["proof_sha256"] == review["certificate_sha256"]
        with np.load(source, allow_pickle=False) as pixels, np.load(cert, allow_pickle=False) as data:
            a, b = pixels["a"], pixels["b"]
            assert sha256(a.tobytes()).hexdigest() == case["a_sha256"]
            assert sha256(b.tobytes()).hexdigest() == case["b_sha256"]
            permutation, u, v = data["assignment"], data["u"], data["v"]
        assert sha256(permutation.tobytes()).hexdigest() == review["assignment_sha256"]
        assert int(u.sum()) + int(v.sum()) == proof["objective"] == int(review["objective"])

        edges = []
        for i, owner in ((0, 0), (1, 1), (0, 1), (1, 0)):
            j = int(permutation[owner])
            assigned = i == owner
            threshold = int(u[i]) + int(v[j])
            read = threshold_read(a[i], b[j], threshold, assigned)
            sign = {-1: "negative", 0: "zero", 1: "positive"}[int(np.sign(threshold))]
            kind = "selected" if assigned else sign
            assert counts[case_id, kind, read] > 0
            meta = dict(case=case_id, edge_type=kind, row=i, column=j,
                        dataset_id_x=case["ids_a"][i], dataset_id_y=case["ids_b"][j], threshold=threshold,
                        full_pixel_pairs=PIXELS, threshold_pixel_pairs=read, threshold_rows=read // SIDE)
            edges.append(meta)
        yield title, edges


def draw_panel(ax, title, edges):
    rows = np.arange(len(edges))
    reads = [int(edge["threshold_pixel_pairs"]) for edge in edges]
    labels = [f'{("Assigned" if edge["edge_type"] == "selected" else "Off-assignment")} '
              f'({edge["row"]}, {edge["column"]})' for edge in edges]
    ax.barh(rows, [PIXELS] * len(rows), height=.61, facecolor="#f2f6f7",
            edgecolor=MASK, linewidth=.6, hatch="///", label="Unread")
    ax.barh(rows, reads, height=.61, color=MASK, label="Threshold reads")
    ax.set_yticks(rows, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold", color=INK)
    ax.set_xticks([0, 1024, 2048, 3072, 4096])
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, PIXELS)
    ax.spines[["right", "top", "left"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path,
                        help="Independently replay all plotted read counts from the read-only archive")
    parser.add_argument("--output", type=Path, default=ROOT / "paper/figures/Fig3.pdf")
    parser.add_argument("--csv", type=Path, default=ROOT / "results/patch_coverage_examples.csv")
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    panels = [(title, [row for row in rows if row["case"] == case]) for case, title in CASES]
    if args.confirmation is not None:
        recomputed = [(name, [{k: str(v) for k, v in edge.items()} for edge in edges])
                      for name, edges in load_cases(args.confirmation)]
        assert panels == recomputed
    assert all(len(edges) == 4 and all(int(row["full_pixel_pairs"]) == PIXELS for row in edges)
               for _, edges in panels)

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "hatch.linewidth": .55})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.05), layout="constrained")
    for ax, (title, edges) in zip(axes, panels, strict=True):
        draw_panel(ax, title, edges)
    fig.supxlabel("Pixel pairs read within a full 4096-pair edge", fontsize=8)
    fig.savefig(args.output, metadata={
        "Title": "Read counts for selected archived DualMatch edges",
        "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)


if __name__ == "__main__":
    main()
