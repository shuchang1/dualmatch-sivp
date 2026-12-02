"""Replay the verified patch provenance and spot-check sealed costs with NumPy."""
import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from common import HERE, hash_pixels, read_json, save_json, sha256


def photo_provenance(manifest, run, archives):
    result = {}
    for scene, source in manifest["sources"]["Photo Tourism"]["scenes"].items():
        path = archives / source["archive"]
        assert sha256(path) == source["archive_sha256"]
        requests = defaultdict(list)
        points = set()
        cases = [case for case in manifest["cases"] if case["corpus"] == "Photo Tourism" and case["unit"] == scene]
        with ZipFile(path) as archive:
            info = [tuple(map(int, line.split()[:2]))
                    for line in archive.read(source["metadata_member"]).splitlines()]
            for case in cases:
                assert not points.intersection(case["ids_a"])
                points.update(case["ids_a"])
                with np.load(run/case["input"], allow_pickle=False) as saved:
                    for side in ("a", "b"):
                        patches = saved[side]
                        assert np.array_equal(saved[f"ids_{side}"], case[f"ids_{side}"])
                        for i, (patch_id, point, source_image) in enumerate(zip(
                            case[f"patch_ids_{side}"], case[f"ids_{side}"], case[f"image_ids_{side}"], strict=True
                        )):
                            assert info[patch_id] == (point, source_image)
                            sheet, tile = divmod(patch_id, 256)
                            requests[sheet].append((tile, patches[i]))
            for sheet, samples in sorted(requests.items()):
                name = f"patches{sheet+source['first_mosaic_ordinal']:04}.bmp"
                with Image.open(io.BytesIO(archive.read(name))) as image:
                    gray = image.convert("L")
                    for tile, expected in samples:
                        row, col = divmod(tile, 16)
                        actual = gray.crop((64*col, 64*row, 64*(col+1), 64*(row+1)))
                        assert actual.tobytes() == expected.tobytes(), (scene, sheet, tile)
        result[scene] = {"cases": len(cases), "source_points": len(points),
                         "raw_observations_matched": sum(map(len, requests.values()))}
    return result


def full_cost_checks(manifest, run):
    with (run/"certificate_review.csv").open(newline="") as stream:
        reviews = {row["case"]: row for row in csv.DictReader(stream)}
    checks = {}
    for case in manifest["cases"]:
        corpus = case["corpus"]
        key = (corpus, case["unit"] if corpus != "HPatches" else "all", case["n"])
        if key in checks or (corpus == "Synthetic" and case["n"] != 128):
            continue
        with np.load(run/case["input"], allow_pickle=False) as patches:
            a, b = patches["a"].astype(np.int32), patches["b"].astype(np.int32)
        cost = np.empty((len(a), len(b)), dtype=np.int64)
        for row, patch in enumerate(a):
            difference = patch - b
            cost[row] = (difference * difference).sum((1, 2), dtype=np.int64)
        cert = run/"certificates"/f"{case['case']}.npz"
        with np.load(cert, allow_pickle=False) as z:
            sse = cost[np.arange(len(a)), z["assignment"]]
            assert int(sse.sum()) == int(reviews[case["case"]]["objective"])
            slack = cost - z["u"][:, None] - z["v"][None, :]
            assert np.min(slack) == 0 and np.all(slack[np.arange(len(a)), z["assignment"]] == 0)
        assert hash_pixels(cost) == reviews[case["case"]]["reference_cost_matrix_sha256"]
        checks[key] = {"case": case["case"], "integer_edges": cost.size, "matrix_sha256": hash_pixels(cost)}
    return list(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"evidence")
    parser.add_argument("--photo", type=Path, default=HERE/"source-data")
    parser.add_argument("--output", type=Path, default=HERE/"tables"/"independent_archive_replay.json")
    args = parser.parse_args()
    run = args.out/"confirmation"
    manifest = read_json(run/"case_manifest.json")
    assert not args.output.exists()
    source_spots = photo_provenance(manifest, run, args.photo)
    crosschecks = full_cost_checks(manifest, run)
    save_json(args.output, {"source_observations": source_spots, "numpy_full_matrix_checks": crosschecks, "violations": 0})
    print(f"Verified all {sum(r['raw_observations_matched'] for r in source_spots.values())} "
          f"external observations and {len(crosschecks)} full integer matrices", flush=True)


if __name__ == "__main__":
    main()
