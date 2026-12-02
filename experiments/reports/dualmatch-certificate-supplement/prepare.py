"""Freeze canonical pixels and identities before running either confirmation verifier."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
from itertools import product
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from common import HERE, PHOTO_PUBLISHER, PRIOR, PROTOCOL, ROOT, hash_pixels, read_json, save_json, seed, sha256

sys.path.insert(0, str(ROOT / "code" / "DualMatch"))
from dualmatch.costs import canonical
from dualmatch.data import read_strip


def historical_hpatches(roster):
    plan_names = ("038-dual-dev", "041-dual-shift", "045-dual-checker-dev", "051-dual-confirm")
    plans = [ROOT / "plans" / f"{name}.matrix.json" for name in plan_names]
    preflight = PRIOR / "preflight" / "DualMatch-data.json"
    scopes = [ROOT / "code" / "DualMatch", PRIOR / "code" / "DualMatch"]
    scopes += [PRIOR / name for name in ("diagnostic_dualmatch", "diagnostic_ready4", "full", "confirmation")]
    scopes += sorted((ROOT / "attempts").glob("*dual*"))
    manifests = {p for scope in scopes for p in scope.rglob("data_manifest.json")}
    manifests.update((ROOT / "attempts").glob("*/jobs/DualMatch*/data_manifest.json"))
    sources = sorted({ROOT / "plans" / "hpatches.split.json", preflight, *plans, *manifests})
    used = defaultdict(list)
    for path in sources:
        raw = path.read_text()
        # The preflight also inventories files that were downloaded but never used.
        if path == preflight:
            raw = str(read_json(path)["profiles"])
        if path in manifests and '"source": "generated_diagnostic"' in raw:
            continue
        for name in sorted(set(re.findall(r"\b[iv]_[a-z0-9_-]+\b", raw)) & roster):
            used[name].append(str(path.relative_to(ROOT.parent)))
    return {
        "historical_sequences": dict(sorted(used.items())),
        "historical_source_sha256": {str(p.relative_to(ROOT.parent)): sha256(p) for p in sources},
    }


class Inputs:
    def __init__(self, out):
        self.out = out
        (out / "inputs").mkdir(parents=True)
        self.cases = []
        self.sources = {}

    def add(self, case_id, corpus, unit, condition, draw, a, b, ids_a, ids_b, **metadata):
        n = len(a)
        assert a.shape == b.shape == (n, 64, 64) and a.dtype == b.dtype == np.uint8
        assert len(set(ids_a)) == len(set(ids_b)) == n and set(ids_a) == set(ids_b)
        path = self.out / "inputs" / f"{case_id}.npz"
        assert not path.exists()
        np.savez(path, a=a, b=b, ids_a=ids_a, ids_b=ids_b)
        self.cases.append({
            "case": case_id, "corpus": corpus, "unit": unit, "condition": condition, "draw": draw, "n": n,
            "input": str(path.relative_to(self.out)), "input_sha256": sha256(path),
            "a_sha256": hash_pixels(a), "b_sha256": hash_pixels(b),
            "ids_a": list(map(int, ids_a)), "ids_b": list(map(int, ids_b)), **metadata,
        })


def hpatches(inputs, strips, phase):
    roster = {p.parent.name for p in strips.glob("*/ref.png")}
    history = historical_hpatches(roster)
    used = set(history["historical_sequences"])
    available = roster - used
    dev = PROTOCOL["development_sequences"]
    assert set(dev) <= used
    holdout = {
        prefix: sorted((s for s in available if s.startswith(prefix)),
                       key=lambda s: (seed("hpatches-holdout", s), s))[:PROTOCOL["hpatches_sequences_per_type"]]
        for prefix in ("i_", "v_")
    }
    assert all(len(s) == PROTOCOL["hpatches_sequences_per_type"] for s in holdout.values())
    selected = dev if phase == "development" else holdout["i_"] + holdout["v_"]
    seeds = PROTOCOL["development_seeds" if phase == "development" else "hpatches_seeds"]
    source_files = {}
    for sequence in selected:
        ref_path = strips / sequence / "ref.png"
        ref = read_strip(ref_path)
        source_files[str(ref_path.relative_to(strips))] = sha256(ref_path)
        for target in PROTOCOL["hpatches_targets"]:
            target_path = strips / sequence / f"{target}.png"
            perturbed = read_strip(target_path)
            source_files[str(target_path.relative_to(strips))] = sha256(target_path)
            assert len(ref) == len(perturbed) and len(ref) >= max(PROTOCOL["sizes"])
            for n, draw in product(PROTOCOL["sizes"], seeds):
                key = ("hpatches", sequence, target, draw, n)
                ids = np.sort(np.random.default_rng(seed(*key, "subset")).choice(len(ref), n, replace=False))
                ids_a = np.random.default_rng(seed(*key, "left")).permutation(ids)
                ids_b = np.random.default_rng(seed(*key, "right")).permutation(ids)
                inputs.add(f"hp-{sequence}-{target}-n{n:03}-s{draw}", "HPatches", sequence, target, draw,
                           canonical(ref[ids_a]), canonical(perturbed[ids_b]), ids_a, ids_b)
    inputs.sources["HPatches"] = {
        "publisher": "https://github.com/hpatches/hpatches-dataset",
        "strips": str(strips), "phase_sequences": selected, "holdout": holdout,
        "eligible_sequence_count": len(available), "roster_count": len(roster),
        "strips_sha256": source_files, **history,
    }


def photo(inputs, archives):
    cases_per_size = PROTOCOL["photo_cases_per_scene_size"]
    sizes = PROTOCOL["sizes"]
    inputs.sources["Photo Tourism"] = {"publisher": PHOTO_PUBLISHER, "scenes": {}}
    for scene in PROTOCOL["photo_scenes"]:
        path = archives / f"{scene}.zip"
        with ZipFile(path) as archive:
            info_name, = [name for name in archive.namelist() if Path(name).name.lower() == "info.txt"]
            info_bytes = archive.read(info_name)
            info = np.loadtxt(io.BytesIO(info_bytes), dtype=np.int64, ndmin=2)
            assert info.shape[1] >= 2
            point_ids, image_ids = info[:, 0], info[:, 1]
            observed = defaultdict(list)
            for patch_id, point_id in enumerate(point_ids):
                observed[int(point_id)].append(patch_id)
            eligible = {
                point: np.array(patches, dtype=np.int64)
                for point, patches in sorted(observed.items())
                if len(patches) >= 2 and np.ptp(image_ids[patches]) > 0
            }

            pool = np.array(list(eligible), dtype=np.int64)
            # Prefer disjoint cases across every size; if the archive is too small,
            # independently partition the eligible points at each size.
            disjoint_across_sizes = len(pool) >= cases_per_size * sum(sizes)
            assert len(pool) >= cases_per_size * max(sizes)
            scene_order = np.random.default_rng(seed("photo", scene, "points")).permutation(pool)
            cases = []
            offset = 0
            for n in sizes:
                if not disjoint_across_sizes:
                    scene_order = np.random.default_rng(seed("photo", scene, n, "points")).permutation(pool)
                    offset = 0
                for draw in range(cases_per_size):
                    points = scene_order[offset:offset + n]
                    offset += n
                    key = ("photo", scene, n, draw)
                    observations = np.random.default_rng(seed(*key, "observations"))
                    left, right = [], []
                    for point in points:
                        records = eligible[point]
                        a = int(observations.choice(records))
                        b = int(observations.choice(records[image_ids[records] != image_ids[a]]))
                        left.append(a)
                        right.append(b)
                    order_a = np.random.default_rng(seed(*key, "left")).permutation(n)
                    order_b = np.random.default_rng(seed(*key, "right")).permutation(n)
                    cases.append((n, draw, np.array(left)[order_a], np.array(right)[order_b]))

            # Only decode mosaics required by the already frozen sampling rule.
            bitmaps = sorted(name for name in archive.namelist()
                             if re.fullmatch(r"patches\d+\.bmp", Path(name).name, re.IGNORECASE))
            extra_bitmaps = [name for name in archive.namelist()
                             if name.lower().endswith(".bmp") and name not in bitmaps]
            assert len(bitmaps) == (len(info) + 255) // 256
            bmp_ordinals = [int(re.search(r"(\d+)\.bmp$", name, re.IGNORECASE)[1]) for name in bitmaps]
            assert bmp_ordinals == list(range(bmp_ordinals[0], bmp_ordinals[0] + len(bitmaps)))
            needed = defaultdict(set)
            for _, _, aa, bb in cases:
                for patch_id in (*aa, *bb):
                    sheet, tile = divmod(int(patch_id), 256)
                    needed[sheet].add(tile)
            pixels = {}
            mosaic_sha256 = {}
            for sheet, tiles in sorted(needed.items()):
                member = bitmaps[sheet]
                bmp = archive.read(member)
                mosaic_sha256[member] = hashlib.sha256(bmp).hexdigest()
                with Image.open(io.BytesIO(bmp)) as image:
                    assert image.size == (1024, 1024)
                    values = np.asarray(image.convert("RGB"))
                    assert np.array_equal(values[:, :, 0], values[:, :, 1])
                    assert np.array_equal(values[:, :, 0], values[:, :, 2])
                    gray = values[:, :, 0]
                    for tile in tiles:
                        row, col = divmod(tile, 16)
                        pixels[sheet * 256 + tile] = gray[row*64:(row+1)*64, col*64:(col+1)*64].copy()
            for n, draw, aa, bb in cases:
                ids_a, ids_b = point_ids[aa], point_ids[bb]
                right_pos = {point: k for k, point in enumerate(ids_b)}
                assert all(image_ids[aa[k]] != image_ids[bb[right_pos[point]]] for k, point in enumerate(ids_a))
                inputs.add(
                    f"pt-{scene}-n{n:03}-c{draw:02}", "Photo Tourism", scene, "distinct-source-image", draw,
                    np.stack([pixels[i] for i in aa]), np.stack([pixels[i] for i in bb]), ids_a, ids_b,
                    patch_ids_a=aa.tolist(), patch_ids_b=bb.tolist(),
                    image_ids_a=image_ids[aa].tolist(), image_ids_b=image_ids[bb].tolist(),
                )
        inputs.sources["Photo Tourism"]["scenes"][scene] = {
            "archive": path.name, "url": f"https://phototour.cs.washington.edu/patches/{path.name}",
            "archive_sha256": sha256(path), "archive_bytes": path.stat().st_size,
            "metadata_member": info_name, "metadata_sha256": hashlib.sha256(info_bytes).hexdigest(),
            "patches": len(info), "mosaics": len(bitmaps), "point_ids": len(observed),
            "eligible_distinct_image_point_ids": len(eligible), "disjoint_across_sizes": disjoint_across_sizes,
            "first_mosaic_ordinal": bmp_ordinals[0], "used_mosaic_sha256": mosaic_sha256,
            "excluded_non_numbered_bitmaps": extra_bitmaps,
        }
        print(f"Frozen {scene}: {len(cases)} cases; {len(eligible)} eligible points", flush=True)


def synthetic(inputs):
    kinds = ("high_texture", "repeated_texture", "near_equal", "multiple_optima", "zero_threshold")
    yy, xx = np.indices((64, 64))
    for kind, n in product(kinds, PROTOCOL["sizes"]):
        ids = np.arange(n, dtype=np.int64)
        key = ("synthetic", kind, n)
        rng = np.random.default_rng(seed(*key))
        if kind == "high_texture":
            a = rng.integers(0, 256, (n, 64, 64), dtype=np.int16)
            b = np.clip(a + rng.integers(-48, 49, a.shape), 0, 255)
        elif kind == "repeated_texture":
            # A repeating 2x2 checkerboard in four phases, with weak identity signatures.
            phases = (((yy[None] + ids[:, None, None] % 2) // 2) +
                      ((xx[None] + (ids[:, None, None] // 2) % 2) // 2)) % 2
            a = (32 + 160 * phases).astype(np.uint8)
            a.reshape(n, -1)[ids, 4096 - n + ids] += 2
            b = a + 12
        elif kind in ("near_equal", "multiple_optima"):
            a = np.broadcast_to(32 + 192 * ((yy + xx) % 2), (n, 64, 64)).astype(np.uint8)
            if kind == "near_equal":
                a.reshape(n, -1)[ids, 4096 - n + ids] += 1
            b = a + 1
        else:
            # Zero-cost matched edges and all off-assignment thresholds exactly zero.
            a = np.broadcast_to(ids[:, None, None], (n, 64, 64)).astype(np.uint8)
            b = a.copy()
        ids_a = np.random.default_rng(seed(*key, "left")).permutation(ids)
        ids_b = np.random.default_rng(seed(*key, "right")).permutation(ids)
        inputs.add(f"sy-{kind}-n{n:03}", "Synthetic", kind, kind, 0,
                   a.astype(np.uint8)[ids_a], b.astype(np.uint8)[ids_b], ids_a, ids_b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "confirmation"))
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--photo", type=Path, default=HERE / "source-data")
    parser.add_argument("--hpatches", type=Path, default=PRIOR / "inputs" / "hpatches-official" / "patch_strips")
    args = parser.parse_args()
    selection = args.out / "selection.json"
    if args.phase == "confirmation" and not selection.is_file():
        raise RuntimeError("Freeze the development choice before preparing confirmation")
    inputs = Inputs(args.out / args.phase)
    hpatches(inputs, args.hpatches, args.phase)
    if args.phase == "confirmation":
        photo(inputs, args.photo)
        synthetic(inputs)
    save_json(inputs.out / "case_manifest.json", {
        "phase": args.phase,
        "frozen_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "protocol_sha256": sha256(HERE / "protocol.json"),
        "selection_sha256": sha256(selection) if args.phase == "confirmation" else None,
        "prepare_sha256": sha256(Path(__file__)),
        "sources": inputs.sources,
        "cases": sorted(inputs.cases, key=lambda c: c["case"]),
    })
    print(f"Frozen {len(inputs.cases)} {args.phase} inputs", flush=True)


if __name__ == "__main__":
    main()
