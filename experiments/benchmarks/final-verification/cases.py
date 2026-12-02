"""Read the disjoint development archive and extract the frozen stereo workflow."""
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from core import array_digest, digest


@dataclass
class Case:
    key: str
    scene: str
    family: str
    n: int
    seed: int
    extract: object
    geometry: object = None


def rng(*parts):
    key = sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "little"))


def archived_arrays(root, item, proof):
    path = root / item["input"]
    key = item["case"]
    cert_path = root / "certificates" / f"{key}.npz"
    assert digest(path) == item["input_sha256"]
    assert digest(cert_path) == proof["proof_sha256"]
    with np.load(path, allow_pickle=False) as source:
        a, b = (np.ascontiguousarray(source[name]) for name in ("a", "b"))
    assert a.shape == b.shape == (item["n"], 64, 64) and a.dtype == b.dtype == np.uint8
    return a, b, None


def development(root, config):
    metadata = json.loads((root / "case_manifest.json").read_bytes())
    assert metadata["phase"] == "development"
    proofs = json.loads((root / "proof_manifest.json").read_bytes())["cases"]
    for item in metadata["cases"]:
        n = item["n"]
        if n in config["development_sizes"]:
            key = item["case"]
            seed = int(item["draw"])
            assert seed in config["development_seeds"]
            yield Case(key, item["unit"], item["unit"], n, seed,
                       lambda item=item, key=key: archived_arrays(root, item, proofs[key]))


def fixture(kind, n):
    ids = np.arange(n, dtype=np.int64)
    yy, xx = np.indices((64, 64))
    if kind == "balanced_all_tie":
        a = np.full((n, 64, 64), 128, dtype=np.uint8)
        b = np.broadcast_to((127 + 2 * ((yy + xx) % 2)).astype(np.uint8), a.shape).copy()
    elif kind == "zero_tie":
        a = np.full((n, 64, 64), 128, dtype=np.uint8)
        b = a.copy()
    else:
        a = np.broadcast_to(32 + 192 * ((yy + xx) % 2), (n, 64, 64)).astype(np.uint8, order="C")
        if kind == "near_equal":
            a.reshape(n, -1)[ids, 4096 - n + ids] += 1
        b = a + 1
    return a, b, None


def fixtures():
    kinds = ("near_equal", "positive_all_tie", "balanced_all_tie", "zero_tie")
    for kind, n in product(kinds, (32, 64, 128, 256)):
        yield Case(f"{kind}-{n}", kind, kind, n, 0, lambda kind=kind, n=n: fixture(kind, n))


def centers(gray, band):
    # Harris response on central differences, aggregated over a 5 x 5 box.
    pixel = gray.astype(np.float64)
    dy, dx = np.gradient(pixel)
    xx, yy, xy = (uniform_filter(v, size=5, mode="reflect") for v in (dx * dx, dy * dy, dx * dy))
    response = xx * yy - xy**2 - 0.04 * (xx + yy)**2
    height, width = gray.shape
    origin_y = height * (band + 1) // 4 - 24
    tiles = response[origin_y:origin_y + 48, 32:width - 32]
    tile_columns = tiles.shape[1] // 8
    cells = tiles[:, :tile_columns * 8].reshape(6, 8, tile_columns, 8)
    cells = cells.transpose(0, 2, 1, 3).reshape(-1, 64)
    within = cells.argmax(axis=1)
    cell = np.arange(len(within))
    y = origin_y + (cell // tile_columns) * 8 + within // 8
    x = 32 + (cell % tile_columns) * 8 + within % 8
    order = np.argsort(-cells[cell, within], kind="stable")[:160]
    if len(order) < 160 or y.min() < 32 or y.max() + 32 > height:
        raise ValueError("Image dimensions do not support the frozen crop")
    return np.column_stack((y[order], x[order]))


def patch_bank(gray, band, n, order):
    locations = centers(gray, band)[order[:n]]
    views = np.lib.stride_tricks.sliding_window_view(gray, (64, 64))
    patches = views[locations[:, 0] - 32, locations[:, 1] - 32]
    return np.ascontiguousarray(patches), locations


def image_extract(images, scene, n, seed, band):
    left, right = (patch_bank(gray, band, n, rng(scene, seed, view).permutation(160))
                   for gray, view in zip(images, ("view1", "view5")))
    return left[0], right[0], (left[1], right[1])


def stereo_geometry(disparities, locations, assignment):
    left_disp, right_disp = disparities
    left, right = locations
    y, x = left.T
    predicted = left_disp[y, x].astype(float) / 3.0
    expected_x = x - predicted
    rounded = np.rint(expected_x).astype(int)
    in_bounds = (rounded >= 0) & (rounded < left_disp.shape[1])
    reverse = right_disp[y, np.clip(rounded, 0, left_disp.shape[1] - 1)]
    valid = (predicted > 0) & in_bounds & (reverse > 0) & (np.abs(reverse / 3 - predicted) <= 1)
    residual = np.hypot(y[:, None] - right[:, 0], expected_x[:, None] - right[:, 1])
    assigned = residual[np.arange(len(left)), assignment]
    return {"scorable": int(valid.sum()), "candidate_covered_3px": int(np.sum(valid & (residual.min(axis=1) <= 3))),
            "assigned_3px": int(np.sum(valid & (assigned <= 3)))}


def read_stereo(source, config):
    assert digest(source) == config["source_sha256"], "Unexpected official archive SHA-256"
    family_by_scene = {scene: family for family, scenes in config["families"].items() for scene in scenes}
    arrays = {}
    sources = {}
    scenes_by_lowercase = {scene.lower(): scene for scene in family_by_scene}
    with ExitStack() as files:
        archive = files.enter_context(ZipFile(source))
        archives = [("", archive)]
        for name in archive.namelist():
            if name.lower().endswith(".zip"):
                archives.append((name, files.enter_context(ZipFile(BytesIO(archive.read(name))))))
        index = {}
        for container, source_zip in archives:
            for name in source_zip.namelist():
                path = PurePosixPath(name)
                filename = path.name.lower()
                if filename not in {"view1.png", "view5.png", "disp1.png", "disp5.png"}:
                    continue
                parts = (*path.parts, PurePosixPath(container).stem.split("-")[0])
                scene = next((scenes_by_lowercase[p.lower()] for p in parts if p.lower() in scenes_by_lowercase), None)
                if scene is not None:
                    key = scene, filename
                    assert key not in index, key
                    index[key] = source_zip, name, f"{container}!/{name}" if container else name
        for scene in family_by_scene:
            scene_meta, scene_images = {}, []
            for name in ("view1.png", "view5.png", "disp1.png", "disp5.png"):
                source_zip, entry, member = index[scene, name]
                with source_zip.open(entry) as file, Image.open(file) as image:
                    if name.startswith("disp"):
                        assert image.mode == "L", (scene, name, image.mode)
                    array = np.asarray(image.convert("L"))
                assert array.ndim == 2 and array.dtype == np.uint8 and array.shape[0] == 370, (scene, name)
                scene_images.append(array)
                scene_meta[name] = {"zip_member": member, "byte_sha256": sha256(source_zip.read(entry)).hexdigest(),
                                    "decoded_sha256": array_digest(array)}
            assert len({a.shape for a in scene_images}) == 1
            arrays[scene] = scene_images
            sources[scene] = scene_meta | {"shape": list(scene_images[0].shape), "family": family_by_scene[scene]}
    return arrays, sources


def confirmation(arrays, sources, config):
    for scene, (seed_index, seed), n in product(arrays, enumerate(config["band_seeds"]), config["confirmation_sizes"]):
        images, disparities = arrays[scene][:2], arrays[scene][2:]
        yield Case(f"{scene}-n{n}-s{seed}", scene, sources[scene]["family"], n, seed,
                   lambda images=images, scene=scene, n=n, seed=seed, band=seed_index:
                       image_extract(images, scene, n, seed, band),
                   lambda locations, p, maps=disparities: stereo_geometry(maps, locations, p))
