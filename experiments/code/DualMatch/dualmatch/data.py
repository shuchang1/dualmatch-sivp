"""Strict local HPatches strip reader and explicit generated diagnostic workload."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from .costs import canonical


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def read_strip(path):
    path = Path(path)
    with Image.open(path) as image:
        if image.mode not in ["L", "P"]:
            raise ValueError(f"Expected grayscale HPatches strip: {path} (mode={image.mode})")
        x = np.asarray(image.convert("L"))
    if x.ndim != 2 or x.shape[1] != 65 or x.shape[0] % 65 or not x.shape[0]:
        raise ValueError(f"Not a 65-pixel-wide stacked HPatches patch strip: {path}. Full-image sequences need an explicit, validated patch conversion and are not guessed.")
    return np.ascontiguousarray(x.reshape(-1, 65, 65))


class Dataset:
    def __init__(self, cfg, data_root=None, synthetic=False):
        self.cfg = cfg
        self.synthetic = synthetic
        self.manifest = {"source": "generated_diagnostic" if synthetic else "local_hpatches_patch_strips", "files": {}}
        self._cache = {}
        if synthetic:
            self.sequences = [f"generated_{i:03d}" for i in range(int(cfg["synthetic_sequences"]))]
            self.root = None
            self.manifest["generated_regimes"] = ["coarse-dominant", "shared coarse templates", "texture-dominant"]
        else:
            self.root = Path(data_root).expanduser().resolve()
            if not self.root.is_dir():
                raise FileNotFoundError(f"HPatches root not found: {self.root}; no download or synthetic substitution")
            self.locations = {str(p.parent.relative_to(self.root)): p.parent for p in sorted(self.root.rglob("ref.png"))}
            if not self.locations:
                raise ValueError("No ref.png patch strips found. Full-image HPatches is a different input format.")
            self.sequences = sorted(self.locations)
            self.manifest["root"] = str(self.root)
        if len(self.sequences) < 2:
            raise ValueError("At least two sequences are needed for independent development/test separation")
        rng = np.random.default_rng(int(cfg.get("split_seed", 2026)))
        order = rng.permutation(len(self.sequences))
        dev_n = max(1, min(len(order)-1, int(round(len(order) * float(cfg.get("development_fraction", .2))))))
        self.development = [self.sequences[i] for i in order[:dev_n]]
        self.test = [self.sequences[i] for i in order[dev_n:]]
        cap = cfg.get("max_test_sequences")
        if cap is not None:
            self.test = self.test[:int(cap)]
        self.manifest["development_sequences"] = self.development
        self.manifest["test_sequences"] = self.test
        self.manifest["selection_note"] = "fixed sequence split before observing performance; custom split, not official full benchmark"
        self.manifest["canonical_pixels"] = "uint8, 65x65 strip patches cropped [0:64,0:64], integer pixel SSE"

    def _generated(self, sequence, target):
        pool = int(self.cfg["synthetic_patch_pool"])
        rng = np.random.default_rng(stable_seed(sequence, "reference", self.cfg.get("synthetic_seed", 101)))
        # Distinct smooth patches plus fine texture; target transformations are independent of method.
        regime = int(sequence.rsplit("_", 1)[-1]) % 3
        coarse = rng.integers(20, 236, size=(pool, 5, 5))
        if regime == 1:
            coarse = np.repeat(coarse[:(pool + 7)//8], 8, axis=0)[:pool]
        elif regime == 2:
            coarse[:] = 128
        base = np.repeat(np.repeat(coarse, 13, axis=1), 13, axis=2).astype(float)
        base += rng.normal(0, 45 if regime == 2 else 12, size=base.shape)
        base = np.clip(np.rint(base), 0, 255).astype(np.uint8)
        if target == "ref":
            return base
        severity = {"e": 6, "h": 20, "t": 40}[target[0]]
        r = np.random.default_rng(stable_seed(sequence, target, self.cfg.get("synthetic_seed", 101)))
        gain = r.uniform(.85, 1.15, size=(pool, 1, 1))
        out = base.astype(float) * gain + r.normal(0, severity, size=base.shape)
        if target[0] != "e":
            out = np.roll(out, 1 if target[0] == "h" else 2, axis=2)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def strip(self, sequence, target):
        key = (sequence, target)
        if key in self._cache:
            return self._cache[key]
        if self.synthetic:
            x = self._generated(sequence, target)
        else:
            p = self.locations[sequence] / f"{target}.png"
            if not p.is_file():
                raise FileNotFoundError(f"Requested strip missing: {p}")
            x = read_strip(p)
            self.manifest["files"][str(p.relative_to(self.root))] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "patches": len(x)}
        # Bound preparation memory: only one image pair is normally needed at a time.
        if len(self._cache) >= 4:
            self._cache.clear()
        self._cache[key] = x
        return x

    def pair(self, sequence, target, n, seed):
        a, b = self.strip(sequence, "ref"), self.strip(sequence, target)
        if len(a) != len(b):
            raise ValueError(f"Mismatched patch counts in sequence {sequence}, target {target}")
        if n > len(a):
            raise ValueError(f"Sequence {sequence} has {len(a)} patches but n={n} requested; change predeclared config instead of silently dropping it")
        rng = np.random.default_rng(stable_seed(sequence, target, seed, n))
        ids_a = rng.choice(len(a), n, replace=False)
        ids_b = ids_a[rng.permutation(n)]
        aa, bb = canonical(a[ids_a]), canonical(b[ids_b])
        metadata = {"sequence": sequence, "target": target, "n": n, "subset_seed": seed,
                    "ids_a": ids_a.tolist(), "ids_b": ids_b.tolist()}
        # These IDs are returned to evaluation code only; the solver receives pixels.
        return aa, bb, metadata
