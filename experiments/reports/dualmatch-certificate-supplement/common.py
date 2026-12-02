import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT.parent / "20261119-150622-20803-aqToqk"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
RESEARCH = ROOT / "research" / "DualMatch"
MAX_COST = 4096 * 255**2
PHOTO_PUBLISHER = "https://phototour.cs.washington.edu/patches/default.htm"


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def seed(*parts):
    token = "|".join(map(str, (PROTOCOL["sampling_version"], *parts)))
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big")


def hash_pixels(patches):
    return hashlib.sha256(patches.tobytes(order="C")).hexdigest()
