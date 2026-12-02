#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import sys
from dualmatch.experiment import run


def main():
    p = argparse.ArgumentParser(description="DualMatch: local exact integer pixel-SSE assignment experiments")
    p.add_argument("--config", default=str(Path(__file__).parent / "configs/quick.json"))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-root", help="Existing HPatches patch-strip root; relative paths resolve under DATA_ROOT when set")
    source.add_argument("--synthetic", action="store_true", help="Explicit generated mechanism diagnostic")
    p.add_argument("--output", required=True)
    p.add_argument("--budget-seconds", type=float)
    p.add_argument("--max-cases", type=int)
    p.add_argument("--patch-counts", help="Comma-separated canonical batch sizes")
    p.add_argument("--seeds", help="Comma-separated subset seeds")
    p.add_argument("--synthetic-seed", type=int, help="Explicit generator draw, distribution unchanged")
    p.add_argument("--methods", help="Comma-separated methods; defaults to config")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for arg in ["budget_seconds", "max_cases"]:
        if getattr(a, arg) is not None: cfg[arg] = getattr(a, arg)
    if a.patch_counts: cfg["patch_counts"] = [int(x) for x in a.patch_counts.split(",")]
    if a.methods: cfg["methods"] = a.methods.split(",")
    if a.seeds: cfg["subset_seeds"] = [int(v) for v in a.seeds.split(",")]
    if a.synthetic_seed is not None: cfg["synthetic_seed"] = a.synthetic_seed
    if cfg["budget_seconds"] <= 0 or any(n < 2 for n in cfg["patch_counts"]):
        p.error("Positive budget and patch sizes >=2 required")
    data_root = a.data_root
    if data_root and not Path(data_root).is_absolute() and os.environ.get("DATA_ROOT"):
        data_root = str(Path(os.environ["DATA_ROOT"]) / data_root)
    try:
        code, status = run(cfg, a.output, data_root, a.synthetic)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 1
    print(json.dumps({"output": str(Path(a.output).resolve()), **status}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
