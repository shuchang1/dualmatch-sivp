from __future__ import annotations
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from .costs import dense_cost, profile_costs
from .data import Dataset
from .solver import METHODS, solve
from .verifier import verify
from .report import report


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run(cfg, out, data_root=None, synthetic=False):
    out = Path(out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory must be new/empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic(); deadline = start + float(cfg["budget_seconds"])
    rows = []; status = {"status": "running", "completed_cases": 0, "failed_rows": 0, "budget_seconds": cfg["budget_seconds"]}
    write_json(out / "status.json", status); write_json(out / "config.json", cfg)
    write_json(out / "environment.json", {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__, "gpu_used": False})
    source = Path(__file__).resolve().parent.parent
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.rglob("*.py")) if "outputs" not in p.parts and "__pycache__" not in p.parts}
    write_json(out / "source_sha256.json", hashes)
    try:
        dataset = Dataset(cfg, data_root, synthetic)
        methods = cfg.get("methods", METHODS)
        if not methods or any(m not in METHODS for m in methods):
            raise ValueError("Invalid method selection")
        profiles = {}; profile_seconds = 0.0
        for n in cfg["patch_counts"]:
            if time.monotonic() >= deadline:
                status["status"] = "partial_budget"; break
            t = time.perf_counter()
            aa, bb, _ = dataset.pair(dataset.development[0], "e1", int(n), cfg["subset_seeds"][0])
            profiles[str(n)] = profile_costs(aa, bb, int(cfg.get("profile_repeats", 5)))
            setup_seconds = time.perf_counter() - t
            profiles[str(n)]["setup_seconds"] = setup_seconds
            profile_seconds += setup_seconds
        write_json(out / "cost_profile.json", {"profiles": profiles, "development_sequence": dataset.development[0],
                   "profile_seconds": profile_seconds, "charged_in_total_wall": True,
                   "amortization_note": "one frozen development profile per n; not hidden inside every query, not learned from test outcomes"})
        write_json(out / "data_manifest.json", dataset.manifest)
        case_index = 0
        repeats = int(cfg.get("timing_repeats", 1))
        if repeats < 1:
            raise ValueError("timing_repeats must be positive")
        planned = len(dataset.test)*len(cfg["targets"])*len(cfg["patch_counts"])*len(cfg["subset_seeds"])*repeats
        status["planned_cases"] = min(planned, int(cfg.get("max_cases") or planned))
        for sequence in dataset.test:
            for target in cfg["targets"]:
                for n in cfg["patch_counts"]:
                    for seed, repeat in [(seed, repeat) for seed in cfg["subset_seeds"] for repeat in range(repeats)]:
                        if time.monotonic() >= deadline or (cfg.get("max_cases") and case_index >= int(cfg["max_cases"])):
                            if time.monotonic() >= deadline:
                                status["status"] = "partial_budget"
                            raise StopIteration
                        aa, bb, meta = dataset.pair(sequence, target, int(n), int(seed))
                        case_id = f"{sequence.replace('/', '_')}_{target}_n{n}_s{seed}_r{repeat}"
                        rotation = case_index % len(methods)
                        order = methods[rotation:]+methods[:rotation]
                        pending = []
                        for method in order:
                            if time.monotonic() >= deadline:
                                status["status"] = "partial_budget"
                                break
                            try:
                                result, cert = solve(aa, bb, method, profiles[str(n)], cfg, deadline)
                                t = time.perf_counter(); checked = verify(cert)
                                result["verify_ms"] = 1000*(time.perf_counter()-t)
                                result.update(status="complete", case_id=case_id, sequence=sequence, target=target, subset_seed=seed, timing_repeat=repeat,
                                              source=dataset.manifest["source"], certificate_verified=checked["verified"],
                                              profile_setup_ms=1000*profiles[str(n)]["setup_seconds"] if method == "dualmatch_v2" else 0.0)
                                pending.append((result, cert))
                            except Exception as exc:
                                failed = {"case_id": case_id, "sequence": sequence, "target": target, "n": n, "subset_seed": seed, "timing_repeat": repeat,
                                          "method": method, "status": "failed", "error": repr(exc)}
                                rows.append(failed); status["failed_rows"] += 1
                                with (out / "errors.log").open("a") as f: f.write(traceback.format_exc()+"\n")
                                with (out / "runs.jsonl").open("a") as f: f.write(json.dumps(failed)+"\n")
                        # Full reference is evaluated only AFTER all timed producer methods.
                        t = time.perf_counter(); full = dense_cost(aa, bb); rr, refp = linear_sum_assignment(full)
                        reference_ms = 1000*(time.perf_counter()-t)
                        optimum = int(full[rr, refp].sum(dtype=np.int64))
                        refacc = float(np.mean(np.asarray(meta["ids_a"]) == np.asarray(meta["ids_b"])[refp]))
                        for result, cert in pending:
                            p = cert["assignment"]
                            result.update(reference_ms=reference_ms, optimal_objective=optimum,
                                          objective_mismatch=int(result["objective"] != optimum),
                                          assignment_disagreement=int(not np.array_equal(p, refp)),
                                          matching_accuracy=float(np.mean(np.asarray(meta["ids_a"]) == np.asarray(meta["ids_b"])[p])),
                                          full_reference_matching_accuracy=refacc)
                            if result["objective_mismatch"]:
                                result["status"] = "failed"; result["error"] = "objective mismatch"; status["failed_rows"] += 1
                            if case_index < int(cfg.get("archive_cases", 1)):
                                archive = out / "certificates"; archive.mkdir(exist_ok=True)
                                np.savez_compressed(archive / f"{case_id}_{result['method']}.npz", **cert)
                                write_json(archive / f"{case_id}_metadata.json", meta)
                            rows.append(result)
                            with (out / "runs.jsonl").open("a") as f: f.write(json.dumps(result)+"\n")
                        case_index += 1
                        status["attempted_cases"] = case_index
                        status["completed_cases"] += int(len(pending) == len(methods) and all(r["status"] == "complete" for r, _ in pending))
                        status["elapsed_seconds"] = time.monotonic()-start
                        write_json(out / "status.json", status)
                        if status["status"] == "partial_budget":
                            raise StopIteration
        status["status"] = "completed_with_failures" if status["failed_rows"] else "complete"
    except StopIteration:
        if status["status"] == "running":
            status["status"] = "completed_with_failures" if status["failed_rows"] else "complete"
    except Exception as exc:
        status["status"] = "failed"; status["error"] = repr(exc)
        (out / "errors.log").write_text(traceback.format_exc())
    finally:
        if "dataset" in locals():
            write_json(out / "data_manifest.json", dataset.manifest)
        summary = report(out, rows, cfg.get("methods", METHODS))
        status.update(summary)
        status["elapsed_seconds"] = time.monotonic()-start
        status["budget_overrun_seconds"] = max(0.0, status["elapsed_seconds"]-float(cfg["budget_seconds"]))
        write_json(out / "status.json", status)
    return 0 if status["status"] == "complete" else (2 if status["status"] == "partial_budget" else 1), status
