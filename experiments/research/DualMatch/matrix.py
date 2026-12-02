"""Exact image-patch assignment timing, shared independent verifier and replay samples."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/DualMatch"))
from dualmatch.costs import block_sums, dense_cost, paired_cost, profile_costs
from dualmatch.data import Dataset
from dualmatch.solver import dual_from_assignment, solve as release
from dualmatch.verifier import verify as legacy_verify
from threshold import InequalityFailure, ThresholdVerifier

ORIGINAL = {"dualmatch", "dualmatch_v2", "full_dense_fast", "no_gate", "lazy_edges"}
MODERN = {"dense_threshold": (0,0), "dense_threshold_full": (0,0), "project4": (4,2), "project8": (8,2), "project4_four": (4,4),
          "shift_row": (8,0), "shift4": (4,0), "shift2": (2,0)}


def write_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def costs_projected(a,b,block):
    x=block_sums(a,block).astype(np.float64)
    y=block_sums(b,block).astype(np.float64)
    d=(x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*(x@y.T)
    if np.any(d<0) or not np.all(d==np.rint(d)):
        raise ArithmeticError("Unexpected block-projection arithmetic")
    m=block*block
    return (d.astype(np.int64)+m-1)//m


def fit(a,b,method,verifier):
    start=time.perf_counter()
    block,rounds=MODERN[method]
    n=len(a)
    idx=np.arange(n)
    bound_ms=distance_ms=assignment_ms=dual_ms=0.
    evaluated=assignment_calls=0
    found=False
    probe_ms=0.
    if method.startswith("shift"):
        tick=time.perf_counter()
        lower=costs_projected(a,b,block)
        bound_ms=1e3*(time.perf_counter()-tick)
        tick=time.perf_counter()
        if method=="shift_row":
            p=np.argmin(lower,axis=1)
        else:
            _,p=linear_sum_assignment(lower)
            assignment_calls+=1
        assignment_ms=1e3*(time.perf_counter()-tick)
        if len(np.unique(p))==n:
            tick=time.perf_counter()
            matched=paired_cost(a,b,idx,p)
            distance_ms=1e3*(time.perf_counter()-tick)
            evaluated+=n
            tick=time.perf_counter()
            if method=="shift_row":
                u,v=matched,np.zeros(n,dtype=np.int64)
            else:
                u,v=dual_from_assignment(lower,p)
                u+=matched-lower[idx,p]
            dual_ms=1e3*(time.perf_counter()-tick)
            proof={"a":a,"b":b,"assignment":p,"u":u,"v":v,"schema":np.array(2)}
            tick=time.perf_counter()
            try:
                verifier.verify(proof,strict=True)
                found=True
                lower[idx,p]=matched
            except InequalityFailure:
                pass
            probe_ms=1e3*(time.perf_counter()-tick)
    if rounds:
        tick=time.perf_counter()
        lower=costs_projected(a,b,block)
        known=np.zeros((n,n),dtype=bool)
        bound_ms=1e3*(time.perf_counter()-tick)
        for r in range(1+rounds):
            tick=time.perf_counter()
            _,p=linear_sum_assignment(lower)
            assignment_calls+=1
            assignment_ms+=1e3*(time.perf_counter()-tick)
            missing=~known[idx,p]
            if not missing.any():
                tick=time.perf_counter()
                u,v=dual_from_assignment(lower,p)
                dual_ms+=1e3*(time.perf_counter()-tick)
                tight=(lower==u[:,None]+v[None,:])
                tight[idx,p]=False
                # A strictly positive off-assignment slack preserves the single
                # matching returned by the dense reference. Ambiguous proofs
                # take exactly the same dense tie-breaking path as the baseline.
                if not tight.any():
                    found=True
                break
            if r==rounds:
                break
            rr,cc=idx[missing],p[missing]
            tick=time.perf_counter()
            exact=paired_cost(a,b,rr,cc)
            if np.any(lower[rr,cc]>exact):
                raise ArithmeticError("Optimistic projection exceeded true SSE")
            lower[rr,cc]=exact
            known[rr,cc]=True
            evaluated+=len(rr)
            distance_ms+=1e3*(time.perf_counter()-tick)
    if not found:
        tick=time.perf_counter()
        lower=dense_cost(a,b)
        distance_ms+=1e3*(time.perf_counter()-tick)
        evaluated+=n*n
        tick=time.perf_counter()
        _,p=linear_sum_assignment(lower)
        assignment_ms+=1e3*(time.perf_counter()-tick)
        assignment_calls+=1
        tick=time.perf_counter()
        u,v=dual_from_assignment(lower,p)
        dual_ms+=1e3*(time.perf_counter()-tick)
    cert={"a":a,"b":b,"assignment":p,"u":u,"v":v,"schema":np.array(2)}
    result={"objective":int(lower[idx,p].sum()),"bound_ms":bound_ms,"distance_ms":distance_ms,
            "assignment_ms":assignment_ms,"dual_ms":dual_ms,"assignment_calls":assignment_calls,
             "evaluated_pairs":evaluated,"fallback":int((bool(rounds) or method.startswith("shift")) and not found),
            "probe_ms":probe_ms,
            "producer_ms":1e3*(time.perf_counter()-start),"certificate_edges":0,"compaction_ms":0.}
    return result,cert


def main(a):
    out=a.output
    out.mkdir(parents=True)
    archive=out/"certificates"; archive.mkdir()
    cfg=json.loads((ROOT/"code/DualMatch/configs/full.json").read_text())
    dset=Dataset(cfg,a.data_root,False)
    if set(a.sequences)&set(dset.development) or not set(a.sequences)<=set(dset.sequences):
        raise ValueError("Unexpected experiment sequence")
    dset.manifest["test_sequences"]=a.sequences
    profiles={}
    for n in a.counts:
        px,py,_=dset.pair("v_artisans","e1",n,211)
        profiles[n]=profile_costs(px,py,9)
    write_json(out/"profile.json",profiles)
    verifier=ThresholdVerifier(Path(os.environ["CACHE_ROOT"])/"dualmatch")
    cases=records=audits=0
    started=time.perf_counter()
    with (out/"records.csv").open("w",newline="",buffering=1) as file:
        writer=None
        for seq in a.sequences:
            for target,n,seed,rep in itertools.product(a.targets,a.counts,a.seeds,range(a.repeats)):
                a0,b0,meta=dset.pair(seq,target,n,seed)
                offset=cases % len(a.methods)
                order=a.methods[offset:]+a.methods[:offset]
                results=[]
                for method in order:
                    t=time.perf_counter()
                    if method in ORIGINAL:
                        report,cert=release(a0,b0,method,profiles[n],cfg)
                    else:
                        report,cert=fit(a0,b0,method,verifier)
                    produced=1e3*(time.perf_counter()-t)
                    t=time.perf_counter()
                    if method in ORIGINAL:
                        checked=legacy_verify(cert)
                        pixels=checked["checked_exact_edges"]*4096
                    else:
                        checked=verifier.verify(cert,partial=method!="dense_threshold_full")
                        pixels=checked["pixel_pairs"]
                    verified=1e3*(time.perf_counter()-t)
                    if checked["objective"]!=report["objective"]:
                        raise AssertionError("Producer/checker objective mismatch")
                    results.append((method,report,cert,produced,verified,pixels))
                dense=dense_cost(a0,b0)
                rr,reference=linear_sum_assignment(dense)
                ref_cost=int(dense[rr,reference].sum())
                identity=dict(sequence=seq,target=target,n=n,seed=seed,repeat=rep)
                audit_case=(rep==0 and seed==a.seeds[0] and n==a.counts[-1] and target==a.targets[0])
                for method,report,cert,produced,verified,pixels in results:
                    p=cert["assignment"]
                    if ref_cost!=report["objective"] or not np.array_equal(p,reference):
                        raise AssertionError((identity,method,"differs from exact reference"))
                    proof_bytes=sum(np.asarray(v).nbytes for v in cert.values())
                    if audit_case:
                        if method in MODERN:
                            other=verifier.verify(cert,partial=False)
                            if other["objective"]!=ref_cost:
                                raise AssertionError("Full native audit mismatch")
                            slack=dense-cert["u"][:,None]-cert["v"][None,:]
                            if np.any(slack<0) or np.any(slack[rr,p]!=0):
                                raise AssertionError("Independent Python dense audit mismatch")
                        np.savez_compressed(archive/f"{seq}_{target}_n{n}_s{seed}_{method}.npz",**cert)
                        audits+=1
                    row=identity|dict(method=method,objective=ref_cost,producer_ms=produced,verify_ms=verified,
                                      total_ms=produced+verified,cert_bytes=proof_bytes,verify_pixel_pairs=pixels,
                                      fallback=int(report.get("adaptive_fallback",report.get("fallback",0))),
                                      matching_accuracy=float(np.mean(np.asarray(meta["ids_a"])==np.asarray(meta["ids_b"])[p])),
                                      bound_ms=report["bound_ms"],distance_ms=report["distance_ms"],
                                      assignment_ms=report["assignment_ms"],dual_ms=report["dual_ms"],
                                      compaction_ms=report.get("certificate_compaction_ms",0.),probe_ms=report.get("probe_ms",0.),
                                      evaluated_pairs=report["evaluated_pairs"],certificate_edges=report["certificate_edges"])
                    if writer is None:
                        writer=csv.DictWriter(file,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row)
                    records+=1
                cases+=1
            print(seq,"cases",cases,"records",records,flush=True)
            write_json(out/"status.json",{"status":"running","cases":cases,"records":records,"violations":0})
    write_json(out/"data_manifest.json",dset.manifest)
    write_json(out/"status.json",{"status":"complete","cases":cases,"records":records,"violations":0,
                                   "audit_count":audits,"elapsed_s":time.perf_counter()-started,
                                   "verifier_library":verifier.library})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--data-root",required=True)
    p.add_argument("--sequences",nargs="+",required=True)
    p.add_argument("--targets",nargs="+",default=["e1","h1","t3"])
    p.add_argument("--counts",type=int,nargs="+",default=[32,64,128])
    p.add_argument("--seeds",type=int,nargs="+",default=[311,313])
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--methods",choices=sorted(ORIGINAL|MODERN.keys()),nargs="+",required=True)
    main(p.parse_args())
