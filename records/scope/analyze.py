"""Paired, scenario-level analysis. Lower loss is better."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from plant import CFG


METRICS=["arrivals","completed","wip","throughput_per_s","tardiness_s","weighted_tardiness_s",
         "observed_flow_s","terminal_loss","late_jobs_at_close","operation_loss","scheduled_calls",
         "solver_calls","no_work_calls","limit_hits","limit_with_incumbent","no_incumbent","applied",
         "stale_rejected","live_no_gain","busy_skips","unfinished_calls","compute_wall_s","compute_cpu_s",
         "solver_s","validation_s","discretionary_reroutes","discretionary_inversions","mandatory_attempts","mandatory_transfers",
         "failures","invalidated_queue_reservations","checks"]
SCOPES=CFG["scopes"]
LOADS=list(CFG["arrival_rate_per_s"])


def calc(directory):
    path=Path(directory)
    with (path/"episodes.csv").open() as f:
        rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    for r in rows:
        for load in [r["load"],"both"]:
            groups[r["split"],r["timing"],load,r["scope"]].append(r)
    means=[]
    for (split,timing,load,scope),rr in groups.items():
        means.append(dict(split=split,timing=timing,load=load,scope=scope,n=len(rr),
                          **{m:float(np.mean([float(r[m]) for r in rr])) for m in METRICS}))
    with (path/"scope_means.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=means[0].keys())
        w.writeheader()
        w.writerows(means)
    dev={r["scope"]:r["operation_loss"] for r in means if r["split"]=="development" and r["load"]=="both"}
    best=min(SCOPES, key=lambda scope:(round(dev[scope],8),SCOPES.index(scope)))
    rng=np.random.default_rng(56701)
    changes=[]
    for split,timing in [("development","measured"),("evaluation","measured"),("evaluation","instant")]:
        for load in LOADS+["both"]:
            for base,test in [("minimal","affected"),("minimal","full"),("affected","full")]:
                left,right,b1,b2=[],[],[],[]
                for l in LOADS if load=="both" else [load]:
                    def values(arm):
                        ordered=sorted(groups[split,timing,l,arm],key=lambda r:int(r["seed"]))
                        return [int(r["seed"]) for r in ordered], np.array([float(r["operation_loss"]) for r in ordered])
                    seeds,one=values(base)
                    other,two=values(test)
                    assert seeds==other
                    idx=rng.integers(0,len(seeds),size=(10_000,len(seeds)))
                    b1.append(one[idx].mean(axis=1))
                    b2.append(two[idx].mean(axis=1))
                    left.extend(one)
                    right.extend(two)
                one,two=np.array(left),np.array(right)
                B1,B2=np.mean(b1,axis=0),np.mean(b2,axis=0)
                delta=two-one
                ci=np.percentile(B2-B1,[2.5,97.5])
                pci=np.percentile(100*(1-B2/B1),[2.5,97.5])
                changes.append(dict(split=split,timing=timing,load=load,baseline=base,alternative=test,n=len(delta),
                    delta=float(delta.mean()),delta_low=float(ci[0]),delta_high=float(ci[1]),
                    reduction_pct=float(100*(1-two.mean()/one.mean())),pct_low=float(pci[0]),pct_high=float(pci[1]),
                    wins=int(np.sum(delta< -1e-8)),ties=int(np.sum(np.abs(delta)<=1e-8)),losses=int(np.sum(delta>1e-8))))
    with (path/"paired_contrasts.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=changes[0].keys())
        w.writeheader()
        w.writerows(changes)
    info=defaultdict(lambda:dict(counts=Counter(),decisions=Counter(),invalid=Counter(),windows=Counter(),
                                 cpu=[],wall=[],mobile=[],waiting=[],solver_wall=[]))
    examples={}
    with gzip.open(path/"traces.jsonl.gz","rt") as f:
        for line in f:
            t=json.loads(line)
            if (t["split"],t["timing"])!=("evaluation","measured"):
                continue
            agg=info[t["scope"]]
            for r in t["calls"]:
                agg["decisions"][r["decision"]]+=1
                agg["counts"][r["status"]]+=1
                if r["status"]=="busy":
                    continue
                agg["windows"].update(r["window_events"])
                for item in r.get("invalid",[]):
                    agg["invalid"][item["constraint"]]+=1
                waiting=sum(map(len,r["snapshot"]))
                if r["status"]!="empty":
                    agg["wall"].append(r["compute_wall_s"])
                    agg["solver_wall"].append(r["solver_s"])
                    agg["cpu"].append(r["compute_cpu_s"])
                    agg["mobile"].append(len(r["movable"]))
                    agg["waiting"].append(waiting)
                reasons={a["constraint"] for a in r.get("invalid",[])}
                if (r["decision"]=="applied" and r.get("locked_removed")):
                    reasons.add("partial_application")
                if r["decision"]=="applied" and r["window_events"].get("arrival"):
                    reasons.add("arrival_during_applied")
                for reason in sorted(reasons):
                    if reason in examples:
                        continue
                    effect_events=[e for e in t["events"][r["event_start"]:] if e["time"]<=r["apply_at"]
                                   and e["kind"] in ["fail","repair","arrival","start","finish"]]
                    examples[reason]=dict(load=t["load"],seed=t["seed"],scope=t["scope"],
                        window_events=effect_events,record={k:r[k] for k in ["id","called_at","apply_at","compute_wall_s",
                        "status","snapshot","proposal","before","after","decision","invalid","locked_removed",
                        "current_score","merged_score"]})
            for e in t["events"]:
                if e["kind"]=="fail" and e["invalid_queue"] and "mandatory" not in examples:
                    examples["mandatory"]=dict(load=t["load"],seed=t["seed"],scope=t["scope"],event=e,
                        transfers=[v for v in t["events"] if v["time"]==e["time"] and v["kind"]=="place" and v["source"]==e["machine"]])
    for a in info.values():
        for name in ["wall","solver_wall","cpu","mobile","waiting"]:
            raw=a[name]
            a[name]=dict(mean=float(np.mean(raw)),p50=float(np.median(raw)),p95=float(np.percentile(raw,95)),max=float(np.max(raw)))
    result=dict(development_selection=best,development_means=dev,test_calls=dict(info),examples=examples)
    (path/"diagnostics.json").write_text(json.dumps(result,indent=2))
    print("Development means:",dev,"frozen choice:",best)
    for r in means:
        if r["split"]=="evaluation" and (r["timing"]=="measured" or r["load"]=="both"):
            print(r["timing"],r["load"],r["scope"],*[round(r[k],3) for k in ["operation_loss","tardiness_s","completed","wip","compute_wall_s","applied"]])
    for r in changes:
        if r["split"]=="evaluation" and r["timing"]=="measured":
            print(r["load"],r["baseline"],r["alternative"],*[round(r[k],2) for k in ["delta","delta_low","delta_high","reduction_pct","pct_low","pct_high"]],r["wins"],r["ties"],r["losses"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory")
    calc(p.parse_args().directory)
