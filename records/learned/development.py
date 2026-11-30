"""Reconstruct one-change recourse targets from historical simple paths and off-path solves."""
import csv
import os
from collections import defaultdict
from copy import deepcopy
from trial_core import *

DEV=Path(os.environ.get("G7_DEVELOPMENT",ROOT.parent/"g7_development_records/results"))

def block(load,seed,indices):
    path=ROOT/"development"/f"{load}_{seed}.json.gz"
    if path.exists():return
    b=read_gz(DEV/"blocks"/path.name)
    base=next(t for t in b["arms"] if t["arm"]=="simple")
    sc=read_scenario(b["scenario"])
    archive=read_gz(DEV/"synchronized_cache"/path.name)["cache"]
    refs=reference(base["calls"]); extra={}; rows=[]
    initial=losses(base["jobs"]); weights={j["job"]:j["weight"] for j in base["jobs"]}
    def inspect(p,_scope,i):
        raw=recorded(base["calls"][i])
        if i not in indices:return raw
        opts=candidates(p,raw)
        assert opts
        for o in opts:
            branch=deepcopy(p)
            def issue(q,_scope,k):
                if k==i:r=dict(o["rec"])
                else:
                    key=key_of(q,k)
                    if key in refs:r=dict(refs[key])
                    elif key in archive:r=dict(archive[key])
                    else:
                        if key not in extra:extra[key]=recorded(previous_issue(q,"fixed_pair",k))
                        r=dict(extra[key])
                r["compute_wall_s"]=base["calls"][k]["compute_wall_s"]
                return r
            log=steps(branch,HORIZON,"affected",1.,issue=issue,validator=return_plan,start_call=i)
            _,jobs=outcome(branch,log,HORIZON);new=losses(jobs)
            delta={j:new[j]-val for j,val in initial.items()}
            first=o["focal"];high=sum(val for j,val in delta.items() if weights[j]==4)
            low=sum(val for j,val in delta.items() if weights[j]==1)
            focal=delta[first] if weights[first]==1 else 0.
            rows.append(dict(load=load,seed=seed,call=i,kind=o["kind"],dest=o["dest"],slot=o["slot"],
                             representative=o["representative"],weight=o["weight"],focal=first,x=o["x"],
                             total=sum(delta.values()),high=high,low=low,focal_loss=focal,peer=low-focal,
                             live=log[0].get("live_selection")))
        return raw
    p=Plant(sc);steps(p,HORIZON,"affected",1.,issue=inspect,validator=return_plan)
    assert p.events==base["events"]
    write_gz(path,dict(load=load,seed=seed,rows=rows,new_solves=extra))

if __name__=="__main__":
    groups=defaultdict(set)
    with (DEV/"matched_calls.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"]=="combined" and r["kind"]:groups[r["load"],int(r["seed"])].add(int(r["call"]))
    assert sum(map(len,groups.values()))==397
    warm()
    for n,((load,seed),idx) in enumerate(sorted(groups.items()),1):
        block(load,seed,idx)
        if n%20==0:print("Development tapes",n,len(groups),flush=True)
