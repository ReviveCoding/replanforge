"""Reproduce historical counterfactual labels using only the archived solver responses."""
from collections import Counter
from copy import deepcopy
import numpy as np
from trial_core import *
from development import DEV

def main():
    n=Counter()
    for file in sorted((ROOT/"development").glob("*.json.gz")):
        b=read_gz(file);hist=read_gz(DEV/"blocks"/file.name);arch=read_gz(DEV/"synchronized_cache"/file.name)["cache"]
        sc=read_scenario(hist["scenario"]);old=next(a for a in hist["arms"] if a["arm"]=="simple")
        refs=reference(old["calls"]);extra=b["new_solves"];base=losses(old["jobs"])
        w={j["job"]:j["weight"] for j in old["jobs"]};lookup={}
        for row in b["rows"]:lookup[row["call"],row["kind"],row["dest"],row["slot"]]=row
        matched=set()
        def call(p,scope,i):
            raw=recorded(old["calls"][i])
            for o in candidates(p,raw):
                key=(i,o["kind"],o["dest"],o["slot"])
                row=lookup[key];matched.add(key)
                assert row["x"]==o["x"] and row["representative"]==o["representative"] and row["weight"]==o["weight"]
                branch=deepcopy(p)
                def replay(q,ss,k):
                    if k==i:rec=dict(o["rec"])
                    else:
                        h=key_of(q,k)
                        rec=dict(refs[h] if h in refs else arch[h] if h in arch else extra[h])
                    rec["compute_wall_s"]=old["calls"][k]["compute_wall_s"]
                    return rec
                log=steps(branch,HORIZON,"affected",1.,issue=replay,validator=return_plan,start_call=i)
                _,jobs=outcome(branch,log,HORIZON);d={j:val-base[j] for j,val in losses(jobs).items()}
                focal=d[o["focal"]] if w[o["focal"]]==1 else 0.
                low=sum(d[j] for j in d if w[j]==1);high=sum(d[j] for j in d if w[j]==4)
                for k,val in [("total",sum(d.values())),("low",low),("high",high),("focal_loss",focal),("peer",low-focal)]:
                    assert math.isclose(row[k],val,rel_tol=1.e-9,abs_tol=2.e-7),(file,k)
                assert row["live"]==log[0].get("live_selection")
            return raw
        p=Plant(sc);steps(p,HORIZON,"affected",1.,issue=call,validator=return_plan)
        assert p.events==old["events"] and matched==set(lookup)
        n["tapes"]+=1;n["candidate_replays"]+=len(matched);n["new_archived_solves"]+=len(extra)
    (ROOT/"development_audit.json").write_text(json.dumps(dict(n,mismatches=0),indent=2)+"\n")
    print(dict(n),flush=True)
if __name__=="__main__":main()
