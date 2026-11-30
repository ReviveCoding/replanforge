"""Retrospective job-level attribution, from fixed counterfactuals only. These features never enter a decision."""
from copy import deepcopy
from collections import Counter
import argparse
from time import sleep
import pandas as pd
from trial_core import *
from run_trial import BLOCKS,schedule
from scenarios import make
from verify_trial import csv_out
from analyze_trial import GROUPS

def block(b,model):
    sc=make(b["load"],b["seed"]);p=Plant(sc)
    data=b["measured"]["simple"]["records"]
    def original(q,scope,i):
        r=dict(data[i]["base"]);r["compute_wall_s"]=data[i]["wall"]
        return r
    base=steps(p,HORIZON,"affected",1.,issue=original,validator=return_plan)
    _,jobs=outcome(p,base,HORIZON);old=losses(jobs);events=p.events[:]
    refs=reference(base);cache=b["cache"];states={s["call"]:s for s in b["one_change"]}
    rows=[]
    def listed(q,scope,i):
        raw=recorded(base[i])
        if i not in states:return raw
        opts=candidates(q,raw);s=states[i]
        for o in opts:
            tag=o["kind"] if o["representative"] else "additional"
            bmark=s["marks"][tag];branch=deepcopy(q)
            def replay(v,scope,k):
                if k==i:r=dict(o["rec"])
                else:
                    key=key_of(v,k);r=dict(refs[key] if key in refs else cache[key])
                r["compute_wall_s"]=base[k]["compute_wall_s"]
                return r
            log=steps(branch,HORIZON,"affected",1.,issue=replay,validator=return_plan,start_call=i)
            _,result=outcome(branch,log,HORIZON);new=losses(result)
            transferred={e["job"] for ev in (events,branch.events) for e in ev
                if e["time"]>q.now+1e-8 and e["kind"]=="place" and isinstance(e["source"],int)}
            totals=Counter();positive=Counter()
            for j,job in branch.jobs.items():
                if job.weight not in (1,4):continue
                d=new[j]-old[j]
                if job.weight==4:
                    name="future4" if job.release>q.now else "known_transfer4" if j in transferred else "known_other4"
                else:
                    name="focal1" if j==o["focal"] else "future1" if job.release>q.now else "known_peer1"
                totals[name]+=d;positive[name]+=max(0.,d)
            expected=sum(totals[k] for k in ("future4","known_transfer4","known_other4"))
            assert abs(expected-bmark["parts"]["4"])<1e-6
            assert abs(sum(totals[k] for k in ("focal1","future1","known_peer1"))-bmark["parts"]["1"])<1e-6
            row=dict(load=b["load"],seed=b["seed"],call=i,key=tag,weight=o["weight"],kind=o["kind"],total=bmark["total"],
                     w4=bmark["parts"]["4"],w1=bmark["parts"]["1"],severe=int(bmark["parts"]["4"]>=24))
            for name in ("future4","known_transfer4","known_other4","focal1","future1","known_peer1"):
                row[name]=totals[name];row["positive_"+name]=positive[name]
            rows.append(row)
        return raw
    z=Plant(sc);steps(z,HORIZON,"affected",1.,issue=listed,validator=return_plan);assert z.events==events
    return rows

def main(follow):
    model=json.loads((ROOT/"frozen_model.json").read_text());rows=[]
    for n,(load,seed,_) in enumerate(schedule(),1):
        path=BLOCKS/f"{load}_{seed}.json.gz"
        while follow and not path.exists():sleep(4.)
        rows.extend(block(read_gz(path),model))
        if n%192==0:print("Attribution",n,flush=True)
    out=ROOT/"analysis";out.mkdir(exist_ok=True)
    csv_out(out/"job_attribution.csv",rows)
    group_rows=[]
    all_rows=pd.DataFrame(rows)
    for group,loads in GROUPS.items():
        q=all_rows[all_rows.load.isin(loads)]
        for label,g in [("all",q),("w4_severe",q[q.severe==1])]:
            if g.empty:continue
            metrics=["total","w4","w1","future4","known_transfer4","known_other4","focal1","future1","known_peer1",
                     "positive_future4","positive_known_transfer4","positive_known_other4"]
            group_rows.append(dict(group=group,subset=label,rows=len(g),**{k:g[k].mean() for k in metrics}))
    csv_out(out/"job_attribution_summary.csv",group_rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--follow",action="store_true")
    main(p.parse_args().follow)
