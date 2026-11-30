"""Full episodes at common measured simple-policy return times and shared solve results."""
import argparse
import gzip
import json
import random
from collections import Counter
from relief_policy import HORIZON, KINDS, Plant, augment, previous_issue, return_plan
from run_relief import D, OUT, clearance, decision_counts, priority_metrics
from verify_results import blocks, recorded, write_csv
from event_driver import steps
from experiment import outcome, read_scenario
from audit import audit
from window_experiment import digest
from effects import comparison

ARMS=("insert","exchange","combined","combined_snapshot")
METRICS=("operation_loss","lower_loss","loss_w4","clear_loss","clear_lower","clear_high")


def state_key(call,queues,up,lag,disturbed):
    return digest([call,queues,up,lag,disturbed])


def simulate(sc,baseline,cache,verify):
    reference={state_key(c["id"],c["snapshot"],c["snapshot_up"],c["snapshot_lag"],c["disturbed"]):recorded(c)
               for c in baseline["calls"] if c["status"]!="busy"}
    order=list(ARMS)
    random.Random(sc.seed*722+D["loads"].index(sc.load)).shuffle(order)
    results=[]
    used=set()
    for arm in order:
        p=Plant(sc);sources=Counter();timeline=[]
        def select(now,_scope,i):
            v=now.view()
            key=state_key(i,v.queues,v.up,v.release_lag,sorted(v.disturbed))
            if key in reference:
                rec=dict(reference[key]);sources["reference_states"]+=1
            else:
                if key not in cache:
                    assert not verify, ("missing off-path decision",sc.load,sc.seed,i,arm)
                    cache[key]=recorded(previous_issue(now,"fixed_pair",i))
                used.add(key)
                rec=dict(cache[key]);sources["off_path_states"]+=1
            if rec.get("pair_submitted"):
                augment(v,rec,arm)
            rec["compute_wall_s"]=baseline["calls"][i]["compute_wall_s"]
            timeline.append(key)
            return rec
        calls=steps(p,HORIZON,"affected",1.,issue=select,validator=return_plan)
        assert [c.get("return_at") for c in calls]==[c.get("return_at") for c in baseline["calls"]]
        summary,jobs=outcome(p,calls,HORIZON)
        audit(dict(summary=summary,calls=calls,jobs=jobs,events=p.events,timing="measured"),sc,HORIZON)
        summary.update(priority_metrics(jobs))
        changes=decision_counts(calls)
        events_hash=digest(p.events)
        jobs_hash=digest(jobs)
        if not changes["relief_applied"] and arm!="combined_snapshot":
            assert jobs==baseline["jobs"] and p.events==baseline["events"]
        summary.update(clearance(p))
        results.append(dict(arm=arm,events_hash=events_hash,jobs_hash=jobs_hash,states=timeline,
                            relief_applied=changes["relief_applied"],live_fallback=changes["live_fallback"],
                            reference_states=sources["reference_states"],off_path_states=sources["off_path_states"],
                            **{m:summary[m] for m in METRICS}))
    assert set(cache)==used
    return results


def process(verify):
    directory=OUT/"synchronized_cache"
    directory.mkdir(exist_ok=True)
    rows=[];data={};n=0;off=0
    for b in blocks():
        sc=read_scenario(b["scenario"])
        baseline=next(tr for tr in b["arms"] if tr["arm"]=="simple")
        file=directory/f"{sc.load}_{sc.seed}.json.gz"
        if verify or file.exists():
            with gzip.open(file,"rt") as f:saved=json.load(f)
            assert saved["load"]==sc.load and saved["seed"]==sc.seed
            if verify:
                assert simulate(sc,baseline,saved["cache"],True)==saved["results"]
        else:
            cache={}
            vals=simulate(sc,baseline,cache,False)
            saved=dict(load=sc.load,seed=sc.seed,cache=cache,results=vals)
            tmp=file.with_suffix(".partial")
            with gzip.open(tmp,"wt",compresslevel=3) as f:
                json.dump(saved,f,separators=(",",":"),allow_nan=False)
            tmp.replace(file)
        n+=1;off+=len(saved["cache"])
        data[sc.load,sc.seed,"simple"]=baseline["summary"]
        for r in saved["results"]:
            data[sc.load,sc.seed,r["arm"]]=r
            rows.append(dict(load=sc.load,seed=sc.seed,**{k:v for k,v in r.items() if k!="states"}))
        if n%160==0:print("Synchronized", "replayed" if verify else "measured",n,flush=True)
    assert n==len(D["loads"])*(D["seeds"][1]-D["seeds"][0]+1)
    if verify:
        (OUT/"synchronized_verified.json").write_text(json.dumps(dict(scenarios=n,paths=n*len(ARMS),
            unique_off_path_solves=off,hash_mismatches=0),indent=2)+"\n")
    else:
        write_csv(OUT/"synchronized_episodes.csv",rows)
        estimates=[]
        for a,b in [(arm,"simple") for arm in ARMS]+[("combined","combined_snapshot"),("combined","exchange"),("combined","insert")]:
            for r in comparison(data,a,b,METRICS):
                r["lo_family"]=r["hi_family"]=""
                estimates.append(r)
        write_csv(OUT/"synchronized_effects.csv",estimates)
    print("Synchronized paths",n*len(ARMS),"unique off-path solves",off,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    process(parser.parse_args().verify)
