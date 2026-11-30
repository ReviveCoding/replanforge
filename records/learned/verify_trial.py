"""Ledger-checked deterministic replay with frozen model and recorded CPU times, without invoking a fresh solver."""
from collections import Counter
import csv
import argparse
from time import sleep
from trial_core import *
from run_trial import BLOCKS,DESIGN,schedule,sample
from scenarios import make
from audit import close
import run_trial

def compare(r,s):
    for k in ("events_hash","job_hash","clear_hash","decision_hash","n_events","eligibility"):
        assert r[k]==s[k],k
    for k,val in r["summary"].items():
        if k not in {"validation_s","end_to_end_s","search_s"}:close(val,s["summary"][k])

def csv_out(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def audit_block(b,model,count,opps,probes,times):
    load,seed=b["load"],b["seed"];sc=make(load,seed)
    assert digest(sc.export())==b["scene_hash"]
    assert set(b["common"])==set(ARMS)
    assert (set(b["measured"])==set(ARMS)) if b["live_subset"] else (list(b["measured"])==["simple"])
    for arm,v in b["measured"].items():
        r,calls,_=sample(sc,arm,model,saved=v["records"])
        compare(r,v["result"]);count["measured_replays"]+=1;count["physical_events"]+=r["n_events"]
        count["calls"]+=len(calls);count["jobs"]+=r["summary"]["arrivals"]
        if b["live_subset"]:
            for c,raw in zip(calls,v["records"]):
                times.append(dict(load=load,seed=seed,arm=arm,call=c["id"],returned_ms=raw["wall"]*1000,
                    selector_increment_ms=1000*(raw["wall"]-raw["base"]["compute_wall_s"]),
                    candidates=c.get("trial_group","none"),proposed=c.get("route_kind","hold"),
                    live_applied=c.get("live_selection")=="compound",live=c.get("live_selection","")))
        if arm=="simple":baseline=calls
    refs=reference(baseline);cache=b["cache"]
    class TrackingCache(dict):
        def __missing__(self,key):raise AssertionError("Missing archived off-path raw proposal")
    for arm in ARMS:
        if arm=="simple":
            compare(b["measured"]["simple"]["result"],b["common"]["simple"]);continue
        r,calls,_=sample(sc,arm,model,refs,TrackingCache(cache),baseline)
        compare(r,b["common"][arm])
        count["additional_common_replays"]+=1;count["physical_events"]+=r["n_events"]
        count["calls"]+=len(calls);count["jobs"]+=r["summary"]["arrivals"]
    initial=Plant(sc);state_rows={s["call"]:s for s in b["one_change"]}
    labels=run_trial.one_change(sc,baseline,refs,TrackingCache(cache),model)
    assert labels==b["one_change"],(load,seed,"counterfactual outcome mismatch")
    count["single_change_replays"]+=sum(len(s["marks"]) for s in labels)
    opportunity_count=0
    def opportunity(p,_scope,i):
        nonlocal opportunity_count
        raw=recorded(baseline[i]);opts=candidates(p,raw)
        if not opts:
            assert i not in state_rows
            return raw
        opportunity_count+=1
        s=state_rows[i]
        reps=[o for o in opts if o["representative"]]
        learned=choose_rows(opts,"learned",model,load,seed,i)
        assert s["learned"]==(learned["kind"] if learned else "hold")
        ps={k:v for k,v in s["marks"].items()}
        for idx,o in enumerate(opts):
            tag=o["kind"] if o["representative"] else "additional"
            v=ps[tag]; pred=predictions(o,model)
            probes.append(dict(load=load,seed=seed,call=i,group=s["group"],key=tag,kind=o["kind"],weight=o["weight"],
                focal=o["focal"],prob=v["prob"],prob_base=v["prob_base"],expected=pred[4],total_hat=pred[0],
                focal_hat=pred[1],peer_hat=pred[2],focal_delta=v["focal"],peer_delta=v["peer"],
                w1_delta=v["parts"]["1"],w2_delta=v["parts"]["2"],w4_delta=v["parts"]["4"],total=v["total"],
                static_hat=o["x"]["projected_total"],live=v["live"],
                urgent_probe=o["x"]["urgent_max"],failure_probe=o["x"]["fail_max"]))
        for arm in ARMS:
            if arm=="simple":selected=None
            elif arm=="insert":selected=next((o for o in reps if o["kind"]=="insert"),None)
            elif arm=="static":selected=min(reps,key=lambda o:o["rank"])
            else:selected=choose_rows(opts,arm,model,load,seed,i)
            tag=("hold" if selected is None else (selected["kind"] if selected["representative"] else "additional"))
            v=ps.get(tag)
            opps.append(dict(load=load,seed=seed,call=i,group=s["group"],arm=arm,tag=tag,
                kind=selected["kind"] if selected else "hold",focal_weight=opts[0]["weight"],
                applied=int(bool(v and v["live"]=="compound")),total=v["total"] if v else 0.,
                w4=v["parts"]["4"] if v else 0.,w1=v["parts"]["1"] if v else 0.,
                focal=v["focal"] if v else 0.,peer=v["peer"] if v else 0.))
        return raw
    calls=steps(initial,HORIZON,"affected",1.,issue=opportunity,validator=return_plan)
    assert opportunity_count==len(state_rows)
    ev=initial.events; fail_calls=[e for e in ev if e["kind"]=="fail"]
    diversion=sum(1 for e in ev if e["kind"]=="place" and isinstance(e["source"],int) and sc.jobs[e["job"]].weight==4)
    return dict(load=load,seed=seed,jobs=len(sc.jobs),w4=sum(j.weight==4 for j in sc.jobs),
                failures=len(fail_calls),repairs=sum(e["kind"]=="repair" for e in ev),w4_failure_reassignments=diversion,
                urgent_dedicated=sum(19.<=j.release<=32. and j.weight==4 and sum(t>0 for t in j.times)==1 for j in sc.jobs),
                opportunities=opportunity_count,offpath_cache=len(cache))

def main(follow=False):
    def missing(*args,**kwargs):raise AssertionError("Replay tried to solve a new state")
    run_trial.previous_issue=missing
    out=ROOT/"analysis";out.mkdir(exist_ok=True)
    model=json.loads((ROOT/"frozen_model.json").read_text())
    count=Counter();opps=[];probes=[];times=[];checks=[]
    for n,(load,seed,live) in enumerate(schedule(),1):
        path=BLOCKS/f"{load}_{seed}.json.gz"
        while follow and not path.exists():
            sleep(3.)
        b=read_gz(path)
        assert b["live_subset"]==live
        checks.append(audit_block(b,model,count,opps,probes,times))
        if n%96==0:print("Audited",n,flush=True)
    for name,rows in [("opportunities",opps),("candidate_outcomes",probes),("measured_calls",times),("scenario_checks",checks)]:
        csv_out(out/(name+".csv"),rows)
    save=dict(count,distinct_tapes=len(checks),all_common_policy_paths=len(checks)*len(ARMS),
              all_subset_measured_paths=sum(b[2] for b in schedule())*len(ARMS),
              state_opportunities=len(opps)//len(ARMS),candidate_outcomes=len(probes),mismatches=0)
    (out/"audit.json").write_text(json.dumps(save,indent=2)+"\n")
    print(json.dumps(save),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--follow",action="store_true")
    main(parser.parse_args().follow)
