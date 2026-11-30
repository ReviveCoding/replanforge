"""Frozen independent trial. Physical traces are reconstructed from the stored issue records without solving."""
import argparse
import random
import platform
from time import perf_counter
from copy import deepcopy
from trial_core import *
from scenarios import make
from audit import audit
from optimizer import check_proposal
import numpy as np
import scipy
import sklearn

DESIGN=json.loads((ROOT/"design_trial.json").read_text())
BLOCKS=ROOT/"blocks"
VARY={"validation_s","end_to_end_s","search_s"}

def group_opt(opts):
    reps=[o for o in opts if o["representative"]]
    return "both" if len(reps)>1 else reps[0]["kind"] if reps else "none"

def snapshot_ok(p,r):
    v=p.view()
    assert v.queues==r["snapshot"] and v.up==r["snapshot_up"] and sorted(v.disturbed)==r["disturbed"]
    assert list(v.release_lag)==list(r["snapshot_lag"])
    assert set(r["movable"])<=scope_jobs(v,"affected")
    if r["proposal"] is not None:assert check_proposal(v,r["proposal"],set(r["movable"]))

def summarize(p,sc,calls):
    summ,jobs=outcome(p,calls,HORIZON)
    audit(dict(events=p.events,summary=summ,jobs=jobs,calls=calls,timing="measured"),sc,HORIZON)
    counts=decision_counts(calls)
    summ.update(priority_metrics(jobs),**counts)
    assert abs(summ["operation_loss"]-summ["lower_loss"]-summ["loss_w4"])<1e-7
    summ["end_to_end_s"]=summ["compute_wall_s"]+summ["validation_s"]
    summ["opportunities"]=sum(bool(c.get("trial_group") and c["trial_group"]!="none") for c in calls)
    summ["extra_options"]=sum(bool(c.get("alternative_w1")) for c in calls)
    events_hash=digest(p.events);n_events=len(p.events)
    summ.update(clearance(p))
    for w in (1,2,4):
        summ[f"clear_tard_w{w}"]=sum(max(0.,p.finished[j]-job.due) for j,job in p.jobs.items() if job.weight==w)
    ledger=[(j,float(p.finished[j])) for j in sorted(p.jobs)]
    return dict(summary=summ,events_hash=events_hash,job_hash=digest(jobs),clear_hash=digest(ledger),
                decision_hash=digest([[c.get(k) for k in ("id","return_at","before","after","decision","live_selection")]
                                      for c in calls]),n_events=n_events)

def sample(sc,arm,model,refs=None,cache=None,baseline=None,saved=None):
    p=Plant(sc);raws=[];elig=[]
    def issue(now,scope,i):
        if saved is not None:
            item=saved[i];raw=dict(item["base"])
            snapshot_ok(now,raw)
            chosen,opts=select(now,raw,arm,model,sc.load,sc.seed,i)
            if arm=="simple":chosen=raw
            chosen["compute_wall_s"]=item["wall"]
            chosen["compute_cpu_s"]=item["cpu"]
        elif baseline is None:
            start,cpu=clock(),cpu_clock()
            raw=previous_issue(now,"fixed_pair",i)
            chosen,opts=select(now,raw,arm,model,sc.load,sc.seed,i)
            if arm!="simple":
                chosen["compute_cpu_s"]=cpu_clock()-cpu
                chosen["compute_wall_s"]=clock()-start
            raws.append(dict(base=recorded(raw),wall=chosen["compute_wall_s"],cpu=chosen["compute_cpu_s"]))
        else:
            k=key_of(now,i)
            if k in refs:raw=dict(refs[k])
            else:
                if k not in cache:
                    cache[k]=recorded(previous_issue(now,"fixed_pair",i))
                raw=dict(cache[k])
            snapshot_ok(now,raw)
            chosen,opts=select(now,raw,arm,model,sc.load,sc.seed,i)
            chosen["compute_wall_s"]=baseline[i]["compute_wall_s"]
            chosen["compute_cpu_s"]=baseline[i]["compute_cpu_s"]
        if opts:
            chosen["trial_group"]=group_opt(opts);chosen["alternative_w1"]=len(opts)>sum(o["representative"] for o in opts)
            elig.append([i,chosen["trial_group"],chosen.get("route_kind","hold")])
        return chosen
    calls=steps(p,HORIZON,"affected",1.,issue=issue,validator=return_plan)
    result=summarize(p,sc,calls)
    result.update(arm=arm,eligibility=elig)
    return result,calls,raws

def one_change(sc,base,refs,cache,model):
    initial=None; states=[]
    p0=Plant(sc)
    steps(p0,HORIZON,"affected",1.,issue=lambda p,scope,i:recorded(base[i]),validator=return_plan)
    _,old_jobs=outcome(p0,base,HORIZON);old=losses(old_jobs)
    def inspect(p,scope,i):
        raw=recorded(base[i]);opts=candidates(p,raw)
        if not opts:return raw
        pref=choose_rows(opts,"learned",model,sc.load,sc.seed,i)
        marks={}
        for o in opts:
            branch=deepcopy(p)
            def issue(q,scope,k):
                if k==i:val=dict(o["rec"])
                else:
                    key=key_of(q,k)
                    if key in refs:val=dict(refs[key])
                    else:
                        if key not in cache:cache[key]=recorded(previous_issue(q,"fixed_pair",k))
                        val=dict(cache[key])
                val["compute_wall_s"]=base[k]["compute_wall_s"]
                return val
            log=steps(branch,HORIZON,"affected",1.,issue=issue,start_call=i,validator=return_plan)
            _,jobs=outcome(branch,log,HORIZON)
            new=losses(jobs)
            d={j["job"]:new[j["job"]]-old[j["job"]] for j in jobs}
            parts={str(w):sum(d[j["job"]] for j in jobs if j["weight"]==w) for w in (1,2,4)}
            focal=d[o["focal"]] if o["weight"]==1 else 0.
            marks[o["kind"] if o["representative"] else "additional"]=dict(total=sum(d.values()),parts=parts,
                   focal=focal,peer=parts["1"]-focal,prob=predictions(o,model)[3],
                   prob_base=1/(1+math.exp(-linear(model["simple_risk"],o["x"]))),
                   live=log[0].get("live_selection"),which=o["kind"])
        states.append(dict(call=i,group=group_opt(opts),learned=pref["kind"] if pref else "hold",marks=marks))
        return raw
    p=Plant(sc);steps(p,HORIZON,"affected",1.,issue=inspect,validator=return_plan)
    assert p.events==p0.events
    return states

def trial_block(load,seed,live,model):
    sc=make(load,seed); live_data={};shared={};cache={}
    order=list(ARMS) if live else ["simple"];random.Random(seed*89+21).shuffle(order)
    for arm in order:
        r,calls,records=sample(sc,arm,model)
        live_data[arm]=dict(result=r,records=records)
        if arm=="simple":baseline=calls
    refs=reference(baseline)
    shared["simple"]=live_data["simple"]["result"]
    for arm in ARMS:
        if arm=="simple":continue
        r,calls,_=sample(sc,arm,model,refs,cache,baseline)
        assert [c["return_at"] for c in calls]==[c["return_at"] for c in baseline]
        shared[arm]=r
    states=one_change(sc,baseline,refs,cache,model)
    return dict(load=load,seed=seed,scene_hash=digest(sc.export()),live_subset=live,
                common=shared,measured=live_data,cache=cache,one_change=states)

def schedule():
    pairs=[(load,seed,seed<first+n_live) for load,(first,n,n_live) in DESIGN["seed_sets"].items()
           for seed in range(first,first+n)]
    assert len({s for _,s,_ in pairs})==len(pairs) and min(s for _,s,_ in pairs)>10420
    random.Random(891125).shuffle(pairs)
    return pairs

def run():
    assert DESIGN["arms"]==ARMS
    model=json.loads((ROOT/"frozen_model.json").read_text())
    files=["frozen_model.json","design_trial.json","trial_core.py","fit_policy.py","development.py","run_trial.py","scenarios.py"]
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT/"source").rglob("*")) if p.suffix in (".py",".json",".txt")]
    freeze=dict(sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
                scipy=scipy.__version__,numpy=np.__version__,sklearn=sklearn.__version__,python=sys.version,
                platform=platform.platform())
    fp=ROOT/"trial_freeze.json"
    if fp.exists():assert json.loads(fp.read_text())==freeze
    else:fp.write_text(json.dumps(freeze,indent=2)+"\n")
    warm();start=perf_counter()
    for n,(load,seed,live) in enumerate(schedule(),1):
        path=BLOCKS/f"{load}_{seed}.json.gz"
        if not path.exists():write_gz(path,trial_block(load,seed,live,model))
        if n==1 or n%16==0:print("Completed fresh paired tapes",n,"of",len(schedule()),"elapsed",round(perf_counter()-start,1),flush=True)
if __name__=="__main__":run()
