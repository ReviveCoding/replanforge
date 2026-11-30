"""G7 prospective policies. All action features are computed from admitted jobs and current machine states."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/"source"), str(ROOT/"source/upstream"), str(ROOT/"source/upstream/baseline")]
from relief_policy import (CFG, EPS, HORIZON, Plant, alternatives, augment, dominates, positions,
                           previous_issue, return_plan, score, scope_jobs)
from relieve import projected
from policies import completion_cost
from event_driver import steps
from experiment import outcome, read_scenario
from verify_results import recorded
from run_relief import clearance, decision_counts, priority_metrics
from window_experiment import digest, warm
from synchronized import state_key
from optimizer import clock, cpu_clock

FEATS = "is_insert both weight2 projected_total projected_high time_left up_n work_dest work_src work_delta shadow w4_dest w4_max_finish w1_proj dest_age total_wait ins_shadow ins_proj".split()
LOW = FEATS + "focal_proj peer_proj peer_positive peer_max peer_n focal_slack".split()
HIGH = FEATS + "urgent_mean urgent_max urgent_pos fail_mean fail_max fail_pos repair_mean dest_flex age_max high_slack high_wait".split()
ARMS = ["simple","insert","static","static_w1","static_w4","static_both","learned","learned_w1","learned_w4","learned_both","random","rank_only"]
MASKS = [(0,1),(0,2),(1,2),(0,1,2)]


def read_gz(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def write_gz(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    with gzip.open(tmp,"wt",compresslevel=2) as stream:
        json.dump(obj,stream,separators=(",",":"),allow_nan=False)
    tmp.replace(path)


def key_of(p,i):
    v=p.view()
    return state_key(i,v.queues,v.up,v.release_lag,sorted(v.disturbed))


def reference(calls):
    return {state_key(c["id"],c["snapshot"],c["snapshot_up"],c["snapshot_lag"],c["disturbed"]):recorded(c)
            for c in calls if c["status"]!="busy"}


def geometry(v,plan):
    ends={}
    work=[]
    for m,q in enumerate(plan):
        t=v.release_lag[m]
        for j in q:
            t+=v.jobs[j].times[m]
            ends[j]=t+v.time
        work.append(t)
    return ends,work


def avg(vals):
    return sum(vals)/len(vals) if vals else 0.


def stress(v,base,new,dest):
    # Conditional hypothetical urgent arrivals after one/two replan intervals.
    urgent=[]; failure=[]; reopen=[]
    for h in (3.,6.):
        for mask in [(dest,)]+[m for m in MASKS if dest in m]:
            eligible=[m for m in mask if v.up[m]]
            if not eligible: continue
            def urgent_loss(work):
                end=max(h,min(work[m] for m in eligible))+2.
                return 4*max(0.,end-h-3.)
            urgent.append(urgent_loss(new)-urgent_loss(base))
        # A known queued priority-four job reroutes if its assigned machine fails.
        # Jobs, service times and observed states are all known at the decision.
        for m,q in enumerate(v.queues):
            if not v.up[m]:continue
            for j in q:
                job=v.jobs[j]
                if job.weight!=4:continue
                alternatives=[d for d in range(3) if d!=m and v.up[d] and job.times[d]>0]
                if not alternatives:continue
                def diverted_loss(work,allow_repair):
                    end=min(max(h,work[d])+job.times[d] for d in alternatives)
                    if allow_repair:
                        end=min(end,h+3.+job.times[m])
                    return 4*max(0.,v.time+end-job.due)
                failure.append(diverted_loss(new,False)-diverted_loss(base,False))
                reopen.append(diverted_loss(new,True)-diverted_loss(base,True))
    return dict(urgent_mean=avg(urgent),urgent_max=max([0.]+urgent),urgent_pos=avg([max(x,0.) for x in urgent]),
                fail_mean=avg(failure),fail_max=max([0.]+failure),fail_pos=avg([max(x,0.) for x in failure]),
                repair_mean=avg(reopen))


def features(p,v,rec,entry,reference_value,previous,old_work,both):
    kind,dest,slot,other,plan,val,rank,peer_pos=entry
    now=v.time;low=rec["pair"][0];src=rec["pair_machine"]
    ends,work=geometry(v,plan)
    dif={j:completion_cost(v.jobs[j],t,HORIZON)-completion_cost(v.jobs[j],previous[j],HORIZON)
         for j,t in ends.items() if v.jobs[j].weight==1}
    others=[x for j,x in dif.items() if j!=low]
    until=max(0.,38.-now)
    def area(z):
        u=min(z,until)
        return z*u-u*u/2.
    shadows=[]
    for mask in MASKS:
        eligible=[m for m in mask if v.up[m]]
        if eligible:
            shadows.append(area(min(work[m] for m in eligible))-area(min(old_work[m] for m in eligible)))
    # Rate is inferred from the publicly observable opening batch, never future arrivals.
    opening=sum(j.release==0 for j in p.jobs.values())
    arrival_rate=.82 if opening==5 else (1.15 if opening==7 else 1.45)
    sh=1.9*arrival_rate*sum(shadows)/4.
    high=[j for j in ends if v.jobs[j].weight==4]
    delta=val[0]-reference_value[0]
    return dict(is_insert=int(kind=="insert"),both=int(both),weight2=int(v.jobs[low].weight==2),
                projected_total=delta,projected_high=val[2]-reference_value[2],time_left=HORIZON-now,
                up_n=sum(v.up),work_dest=old_work[dest],work_src=old_work[src],work_delta=work[dest]-old_work[dest],
                shadow=sh,w4_dest=sum(v.jobs[j].weight==4 for j in plan[dest]),
                w4_max_finish=max([0.]+[ends[j]-previous[j] for j in high]),
                w1_proj=sum(dif.values()),dest_age=p.machines[dest].age,total_wait=len(v.jobs),
                ins_shadow=sh*(kind=="insert"),ins_proj=delta*(kind=="insert"),focal_proj=dif.get(low,0.),
                peer_proj=sum(others),peer_positive=peer_pos,peer_max=max([0.]+others),peer_n=len(others),
                focal_slack=v.jobs[low].due-previous[low],dest_flex=sum(v.up[m] and v.jobs[low].times[m]>0 for m in range(3)),
                age_max=max(m.age for m in p.machines),high_slack=min([v.jobs[j].due-previous[j] for j in high],default=0.),
                high_wait=len(high),**stress(v,old_work,work,dest))


def candidates(p,rec):
    if not rec.get("pair_submitted"):return []
    v=p.view();simple=rec["proposal"];src=rec["pair_machine"];low=rec["pair"][0]
    prev,old_work=geometry(v,simple);base=projected(v,simple)
    good=[]
    for kind,dest,slot,other,plan in alternatives(v,simple,src,rec["slot"]+1,low,scope_jobs(v,"affected"),("insert","exchange")):
        val=projected(v,plan)
        if not dominates(val,base) or score(v,plan)>=rec["old_score"]-EPS:continue
        ends,_=geometry(v,plan)
        positive=sum(max(0.,completion_cost(v.jobs[j],ends[j],HORIZON)-completion_cost(v.jobs[j],prev[j],HORIZON))
                     for j in ends if j!=low and v.jobs[j].weight==1)
        rank=(val[0],val[1],kind,dest,slot)
        good.append((kind,dest,slot,other,plan,val,rank,positive))
    if not good:return []
    best=[min((r for r in good if r[0]==k),key=lambda r:r[6]) for k in sorted({r[0] for r in good})]
    other=min(good,key=lambda r:(r[7],r[6]))
    rows=[]
    for entry in best+([] if other in best else [other]):
        kind,dest,slot,swapped,plan,val,rank,_=entry
        old,new=positions(v.queues),positions(plan)
        r=dict(rec,simple_proposal=simple,proposal=plan,route_kind=kind,route_dest=dest,route_slot=slot,
               route_other=swapped,simple_projected=base,route_projected=val,guarded=True,
               movable=sorted(j for j in old if old[j]!=new[j]),proposal_score=score(v,plan))
        f=features(p,v,rec,entry,base,prev,old_work,len(best)==2)
        rows.append(dict(kind=kind,dest=dest,slot=slot,representative=entry in best,rank=rank,
                         x=f,rec=r,focal=low,weight=v.jobs[low].weight))
    return rows


def linear(model,features):
    return model["intercept"]+sum(c*features[k] for k,c in zip(model["names"],model["coef"]))


def predictions(o,model):
    x=o["x"]
    total=x["projected_total"]+linear(model["recourse"],x)
    focal=(x["focal_proj"]+linear(model["focal"],x)) if o["weight"]==1 else 0.
    peer=x["peer_proj"]+linear(model["peer"],x)
    logit=linear(model["severe"],x)
    prob=1/(1+math.exp(-max(-40.,min(40.,logit))))
    excess=max(0.,linear(model["excess"],x))
    return total,focal,peer,prob,prob*(24.+excess)


def random_u(load,seed,idx,channel):
    data=f"{load}/{seed}/{idx}/{channel}/402751".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8],"big")/2**64


def choose_rows(opts,arm,model,load,seed,idx):
    if not opts:return None
    reps=[o for o in opts if o["representative"]]
    if arm=="random":
        group="both" if len(reps)==2 else reps[0]["kind"]
        if random_u(load,seed,idx,0)>=model["frequency"][group]["act"]:return None
        if len(reps)==1:return reps[0]
        kind="insert" if random_u(load,seed,idx,1)<model["frequency"][group]["insert_share"] else "exchange"
        return next(o for o in reps if o["kind"]==kind)
    use_low=arm.endswith("_w1") or arm.endswith("_both")
    use_high=arm.endswith("_w4") or arm.endswith("_both")
    threshold=model["threshold"]
    pool=[]
    for o in (opts if use_low else reps):
        total,focal,peer,prob,burden=predictions(o,model)
        if use_low and (focal+peer>threshold["class1"] or peer>threshold["peer"]):continue
        if use_high and (prob>threshold["prob"] or burden>threshold["burden"]):continue
        if arm.startswith("learned") and total>=0.:continue
        cost=total if arm.startswith("learned") or arm=="rank_only" else o["x"]["projected_total"]
        pool.append((cost,tuple(o["rank"]),o))
    return min(pool,key=lambda v:v[:2])[2] if pool else None


def select(p,raw,arm,model,load,seed,i):
    if arm=="simple":return dict(raw),[]
    if arm in ("insert","static"):
        r=dict(raw)
        if r.get("pair_submitted"):augment(p.view(),r,"combined" if arm=="static" else "insert")
        return r,[]
    opts=candidates(p,raw)
    pref=choose_rows(opts,arm,model,load,seed,i)
    return dict(pref["rec"] if pref else raw),opts


def losses(jobs):
    return {j["job"]: j["weight"]*j["observed_tardiness"]+.05*j["observed_flow"]+
            (6*j["weight"] if j["completed_at"] is None else 0.) for j in jobs}
