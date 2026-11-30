"""Shared interface, diagnostics, observable policies and timing protocol."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
import sys, json, hashlib, math
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
from trial_core import (CFG, EPS, HORIZON, Plant, candidates, predictions, geometry, augment,
                        previous_issue, return_plan, steps, outcome, clearance, priority_metrics,
                        decision_counts, recorded, clock, cpu_clock, write_gz, read_gz, key_of, digest)
from scenarios import make
from plant import Job, Scenario, INF
from run_trial import snapshot_ok
MODEL = json.loads((ROOT/"engine/frozen_model.json").read_text())
LOADS = ("moderate","transition","heavy")
GROUPS = ("insert","exchange","both")
MASKS = [set(mask) for mask in ((0,1),(0,2),(1,2),(0,1,2))]
SUBSETS = [set(s) for n in (1,2,3) for s in combinations(range(3),n)]

def fixed_hash(*keys):
    return int.from_bytes(hashlib.sha256("/".join(map(str,keys)).encode()).digest()[:8],"big")

def save_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(path)

def observed_rate(plant):
    opening=sum(j.release==0 for j in plant.jobs.values())
    if opening!=7:
        return (.82 if opening==5 else 1.45),None
    t=min(plant.now,38.)
    left=min(t,19.)
    right=max(0.,t-19.)
    pre=sum(0<j.release<19 for j in plant.jobs.values())
    post=sum(j.release>=19 for j in plant.jobs.values())
    # Posterior odds of rising versus falling under equal prior mass.
    odds=(pre-post)*math.log(.82/1.45)+(1.45-.82)*(left-right)
    rising=1/(1+math.exp(-odds))
    rate=(.82*rising+1.45*(1-rising)) if t<19. else (1.45*rising+.82*(1-rising))
    return rate,rising

def capacity_pressure(plant,plan):
    """Worst restricted urgent-demand shortfall across subsets, averaged at two horizons."""
    v=plant.view()
    rate,_=observed_rate(plant)
    # Updating the observed eligibility mix allows single-machine urgent-order stress.
    counts={tuple(sorted(s)):2. for s in MASKS}
    for j in plant.jobs.values():
        if j.weight==4:
            m=tuple(i for i,t in enumerate(j.times) if t)
            counts[m]=counts.get(m,0.)+1
    n=sum(counts.values())
    share=(2+sum(j.weight==4 for j in plant.jobs.values()))/(10+len(plant.jobs))
    _,work=geometry(v,plan)
    out=[]
    for h in (3.,6.):
        free=[max(0., h-w) if up else 0. for w,up in zip(work,v.up)]
        exposure=max(0.,min(h,38.-v.time))
        total=rate*exposure*share*2.1
        stress=[]
        for subset in SUBSETS:
            # Down machines cannot take an immediate assignment. Empty eligible masks imply waiting.
            mass=sum(c for mask,c in counts.items() if set(mask)&{i for i in range(3) if v.up[i]} and
                     (set(mask)&{i for i in range(3) if v.up[i]})<=subset)/n
            stress.append(max(0.,total*mass-sum(free[i] for i in subset)))
        out.append(max(stress))
    return sum(out)/2

def options(plant,raw):
    return sorted((r for r in candidates(plant,raw) if r["representative"]),key=lambda o:o["rank"])

def names(opts):
    return "both" if len(opts)==2 else opts[0]["kind"] if opts else "none"

def decision(plant,raw,arm,seed,idx,frequencies=None):
    if arm=="static":
        r=dict(raw)
        if r.get("pair_submitted"): augment(plant.view(),r,"combined")
        return r
    opts=options(plant,raw)
    if not opts:return dict(raw)
    primary=opts[0]
    group=names(opts)
    if arm=="score":
        picked=primary if predictions(primary,MODEL)[0]<0 else None
    elif arm=="random":
        u=fixed_hash("control",seed,idx)/2**64
        picked=primary if u<frequencies[group] else None
    elif arm=="capacity":
        base=capacity_pressure(plant,raw["proposal"])
        ranked=[(o["x"]["projected_total"]+4.*(capacity_pressure(plant,o["rec"]["proposal"])-base),o)
                for o in opts]
        val,picked=min(ranked,key=lambda t:(t[0],t[1]["rank"]))
        if val>=0:picked=None
    else:raise ValueError(arm)
    return dict(picked["rec"] if picked else raw,offered=group)

def metrics(p,calls):
    s,jobs=outcome(p,calls,HORIZON)
    s.update(priority_metrics(jobs),**decision_counts(calls))
    s["end_to_end_s"]=s["compute_wall_s"]+s["validation_s"]
    s["eligible"]=sum(c.get("offered","none")!="none" or bool(c.get("route_kind")) for c in calls)
    assert abs(s["operation_loss"]-sum(s["loss_w"+str(i)] for i in (1,2,4)))<1e-7
    return s,jobs

def finish(p,s):
    s.update(clearance(p))
    for w in (1,2,4):
        s["clear_tard_w"+str(w)]=sum(max(0.,p.finished[j]-job.due) for j,job in p.jobs.items() if job.weight==w)
    assert len(p.finished)==len(p.scenario.jobs) and len(p.held)==0 and all(a.active is None and not a.queue for a in p.machines)
    return s

