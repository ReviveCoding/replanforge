"""Paired fresh measured paths and matched internal-solver budget experiments. One active solver at a time."""
import random, platform, time
from base import *
from audit import audit
from window_experiment import warm
import numpy,scipy

def schedule(phase):
    design=json.loads((ROOT/"design/protocol.json").read_text())
    sets=(design["standard"]|design["stress"]) if phase=="measured" else {l:[760001+1000*i,32] for i,l in enumerate(LOADS)}
    keys=[(l,seed) for l,(start,n) in sets.items() for seed in range(start,start+n)]
    random.Random(2937 if phase=="measured" else 50819).shuffle(keys)
    return keys

def solve_path(p,seed,arm,mode,frequencies):
    budgets={}
    def issue(q,scope,idx):
        start,cpu=clock(),cpu_clock()
        if mode=="fixed":cap=.065
        elif idx%2:cap=.130-budgets[idx-1]
        else:
            hard=sum(len(m.queue) for m in q.machines)>=7 and sum(not m.down for m in q.machines)>=2
            long_first=hard if mode=="adaptive" else fixed_hash("budget",seed,idx)//(2**63)==1
            cap=.095 if long_first else .035
        budgets[idx]=cap;CFG["solver_limit_s"]=cap
        raw=previous_issue(q,"fixed_pair",idx)
        rec=decision(q,raw,arm,seed,idx,frequencies)
        rec["internal_cap"]=cap;rec["compute_cpu_s"]=cpu_clock()-cpu
        rec["compute_wall_s"]=clock()-start
        return rec
    try:
        calls=steps(p,HORIZON,"affected",1.,issue=issue,validator=return_plan)
    finally:CFG["solver_limit_s"]=.065
    assert len(calls)==14 and len(budgets)==14 and abs(sum(budgets.values())-.91)<1e-8
    return calls

def compact_calls(calls):
    return [dict(recorded(c),internal_cap=c["internal_cap"],offered=c.get("offered"),
                 selection=c.get("live_selection"),result=c.get("decision")) for c in calls]

def measured_episode(sc,arm,mode,freq):
    p=Plant(sc)
    calls=solve_path(p,sc.seed,arm,mode,freq)
    s,jobs=metrics(p,calls)
    audit(dict(events=p.events,summary=s,jobs=jobs,calls=calls,timing="measured"),sc,HORIZON)
    event_hash=digest(p.events);n_events=len(p.events)
    finish(p,s)
    return dict(summary=s,calendar_sha256=event_hash,clear_sha256=digest(sorted(p.finished.items())),
                events=n_events,calls=compact_calls(calls))

def run(phase):
    nominee=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    freq=json.loads((ROOT/"design/frequency.json").read_text())["act"]
    if phase=="budget":
        primary=json.loads((ROOT/"results/primary.json").read_text())
        routing=nominee if primary["upper"]<0 else "static"
    else:routing=None
    names_to_hash=["base.py","measured.py","engine/frozen_model.json","design/nomination.json","design/frequency.json","design/protocol.json"]
    if phase=="budget":names_to_hash+=["results/primary.json"]
    freeze=dict(nominee=nominee,routing=routing,python=sys.version,platform=platform.platform(),numpy=numpy.__version__,
                scipy=scipy.__version__,source={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names_to_hash})
    target=ROOT/f"design/{phase}_lock.json"
    if target.exists():assert json.loads(target.read_text())==freeze
    else:save_json(target,freeze)
    warm();keys=schedule(phase);start=time.monotonic()
    for n,(load,seed) in enumerate(keys,1):
        path=ROOT/f"results/{phase}/{load}_{seed}.json.gz"
        if not path.exists():
            sc=make(load,seed)
            labels=["static","score","capacity","random"] if phase=="measured" else ["fixed","adaptive","random_budget"]
            random.Random(fixed_hash("arm_order",phase,seed)).shuffle(labels)
            rows={}
            for label in labels:
                arm=label if phase=="measured" else routing
                mode="fixed" if phase=="measured" else label
                rows[label]=measured_episode(sc,arm,mode,freq)
            write_gz(path,dict(load=load,seed=seed,scene=digest(sc.export()),order=labels,arms=rows))
        if n==1 or n%16==0 or n==len(keys):
            print(phase,n,"/",len(keys),"elapsed",round(time.monotonic()-start,1),flush=True)
if __name__=="__main__":run(sys.argv[1])

