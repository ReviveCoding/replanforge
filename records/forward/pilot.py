"""Branch common conditional futures from archival observed prefixes; evaluate one intervention then return to incumbent."""
import random
from copy import deepcopy
from statistics import mean
from base import *
from policies import from_observation, current_downtimes
from window_experiment import warm

def anchor(entry):
    load,seed,idx=entry["load"],entry["seed"],entry["call"]
    p=Plant(make(load,seed)); saved=entry["history"]
    class Found(Exception):pass
    def inspect(q,scope,k):
        item=saved[k];r=dict(item["base"])
        snapshot_ok(q,r)
        if k==idx:raise Found
        return dict(r,compute_wall_s=item["wall"],compute_cpu_s=item["cpu"])
    try:steps(p,HORIZON,"affected",1.,issue=inspect,validator=return_plan)
    except Found:pass
    assert abs(p.now-(1.5+idx*3))<EPS
    raw=dict(saved[idx]["base"]);opts=options(p,raw)
    assert names(opts)==entry["group"] and opts
    return p,raw,opts

def conditional(p,load,seed):
    a_rng=random.Random(fixed_hash(seed,"arrival"))
    types=random.Random(fixed_hash(seed,"mark"))
    rate,post=observed_rate(p)
    rising=a_rng.random()<post if post is not None else None
    jobs=[p.jobs[k] for k in sorted(p.jobs)]
    segments=[(min(19.,38.),.82 if rising else 1.45),(38.,1.45 if rising else .82)] if post is not None else [(38.,rate)]
    start=p.now
    for stop,hz in segments:
        if stop<=start:continue
        t=start
        while True:
            t+=a_rng.expovariate(hz)
            if t>stop:break
            mask=types.choice(((0,1),(0,2),(1,2),(0,1,2)));base=types.uniform(1.35,2.8)
            times=tuple(round(base*types.uniform(.8,1.32),5) if m in mask else 0. for m in range(3))
            weight=types.choices([1,2,4],weights=[5,3,2])[0]
            due=t+min(x for x in times if x)*types.uniform(1.25,3.1)+types.uniform(.2,2.)
            jobs.append(Job(len(jobs),t,due,weight,times))
        start=stop
    elapsed=current_downtimes(p);life=[];repair=[];returns=[]
    for m,a in enumerate(p.machines):
        wear=random.Random(fixed_hash(seed,"wear",m)); fix=random.Random(fixed_hash(seed,"repair",m))
        ls=[wear.uniform(4.,11.)]+[wear.uniform(8.,17.) for _ in range(39)]
        rs=[fix.uniform(1.5,4.8) for _ in range(40)]
        if a.down:
            ls[a.cycle]=a.age
            rs[a.cycle]=fix.uniform(max(1.5,elapsed[m]),4.8)
            returns.append(p.now+max(0.,rs[a.cycle]-elapsed[m]))
        else:
            low,hi=(4.,11.) if a.cycle==0 else (8.,17.)
            assert a.age<=hi+EPS
            ls[a.cycle]=wear.uniform(max(low,a.age),hi)
            returns.append(INF)
        life.append(ls);repair.append(rs)
    tape=Scenario(load,seed,jobs,life,repair)
    child=from_observation(p,tape,returns,[a.queue for a in p.machines])
    child.disturbed=p.disturbed.copy()
    child.events=p.events.copy()
    child.repair_attempts=p.repair_attempts;child.repair_moves=p.repair_moves
    child.check()
    return child

def future_result(p,idx,raw,opts,load,seed,draw):
    new=conditional(p,load,fixed_hash("replication",load,seed,idx,draw))
    cache={};rows={}
    for typ,r in [("hold",raw)]+[(o["kind"],o["rec"]) for o in opts]:
        q=deepcopy(new)
        def issue(state,scope,k):
            if k==idx:c=dict(r)
            else:
                key=key_of(state,k)
                if key not in cache:
                    proposal=previous_issue(state,"fixed_pair",k)
                    cache[key]=decision(state,proposal,"static",seed,k)
                c=dict(cache[key])
            c["compute_wall_s"]=.075
            return c
        calls=steps(q,HORIZON,"affected",1.,issue=issue,start_call=idx,validator=return_plan)
        s,_=metrics(q,calls); finish(q,s)
        rows[typ]={k:s[k] for k in ("operation_loss","clear_loss","loss_w1","loss_w2","loss_w4","clear_tard_w1","clear_high")}
        rows[typ]["applied"]=calls[0].get("live_selection")=="compound"
    soon=[j for j in new.scenario.jobs[p.next_job:] if j.release<=p.now+3 and j.weight==4]
    # Perfect binary preview of the next three seconds of external priority arrivals, for value-of-information only.
    return dict(draw=draw,urgent_next3=bool(soon),soon_count=len(soon),simulated_calls=len(cache),
                future_sha256=digest(new.scenario.export()),results=rows)

def process(entry):
    p,raw,opts=anchor(entry);seed=entry["seed"];idx=entry["call"];load=entry["load"]
    rules={"static":opts[0]["kind"]}
    for arm in ("score","capacity"):
        rules[arm]=decision(p,raw,arm,seed,idx).get("route_kind","hold")
    pres=capacity_pressure(p,raw["proposal"])
    meta={o["kind"]:dict(score=predictions(o,MODEL)[0],capacity_delta=capacity_pressure(p,o["rec"]["proposal"])-pres,
                         projected=o["x"]["projected_total"]) for o in opts}
    return dict(load=load,seed=seed,call=idx,group=names(opts),now=p.now,
                rules=rules,features=meta,draws=[future_result(p,idx,raw,opts,load,seed,d) for d in range(16)])

def select_nominee(data):
    scores={}
    for arm in ("static","score","capacity"):
        means=[]
        for l in LOADS:
            per=[mean(d["results"][e["rules"][arm]]["operation_loss"]-d["results"][e["rules"]["static"]]["operation_loss"]
                      for d in e["draws"][:8]) for e in data if e["load"]==l]
            means.append(mean(per))
        scores[arm]=mean(means)
    winner="capacity" if scores["capacity"]<min(0,scores["score"])-EPS else "score"
    return dict(nominated=winner,selection_delta=scores,pressure_weight=4.,used_draw_ids=list(range(8)),
                selected_states=len(data),lock_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
                for n in ("base.py","prepare.py","pilot.py","design/protocol.json","design/frequency.json")})

def run():
    warm();data=[]
    entries=read_gz(ROOT/"data/anchors.json.gz")
    entries.sort(key=lambda e:fixed_hash("order",e["seed"]))
    for i,e in enumerate(entries,1):
        f=ROOT/f'results/pilot/{e["load"]}_{e["seed"]}.json.gz'
        if not f.exists():write_gz(f,process(e))
        data.append(read_gz(f))
        print("pilot",i,"/48",e["load"],e["seed"],flush=True)
    save_json(ROOT/"design/nomination.json",select_nominee(data))
if __name__=="__main__":run()

