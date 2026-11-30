"""Compare individual decisions at one physical state and one recorded return time."""
from collections import defaultdict
from copy import deepcopy
import json
from relief_policy import CFG, EPS, HORIZON, KINDS, Plant, augment, return_plan
from policies import coast
from event_driver import steps
from experiment import np, read_scenario
from verify_results import blocks, recorded, write_csv
from run_relief import OUT

ARMS=("insert","exchange","combined","combined_snapshot")


def one_decision(state,c,i):
    p=deepcopy(state)
    stop=min(p.now+max(c["compute_wall_s"],EPS*2),HORIZON)
    out=steps(p,stop,"affected",1.,issue=lambda *args:dict(c),
              start_call=i,validator=return_plan)
    assert all(r["status"]=="busy" for r in out[1:])
    coast(p,HORIZON)
    return p,out[0]


def costs(p):
    values={}
    for j,job in p.jobs.items():
        end=p.finished.get(j,HORIZON)
        values[j]=job.weight*max(0.,end-job.due)+CFG["flow_cost"]*(end-job.release)
        if j not in p.finished:values[j]+=CFG["unfinished_penalty_per_weight"]*job.weight
    return values


def evaluate():
    rows=[]
    for b in blocks():
        sc=read_scenario(b["scenario"]);p=Plant(sc)
        actual=next(a for a in b["arms"] if a["arm"]=="simple")
        def inspect(now,scope,i):
            ref=recorded(actual["calls"][i])
            if not ref.get("pair_submitted"):return ref
            v=now.view();base_cost=None
            cache={}
            low,high=ref["pair"]
            for arm in ARMS:
                c=augment(v,dict(ref),arm)
                row=dict(load=sc.load,seed=sc.seed,call=i,arm=arm,weight=v.jobs[low].weight,displaced=low,
                         promoted=high,legal=c.get("legal_routes",0),qualify=c.get("qualifying_routes",0),
                         kind=c.get("route_kind",""),destination=c.get("route_dest",""),live="",total=0.,
                         lower=0.,high=0.,displaced_loss=0.,promoted_loss=0.,other_lower=0.,other_high=0.,
                         projected_total=0.,projected_lower=0.,projected_high=0.)
                if "route_kind" in c:
                    pred=np.subtract(c["route_projected"],c["simple_projected"])
                    row.update(projected_total=pred[0],projected_lower=pred[1],projected_high=pred[2])
                    if base_cost is None:
                        baseline,_=one_decision(now,ref,i)
                        base_cost=costs(baseline)
                    key=(c["route_kind"],c["route_dest"],c["route_slot"],c["guarded"])
                    if key not in cache:
                        alternative,applied=one_decision(now,c,i)
                        candidate=costs(alternative)
                        assert candidate.keys()==base_cost.keys()
                        dif={j:candidate[j]-base_cost[j] for j in candidate}
                        lower=sum(dif[j] for j in dif if alternative.jobs[j].weight<4)
                        upper=sum(dif[j] for j in dif if alternative.jobs[j].weight==4)
                        cache[key]=dict(live=applied.get("live_selection",applied["decision"]),
                                        total=lower+upper,lower=lower,high=upper,
                                        displaced_loss=dif[low],promoted_loss=dif[high],
                                        other_lower=lower-dif[low],other_high=upper-dif[high])
                    row.update(cache[key])
                rows.append(row)
            return ref
        steps(p,HORIZON,"affected",1.,issue=inspect,validator=return_plan)
        assert p.events==actual["events"]
    write_csv(OUT/"matched_calls.csv",rows)
    return rows


def describe(rows):
    summary=[]
    metrics=("total","lower","high","displaced_loss","other_lower","promoted_loss","other_high")
    for arm in ARMS:
        for name,selected in [("all_pair_opportunities",False),("selected_route",True)]:
            rs=[r for r in rows if r["arm"]==arm and (not selected or r["kind"])]
            if not rs:continue
            by=defaultdict(list)
            for r in rs:by[r["load"],r["seed"]].append(r)
            keys=sorted(by)
            sizes=np.array([len(by[k]) for k in keys],dtype=float)
            rng=np.random.default_rng(802953)
            weights=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=20000)
            sums=np.array([[sum(x[m] for x in by[k]) for m in metrics] for k in keys])
            samples=(weights@sums)/(weights@sizes)[:,None]
            for j,m in enumerate(metrics):
                v=np.array([r[m] for r in rs]);lo,hi=np.percentile(samples[:,j],[2.5,97.5])
                summary.append(dict(arm=arm,set=name,metric=m,calls=len(rs),clusters=len(keys),
                                    mean=v.mean(),lo95=lo,hi95=hi,improved=int(sum(v< -EPS)),
                                    tied=int(sum(abs(v)<=EPS)),worse=int(sum(v>EPS))))
    write_csv(OUT/"matched_effects.csv",summary)


if __name__=="__main__":
    result=evaluate()
    describe(result)
    print("Matched opportunity by variant rows",len(result))
