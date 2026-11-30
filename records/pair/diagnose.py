"""Matched one-decision attribution on the control's recorded trajectory.

This is separate from the full-episode policy comparisons. Competing decisions
receive the same recorded return time and the same future mandatory recovery.
"""
import csv
from collections import Counter
from copy import deepcopy
import json

from policies import HORIZON, EPS, SELECT, Plant, best_pair, switched, breakdown_gains, completion_cost, coast, loss, score
from run import OUT
from analyze import read_blocks, REPLAY_FIELDS, csv_write
from experiment import steps, np, read_scenario, outcome


def projected(v,plan):
    total=0.
    priority=0.
    for m,q in enumerate(plan):
        end=v.time+v.release_lag[m]
        for j in q:
            job=v.jobs[j]
            end+=job.times[m]
            total+=completion_cost(job,end,HORIZON)
            if job.weight==4:
                priority+=job.weight*max(0.,end-job.due)
    return total,priority


def deviation(p,call,rec,plan=None,pair=None):
    branch=deepcopy(p)
    until=min(p.now+3.,HORIZON)
    def first(now,scope,i):
        assert i==call and now.now==p.now
        r={k:rec[k] for k in REPLAY_FIELDS}
        if plan is not None:
            r.update(proposal=plan,movable=sorted((pair.first,pair.second)),incumbent_available=True,
                     proposal_score=score(now.view(),plan))
        return r
    log=steps(branch,until,"affected",1.,issue=first,start_call=call)
    assert len(log)==1 and log[0]["apply_at"] is not None
    coast(branch,HORIZON)
    return loss(branch,HORIZON,True), log[0]["decision"]


def diagnose():
    rows=[]
    for block in read_blocks():
        sc=read_scenario(block["scenario"])
        tr=next(t for t in block["arms"] if t["arm"]=="fixed")
        p=Plant(sc)
        def saved(now,_scope,i):
            c=tr["calls"][i]
            rec={k:c[k] for k in REPLAY_FIELDS}
            v=now.view()
            assert c["snapshot"]==v.queues and sorted(v.disturbed)==c["disturbed"]
            candidate=best_pair(v)
            if candidate is None:return rec
            plan=switched(v.queues,candidate)
            raw=c["old_score"]-c["proposal_score"] if c["proposal_score"] is not None else 0.
            forecast=None
            if raw<=EPS:
                kind="fallback"
                forecast=breakdown_gains(now,v,candidate,plan,i)
            else:
                identity,wh=projected(v,v.queues)
                incumbent,wi=projected(v,c["proposal"])
                if not (candidate.finite_gain>identity-incumbent+EPS and candidate.raw_gain>=raw-EPS
                        and candidate.priority_gain>=wh-wi-EPS):
                    return rec
                kind="better_than_improving_incumbent"
            base,base_status=deviation(now,i,rec)
            alt,status=deviation(now,i,rec,plan,candidate)
            rows.append(dict(load=sc.load,seed=sc.seed,call=i,kind=kind,tree_leaf=SELECT(v)[0],
                             slot=candidate.slot,predicted_finite_gain=candidate.finite_gain,
                             predicted_forecast_gain=np.mean(forecast) if forecast is not None else "",
                             predicted_veto=sum(forecast)<-EPS if forecast is not None else "",
                             actual_gain=base-alt,baseline_return=base_status,swap_return=status))
            return rec
        log=steps(p,HORIZON,"affected",1.,issue=saved)
        assert tr["events"]==p.events and tr["jobs"]==outcome(p,log,HORIZON)[1]
    csv_write(OUT/"matched_calls.csv",rows)
    stats={}
    fallback=[r for r in rows if r["kind"]=="fallback"]
    for label,subset in [("fallback",fallback),("veto",[r for r in fallback if r["predicted_veto"]]),
                         ("keep",[r for r in fallback if not r["predicted_veto"]]),
                         ("alternative_to_incumbent",[r for r in rows if r["kind"]!="fallback"])]:
        v=np.array([r["actual_gain"] for r in subset])
        stats[label]=dict(n=len(v),improved=int(sum(v>EPS)),tied=int(sum(abs(v)<=EPS)),worse=int(sum(v< -EPS)),
                          mean_gain=float(v.mean()) if len(v) else None,
                          tree_leaf=dict(Counter(r["tree_leaf"] for r in subset)),
                          scenario_count=len({(r["load"],r["seed"]) for r in subset}))
    (OUT/"matched_summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats)


if __name__=="__main__":
    diagnose()
