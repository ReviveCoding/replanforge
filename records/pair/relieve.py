"""Exploratory feasibility of helping the lower-weight job displaced by an adjacent swap."""
from copy import deepcopy
import json
from policies import (CFG, EPS, HORIZON, Plant, scope_jobs, best_pair, switched,
                      completion_cost, check_proposal, coast, score)
from plant import positions
from run import OUT
from analyze import read_blocks, REPLAY_FIELDS, csv_write
from experiment import steps, read_scenario, np


def projected(v,plan):
    cost={1:0.,2:0.,4:0.}
    raw_priority=0.
    for m,q in enumerate(plan):
        t=v.time+v.release_lag[m]
        for j in q:
            job=v.jobs[j];t+=job.times[m]
            cost[job.weight]+=completion_cost(job,t,HORIZON)
            if job.weight==4:raw_priority+=4*max(0.,t-job.due)
    return sum(cost.values()),cost[1]+cost[2],cost[4],raw_priority


def alternatives(v,pair,base,allowed):
    m,s=pair.machine,pair.slot+1
    j=pair.first
    if v.jobs[j].weight==4:return
    for d,q in enumerate(base):
        if d==m or not v.up[d] or v.jobs[j].times[d]<=0:continue
        for dest in range(len(q)+1):
            proposal=[x.copy() for x in base]
            assert proposal[m].pop(s)==j
            proposal[d].insert(dest,j)
            if check_proposal(v,proposal,allowed):
                yield "insert",d,dest,proposal
        for dest,other in enumerate(q):
            if other not in allowed or v.jobs[other].times[m]<=0:continue
            proposal=[x.copy() for x in base]
            proposal[m][s],proposal[d][dest]=other,j
            if check_proposal(v,proposal,allowed):
                yield "exchange",d,dest,proposal


def realized(p,rec,i,plan,touched):
    branch=deepcopy(p)
    def first(now,scope,idx):
        assert idx==i
        r={k:rec[k] for k in REPLAY_FIELDS}
        r.update(movable=sorted(touched),incumbent_available=True,proposal=plan,proposal_score=score(now.view(),plan))
        return r
    log=steps(branch,min(p.now+3.,HORIZON),"affected",1.,issue=first,start_call=i)
    assert len(log)==1 and log[0]["apply_at"] is not None
    coast(branch,HORIZON)
    cost={1:0.,2:0.,4:0.}
    for j,job in branch.jobs.items():
        end=branch.finished.get(j,HORIZON)
        cost[job.weight]+=job.weight*max(0.,end-job.due)+CFG["flow_cost"]*(end-job.release)
        if j not in branch.finished: cost[job.weight]+=CFG["unfinished_penalty_per_weight"]*job.weight
    return np.array([sum(cost.values()),cost[1]+cost[2],cost[4]]),log[0]["decision"]


def explore():
    rows=[]
    for block in read_blocks():
        sc=read_scenario(block["scenario"]);p=Plant(sc)
        tr=next(t for t in block["arms"] if t["arm"]=="fixed")
        def inspect(now,scope,i):
            rec=tr["calls"][i];r={k:rec[k] for k in REPLAY_FIELDS}
            if rec["proposal_score"] is not None and rec["old_score"]-rec["proposal_score"]>EPS:return r
            v=now.view();pair=best_pair(v)
            if pair is None:return r
            simple=switched(v.queues,pair);ref=projected(v,simple);allowed=scope_jobs(v,"affected")
            best=None;best_key=None;n=0;k=0
            for typ,d,pos,plan in alternatives(v,pair,simple,allowed):
                n+=1
                total,low,high,raw_high=projected(v,plan)
                if (low>=ref[1]-EPS or high>ref[2]+EPS or total>=ref[0]-EPS or
                    raw_high>ref[3]+EPS or score(v,plan)>=rec["old_score"]-EPS):
                    continue
                k+=1
                key=(total,low,typ,d,pos)
                if best_key is None or key<best_key:
                    best_key=key;best=plan
            row=dict(load=sc.load,seed=sc.seed,call=i,legal=n,dominant=k,move="",applied="",
                     comparison="",delta_total="",delta_lower="",delta_high="")
            if best is not None:
                orig,alt=positions(v.queues),positions(best)
                touched={j for j in orig if orig[j]!=alt[j]}
                assert touched<=allowed and check_proposal(v,best,touched)
                reference,prior_status=realized(now,rec,i,simple,{pair.first,pair.second})
                changed,status=realized(now,rec,i,best,touched)
                delta=changed-reference
                row.update(move=best_key[2],applied=status,comparison=prior_status,delta_total=delta[0],
                           delta_lower=delta[1],delta_high=delta[2])
            rows.append(row)
            return r
        steps(p,HORIZON,"affected",1.,issue=inspect)
        assert p.events==tr["events"]
    csv_write(OUT/"relief_candidates.csv",rows)
    selected=[r for r in rows if r["dominant"]]
    clusters=sorted({(r["load"],r["seed"]) for r in selected})
    indices=np.random.default_rng(614531).integers(len(clusters),size=(20000,len(clusters))) if clusters else None
    summary=dict(states=len(rows),with_legal=sum(r["legal"]>0 for r in rows),selected=len(selected),
                 selected_scenarios=len(clusters))
    for key in ("delta_total","delta_lower","delta_high"):
        d=np.array([r[key] for r in selected])
        summary[key]=dict(mean=float(d.mean()) if len(d) else None,improved=int(sum(d< -EPS)),
                          tied=int(sum(abs(d)<=EPS)),worse=int(sum(d>EPS)))
        if clusters:
            groups=[np.array([r[key] for r in selected if (r["load"],r["seed"])==cl]) for cl in clusters]
            numer=np.array([v.sum() for v in groups])[indices].sum(axis=1)
            denom=np.array([len(v) for v in groups])[indices].sum(axis=1)
            summary[key]["conditional_ci95"]=np.percentile(numer/denom,[2.5,97.5]).tolist()
    (OUT/"relief_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    explore()
