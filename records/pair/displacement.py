"""Check how often the one-pair move has a lower-priority alternative on fixed-policy states."""
import json
from policies import CFG, HORIZON, EPS, Plant, best_pair, completion_cost, scope_jobs
from experiment import steps, read_scenario
from analyze import REPLAY_FIELDS, read_blocks, csv_write
from run import OUT


def options(v):
    allowed=scope_jobs(v,"affected")
    result=[]
    for m,q in enumerate(v.queues):
        t=v.time+v.release_lag[m]
        for j,k in zip(q,q[1:]):
            a,b=v.jobs[j],v.jobs[k]
            tj=t+a.times[m];tk=t+b.times[m];tail=tj+b.times[m]
            if j in allowed and k in allowed and (a.weight==4 or b.weight==4):
                delta={};high=0.;raw=0.
                for job,old,new in [(a,tj,tail),(b,tail,tk)]:
                    raw_tard=job.weight*(max(0.,old-job.due)-max(0.,new-job.due))
                    high+=raw_tard if job.weight==4 else 0.
                    raw+=raw_tard+CFG["flow_cost"]*(old-new)
                    delta[job.id]=completion_cost(job,old,HORIZON)-completion_cost(job,new,HORIZON)
                net=sum(delta.values())
                if min(raw,high,net)>EPS:
                    low=sum(delta[job.id] for job in (a,b) if job.weight!=4)
                    result.append((j,k,net,low))
            t=tj
    return result


def report():
    rows=[]
    for block in read_blocks():
        sc=read_scenario(block["scenario"]);p=Plant(sc)
        saved=next(t for t in block["arms"] if t["arm"]=="fixed")
        def get(now,_scope,i):
            c=saved["calls"][i];r={k:c[k] for k in REPLAY_FIELDS}
            if c["proposal_score"] is not None and c["old_score"]-c["proposal_score"]>EPS:return r
            v=now.view();pair=best_pair(v)
            if pair is None:return r
            opts=options(v)
            chosen=next(x for x in opts if x[:2]==(pair.first,pair.second))
            assert abs(chosen[2]-pair.finite_gain)<1e-7
            low=chosen[3]
            rows.append(dict(load=sc.load,seed=sc.seed,call=i,options=len(opts),selected_lower_gain=low,
                             any_lower_neutral=any(x[3]>=-EPS for x in opts),
                             less_lower_loss_available=any(x[3]>low+EPS for x in opts),
                             another_up_machine_for_displaced=any(v.up[m] and m!=pair.machine and
                                 v.jobs[pair.first].weight!=4 and v.jobs[pair.first].times[m]>0 for m in range(len(v.up)))))
            return r
        steps(p,HORIZON,"affected",1.,issue=get)
        assert p.events==saved["events"]
    csv_write(OUT/"displacement.csv",rows)
    counts=dict(n=len(rows),single=sum(r["options"]==1 for r in rows),
                predicted_lower_harm=sum(r["selected_lower_gain"] < -EPS for r in rows),
                any_lower_neutral=sum(r["any_lower_neutral"] for r in rows),
                less_lower_loss_available=sum(r["less_lower_loss_available"] for r in rows),
                another_up_machine_for_displaced=sum(r["another_up_machine_for_displaced"] for r in rows))
    (OUT/"displacement_summary.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(counts)


if __name__=="__main__":
    report()
