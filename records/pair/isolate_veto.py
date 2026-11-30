"""Remove only the forecast veto from its recorded full-episode histories.

The original end-to-end experiment includes policy-specific latency. This
post-hoc diagnostic instead fixes the entire return-time sequence to the
recorded forecast policy. Matching states reuse its solver output, while
different states must be re-solved with the same original 65-ms solver limit.
"""
from collections import Counter
import gzip
import json
import sys
from policies import HORIZON, EPS, Plant, generate, issue, best_pair, switched, score
from run import OUT, D, clearance
from analyze import read_blocks, REPLAY_FIELDS, csv_write
from experiment import steps, read_scenario, outcome, np
from audit import audit


def synchronized(sc,observed):
    plant=Plant(sc)
    counters=Counter()
    def action(now,scope,i):
        c=observed["calls"][i]
        v=now.view()
        if (v.queues,v.up,v.release_lag,sorted(v.disturbed)) == (
                c["snapshot"],c["snapshot_up"],c["snapshot_lag"],c["disturbed"]):
            rec={k:c[k] for k in REPLAY_FIELDS}
            if "pair" in c and not c["pair_submitted"]:
                pair=best_pair(v)
                assert c["pair"]==[pair.first,pair.second]
                plan=switched(v.queues,pair)
                rec.update(proposal=plan,proposal_score=score(v,plan),movable=sorted(c["pair"]),
                           incumbent_available=True)
                counters["restored_at_matching_state"]+=1
        else:
            rec=issue(now,"fixed_pair",i)
            counters["fresh_call"]+=1
        rec["compute_wall_s"]=c["compute_wall_s"]
        return rec
    calls=steps(plant,HORIZON,"affected",1.,issue=action)
    summary,jobs=outcome(plant,calls,HORIZON)
    trace=dict(calls=calls,jobs=jobs,events=plant.events.copy(),summary=summary,timing="measured")
    audit(trace,sc,HORIZON)
    assert [r["return_at"] for r in calls]==[r["return_at"] for r in observed["calls"]]
    if not observed["summary"]["forecast_vetoes"]:
        assert not counters and plant.events==observed["events"] and jobs==observed["jobs"]
    tail=clearance(plant)
    return (observed["summary"]["operation_loss"]-summary["operation_loss"],
            observed["summary"]["clear_loss"]-tail["clear_loss"],counters,trace)


def report():
    rows=[]
    with gzip.open(OUT/"synchronized_changes.jsonl.gz","wt",compresslevel=5) as f:
        for block in read_blocks():
            sc=read_scenario(block["scenario"])
            observed=next(t for t in block["arms"] if t["arm"]=="fixed_forecast")
            nv=observed["summary"]["forecast_vetoes"]
            for rep in range(3):
                if rep==0 or nv:
                    dif,tail,c,trace=synchronized(sc,observed)
                if nv:
                    f.write(json.dumps(dict(load=sc.load,seed=sc.seed,rep=rep,**trace),separators=(",",":"))+"\n")
                rows.append(dict(load=sc.load,seed=sc.seed,rep=rep,observed_vetoes=nv,
                                 restored=c["restored_at_matching_state"],fresh_calls=c["fresh_call"],
                                 delta42=dif,delta_clear=tail))
    csv_write(OUT/"synchronized_episodes.csv",rows)
    summary={}
    for metric in ("delta42","delta_clear"):
        rng=np.random.default_rng(736150)
        estimates=[];boots=[];repmeans=[]
        for load in D["loads"]:
            vals=np.array([[r[metric] for r in rows if r["load"]==load and r["rep"]==i] for i in range(3)])
            by_seed=vals.mean(axis=0)
            estimates.append(by_seed.mean())
            boots.append(by_seed[rng.integers(0,len(by_seed),(20000,len(by_seed)))].mean(axis=1))
            repmeans.append(vals.mean(axis=1))
        summary[metric]=dict(mean=float(np.mean(estimates)),ci95=np.percentile(np.mean(boots,axis=0),[2.5,97.5]).tolist(),
                             by_repeat=np.mean(repmeans,axis=0).tolist())
    summary["episodes_with_veto"]=sum(r["observed_vetoes"]>0 for r in rows if r["rep"]==0)
    summary["episodes_without_veto"]=sum(r["observed_vetoes"]==0 for r in rows if r["rep"]==0)
    summary["off_path_calls_by_repeat"]=[sum(r["fresh_calls"] for r in rows if r["rep"]==i) for i in range(3)]
    (OUT/"synchronized_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


def replay_changed():
    counts=0
    with gzip.open(OUT/"synchronized_changes.jsonl.gz","rt") as f:
        for line in f:
            r=json.loads(line)
            p=Plant(generate(r["load"],r["seed"]))
            log=steps(p,HORIZON,"affected",1.,replay=r["calls"])
            saved,jobs=outcome(p,log,HORIZON)
            assert p.events==r["events"] and jobs==r["jobs"]
            assert saved["operation_loss"]==r["summary"]["operation_loss"]
            counts+=1
    print("Replayed synchronized changed-scenario traces",counts)


if __name__=="__main__":
    if sys.argv[1:]==["--replay"]:
        replay_changed()
    else:
        assert len(sys.argv)==1
        report()
