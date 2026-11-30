"""Verify recorded event histories, then compare complete paired scenarios."""
from collections import Counter
import csv
import gzip
import json
import random

from policies import ROOT, CFG, EPS, HORIZON, SELECT, Plant, best_pair, switched, score, scope_jobs, check_proposal
from run import D, OUT, clearance, fingerprint
from experiment import steps, outcome, np, read_scenario, generate
from audit import audit, close
from window_experiment import digest

REPLAY_FIELDS = ("snapshot","snapshot_up","snapshot_lag","disturbed","movable","proposal","status",
                 "incumbent_available","old_score","proposal_score","compute_cpu_s","compute_wall_s",
                 "model_s","solver_s","decode_s","binary","variables","rows","node_count","mip_gap")
METRICS = ["operation_loss","clear_loss","weighted_tardiness_s","terminal_loss","priority4_loss",
           "priority4_open","priority4_weighted_tard","clear_priority4","wip","completed","last_completion",
           "compute_wall_s","compute_cpu_s","validation_s","end_to_end_s","milp_executions",
           "applied","applied_swaps","candidates","forecast_vetoes","discretionary_reroutes"]


def csv_write(file, rows):
    with file.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_blocks():
    for file in sorted((OUT/"blocks").glob("*.json.gz")):
        with gzip.open(file,"rt") as f:
            yield json.load(f)


def verify_arm(sc, tr, counters):
    arm=tr["arm"]
    p=Plant(sc)
    calls=tr["calls"]
    audit(dict(**tr,timing="measured"),sc,HORIZON)
    def saved(now,_,i):
        c=calls[i]
        v=now.view()
        assert (c["snapshot"],c["snapshot_up"],c["snapshot_lag"],c["disturbed"]) == (
            v.queues,v.up,v.release_lag,sorted(v.disturbed))
        assert c["chosen_scope"] == (SELECT(v)[0] if arm in ("adaptive","adaptive_pair")
                                      else "pair_only" if arm=="pair_only" else "affected")
        close(c["old_score"],score(v,v.queues))
        mobile=set(c["movable"])
        if c.get("pair_gate_open"):
            pair=best_pair(v)
            assert (pair is not None)==("pair" in c)
            if pair is not None:
                assert c["pair"]==[pair.first,pair.second]
                close(pair.finite_gain,c["finite_gain"])
                close(pair.raw_gain,c["raw_gain"])
                assert set(c["pair"])<=scope_jobs(v,"affected")
                if arm=="fixed_forecast":
                    assert len(c["forecast_gains"])==D["forecast_draws"]
                    assert (sum(c["forecast_gains"])>=-EPS)==c["pair_submitted"]
        if c.get("pair_submitted"):
            assert mobile==set(c["pair"])
            assert c["proposal"]==switched(v.queues,best_pair(v))
            if arm=="adaptive_pair":
                assert c["chosen_scope"]=="minimal"
        elif arm!="pair_only":
            assert mobile==scope_jobs(v,c["chosen_scope"])
        if c["proposal"] is not None:
            assert check_proposal(v,c["proposal"],mobile)
            close(c["proposal_score"],score(v,c["proposal"]))
        return {key:c[key] for key in REPLAY_FIELDS}

    replay=steps(p,HORIZON,"affected",1.,issue=saved)
    summary,jobs=outcome(p,replay,HORIZON)
    assert p.events==tr["events"] and jobs==tr["jobs"]
    for a,b in zip(replay,calls,strict=True):
        for key in ("return_at","apply_at","decision","before","after","invalid","locked_removed","window_events"):
            assert a.get(key)==b.get(key)
    for field,x in summary.items():
        if field!="validation_s":
            close(x,tr["summary"][field])
    cleared=clearance(p)
    assert set(p.finished)==set(p.jobs)
    by_priority=Counter()
    for j,job in p.jobs.items():
        end=p.finished[j]
        close(p.work[j],job.times[p.started[j][1]])
        by_priority[job.weight]+=job.weight*max(0.,end-job.due)+CFG["flow_cost"]*(end-job.release)
    close(sum(by_priority.values()),tr["summary"]["clear_loss"])
    close(by_priority[4],tr["summary"]["clear_priority4"])
    for k,value in cleared.items():
        close(value,tr["summary"][k])
    counters.update(episodes=1,calls=len(calls),events=len(tr["events"]),jobs=len(jobs))


def estimate(episodes,a,b,group):
    loads=D["loads"] if group=="both" else [group]
    rng=np.random.default_rng(D["bootstrap_seed"])
    arrays=[]
    for load in loads:
        seeds=sorted(s for l,s,arm in episodes if l==load and arm==a and (l,s,b) in episodes)
        A=np.array([[episodes[load,s,a][k] for k in METRICS] for s in seeds])
        B=np.array([[episodes[load,s,b][k] for k in METRICS] for s in seeds])
        indices=rng.integers(0,len(seeds),(D["bootstrap_draws"],len(seeds)))
        arrays.append((A,B,indices))
    rows=[]
    for j,k in enumerate(METRICS):
        deltas=[A[:,j]-B[:,j] for A,B,_ in arrays]
        dif=np.concatenate(deltas)
        boot=np.mean([v[idx].mean(axis=1) for v,(_,_,idx) in zip(deltas,arrays)],axis=0)
        lo99,lo,hi,hi99=np.percentile(boot,[.5,2.5,97.5,99.5])
        Amean=np.mean([A[:,j].mean() for A,_,_ in arrays]);Bmean=np.mean([B[:,j].mean() for _,B,_ in arrays])
        rows.append(dict(arm=a,reference=b,load=group,metric=k,n=len(dif),mean=Amean,ref_mean=Bmean,
                         delta=np.mean([v.mean() for v in deltas]),lo95=lo,hi95=hi,lo99=lo99,hi99=hi99,
                         lower_n=sum(dif< -EPS),ties_n=sum(abs(dif)<=EPS),higher_n=sum(dif>EPS),
                         mean_abs=np.abs(dif).mean(),relative_pct=100*(Amean/Bmean-1) if Bmean else ""))
    return rows


def influence(episodes,a,b,group):
    loads=D["loads"] if group=="both" else [group]
    values=[]
    for l in loads:
        keys=sorted(s for ll,s,arm in episodes if ll==l and arm==a and (l,s,b) in episodes)
        values.append(np.array([episodes[l,s,a]["operation_loss"]-episodes[l,s,b]["operation_loss"] for s in keys]))
    mean=float(np.mean([v.mean() for v in values]))
    loo=np.concatenate([mean+(v.mean()-v)/(len(loads)*(len(v)-1)) for v in values])
    all_values=np.concatenate(values)
    trimmed=[]
    for v in values:
        k=int(len(v)*.1)
        trimmed.append(np.sort(v)[k:len(v)-k].mean())
    return dict(arm=a,reference=b,load=group,paired_median=np.median(all_values),
                symmetric_trim10=np.mean(trimmed),min_leave_one_tape_out=loo.min(),
                max_leave_one_tape_out=loo.max(),worst_harm=all_values.max(),largest_gain=-all_values.min())


def analyze():
    assert json.loads((OUT/"environment.json").read_text())["source"]==fingerprint()
    counters=Counter()
    episodes={}
    lines=[]
    strat=[]
    for block in read_blocks():
        sc=read_scenario(block["scenario"])
        assert digest(block["scenario"])==digest(generate(sc.load,sc.seed).export())
        expected=D["arms"].copy()
        if (sc.seed-D["seeds"][0])%D["repeat_every"]==0:expected.append("fixed_repeat")
        random.Random(917*sc.seed+D["loads"].index(sc.load)).shuffle(expected)
        assert [t["arm"] for t in block["arms"]]==expected
        for tr in block["arms"]:
            arm=tr["arm"]
            verify_arm(sc,tr,counters)
            key=(sc.load,sc.seed,arm)
            assert key not in episodes
            episodes[key]=tr["summary"]
            lines.append(dict(load=sc.load,seed=sc.seed,arm=arm,**tr["summary"]))
            for c in tr["calls"]:
                if "pair" in c:
                    strat.append(dict(load=sc.load,seed=sc.seed,arm=arm,call=c["id"],slot=c["slot"],
                                      milp_has_incumbent=c.get("milp_has_incumbent"),decision=c["decision"],
                                      finite_gain=c["finite_gain"],submitted=int(c["pair_submitted"]),
                                      raw_gain=c["raw_gain"],extra_wall_ms=1000*c["extra_wall_s"],
                                      forecast_mean=np.mean(c["forecast_gains"]) if c["forecast_gains"] else ""))
    wanted={(l,s,arm) for l in D["loads"] for s in range(D["seeds"][0],D["seeds"][1]+1) for arm in D["arms"]}
    assert {k for k in episodes if k[2]!="fixed_repeat"}==wanted
    counters["scenario_tapes"]=len({(l,s) for l,s,_ in episodes})
    counters["ledger_or_replay_mismatches"]=0
    csv_write(OUT/"episodes.csv",lines)
    csv_write(OUT/"pair_calls.csv",strat)
    comparisons=D["family"]+[["adaptive","fixed"],["adaptive_pair","adaptive"],["fixed_pair","adaptive_pair"],
                             ["pair_only","fixed_pair"],["fixed_repeat","fixed"]]
    rows=[]
    robust=[]
    for a,b in comparisons:
        for group in ["both"]+D["loads"]:
            rows.extend(estimate(episodes,a,b,group))
            robust.append(influence(episodes,a,b,group))
    csv_write(OUT/"paired.csv",rows)
    csv_write(OUT/"influence.csv",robust)
    (OUT/"verified.json").write_text(json.dumps(counters,indent=2)+"\n")
    print(dict(counters))


if __name__=="__main__":
    analyze()
