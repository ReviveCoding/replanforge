"""Summarize where the two proposed move families overlap and what happens to other jobs."""
from collections import Counter,defaultdict
import csv
import json
from run_relief import D, OUT
from experiment import np


def summarize():
    with (OUT/"matched_calls.csv").open() as f: matched=list(csv.DictReader(f))
    grouped=defaultdict(dict)
    for r in matched:grouped[(r["load"],r["seed"],r["call"])][r["arm"]]=r
    counts=Counter()
    feasible=Counter()
    both=Counter()
    regret=[]
    guard_cost=[]
    observed={}
    for variants in grouped.values():
        i=variants["insert"];e=variants["exchange"];u=variants["combined"];ung=variants["combined_snapshot"]
        valid_i=bool(i["kind"]);valid_e=bool(e["kind"])
        labels={(False,False):"neither",(True,False):"insert_only",(False,True):"exchange_only",(True,True):"both"}
        counts[labels[valid_i,valid_e]]+=1
        feasible[labels[int(i["legal"])>0,int(e["legal"])>0]]+=1
        assert bool(u["kind"])==(valid_i or valid_e)
        if valid_i and valid_e:
            selected=u["kind"]
            both[selected]+=1
            chosen=float(u["total"]);alternative=float((e if selected=="insert" else i)["total"])
            if abs(chosen-alternative)<1e-8:both["realized_tie"]+=1
            elif chosen<alternative:both["chosen_better"]+=1
            else:both["chosen_worse"]+=1
            regret.append(max(0.,chosen-alternative))
        if u["kind"]:
            guard_cost.append(float(u["total"])-float(ung["total"]))
    for arm in ("insert","exchange","combined"):
        rs=[r for r in matched if r["arm"]==arm and r["kind"]]
        if not rs:continue
        observed[arm]={}
        for metric in ("total","lower","high"):
            actual=np.array([float(r[metric]) for r in rs])
            pred=np.array([float(r["projected_"+metric]) for r in rs])
            observed[arm][metric]=dict(projected_mean=float(pred.mean()),actual_mean=float(actual.mean()),
                worsened=int(sum(actual>1e-8)),all=len(rs))
    with (OUT/"episodes.csv").open() as f: episodes=list(csv.DictReader(f))
    timing={}
    for arm in D["main_arms"]+D["reference_arms"]:
        er=[r for r in episodes if r["arm"]==arm]
        timing[arm]=dict(episodes=len(er),calls=sum(int(x["scheduled_calls"]) for x in er),
                         busy=sum(int(x["busy_skips"]) for x in er),
                         pending=sum(int(x["unfinished_calls"]) for x in er),
                         proposals=sum(int(x["relief_proposals"]) for x in er),
                         applied=sum(int(x["relief_applied"]) for x in er),
                         insert=sum(int(x["inserts_applied"]) for x in er),
                         exchange=sum(int(x["exchanges_applied"]) for x in er),
                         fallback=sum(int(x["live_fallback"]) for x in er),
                         fallback_applied=sum(int(x["fallback_simple_applied"]) for x in er))
    with (OUT/"call_candidates.csv").open() as f: candidates=list(csv.DictReader(f))
    for arm in D["main_arms"]:
        rs=[r for r in candidates if r["arm"]==arm and r["kind"]]
        if rs:
            timing[arm]["proposed_search_ms_median_p95"]=np.percentile([float(r["search_ms"]) for r in rs],[50,95]).tolist()
            timing[arm]["proposed_validation_ms_median_p95"]=np.percentile([float(r["validation_ms"]) for r in rs],[50,95]).tolist()
            timing[arm]["return_choices"]=dict(Counter(r["live"] for r in rs))
    result=dict(opportunities=len(grouped),physically_feasible=feasible,qualifying_family_coverage=counts,overlap=both,
                selected_projection_vs_realization=observed,
                conditional_oracle_gap=np.mean(regret).item() if regret else None,
                live_minus_snapshot_mean=float(np.mean(guard_cost)) if guard_cost else None,
                arm_counts=timing)
    (OUT/"mechanisms.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Matched candidates",dict(counts),"overlap",dict(both))


if __name__=="__main__":
    summarize()
