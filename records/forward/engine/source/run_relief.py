"""Fresh, paired, wall-time-charged full episodes for G7."""
import gzip
import hashlib
import json
import platform
import random
import sys
from time import perf_counter

from relief_policy import ROOT, CFG, EPS, HORIZON, Plant, generate, issue, return_plan, surviving_route
from event_driver import steps
from experiment import outcome, np, scipy, highs_core
from window_experiment import warm

D = json.loads((ROOT / "design.json").read_text())
OUT = ROOT / "results"


def clearance(plant):
    while len(plant.finished) < len(plant.jobs):
        future = plant.next_event()
        assert future < float("inf")
        plant.advance(future)
        plant.physical()
    pieces = {1: 0., 2: 0., 4: 0.}
    for j, job in plant.jobs.items():
        end = plant.finished[j]
        pieces[job.weight] += job.weight * max(0., end-job.due) + CFG["flow_cost"] * (end-job.release)
    return dict(clear_loss=sum(pieces.values()), clear_lower=pieces[1]+pieces[2], clear_high=pieces[4],
                last_completion=max(plant.finished.values()))


def priority_metrics(jobs):
    out = {}
    for w in (1, 2, 4):
        group = [j for j in jobs if j["weight"] == w]
        tard = sum(j["observed_tardiness"] for j in group)
        flow = sum(j["observed_flow"] for j in group)
        unfinished = sum(j["completed_at"] is None for j in group)
        out.update({f"loss_w{w}": w*tard + CFG["flow_cost"]*flow + w*CFG["unfinished_penalty_per_weight"]*unfinished,
                    f"tard_s_w{w}": tard, f"jobs_w{w}": len(group), f"open_w{w}": unfinished})
    out["lower_loss"] = out["loss_w1"] + out["loss_w2"]
    out["lower_weighted_tard"] = out["tard_s_w1"] + 2*out["tard_s_w2"]
    out["high_weighted_tard"] = 4*out["tard_s_w4"]
    return out


def decision_counts(calls):
    timed = [c for c in calls if "compute_wall_s" in c]
    proposed = [c for c in timed if "route_kind" in c]
    applied = [c for c in proposed if c["decision"]=="applied"
               and (c.get("live_selection")=="compound" if c.get("guarded") else surviving_route(c,c["before"],c["after"]))]
    return dict(simple_opportunities=sum(bool(c.get("pair_submitted")) for c in timed),
                relief_proposals=len(proposed), relief_applied=len(applied),
                inserts_applied=sum(c["route_kind"]=="insert" for c in applied),
                exchanges_applied=sum(c["route_kind"]=="exchange" for c in applied),
                live_fallback=sum(c.get("guarded",False) and c.get("live_selection")!="compound" for c in proposed),
                fallback_simple_applied=sum(c.get("guarded",False) and c.get("live_selection")!="compound"
                                            and c["decision"]=="applied" for c in proposed),
                search_s=sum(c.get("route_search_s",0.) for c in timed))


def episode(sc, arm):
    plant = Plant(sc)
    calls = steps(plant, HORIZON, "affected", 1., issue=lambda p,_,i:issue(p,arm,i), validator=return_plan)
    summary, jobs = outcome(plant, calls, HORIZON)
    summary.update(priority_metrics(jobs))
    assert abs(summary["operation_loss"]-summary["lower_loss"]-summary["loss_w4"])<1e-7
    summary.update(decision_counts(calls))
    summary["end_to_end_s"] = summary["compute_wall_s"] + summary["validation_s"]
    events = plant.events.copy()
    summary.update(clearance(plant))
    return dict(arm=arm, summary=summary, calls=calls, jobs=jobs, events=events)


def arm_order(load, seed):
    arms=D["main_arms"].copy()
    if (seed-D["seeds"][0])%D["reference_subset_every"]==0:
        arms.extend(D["reference_arms"])
    random.Random(3571*seed + D["loads"].index(load) + 19533).shuffle(arms)
    return arms


def fingerprints():
    files = [ROOT/name for name in ["design.json","relief_policy.py","event_driver.py","run_relief.py"]]
    files.extend(sorted(x for x in (ROOT/"upstream").rglob("*") if x.suffix in (".py",".json",".txt")))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run():
    blocks=OUT/"blocks"
    blocks.mkdir(parents=True,exist_ok=True)
    metadata = dict(source=fingerprints(), python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    highs=".".join(str(getattr(highs_core,"HIGHS_VERSION_"+v)) for v in ["MAJOR","MINOR","PATCH"]),
                    platform=platform.platform())
    meta=OUT/"environment.json"
    if meta.exists():
        assert json.loads(meta.read_text())==metadata, "Changed source or runtime on resume"
    else:
        meta.write_text(json.dumps(metadata,indent=2)+"\n")
    low,high=D["seeds"]
    assert all(max(a,low)>min(b,high) for a,b in D["prior_ranges"])
    scenarios=[(l,s) for l in D["loads"] for s in range(low,high+1)]
    random.Random(652148).shuffle(scenarios)
    warm()
    start=perf_counter()
    for i,(l,s) in enumerate(scenarios,1):
        file=blocks/f"{l}_{s}.json.gz"
        if not file.exists():
            sc=generate(l,s)
            block=dict(scenario=sc.export(),arms=[episode(sc,a) for a in arm_order(l,s)])
            tmp=file.with_suffix(".partial")
            with gzip.open(tmp,"wt",compresslevel=3) as f:
                json.dump(block,f,separators=(",",":"),allow_nan=False)
            tmp.replace(file)
        if i%32==0 or i==len(scenarios):
            print(f"Completed paired tapes {i}/{len(scenarios)}, {perf_counter()-start:.0f} s",flush=True)


if __name__=="__main__":
    run()
