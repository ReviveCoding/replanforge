"""Measure all complete policies on shuffled paired copies of fresh tapes."""
import gzip
import hashlib
import json
import platform
import random
import sys
from pathlib import Path
from time import perf_counter

from policies import ROOT, CFG, HORIZON, EPS, Plant, generate, issue, loss
from experiment import steps, outcome, np, scipy, highs_core
from window_experiment import warm

D = json.loads((ROOT / "design.json").read_text())
OUT = ROOT / "results"


def clearance(plant):
    while len(plant.finished) < len(plant.jobs):
        event = plant.next_event()
        assert event < float("inf")
        plant.advance(event)
        plant.physical()
    total = loss(plant,plant.now,False)
    high = sum(j.weight*max(0.,plant.finished[k]-j.due)+CFG["flow_cost"]*(plant.finished[k]-j.release)
               for k,j in plant.jobs.items() if j.weight==4)
    return dict(clear_loss=total, clear_priority4=high, last_completion=max(plant.finished.values()))


def episode(sc, arm):
    plant = Plant(sc)
    calls = steps(plant,HORIZON,"affected",1.,issue=lambda p,_scope,i:issue(p,arm,i))
    summary,jobs = outcome(plant,calls,HORIZON)
    assert abs(loss(plant,HORIZON,True)-summary["operation_loss"]) < 1e-7
    events = plant.events.copy()
    returned = [c for c in calls if "compute_wall_s" in c]
    high = [j for j in jobs if j["weight"]==4]
    summary.update(
        priority4_loss=sum(4*j["observed_tardiness"]+CFG["flow_cost"]*j["observed_flow"]
                           +4*CFG["unfinished_penalty_per_weight"]*(j["completed_at"] is None) for j in high),
        priority4_open=sum(j["completed_at"] is None for j in high),
        priority4_weighted_tard=sum(4*j["observed_tardiness"] for j in high),
        milp_executions=sum(arm!="pair_only" and c["status"]!="empty" for c in returned),
        fallback_open=sum(bool(c.get("pair_gate_open")) for c in returned),
        candidates=sum("pair" in c for c in returned),
        submitted_swaps=sum(bool(c.get("pair_submitted")) for c in returned),
        applied_swaps=sum(c.get("pair_submitted",False) and c["decision"]=="applied" for c in returned),
        forecast_vetoes=sum("pair" in c and not c["pair_submitted"] for c in returned),
        physical_check_count=plant.checks,
        end_to_end_s=summary["compute_wall_s"] + summary["validation_s"])
    summary.update(clearance(plant))
    return dict(arm=arm,summary=summary,calls=calls,jobs=jobs,events=events)


def fingerprint():
    paths = [ROOT/"design.json",ROOT/"policies.py",ROOT/"run.py"]
    paths += sorted(p for p in (ROOT/"baseline").rglob("*") if p.suffix in (".py",".json",".txt"))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run():
    blocks = OUT/"blocks"
    blocks.mkdir(parents=True,exist_ok=True)
    metadata = dict(source=fingerprint(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                    highs=".".join(str(getattr(highs_core,"HIGHS_VERSION_"+i)) for i in ("MAJOR","MINOR","PATCH")),
                    platform=platform.platform())
    file = OUT/"environment.json"
    if file.exists():
        assert json.loads(file.read_text()) == metadata, "Source or environment changed on resume"
    else:
        file.write_text(json.dumps(metadata,indent=2)+"\n")
    low, high = D["seeds"]
    assert all(max(a,low)>min(b,high) for a,b in D["previous_ranges"])
    order = [(load,s) for load in D["loads"] for s in range(low,high+1)]
    random.Random(876045).shuffle(order)
    warm()
    t=perf_counter()
    for ordinal,(load,seed) in enumerate(order,1):
        result=blocks/f"{load}_{seed}.json.gz"
        if not result.exists():
            sc=generate(load,seed)
            arms=D["arms"].copy()
            if (seed-low)%D["repeat_every"]==0:
                arms.append("fixed_repeat")
            random.Random(917*seed+D["loads"].index(load)).shuffle(arms)
            data=dict(scenario=sc.export(),arms=[episode(sc,a) for a in arms])
            tmp=result.with_suffix(".partial")
            with gzip.open(tmp,"wt",compresslevel=3) as f:
                json.dump(data,f,separators=(",",":"),allow_nan=False)
            tmp.replace(result)
        if ordinal%16==0:
            print(f"Paired scenarios {ordinal}/{len(order)}, wall {perf_counter()-t:.0f} s",flush=True)


if __name__=="__main__":
    run()
