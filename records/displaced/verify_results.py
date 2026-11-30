"""Independent physical ledger and deterministic two-stage replay of every measured arm."""
import csv
import gzip
import json
from collections import Counter
from relief_policy import (CFG, EPS, HORIZON, KINDS, Plant, augment, best_pair, check_proposal,
                           generate, positions, return_plan, score, scope_jobs)
from policies import switched, breakdown_gains
from event_driver import steps
from experiment import outcome, read_scenario
from audit import audit, close
from window_experiment import digest
from run_relief import D, OUT, arm_order, clearance, decision_counts, fingerprints, priority_metrics

CORE_FIELDS=("snapshot","snapshot_up","snapshot_lag","disturbed","movable","proposal","status",
             "incumbent_available","old_score","proposal_score","compute_cpu_s","compute_wall_s",
             "model_s","solver_s","decode_s","binary","variables","rows","node_count","mip_gap")
EXTRA_FIELDS=("chosen_scope","pair_gate_open","pair_submitted","milp_has_incumbent","pair","pair_machine","slot",
              "raw_gain","finite_gain","priority_gain","forecast_gains","extra_wall_s","route_search_s",
              "legal_routes","qualifying_routes","simple_proposal","route_kind","route_dest","route_slot",
              "route_other","simple_projected","route_projected","guarded")


def recorded(c):
    return {k:c[k] for k in CORE_FIELDS+EXTRA_FIELDS if k in c}


def blocks():
    for path in sorted((OUT/"blocks").glob("*.json.gz")):
        with gzip.open(path,"rt") as f:
            yield json.load(f)


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_snapshot(p, arm, c, idx):
    view=p.view()
    assert (view.queues,view.up,view.release_lag,sorted(view.disturbed)) == (
        c["snapshot"],c["snapshot_up"],c["snapshot_lag"],c["disturbed"])
    close(score(view,view.queues),c["old_score"])
    mobile=set(c["movable"])
    allowed=scope_jobs(view,"affected")
    assert mobile<=allowed
    if c["proposal"] is not None:
        assert check_proposal(view,c["proposal"],mobile)
        close(score(view,c["proposal"]),c["proposal_score"])
    if c.get("pair_gate_open"):
        best=best_pair(view)
        assert (best is not None)==("pair" in c)
        if best:
            assert c["pair"]==[best.first,best.second] and c["pair_machine"]==best.machine and c["slot"]==best.slot
            close(best.finite_gain,c["finite_gain"])
            simple=switched(view.queues,best)
            if arm=="forecast":
                pred=breakdown_gains(p,view,best,simple,idx)
                assert pred==c["forecast_gains"] and c["pair_submitted"]==(sum(pred)>=-EPS)
            if arm in KINDS:
                rec=dict(proposal=simple,pair=c["pair"],slot=best.slot,pair_machine=best.machine,
                         movable=sorted(c["pair"]),old_score=c["old_score"],pair_submitted=True)
                augment(view,rec,arm)
                for key in ("proposal","movable","route_kind","route_dest","route_slot","route_other",
                            "qualifying_routes","legal_routes","simple_proposal","guarded"):
                    assert rec.get(key)==c.get(key)
            elif c.get("pair_submitted"):
                assert c["proposal"]==simple and mobile==set(c["pair"])
    elif not c.get("pair_submitted"):
        assert mobile==allowed


def check_arm(sc,tr):
    trace=dict(**tr,timing="measured")
    audit(trace,sc,HORIZON)
    arm=tr["arm"]
    p=Plant(sc)
    def stored(now,scope,idx):
        c=tr["calls"][idx]
        check_snapshot(now,arm,c,idx)
        return recorded(c)
    replay=steps(p,HORIZON,"affected",1.,issue=stored,validator=return_plan)
    summary,jobs=outcome(p,replay,HORIZON)
    assert p.events==tr["events"] and jobs==tr["jobs"]
    for a,b in zip(replay,tr["calls"],strict=True):
        for key in ("apply_at","return_at","decision","before","after","invalid","locked_removed","window_events",
                    "live_selection","compound_decision","simple_decision","compound_invalid","simple_invalid"):
            assert a.get(key)==b.get(key), (arm,key)
    summary.update(priority_metrics(jobs),**decision_counts(replay))
    for k,v in summary.items():
        if k!="validation_s":close(v,tr["summary"][k])
    close(sum(c.get("validation_s",0.) for c in tr["calls"]),tr["summary"]["validation_s"])
    close(sum(c.get("validation_s",0.)+c.get("compute_wall_s",0.) for c in tr["calls"]),tr["summary"]["end_to_end_s"])
    tail=clearance(p)
    assert set(p.jobs)==set(p.finished)
    portions=Counter()
    tard=Counter()
    late=Counter()
    for j,job in p.jobs.items():
        end=p.finished[j]
        close(p.work[j],job.times[p.started[j][1]])
        seconds=max(0.,end-job.due)
        tard[job.weight]+=seconds
        late[job.weight]+=seconds>EPS
        portions[job.weight]+=job.weight*seconds+CFG["flow_cost"]*(end-job.release)
    close(portions[1]+portions[2],tr["summary"]["clear_lower"])
    close(portions[4],tr["summary"]["clear_high"])
    for k,v in tail.items():close(v,tr["summary"][k])
    extra={f"finish_tard_s_w{w}":tard[w] for w in (1,2,4)}
    extra.update({f"finish_late_jobs_w{w}":late[w] for w in (1,2,4)})
    return extra


def verify():
    assert json.loads((OUT/"environment.json").read_text())["source"]==fingerprints()
    summary=Counter()
    episodes=[];calls=[];seen=set()
    for block in blocks():
        sc=read_scenario(block["scenario"])
        assert digest(sc.export())==digest(generate(sc.load,sc.seed).export())
        assert [a["arm"] for a in block["arms"]]==arm_order(sc.load,sc.seed)
        assert (sc.load,sc.seed) not in seen
        seen.add((sc.load,sc.seed))
        for tr in block["arms"]:
            extra=check_arm(sc,tr)
            summary.update(episodes=1,scheduled_calls=len(tr["calls"]),events=len(tr["events"]),job_records=len(tr["jobs"]))
            episodes.append(dict(load=sc.load,seed=sc.seed,arm=tr["arm"],**tr["summary"],**extra))
            for c in tr["calls"]:
                if c.get("pair_submitted") or "route_kind" in c:
                    calls.append(dict(load=sc.load,seed=sc.seed,arm=tr["arm"],call=c["id"],source=c["pair_machine"],
                                      pair_a=c["pair"][0],pair_b=c["pair"][1],legal=c.get("legal_routes",""),
                                      qualify=c.get("qualifying_routes",""),kind=c.get("route_kind",""),
                                      live=c.get("live_selection",""),decision=c["decision"],
                                      forecasted=bool(c.get("forecast_gains")),search_ms=1000*c.get("route_search_s",0.),
                                      compute_ms=1000*c["compute_wall_s"],validation_ms=1000*c["validation_s"]))
    wanted={(l,s) for l in D["loads"] for s in range(D["seeds"][0],D["seeds"][1]+1)}
    assert seen==wanted
    summary.update(scenarios=len(seen),mismatches=0)
    write_csv(OUT/"episodes.csv",episodes)
    write_csv(OUT/"call_candidates.csv",calls)
    (OUT/"verified.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(dict(summary),flush=True)


if __name__=="__main__":
    verify()
