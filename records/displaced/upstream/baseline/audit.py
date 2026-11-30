"""Independent event ledger, followed by a deterministic replay using recorded decisions and times."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from experiment import CFG, N, read_scenario, run


def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-9,abs_tol=2e-7),(a,b)


def locations(queues):
    return {j:(m,k) for m,q in enumerate(queues) for k,j in enumerate(q)}


def audit(trace, sc, horizon=None):
    jobs={j.id:j for j in sc.jobs}
    arrived,done,held=set(),{},set()
    up=[True]*N
    active=[None]*N
    queues=[[] for _ in range(N)]
    started={}
    work=Counter()
    used=[0.]*N
    cycle=[0]*N
    due_repair=[None]*N
    horizon=CFG["horizon_s"] if horizon is None else horizon
    clock=0.
    def advance(to):
        nonlocal clock
        assert to >= clock-1e-8
        for m,j in enumerate(active):
            if up[m] and j is not None:
                used[m]+=to-clock
                work[j]+=to-clock
        clock=to
    for e in trace["events"]:
        advance(e["time"])
        k=e["kind"]
        m=e.get("machine")
        j=e.get("job")
        if k=="arrival":
            assert j not in arrived
            close(jobs[j].release,clock)
            arrived.add(j)
        elif k=="place":
            assert j in arrived and j not in started
            held.discard(j)
            dest=e["dest"]
            if dest is None:
                assert all(not is_up or not jobs[j].times[m] for m,is_up in enumerate(up))
                held.add(j)
            else:
                assert up[dest] and jobs[j].times[dest]>0
                queues[dest].append(j)
        elif k=="start":
            assert up[m] and active[m] is None and j not in started and queues[m].pop(0)==j
            assert j in arrived and jobs[j].times[m]>0
            started[j]=(clock,m)
            active[m]=j
        elif k=="finish":
            assert up[m] and active[m]==j and j not in done
            close(work[j],jobs[j].times[m])
            done[j]=clock
            active[m]=None
        elif k=="fail":
            assert up[m] and active[m]==j and e["cycle"]==cycle[m]
            close(used[m],sc.life[m][cycle[m]])
            assert e["invalid_queue"]==queues[m]
            queues[m]=[]
            up[m]=False
            due_repair[m]=clock+sc.repair[m][cycle[m]]
        elif k=="repair":
            assert not up[m] and active[m]==e["resumed"]
            close(clock,due_repair[m])
            up[m]=True
            cycle[m]+=1
            used[m]=0.
            due_repair[m]=None
        elif k=="decision":
            r=trace["calls"][e["call"]]
            assert r["before"]==queues and r["live_up"]==up and r["decision"]==e["outcome"]
            close(r["apply_at"],clock)
            old,new=locations(queues),locations(r["after"])
            assert len(new)==sum(map(len,r["after"])) and old.keys()==new.keys()
            if r["decision"]=="applied":
                assert r["merged_score"]<r["current_score"] and r["before"]!=r["after"]
                src=locations(r["snapshot"])
                for jj,(mm,kk) in new.items():
                    assert jj not in started and jj in arrived and jobs[jj].times[mm] and up[mm]
                    if jj not in r["movable"] or jj not in src or old[jj][0]!=src[jj][0]:
                        assert (mm,kk)==old[jj]
                queues=[q[:] for q in r["after"]]
            else:
                assert r["after"]==r["before"]
        else:
            raise AssertionError(k)
    advance(horizon)
    assert arrived=={j for j,x in jobs.items() if x.release<=horizon}
    remaining=set(held)|set(locations(queues))|{j for j in active if j is not None}
    assert remaining==arrived-done.keys() and remaining.isdisjoint(done)
    row=trace["summary"]
    assert (len(arrived),len(done),len(remaining))==(row["arrivals"],row["completed"],row["wip"])
    assert len(trace["jobs"])==len(arrived)
    for x in trace["jobs"]:
        j=x["job"]
        assert x["completed_at"]==done.get(j) and (x["status"]=="done")== (j in done)
        assert x["started_at"]==started.get(j,(None,None))[0]
        close(work[j],x["work_s"])
    recovery=[e for e in trace["events"] if e["kind"]=="place" and e["source"] is not None]
    assert len(recovery)==row["mandatory_attempts"]
    assert sum(e["source"]!="hold" or e["dest"] is not None for e in recovery)==row["mandatory_transfers"]
    tard=sum(jobs[j].weight*max(0.,done.get(j,horizon)-jobs[j].due) for j in arrived)
    flow=sum(done.get(j,horizon)-jobs[j].release for j in arrived)
    terminal=CFG["unfinished_penalty_per_weight"]*sum(jobs[j].weight for j in remaining)
    close(tard,row["weighted_tardiness_s"])
    close(flow,row["observed_flow_s"])
    close(terminal,row["terminal_loss"])
    close(tard+CFG["flow_cost"]*flow+terminal,row["operation_loss"])
    factor=CFG["simulation_seconds_per_wall_second"] if trace["timing"]=="measured" else 0.
    expected=CFG["first_call_s"]
    free=-1.
    for r in trace["calls"]:
        close(r["called_at"],expected)
        expected+=CFG["call_interval_s"]
        if r["status"]=="busy":
            assert free>r["called_at"]
            continue
        assert free<=r["called_at"]+1e-8 and r["compute_wall_s"]>=0.
        close(r["return_at"],r["called_at"]+factor*r["compute_wall_s"])
        free=r["return_at"]
        if free<=horizon:
            close(free,r["apply_at"])
        else:
            assert r["decision"]=="pending_at_horizon" and r["apply_at"] is None
    assert expected>=horizon


def verify(directory):
    path=Path(directory)
    with gzip.open(path/"scenarios.jsonl.gz","rt") as f:
        scenarios={(s.load,s.seed):s for line in f if (s:=read_scenario(json.loads(line)))}
    with (path/"episodes.csv").open() as f:
        csvrows={(r["split"],r["load"],int(r["seed"]),r["scope"],r["timing"]):r for r in csv.DictReader(f)}
    keys=set()
    stats=Counter()
    with gzip.open(path/"traces.jsonl.gz","rt") as f:
        for line in f:
            t=json.loads(line)
            key=tuple(t[k] for k in ["split","load","seed","scope","timing"])
            assert key not in keys
            keys.add(key)
            sc=scenarios[t["load"],t["seed"]]
            audit(t,sc)
            for name,val in t["summary"].items():
                close(float(csvrows[key][name]),val)
            replay=run(sc,t["scope"],t["timing"],replay=t["calls"])
            assert replay["jobs"]==t["jobs"] and replay["events"]==t["events"]
            for metric, value in replay["summary"].items():
                if metric!="validation_s":
                    close(value, t["summary"][metric])
            for a,b in zip(replay["calls"],t["calls"],strict=True):
                for field in ("decision","before","after","invalid","locked_removed","window_events","apply_at"):
                    assert a.get(field)==b.get(field),(key,field)
            stats["episodes"]+=1
            stats["audited_events"]+=len(t["events"])
            stats["audited_calls"]+=len(t["calls"])
            stats["audited_job_rows"]+=len(t["jobs"])
            stats["exact_recorded_replays"]+=1
    assert keys==csvrows.keys()
    quick=json.loads((path/"environment.json").read_text())["quick"]
    if not quick:
        expected={(split,load,seed,scope,timing) for split in ["development","evaluation"]
                  for load in CFG["arrival_rate_per_s"]
                  for seed in range(CFG[split+"_seed_range_inclusive"][0], CFG[split+"_seed_range_inclusive"][1]+1)
                  for scope in CFG["scopes"] for timing in (["measured"] if split=="development" else ["measured","instant"])}
        assert keys==expected
    stats["distinct_scenarios"]=len(scenarios)
    d=dict(stats, runtime_constraint_violations=0, ledger_mismatches=0)
    (path/"audit.json").write_text(json.dumps(d,indent=2))
    print(json.dumps(d))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory")
    verify(p.parse_args().directory)
