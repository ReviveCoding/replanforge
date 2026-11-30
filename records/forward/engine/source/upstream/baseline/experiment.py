"""Execute one optimizer at a time. Record real delay, apply in simulated event time."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import random
import sys
from collections import Counter
from pathlib import Path

# Local worker settings, set before importing NumPy/SciPy. No host or peer process changes.
for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[name] = "1"

import numpy as np
import scipy
from scipy.optimize._highspy import _core as highs_core
from optimizer import make_call, optimize, validate
from plant import CFG, EPS, INF, N, Plant, Scenario, Job, View, generate


def steps(plant, horizon, scope, scale, replay=None, *, issue=None, start_call=None):
    # A fork is taken after all physical events at a scheduled, unoccupied call.
    resume = start_call is not None
    first_id = start_call if resume else 0
    next_call = plant.now if resume else CFG["first_call_s"]
    pending = None
    log = []
    while True:
        at = min(plant.next_event(), pending["return_at"] if pending else INF, next_call, horizon)
        if resume:
            assert at == plant.now
            resume = False
        else:
            plant.advance(at)
            plant.physical()
        if pending and pending["return_at"] <= at + EPS:
            rec = pending
            pending = None
            observed = plant.events[rec["event_start"]:]
            rec["window_events"] = dict(Counter(e["kind"] for e in observed))
            rec["apply_at"] = at
            rec.update(validate(plant, rec))
            plant.log("decision", call=rec["id"], outcome=rec["decision"],
                      changed_machines=[m for m in range(N) if rec["before"][m] != rec["after"][m]])
            plant.dispatch()
            plant.check()
        if next_call <= at + EPS and next_call < horizon:
            call_id = first_id + len(log)
            if pending is None:
                if replay is None:
                    rec = make_call(plant, scope) if issue is None else issue(plant, scope, call_id)
                else:
                    ref = replay[call_id]
                    snap = plant.view()
                    assert snap.queues == ref["snapshot"] and snap.up == ref["snapshot_up"]
                    assert sorted(snap.disturbed) == ref["disturbed"]
                    fields = ("snapshot", "snapshot_up", "snapshot_lag", "disturbed", "movable", "proposal",
                              "status", "incumbent_available", "old_score", "proposal_score", "compute_cpu_s",
                              "compute_wall_s", "model_s", "solver_s", "decode_s", "binary", "variables",
                              "rows", "node_count", "mip_gap")
                    rec = {k: ref[k] for k in fields}
                rec.update(id=call_id, called_at=at, event_start=len(plant.events),
                           return_at=at + rec["compute_wall_s"] * scale)
                pending = rec
                plant.disturbed.clear()
            else:
                rec = dict(id=call_id, called_at=at, status="busy", decision="busy_skip",
                           active_id=pending["id"])
            log.append(rec)
            next_call += CFG["call_interval_s"]
        if at >= horizon - EPS:
            if pending:
                pending.update(decision="pending_at_horizon", apply_at=None, window_events=
                               dict(Counter(e["kind"] for e in plant.events[pending["event_start"]:])))
            break
    return log


def outcome(plant, calls, horizon):
    jobs = []
    for j, job in plant.jobs.items():
        finished = j in plant.finished
        end = plant.finished.get(j, horizon)
        first, machine = plant.started.get(j, (None, None))
        late = max(0., end - job.due)
        jobs.append(dict(job=j, release=job.release, due=job.due, weight=job.weight,
                         started_at=first, machine=machine, completed_at=plant.finished.get(j),
                         status="done" if finished else "interrupted" if machine is not None and
                         plant.machines[machine].down else "running" if machine is not None else
                         "hold" if j in plant.held else "waiting", work_s=plant.work.get(j, 0.),
                         observed_tardiness=late, observed_flow=end-job.release))
    arrivals = len(jobs)
    complete = len(plant.finished)
    wt = sum(j["weight"] * j["observed_tardiness"] for j in jobs)
    flow = sum(j["observed_flow"] for j in jobs)
    terminal = CFG["unfinished_penalty_per_weight"] * sum(j["weight"] for j in jobs if j["status"] != "done")
    t = [r for r in calls if "compute_wall_s" in r]
    executed = [r for r in t if r["status"] != "empty"]
    tally = Counter(r["decision"] for r in calls)
    rows = dict(arrivals=arrivals, completed=complete, wip=arrivals-complete, throughput_per_s=complete/horizon,
                tardiness_s=sum(j["observed_tardiness"] for j in jobs), weighted_tardiness_s=wt,
                late_jobs_at_close=sum(j["observed_tardiness"] > EPS for j in jobs),
                observed_flow_s=flow, terminal_loss=terminal, operation_loss=wt+CFG["flow_cost"]*flow+terminal,
                scheduled_calls=len(calls), solver_calls=len(executed), no_work_calls=len(t)-len(executed),
                busy_skips=tally["busy_skip"], unfinished_calls=tally["pending_at_horizon"],
                limit_hits=sum(r["status"]=="limit" for r in executed),
                limit_with_incumbent=sum(r["status"]=="limit" and r["incumbent_available"] for r in executed),
                no_incumbent=sum(not r["incumbent_available"] for r in executed),
                applied=tally["applied"], stale_rejected=tally["stale_rejected"],
                live_no_gain=tally["no_live_gain"], unchanged=tally["unchanged"],
                compute_wall_s=sum(r["compute_wall_s"] for r in t), compute_cpu_s=sum(r["compute_cpu_s"] for r in t),
                solver_s=sum(r["solver_s"] for r in t), validation_s=sum(r.get("validation_s",0.) for r in t),
                discretionary_reroutes=sum(r.get("moved_jobs",0) for r in t),
                discretionary_inversions=sum(r.get("order_inversions",0) for r in t),
                mandatory_attempts=plant.repair_attempts, mandatory_transfers=plant.repair_moves,
                failures=sum(e["kind"]=="fail" for e in plant.events),
                invalidated_queue_reservations=sum(len(e["invalid_queue"]) for e in plant.events if e["kind"]=="fail"),
                checks=plant.checks)
    return rows, jobs


def run(scenario, scope, mode="measured", replay=None):
    plant = Plant(scenario)
    scale = CFG["simulation_seconds_per_wall_second"] if mode == "measured" else 0.
    horizon = CFG["horizon_s"]
    calls = steps(plant, horizon, scope, scale, replay)
    summary, jobs = outcome(plant, calls, horizon)
    return dict(summary=summary, jobs=jobs, calls=calls, events=plant.events)


def dump_line(f, x):
    f.write(json.dumps(x, separators=(",",":"), allow_nan=False) + "\n")


def read_scenario(d):
    return Scenario(d["load"], d["seed"], [Job(**j) for j in d["jobs"]], d["life"], d["repair"])


def experiment(output, quick=False):
    out = Path(output)
    out.mkdir(exist_ok=False, parents=True)
    # Warm imports and the solver on one disjoint, deterministic one-job instance.
    warm = Job(0, 0., 1., 1, (1., 0., 0.))
    optimize(View(0., {0:warm}, [[0],[],[]], [True]*3, [0.]*3, set()), set())
    loads = list(CFG["arrival_rate_per_s"])
    scopes = CFG["scopes"]
    scipy_ver = ".".join(str(getattr(highs_core, f"HIGHS_VERSION_{k}")) for k in ["MAJOR","MINOR","PATCH"])
    meta = dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, highs=scipy_ver,
                platform=platform.platform(), processor=platform.machine(), threads=1, quick=quick,
                protocol_sha256=hashlib.sha256(Path(__file__).with_name("protocol.json").read_bytes()).hexdigest())
    (out/"environment.json").write_text(json.dumps(meta, indent=2))
    with gzip.open(out/"scenarios.jsonl.gz","wt") as scen, gzip.open(out/"traces.jsonl.gz","wt") as traces, \
            (out/"episodes.csv").open("w",newline="") as result:
        writer = None
        number = 0
        for part in ["development","evaluation"]:
            a,b = CFG[part+"_seed_range_inclusive"]
            if quick:
                a, b = a + 9000, a + 9000
            scenarios = [(load, seed) for seed in range(a, a+1 if quick else b+1) for load in loads]
            # Identical tapes per arm. Shuffle arm / diagnostic order to avoid monotone wall-clock ordering.
            random.Random(381 + a).shuffle(scenarios)
            for load, seed in scenarios:
                sc = generate(load, seed)
                dump_line(scen, sc.export())
                arms = [(s, mode) for s in scopes for mode in
                        (["measured"] if part=="development" else ["measured","instant"])]
                random.Random(793*seed + loads.index(load)).shuffle(arms)
                for scope, mode in arms:
                    key = dict(split=part, load=load, seed=seed, scope=scope, timing=mode)
                    record = run(sc, scope, mode)
                    row = {**key, **record["summary"]}
                    if writer is None:
                        writer = csv.DictWriter(result, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    dump_line(traces, {**key, **record})
                    number += 1
                result.flush()
                traces.flush()
                if number % 18 == 0:
                    print(f"{number} runs completed",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    experiment(args.output,args.quick)
