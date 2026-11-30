"""Measured counterfactual windows and fresh full-episode measurements for G7."""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import platform
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from experiment import (CFG, Job, Plant, View, dump_line, generate, highs_core, np,
                        optimize, outcome, scipy, steps)
from optimizer import make_call
from plant import scope_jobs

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "adaptive_protocol.json").read_text())
BASE = SPEC["reference_scope"]


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def features(view):
    """This is the entire input channel of the online policy."""
    waiting = sum(map(len, view.queues))
    slack = []
    for m, queue in enumerate(view.queues):
        end = view.time + view.release_lag[m]
        for j in queue:
            job = view.jobs[j]
            end += job.times[m]
            slack.append(job.due - end)
    fraction = len(scope_jobs(view, BASE)) / waiting if waiting else 0.
    return [waiting, sum(view.up), fraction, min(slack, default=0.)]


def predict(tree, values):
    while "action" not in tree:
        side = "left" if values[tree["feature"]] <= tree["threshold"] else "right"
        tree = tree[side]
    return tree["action"]


def policy_selector(tree):
    def choose(view):
        values = features(view)
        return predict(tree, values), values
    return choose


def cumulative(plant, at):
    """Weighted tardiness and flow accumulated through at, without a WIP charge."""
    tard, flow = 0., 0.
    for j, job in plant.jobs.items():
        if job.release <= at:
            stop = min(at, plant.finished.get(j, at))
            tard += job.weight * max(0., stop - job.due)
            flow += stop - job.release
    return tard + CFG["flow_cost"] * flow


def fork_fingerprint(p):
    machines = [asdict(m) for m in p.machines]
    for m in machines:
        if not m["down"]:
            m["repair_at"] = None
    return digest([p.now, p.next_job, sorted(p.jobs), machines, sorted(p.held),
                   sorted(p.disturbed), p.started, p.finished, p.work, p.events,
                   p.repair_attempts, p.repair_moves, p.checks])


def record_trace(plant, calls, cutoff):
    summary, jobs = outcome(plant, calls, cutoff)
    return dict(calls=calls, events=plant.events, jobs=jobs, summary=summary)


def choose_checkpoints(seed, load):
    rng = random.Random(seed * 193 + SPEC["loads"].index(load))
    return {rng.choice(stratum): len(stratum) for stratum in SPEC["call_id_strata"]}


def window_label(plant, first, start, end):
    check_time = first.get("apply_at")
    split_at = min(end, first["return_at"]) if check_time is None else check_time
    at_start = cumulative(plant, start)
    at_return = cumulative(plant, split_at)
    at_end = cumulative(plant, end)
    remaining = set(plant.jobs) - set(plant.finished)
    wip_weight = sum(plant.jobs[j].weight for j in remaining)
    penalty = CFG["unfinished_penalty_per_weight"] * wip_weight
    return dict(call_time=start, window_end=end, return_at=first["return_at"],
                checked_at=check_time, changed_at=check_time if first["decision"] == "applied" else None,
                status=first["status"], decision=first["decision"],
                pre_return_cost=at_return-at_start, post_return_cost=at_end-at_return,
                terminal_wip=len(remaining), terminal_wip_weight=wip_weight,
                terminal_penalty=penalty, window_loss=at_end-at_start+penalty,
                first_solve_wall_s=first["compute_wall_s"],
                first_solve_cpu_s=first["compute_cpu_s"])


def development_episode(scenario, parents, branches):
    selected = choose_checkpoints(scenario.seed, scenario.load)
    checkpoints = {}

    def capture(p, scope, idx):
        if idx in selected:
            checkpoints[idx] = copy.deepcopy(p)
        return make_call(p, scope)

    plant = Plant(scenario)
    horizon = CFG["horizon_s"]
    calls = steps(plant, horizon, BASE, 1., issue=capture)
    key = dict(load=scenario.load, seed=scenario.seed)
    parent = record_trace(plant, calls, horizon)
    missing = sorted(set(selected) - checkpoints.keys())
    assert all(calls[i]["status"] == "busy" for i in missing)
    dump_line(parents, dict(**key, timing="measured", sampled=sorted(selected),
                            busy_sampled=missing, **parent))
    rows = []
    for idx, checkpoint in sorted(checkpoints.items()):
        start = checkpoint.now
        end = min(start + SPEC["label_horizon_s"], horizon)
        state_hash = fork_fingerprint(checkpoint)
        x = features(checkpoint.view())
        actions = SPEC["actions"][:]
        random.Random(137 * scenario.seed + 43 * idx + SPEC["loads"].index(scenario.load)).shuffle(actions)
        for first_action in actions:
            branch = copy.deepcopy(checkpoint)
            assert fork_fingerprint(branch) == state_hash

            def issue(p, scope, call_id):
                action = first_action if call_id == idx else scope
                rec = make_call(p, action)
                rec["chosen_scope"] = action
                return rec

            suffix = steps(branch, end, BASE, 1., issue=issue, start_call=idx)
            combined = calls[:idx] + suffix
            trace = record_trace(branch, combined, end)
            label = window_label(branch, suffix[0], start, end)
            row = dict(**key, call_id=idx, scope=first_action, stratum_size=selected[idx],
                       state_hash=state_hash, **dict(zip(SPEC["features"], x)), **label)
            rows.append(row)
            dump_line(branches, dict(**key, call_id=idx, scope=first_action, calls=suffix,
                                     state_hash=state_hash, jobs_hash=digest(trace["jobs"]),
                                     events_hash=digest(trace["events"]), summary=trace["summary"]))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_lines(path):
    with gzip.open(path, "rt") as f:
        yield from (json.loads(line) for line in f)


def schedule(split):
    low, high = SPEC[split + "_seed_bounds"]
    pairs = [(load, seed) for seed in range(low, high + 1) for load in SPEC["loads"]]
    random.Random(low + 273).shuffle(pairs)
    return pairs


def measure_development(out):
    rows = []
    with gzip.open(out/"dev_scenarios.jsonl.gz", "wt") as tapes, \
            gzip.open(out/"dev_parents.jsonl.gz", "wt") as parents, \
            gzip.open(out/"dev_forks.jsonl.gz", "wt") as forks:
        for number, (load, seed) in enumerate(schedule("development"), start=1):
            sc = generate(load, seed)
            dump_line(tapes, sc.export())
            rows.extend(development_episode(sc, parents, forks))
            if number % 8 == 0:
                print(f"Development {number} episodes, {len(rows)} measured branches", flush=True)
    write_csv(out/"window_labels.csv", rows)


def measure_evaluation(out, tree):
    selector = policy_selector(tree)
    reference_names = ["fixed_affected", "adaptive"]
    low = SPEC["evaluation_seed_bounds"][0]
    rows = []
    with gzip.open(out/"eval_scenarios.jsonl.gz", "wt") as tapes, \
            gzip.open(out/"eval_traces.jsonl.gz", "wt") as traces:
        for number, (load, seed) in enumerate(schedule("evaluation"), start=1):
            sc = generate(load, seed)
            dump_line(tapes, sc.export())
            arms = reference_names[:]
            if (seed - low) % SPEC["repeat_every"] == 0:
                arms.append("fixed_repeat")
            random.Random(943 * seed + SPEC["loads"].index(load)).shuffle(arms)
            for order, arm in enumerate(arms):
                plant = Plant(sc)

                def issue(p, scope, idx):
                    if arm == "adaptive":
                        return make_call(p, scope, selector=selector)
                    r = make_call(p, scope)
                    r["chosen_scope"] = scope
                    return r

                calls = steps(plant, CFG["horizon_s"], BASE, 1., issue=issue)
                trace = record_trace(plant, calls, CFG["horizon_s"])
                key = dict(load=load, seed=seed, arm=arm, run_order=order, timing="measured")
                dump_line(traces, dict(**key, **trace))
                chosen = Counter(r["chosen_scope"] for r in calls if r["status"] != "busy")
                rows.append(dict(**key, **trace["summary"],
                                 **{"n_"+s: chosen[s] for s in SPEC["actions"]},
                                 routing_wall_s=sum(r.get("routing_wall_s", 0.) for r in calls)))
            if number % 16 == 0:
                print(f"Evaluation {number} paired scenarios, {len(rows)} complete episodes", flush=True)
    write_csv(out/"evaluation_episodes.csv", rows)


def warm():
    job = Job(0, 0., 1., 1, (1., 0., 0.))
    optimize(View(0., {0: job}, [[0], [], []], [True]*3, [0.]*3, set()), set())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["development", "evaluation"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    warm()
    if args.phase == "development":
        out.mkdir(parents=True, exist_ok=False)
        meta = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                    scipy=scipy.__version__, highs=".".join(str(getattr(highs_core, "HIGHS_VERSION_"+part))
                        for part in ["MAJOR", "MINOR", "PATCH"]), threads=CFG["solver_threads"],
                    protocol_sha256=hashlib.sha256((ROOT/"adaptive_protocol.json").read_bytes()).hexdigest())
        (out/"environment.json").write_text(json.dumps(meta, indent=2)+"\n")
        measure_development(out)
    else:
        assert not (out/"eval_traces.jsonl.gz").exists(), "Use a fresh output directory for new measurements"
        model = json.loads((out/"frozen_tree.json").read_text())
        assert model["protocol_sha256"] == hashlib.sha256((ROOT/"adaptive_protocol.json").read_bytes()).hexdigest()
        assert model["training_sha256"] == hashlib.sha256((out/"window_labels.csv").read_bytes()).hexdigest()
        measure_evaluation(out, model["tree"])
