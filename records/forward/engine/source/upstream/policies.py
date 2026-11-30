"""G7 full-episode policy comparisons. Only the outer simulator owns the realized future."""
import json
import random
import sys
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "baseline"))
from experiment import CFG, Plant, View, Job, generate
from plant import EPS, INF, Machine, Scenario, scope_jobs, score
from optimizer import check_proposal, clock, cpu_clock, make_call
from window_experiment import policy_selector

HORIZON = CFG["horizon_s"]
SELECT = policy_selector(json.loads((ROOT / "baseline/results/frozen_tree.json").read_text())["tree"])
ROLLOUTS = 4


@dataclass(frozen=True)
class Pair:
    machine: int
    slot: int
    first: int
    second: int
    start: float
    raw_gain: float
    priority_gain: float
    finite_gain: float


def completion_cost(job, finish, horizon):
    censored = min(horizon, finish)
    penalty = CFG["unfinished_penalty_per_weight"] * job.weight if finish > horizon + EPS else 0.
    return job.weight * max(0., censored - job.due) + CFG["flow_cost"] * (censored - job.release) + penalty


def best_pair(view):
    allowed = scope_jobs(view, "affected")
    best = None
    best_key = None
    for m, queue in enumerate(view.queues):
        start = view.time + view.release_lag[m]
        for slot, (j, k) in enumerate(zip(queue, queue[1:])):
            a, b = view.jobs[j], view.jobs[k]
            if j in allowed and k in allowed and (a.weight == 4 or b.weight == 4):
                end_a, end_b = start + a.times[m], start + b.times[m]
                finish = end_a + b.times[m]
                ta = a.weight * (max(0., end_a - a.due) - max(0., finish - a.due))
                tb = b.weight * (max(0., finish - b.due) - max(0., end_b - b.due))
                priority = (ta if a.weight == 4 else 0.) + (tb if b.weight == 4 else 0.)
                raw = ta + tb + CFG["flow_cost"] * (end_a - end_b)
                if min(raw, priority) > EPS:
                    finite = (completion_cost(a, end_a, HORIZON) + completion_cost(b, finish, HORIZON)
                              - completion_cost(a, finish, HORIZON) - completion_cost(b, end_b, HORIZON))
                    key = (finite, -start, raw, -m, -slot)
                    if finite > EPS and (best_key is None or key > best_key):
                        best_key = key
                        best = Pair(m, slot, j, k, start, raw, priority, finite)
            start += a.times[m]
    return best


def switched(queues, pair):
    plan = [q.copy() for q in queues]
    q = plan[pair.machine]
    assert q[pair.slot:pair.slot+2] == [pair.first, pair.second]
    q[pair.slot:pair.slot+2] = [pair.second, pair.first]
    return plan


def loss(plant, horizon, terminal):
    weight_unfinished = 0
    total = 0.
    for j, job in plant.jobs.items():
        end = plant.finished.get(j, horizon)
        total += job.weight * max(0., end - job.due) + CFG["flow_cost"] * (end - job.release)
        if j not in plant.finished:
            weight_unfinished += job.weight
    return total + (CFG["unfinished_penalty_per_weight"] * weight_unfinished if terminal else 0.)


def coast(plant, horizon):
    while plant.now < horizon - EPS:
        plant.advance(min(plant.next_event(), horizon))
        plant.physical()


def current_downtimes(source):
    last_failure = {e["machine"]: e["time"] for e in source.events if e["kind"] == "fail"}
    return [(source.now-last_failure[m]) if a.down else 0. for m, a in enumerate(source.machines)]


def conditional_tape(source, pair, call, draw, downtimes, load):
    """Only admitted jobs, observed state and public independent generator priors enter here."""
    forecast_seed = 31_000_000 + 53 * call + 7 * draw
    future = generate(load, forecast_seed)
    rng = random.Random(91_000_000 + 47 * call + 101 * draw)
    jobs = list(source.jobs.values())
    for j in future.jobs:
        if j.release > source.now + EPS:
            jobs.append(Job(len(jobs), j.release, j.due, j.weight, j.times))
    life = future.life
    repair = future.repair
    return_at = []
    for m, a in enumerate(source.machines):
        if a.down:
            # The eventual observed repair completion is purposely unavailable here.
            elapsed = downtimes[m]
            duration = rng.uniform(max(1.5, elapsed), 4.8)
            repair[m][a.cycle] = duration
            life[m][a.cycle] = a.age
            return_at.append(source.now + max(0., duration-elapsed))
        else:
            lo, hi = (4., 11.) if a.cycle == 0 else (8., 17.)
            lo = max(lo, a.age)
            fraction = rng.random()
            if m == pair.machine:
                fraction = (draw + fraction) / ROLLOUTS
            life[m][a.cycle] = lo + fraction * (hi-lo)
            return_at.append(INF)
    return Scenario(load, forecast_seed, jobs, life, repair), return_at


def from_observation(source, tape, repair_times, queues):
    # No realized lifetime, scheduled repair completion or unadmitted order is copied.
    plant = Plant(tape)
    plant.now = source.now
    plant.jobs = source.jobs.copy()
    plant.next_job = len(plant.jobs)
    plant.held = source.held.copy()
    plant.finished = source.finished.copy()
    plant.started = source.started.copy()
    plant.work = source.work.copy()
    plant.machines = [
        Machine(queue=q.copy(), active=a.active, service=a.service, down=a.down,
                repair_at=repair_times[m], age=a.age, cycle=a.cycle)
        for m, (a, q) in enumerate(zip(source.machines, queues, strict=True))
    ]
    return plant


def breakdown_gains(source, view, pair, plan, call):
    # The initial batch size identifies the two published arrival laws.
    batch = sum(j.release == 0. for j in source.jobs.values())
    load = next(k for k, n in CFG["initial_jobs"].items() if n == batch)
    down = current_downtimes(source)
    gains = []
    for draw in range(ROLLOUTS):
        tape, returns = conditional_tape(source, pair, call, draw, down, load)
        hold = from_observation(source, tape, returns, view.queues)
        swap = from_observation(source, tape, returns, plan)
        coast(hold, HORIZON)
        coast(swap, HORIZON)
        gains.append(loss(hold, HORIZON, True) - loss(swap, HORIZON, True))
    return gains


def direct_record(view):
    base = score(view, view.queues)
    return dict(snapshot=view.queues, snapshot_lag=view.release_lag, snapshot_up=view.up,
                disturbed=sorted(view.disturbed), proposal=view.queues, movable=[],
                old_score=base, proposal_score=base, incumbent_available=True,
                status="direct", model_s=0., solver_s=0., decode_s=0., variables=0,
                binary=0, rows=0, node_count=None, mip_gap=None, chosen_scope="pair_only")


def issue(plant, arm, call):
    if arm in ("fixed", "fixed_repeat"):
        r = make_call(plant, "affected")
        r["chosen_scope"] = "affected"
        return r
    if arm == "adaptive":
        return make_call(plant, "affected", selector=SELECT)

    start, cpu = clock(), cpu_clock()
    if arm == "pair_only":
        v = plant.view()
        r = direct_record(v)
        eligible = True
    elif arm == "adaptive_pair":
        r = make_call(plant, "affected", selector=SELECT)
        eligible = r["chosen_scope"] == "minimal"
    else:
        assert arm in ("fixed_pair", "fixed_forecast")
        r = make_call(plant, "affected")
        r["chosen_scope"] = "affected"
        eligible = r["proposal_score"] is None or r["old_score"] - r["proposal_score"] <= EPS
    extra_start = clock()
    r["pair_gate_open"] = eligible
    r["pair_submitted"] = False
    r["milp_has_incumbent"] = r["incumbent_available"] if arm != "pair_only" else None
    if eligible:
        if arm != "pair_only":
            v = plant.view()
        pair = best_pair(v)
        if pair is not None:
            plan = switched(v.queues, pair)
            gains = breakdown_gains(plant, v, pair, plan, call) if arm == "fixed_forecast" else None
            r.update(pair=[pair.first,pair.second], pair_machine=pair.machine, slot=pair.slot,
                     raw_gain=pair.raw_gain, finite_gain=pair.finite_gain, priority_gain=pair.priority_gain,
                     forecast_gains=gains)
            if gains is None or sum(gains) >= -EPS:
                r.update(pair_submitted=True, proposal=plan, movable=sorted((pair.first,pair.second)),
                         incumbent_available=True, proposal_score=score(v, plan))
    r["extra_wall_s"] = clock()-extra_start
    r["compute_cpu_s"] = cpu_clock()-cpu
    r["compute_wall_s"] = clock()-start
    return r
