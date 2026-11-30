"""Snapshot MILP and transactional, live-state validation of a proposed plan."""
import time
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from plant import CFG, EPS, INF, N, positions, scope_jobs, score


def clock():
    return time.perf_counter_ns() * 1e-9


def cpu_clock():
    return time.process_time_ns() * 1e-9


def check_proposal(view, plan, movable):
    if plan is None or len(plan) != N:
        return False
    pos, old = positions(plan), positions(view.queues)
    if sum(map(len, plan)) != len(old) or pos.keys() != old.keys():
        return False
    return all(view.up[m] and view.jobs[j].times[m] > 0 and
               (j in movable or old[j] == (m, k)) for j, (m, k) in pos.items())


def optimize(view, movable):
    before = clock()
    pos = positions(view.queues)
    ids = sorted(pos)
    info = dict(status="empty", model_s=0., solver_s=0., decode_s=0., variables=0,
                binary=0, rows=0, node_count=0, mip_gap=None, incumbent_available=False)
    if not ids:
        return None, info
    costs, integer, lower, upper = [], [], [], []
    def var(cost=0., integral=0, hi=INF, lo=0.):
        i = len(costs)
        costs.append(cost)
        integer.append(integral)
        lower.append(lo)
        upper.append(hi)
        return i

    rows, cols, values, lo, hi = [], [], [], [], []
    def row(terms, lower_b=-INF, upper_b=INF):
        i = len(lo)
        for col, value in terms:
            rows.append(i)
            cols.append(col)
            values.append(value)
        lo.append(lower_b)
        hi.append(upper_b)

    max_end = max(view.release_lag) + sum(max(view.jobs[j].times) for j in ids) + 1.
    ends = {j: var(CFG["flow_cost"], hi=max_end) for j in ids}
    tard = {j: var(view.jobs[j].weight) for j in ids}
    for j in ids:
        row([(tard[j], 1), (ends[j], -1)], lower_b=view.time - view.jobs[j].due)
    choices = {j: [] for j in ids}
    assignments = {}
    for m in range(N):
        if not view.up[m]:
            continue
        frozen = {k: j for k, j in enumerate(view.queues[m]) if j not in movable}
        mobile = sorted(j for j in movable if view.jobs[j].times[m] > 0)
        # Frozen jobs keep machine and ordinal. Empty suffixes allow queue lengths to change.
        nslots = len(frozen) + len(mobile)
        prev_end, prev_bits = None, None
        for k in range(nslots):
            options = [frozen[k]] if k in frozen else mobile
            t = var(hi=max_end)
            bits = []
            terms = [(t, 1)] if prev_end is None else [(t, 1), (prev_end, -1)]
            for j in options:
                b = var(integral=1, hi=1, lo=int(j not in movable))
                assignments[b] = (j, m, k)
                choices[j].append(b)
                bits.append(b)
                terms.append((b, -view.jobs[j].times[m]))
                row([(ends[j], 1), (t, -1), (b, -max_end)], lower_b=-max_end)
            rhs = view.release_lag[m] if prev_end is None else 0.
            row(terms, rhs, rhs)
            row([(b, 1) for b in bits], upper_b=1)
            if prev_bits is not None:
                row([(b, 1) for b in bits] + [(b, -1) for b in prev_bits], upper_b=0)
            prev_end, prev_bits = t, bits
    for j in ids:
        row([(b, 1) for b in choices[j]], 1, 1)
    matrix = coo_array((values, (rows, cols)), shape=(len(lo), len(costs))).tocsc()
    options = dict(time_limit=CFG["solver_limit_s"], mip_rel_gap=0.,
                   threads=CFG["solver_threads"], random_seed=CFG["solver_rng_seed"], presolve=True)
    bound = Bounds(lower, upper)
    constraint = LinearConstraint(matrix, lo, hi)
    info.update(variables=len(costs), binary=len(assignments), rows=len(lo), model_s=clock()-before)
    solving = clock()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
        result = milp(costs, integrality=integer, bounds=bound, constraints=constraint, options=options)
    decoded = clock()
    info.update(solver_s=decoded-solving, status={0:"optimal", 1:"limit", 2:"infeasible",
                3:"unbounded", 4:"solver_error"}.get(result.status, str(result.status)),
                node_count=getattr(result, "mip_node_count", None),
                mip_gap=getattr(result, "mip_gap", None))
    plan = None
    if result.x is not None and result.status in (0, 1):
        x = result.x
        if all(np.isfinite(x[b]) and abs(x[b]-round(x[b])) < 1e-5 for b in assignments):
            slots = [[] for _ in range(N)]
            for b, (j, m, k) in assignments.items():
                if x[b] > .5:
                    slots[m].append((k, j))
            slots = [sorted(q) for q in slots]
            trial = [[j for _, j in q] for q in slots]
            if (all([k for k, _ in q] == list(range(len(q))) for q in slots)
                    and check_proposal(view, trial, movable)):
                expected = score(view, trial)
                tol = 1e-4 * max(1., abs(expected))
                if expected > result.fun + tol or (result.status == 0 and abs(expected-result.fun) > tol):
                    raise AssertionError(("decoded objective mismatch", expected, result.fun))
                plan = trial
                info["incumbent_available"] = True
    info["decode_s"] = clock() - decoded
    return plan, info


def make_call(plant, scope, *, selector=None):
    begin, cpu = clock(), cpu_clock()
    snap = plant.view()
    if selector is not None:
        selecting = clock()
        scope, features = selector(snap)
        routing_wall = clock() - selecting
    movable = scope_jobs(snap, scope)
    plan, info = optimize(snap, movable)
    info.update(snapshot=snap.queues, snapshot_up=snap.up, snapshot_lag=snap.release_lag,
                disturbed=sorted(snap.disturbed), movable=sorted(movable), proposal=plan,
                old_score=score(snap, snap.queues), proposal_score=score(snap, plan) if plan is not None else None)
    if selector is not None:
        info.update(chosen_scope=scope, features=features, routing_wall_s=routing_wall)
    info["compute_cpu_s"] = cpu_clock() - cpu
    info["compute_wall_s"] = clock() - begin
    return info


def pair_inversions(before, after):
    b = positions(after)
    count = 0
    for m, q in enumerate(before):
        stayed = [j for j in q if j in b and b[j][0] == m]
        count += sum(b[j][1] > b[k][1] for i, j in enumerate(stayed) for k in stayed[i+1:])
    return count


def validate(plant, rec):
    """Merge only surviving changes. Recovered and post-snapshot jobs are pinned at live slots."""
    start = clock()
    live = plant.view()
    old = rec["snapshot"]
    proposed = rec["proposal"]
    oldpos = positions(old)
    livepos = positions(live.queues)
    out = dict(decision="no_candidate", before=live.queues, after=live.queues,
               live_up=live.up, current_score=score(live, live.queues), merged_score=None,
               locked_removed=[], invalid=[], moved_jobs=0, order_inversions=0)
    def done():
        out["validation_s"] = clock() - start
        return out
    if proposed is None:
        return done()
    if proposed == old:
        out["decision"] = "unchanged"
        return done()
    goalpos = positions(proposed)
    changed = {j for j in oldpos if oldpos[j] != goalpos[j]}
    mobile = set(rec["movable"])
    frozen_started = {j for j in mobile if j in plant.started}
    out["locked_removed"] = sorted(frozen_started)
    for j in sorted(changed):
        dest = goalpos[j][0]
        if j in plant.started:
            out["invalid"].append(dict(constraint="already_started", job=j, phase=
                "completed" if j in plant.finished else "active", handling="project_out"))
        elif not live.up[dest]:
            out["invalid"].append(dict(constraint="destination_down", job=j, dest=dest, handling="reject"))
        elif j not in livepos or livepos[j][0] != oldpos[j][0]:
            out["invalid"].append(dict(constraint="source_repaired", job=j, handling="reject"))
    if any(x["handling"] == "reject" for x in out["invalid"]):
        out["decision"] = "stale_rejected"
        return done()
    editable = {j for j in mobile if j in livepos and livepos[j][0] == oldpos[j][0]}
    merged = []
    for m, q in enumerate(live.queues):
        desired = [j for j in proposed[m] if j in editable]
        it = iter(desired)
        remaining = len(desired)
        seq = []
        for k, j in enumerate(q):
            if j in editable:
                if remaining:
                    seq.append(next(it))
                    remaining -= 1
            else:
                if len(seq) != k:
                    out["invalid"].append(dict(constraint="frozen_live_slot", job=j, machine=m,
                                               slot=k, handling="reject"))
                    out["decision"] = "stale_rejected"
                    return done()
                seq.append(j)
        seq.extend(it)
        merged.append(seq)
    assert check_proposal(live, merged, editable)
    out["merged_score"] = score(live, merged)
    if merged == live.queues:
        out["decision"] = "no_live_change"
    elif out["merged_score"] >= out["current_score"] - EPS:
        out["decision"] = "no_live_gain"
    else:
        newpos = positions(merged)
        out.update(decision="applied", after=merged,
                   moved_jobs=sum(newpos[j][0] != livepos[j][0] for j in editable),
                   order_inversions=pair_inversions(live.queues, merged))
        for m, q in enumerate(merged):
            plant.machines[m].queue = q[:]
    return done()
