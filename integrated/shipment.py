"""Packing forecasts, bounded candidate discovery and observable decision features."""

import math
import time
from .models import predict

PACK_WAIT = 1.5


def pack_duration(size):
    return 0.35 + 0.12 * size


def loss(order, t):
    return order.weight * max(0.0, t - order.due) + 0.05 * (t - order.release)


def pack_times(ready, arrivals, now, busy_until):
    waiting = list(ready)
    future = sorted(arrivals, key=lambda x: (x[1], x[0]))
    times = {}
    t = max(now, busy_until)
    i = 0
    while waiting or i < len(future):
        while i < len(future) and future[i][1] <= t:
            waiting.append(future[i])
            i += 1
        if waiting and (len(waiting) >= 3 or waiting[0][1] + PACK_WAIT <= t):
            batch, waiting = waiting[:3], waiting[3:]
            t += pack_duration(len(batch))
            times.update((j, t) for j, _ in batch)
        else:
            t = min(
                future[i][1] if i < len(future) else math.inf, waiting[0][1] + PACK_WAIT if waiting else math.inf
            )
    return times


def conditional_target_benefit(order, ready, now, busy, nominal_end, outbound, support):
    """Expected FIFO shipment gain given that repair finishes after arrival.

    Only the candidate adds a future packing arrival. All ready orders are
    already waiting at departure. Full triples precede it in FIFO order.
    """
    first = nominal_end + max(outbound, support[0])
    last = nominal_end + support[1]
    if first >= last:
        return 0.0

    def projected_loss(arrival):
        shipped = pack_times(ready, [(order.id, arrival)], now, busy)[order.id]
        return loss(order, shipped)

    full, remainder = divmod(len(ready), 3)
    free = max(now, busy) + full * pack_duration(3)
    # Split at each possible packing boundary and due-date crossing. Within
    # each open interval loss is affine, so its midpoint integrates exactly.
    cuts = {free, free - PACK_WAIT, order.due - pack_duration(3),
            order.due - PACK_WAIT - pack_duration(1)}
    if remainder:
        cuts.add(max(free, ready[3 * full][1] + PACK_WAIT))
    edges = [first, *sorted(x for x in cuts if first < x < last), last]
    early = projected_loss(nominal_end + outbound)
    return sum((b - a) * (projected_loss((a + b) / 2) - early)
               for a, b in zip(edges, edges[1:])) / (last - first)


def projected_orders(p, queues, rework_probability=0.0, *, include_ready=False):
    if not 0 <= rework_probability <= 1:
        raise ValueError("Invalid expected rework probability")
    ready = list(p.ready)
    active_packed = {j: p.packed_at for j, _ in p.pack}
    arrivals = []
    ends = []
    for m, a in enumerate(p.machines):
        t = p.now
        if a.down:
            lo, hi = p.cfg["repair_bounds"]
            elapsed = p.now - p.repair_start[m]
            t += (max(0.0, lo - elapsed) + max(0.0, hi - elapsed)) / 2
        visits = ([a.active] if a.active is not None else []) + list(queues[m])
        for j in visits:
            job = p.jobs[j]
            nominal = job.times[m]
            t += max(0.0, nominal - (a.service if j == a.active else 0.0))
            parent = p.parent_id(j)
            if j == parent:
                t += rework_probability * 0.45 * nominal
            arrivals.append((parent, t))
        ends.append(t)
    for j in sorted(p.held, key=lambda j: (p.jobs[j].release, j != p.parent_id(j), p.parent_id(j))):
        job = p.jobs[j]
        # Project already admitted entrance work without consuming future arrivals,
        # realized quality draws, or future inventory deliveries.
        factor = 1 + (0.45 * rework_probability if j == p.parent_id(j) else 0.0)
        finish, m = min(
            (ends[m] + duration * factor, m) for m, duration in enumerate(job.times) if duration > 0
        )
        ends[m] = finish
        arrivals.append((p.parent_id(j), finish))
    times = pack_times(ready, arrivals, p.now, p.packed_at if p.pack else p.now)
    times.update(active_packed)
    return (times, dict(arrivals)) if include_ready else times


def decomposition(orders, base, proposal, touched, *, detail=True):
    if base.keys() != proposal.keys():
        raise ValueError("Original order sets differ")
    parts = dict(advance=0.0, delay=0.0, batch_peer=0.0)
    rows = []
    for j in sorted(base):
        delta = loss(orders[j], proposal[j]) - loss(orders[j], base[j])
        group = "batch_peer" if j not in touched else ("advance" if proposal[j] < base[j] else "delay")
        parts[group] += delta
        if detail:
            rows.append(
                dict(
                    order=j,
                    before=base[j],
                    after=proposal[j],
                    delta=delta,
                    group="unchanged" if proposal[j] == base[j] else group,
                )
            )
    audit = {"rows": rows} if detail else {"projection": (base, proposal, touched)}
    return dict(**audit, **parts, total=sum(parts.values()))


def expand_audit(trace, orders):
    """Materialize per-order evidence after the timed selection and physical replay."""
    for offer in trace.get("offers", []):
        for name in ("packing", "combined"):
            block = offer.get(name, {})
            if "projection" in block:
                offer[name] = decomposition(orders, *block["projection"])
    return trace


def insertion(view, movable, limit, deadline, clock, legal):
    positions = {j: (m, k) for m, q in enumerate(view.queues) for k, j in enumerate(q)}
    ranked = []
    for m, q in enumerate(view.queues):
        t = view.time + view.release_lag[m]
        for j in q:
            t += view.jobs[j].times[m]
            if j in movable:
                ranked.append((-view.jobs[j].weight * max(0.0, t - view.jobs[j].due), j))
    if not ranked:
        return None, "no_candidate"
    _, j = min(ranked)
    src, k = positions[j]
    choices = []
    for m, q in enumerate(view.queues):
        if m == src or not view.up[m] or not view.jobs[j].times[m] or len(q) >= limit:
            continue
        t = view.time + view.release_lag[m] + view.jobs[j].times[m]
        for pos in range(len(q) + 1):
            if clock() >= deadline:
                return None, "timeout"
            new = [row.copy() for row in view.queues]
            new[src].pop(k)
            new[m].insert(pos, j)
            if legal(view, new, movable):
                choices.append((t, m, pos, new))
                break
            if pos < len(q):
                t += view.jobs[q[pos]].times[m]
    if not choices:
        return None, "no_candidate"
    return min(choices, key=lambda x: x[:3])[-1], "discovered"


def estimated_gain(p, raw, candidate, mode, cfg):
    reference = raw.get("proposal") or p.view().queues
    plan = candidate["proposal"]
    old = {j: (i, k) for i, q in enumerate(reference) for k, j in enumerate(q)}
    touched = {p.parent_id(j) for i, q in enumerate(plan) for k, j in enumerate(q) if old[j] != (i, k)}

    def parts(prob):
        before, old_ready = projected_orders(p, reference, prob, include_ready=True)
        after, new_ready = projected_orders(p, plan, prob, include_ready=True)
        directly_affected = touched | {j for j in old_ready if old_ready[j] != new_ready[j]}
        return decomposition(p.jobs, before, after, directly_affected, detail=False)

    packing = parts(0.0)
    combined = parts(cfg["rework_probability"]) if mode == "packing_rework" else packing
    features = {k: packing[k] for k in ("advance", "delay", "batch_peer")}
    features["expected_rework"] = combined["total"] - packing["total"]
    residual = predict(cfg["shipment_residual"], features, "shipment") if cfg["shipment_residual"] else 0.0
    return -(combined["total"] + residual), dict(
        packing=packing,
        expected_rework=features["expected_rework"],
        combined=combined,
        residual=residual,
        observed=features,
    )


def select(p, raw, arm, cfg, *, clock=time.monotonic, frozen=None):
    from base import options, decision
    from plant import score, scope_jobs, positions
    from optimizer import check_proposal

    deadline = clock() + cfg["external_budget_s"]
    view = p.view()
    empty = not raw.get("pair_submitted") and (
        raw["proposal"] is None
        or raw["proposal"] == view.queues
        or raw.get("proposal_score", math.inf) >= raw["old_score"] - 1e-8
    )
    info = dict(
        status="baseline",
        offers=[],
        choice="baseline",
        baseline_search_complete=False,
        context="empty" if empty else "existing",
        proposed=raw.get("proposal") is not None and raw["proposal"] != view.queues,
    )
    if clock() >= deadline:
        return raw, dict(info, status="timeout")
    reference = frozen["reference"] if frozen is not None else decision(p, raw, "static", p.original.seed, 0)
    if clock() >= deadline:
        return raw, dict(info, status="timeout")
    info.update(
        choice=reference.get("route_kind", "baseline"),
        baseline_search_complete=True,
        proposed=reference.get("proposal") is not None and reference["proposal"] != view.queues,
    )
    if arm == "C00":
        return reference, dict(info, status="no_candidate" if empty else "baseline")
    expanded = arm in ("C10", "C11")
    corrected = arm in ("C01", "C11")
    if clock() >= deadline:
        return reference, dict(info, status="timeout")
    existing = (frozen["existing"] if frozen is not None else options(p, raw)) if corrected else []
    candidates = [(o["kind"], o["rec"]) for o in existing]
    fallback = raw
    if empty:
        if expanded:
            movable = scope_jobs(view, "affected")
            new, state = (
                frozen["extra"]
                if frozen is not None
                else insertion(view, movable, p.buffer_limit, deadline, clock, check_proposal)
            )
            info["status"] = state
            if new is not None:
                changed = [j for j, loc in positions(new).items() if loc != positions(view.queues)[j]]
                fallback = dict(raw, proposal=None)
                candidates.append(
                    (
                        "extra_insert",
                        dict(
                            raw,
                            proposal=new,
                            movable=sorted(changed),
                            proposal_score=score(view, new),
                            guarded=False,
                        ),
                    )
                )
    if not candidates:
        status = "no_candidate" if empty and info["status"] == "baseline" else info["status"]
        return reference, dict(info, status="timeout" if clock() >= deadline else status)
    best = None
    for family, rec in candidates:
        if clock() >= deadline:
            return reference, dict(info, status="timeout")
        if corrected:
            gain, parts = estimated_gain(p, fallback, rec, cfg["score_mode"], cfg)
        else:
            gain, parts = raw["old_score"] - rec["proposal_score"], {}
        info["offers"].append(dict(family=family, gain=gain, plan=rec["proposal"], **parts))
        if gain > 0 and (best is None or gain > best[0]):
            best = (gain, family, rec)
    if clock() >= deadline:
        return reference, dict(info, status="timeout")
    if best is None:
        return fallback, dict(info, status="deferred", choice="hold")
    return best[2], dict(info, status="selected", choice=best[1], proposed=True)


def common_state_choices(p, raw, cfg):
    """Offline rank comparison at one pre-call state with one frozen candidate pool."""
    from base import options, decision
    from plant import scope_jobs
    from optimizer import check_proposal

    view = p.view()
    extra = (None, "not_eligible")
    if not raw.get("pair_submitted") and (
        not raw.get("proposal")
        or raw["proposal"] == view.queues
        or raw["proposal_score"] >= raw["old_score"] - 1e-8
    ):
        extra = insertion(
            view,
            scope_jobs(view, "affected"),
            p.buffer_limit,
            cfg["external_budget_s"],
            lambda: 0.0,
            check_proposal,
        )
    frozen = dict(
        extra=extra, existing=options(p, raw), reference=decision(p, raw, "static", p.original.seed, 0)
    )
    results = {}
    for arm in ("C00", "C01", "C10", "C11"):
        rec, info = select(p, raw, arm, cfg, clock=lambda: 0.0, frozen=frozen)
        results[arm] = dict(
            plan=rec["proposal"],
            choice=info["choice"],
            status=info["status"],
            common_return_s=cfg["fixed_return_s"],
        )
    return results


def mechanism_rates(rows):
    def ratio(n, d):
        return dict(numerator=n, denominator=d, rate=n / d if d else None)

    beneficial = [r for r in rows if r["reference_beneficial"]]
    actions = [r for r in rows if r["intervened"]]
    return dict(
        discovery=ratio(sum(bool(r["offered_beneficial"]) for r in beneficial), len(beneficial)),
        precision=ratio(sum(bool(r["selected_beneficial"]) for r in actions), len(actions)),
        live_valid=ratio(sum(bool(r["changed_at_return"]) for r in rows), len(rows)),
    )


def changed_at_return(call):
    return "after" in call and call["after"] != call["before"]
