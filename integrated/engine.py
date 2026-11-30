"""Runtime adapter. Imported only after explicitly loading the pinned forward engine."""

from copy import deepcopy
from dataclasses import asdict, replace
import math
import time
from base import CFG, EPS, HORIZON, decision, options, previous_issue, recorded, steps, key_of
from shop_dispatch import shop_return, customer_rows, priority_metrics
from .operators import MobilityShop
from .models import layouts
from .analysis import original_metrics
from .futures import feature_view, defer, conditional_shop, common_branches, labels
from .shipment import select, common_state_choices, expand_audit, changed_at_return
from .protocol import digest


def arm_shop(scene, stage, arm, cfg):
    lo, hi = cfg["repair_bounds"]
    if (lo, hi) != (1.5, 4.8):
        # Preserve each reference uniform quantile across all arms of the scenario.
        if any(not 1.5 <= v <= 4.8 for machine in scene.repair for v in machine):
            raise ValueError("Cannot transform repairs outside the reference uniform support")
        scene = replace(
            scene, repair=[[lo + (v - 1.5) * (hi - lo) / 3.3 for v in machine] for machine in scene.repair]
        )
    dispatch = cfg["dispatch"]
    movement = "retain"
    matrix = cfg["qualification_matrix"] if stage in ("D2", "D3") else None
    trained = None
    if stage == "D2":
        movement = "retain" if arm in ("retain_v1", "retain_v2") else arm
    if stage == "D3":
        dispatch, suffix = arm.rsplit("_", 1)
        movement = cfg["mobility_rule"] if suffix == "move" else "retain"
    if stage == "D6":
        base = cfg["qualification_matrix"]
        choices = layouts(base)
        if arm == "untrained":
            matrix = base
        elif arm == "fully_qualified":
            matrix = [[1] * 3, [1] * 3]
        else:
            trained = arm.removeprefix("edge_") if arm.startswith("edge_") else cfg["placements"][arm]
            matrix = choices[trained]
        movement = cfg["mobility_rule"] or "retain"
    plant = MobilityShop(
        scene, cfg, dispatch, movement, matrix, protocol="v1" if arm == "retain_v1" else "v2"
    )
    if trained:
        plant.speed_edges.add(tuple(map(int, trained.split("-"))))
    return plant


def verify_snapshot(p, r):
    view = p.view()
    if (
        r["snapshot"] != view.queues
        or r["snapshot_up"] != view.up
        or sorted(view.disturbed) != r["disturbed"]
        or len(view.release_lag) != len(r["snapshot_lag"])
        or any(abs(a - b) > 1e-7 for a, b in zip(view.release_lag, r["snapshot_lag"]))
    ):
        raise ValueError("Replay snapshot differs")


def replay_issue(p, saved):
    verify_snapshot(p, saved)
    # Reconstruct only what was issued. Live rejection, selection and queue changes
    # must come from the return validator on this replay.
    return deepcopy(
        dict(
            recorded(saved),
            **{
                k: saved[k]
                for k in ("base_record", "study_choice", "measured_wall_s", "selection_wall_s")
                if k in saved
            },
        )
    )


def proposal(p, stage, arm, cfg, i, raw):
    if stage == "D4":
        return select(p, raw, arm, cfg)
    if stage == "D5":
        incumbent = decision(p, raw, "static", p.original.seed, i)
        if not incumbent.get("route_kind"):
            return incumbent, dict(status="no_candidate")
        obs = feature_view(p, raw, incumbent)
        hold = defer(arm, obs, cfg, p.original.load, p.original.seed, i)
        return (raw if hold else incumbent), dict(
            status="deferred" if hold else "selected", observed=obs, family=incumbent["route_kind"]
        )
    return decision(p, raw, "static", p.original.seed, i), dict(status="baseline")


def drain(p):
    while len(p.ship) < p.n:
        t = p.next_event()
        if not math.isfinite(t) or t >= 1000 or t < p.now - EPS:
            raise RuntimeError("Incomplete shipment or invalid next event")
        p.advance(t)
        p.physical()


def execute(scene, stage, arm, cfg, *, replay=None, solver=None):
    if arm == "elapsed_analytic":
        arm, cfg = "elapsed", dict(cfg, mobility_residual=None)
    elif arm == "C11_analytic":
        arm, cfg = "C11", dict(cfg, shipment_residual=None)
    p = arm_shop(scene, stage, arm, cfg)
    solver = solver or previous_issue

    def issue(q, scope, i):
        if replay is not None:
            return replay_issue(q, replay[i])
        start = time.monotonic()
        cpu = time.process_time()
        raw = solver(q, "fixed_pair", i)
        selection_start = time.monotonic()
        r, trace = proposal(q, stage, arm, cfg, i, raw)
        returned = time.monotonic()
        elapsed = returned - start
        measured_cpu = time.process_time() - cpu
        return dict(
            r,
            base_record=recorded(raw),
            study_choice=trace,
            compute_cpu_s=measured_cpu,
            measured_wall_s=elapsed,
            selection_wall_s=returned - selection_start,
            compute_wall_s=elapsed if cfg["fixed_return_s"] is None else cfg["fixed_return_s"],
        )

    if CFG["solver_limit_s"] != 0.065:
        raise ValueError("Reference internal solver limit must be 65 ms")
    calls = steps(p, HORIZON, "affected", 1.0, issue=issue, validator=shop_return)
    at_cutoff = priority_metrics(customer_rows(p, HORIZON))
    drain(p)
    metrics = original_metrics(scene.jobs, p.ship)
    at_final = priority_metrics(customer_rows(p, p.now))
    ledger = [(event["job"], event["time"]) for event in p.events if event["kind"] == "ship"]
    if len(ledger) != len(p.ship) or dict(ledger) != p.ship:
        raise ValueError("Shipment ledger and original-order endpoints differ")
    for name, reference in (("operation_loss", at_cutoff), ("clear_loss", at_final)):
        if not math.isclose(metrics[name], sum(reference[f"loss_w{w}"] for w in (1, 2, 4)), abs_tol=1e-6):
            raise ValueError("Registered and reconstructed original-order loss differ: " + name)
    if len(p.ship) != p.n or set(p.finished) != set(p.jobs) or p.pack or p.ready:
        raise ValueError("Conservation failed")
    rows = []
    for r in calls:
        row = {k: v for k, v in r.items() if k != "validation_s"}
        if "study_choice" in row:
            expand_audit(row["study_choice"], p.jobs)
        rows.append(row)
    machine_work = [sum(p.work[j] for j, (_, m) in p.started.items() if m == idx) for idx in range(3)]
    urgency = [
        sum(1 / sum(t > 0 for t in j.times) for j in scene.jobs if j.weight == 4 and j.times[m] > 0)
        for m in range(3)
    ]
    return dict(
        status="complete",
        scene_sha256=digest(scene.export()),
        physical_scene_sha256=digest(p.original.export()),
        metrics=metrics,
        machine_work=machine_work,
        urgent_scarcity=urgency,
        shipments=[p.ship[i] for i in range(p.n)],
        orders=[asdict(j) for j in scene.jobs],
        stats=dict(p.stats),
        labor_events=p.labor_events,
        dispatch_changes=p.dispatch_changes,
        loan_offers=p.loan_offers,
        events_hash=digest(p.events),
        calls=rows,
        validation_s=[r["validation_s"] for r in calls if "validation_s" in r],
    )


def measured_arm(scene, stage, arm, cfg):
    rec = execute(scene, stage, arm, cfg)
    rep = execute(scene, stage, arm, cfg, replay=rec["calls"])
    for key in (
        "metrics",
        "events_hash",
        "shipments",
        "labor_events",
        "loan_offers",
        "dispatch_changes",
        "calls",
    ):
        if rec[key] != rep[key]:
            raise ValueError("Replay differs in " + key)
    rec["replay_verified"] = True
    return rec


def branch_anchor(scene, source, arm, cfg, draw_count, extra=0, *, collect_opportunities=False):
    """Reconstruct the first eligible pre-call state without consulting its observed outcome."""
    p = arm_shop(scene, "D4", arm, cfg)
    captured = {}
    opportunities = []

    class AtAnchor(Exception):
        pass

    def inspect(q, scope, i):
        saved = source["calls"][i]
        verify_snapshot(q, saved)
        raw = deepcopy(saved["base_record"])
        opts = options(q, raw)
        if opts:
            if collect_opportunities:
                opportunities.append(
                    dict(
                        seed=scene.seed,
                        load=scene.load,
                        call=i,
                        observed=feature_view(q, raw, opts[0]["rec"]),
                    )
                )
            if not captured:
                captured.update(i=i, raw=raw, opts=opts, plant=deepcopy(q) if collect_opportunities else q)
                if not collect_opportunities:
                    raise AtAnchor
        return replay_issue(q, saved)

    try:
        steps(p, HORIZON, "affected", 1.0, issue=inspect, validator=shop_return)
    except AtAnchor:
        pass
    if not captured:
        return dict(seed=scene.seed, load=scene.load, eligible=False, opportunities=opportunities)
    idx, raw, opts = (captured[k] for k in ("i", "raw", "opts"))
    p = captured["plant"]
    actions = {"hold": raw, **{o["kind"]: o["rec"] for o in opts}}
    features = {a: feature_view(p, raw, r) for a, r in actions.items() if a != "hold"}
    if cfg["fixed_return_s"] is None:
        raise ValueError("Declare fixed_return_s for matched branches")
    cache = {}

    def continuation(q, action):
        return conditional_loss(q, action, idx, cfg, scene.seed, cache)

    draws = common_branches(
        p, actions, (scene.load, scene.seed, idx), draw_count, conditional_shop, continuation, extra=extra
    )
    return dict(
        seed=scene.seed,
        load=scene.load,
        call=idx,
        eligible=True,
        opportunities=opportunities,
        draws=draws,
        incumbent=opts[0]["kind"],
        actions={a: dict(observed=f, **labels(draws, a)) for a, f in features.items()},
    )


def conditional_loss(q, action, idx, cfg, policy_seed, cache):
    """Force one action, then hold continuation policy and return delay fixed."""
    if cfg["fixed_return_s"] is None:
        raise ValueError("Common return time required")

    def issue(state, scope, k):
        if k == idx:
            rec = action
        else:
            # For one future the immutable job attributes are shared across arms.
            # The key includes every variable input to the fixed-pair selector.
            attributes = tuple(
                (j.id, j.release, j.due, j.weight, j.times)
                for j in sorted(state.view().jobs.values(), key=lambda job: job.id)
            )
            key = (q.original.seed, key_of(state, k), attributes)
            if key not in cache:
                cache[key] = decision(state, previous_issue(state, "fixed_pair", k), "static", policy_seed, k)
            rec = cache[key]
        return dict(rec, compute_wall_s=cfg["fixed_return_s"])

    steps(q, HORIZON, "affected", 1.0, issue=issue, start_call=idx, validator=shop_return)
    drain(q)
    return original_metrics(q.original.jobs, q.ship)["clear_loss"]


def reference_actions(p, raw, submitted, info, limit):
    """Keep the recorded offer set, then add at most limit legal one-job insertions."""
    from plant import scope_jobs, score
    from optimizer import check_proposal

    view = p.view()
    movable = scope_jobs(view, "affected")
    actions = {"hold": raw}

    def add(candidate):
        if (candidate.get("proposal") or view.queues) == (raw.get("proposal") or view.queues):
            return "hold"
        identity = digest(
            {k: candidate.get(k) for k in ("proposal", "movable", "guarded", "simple_proposal", "route_kind")}
        )
        actions.setdefault(identity, candidate)
        return identity

    offered = set()
    for opt in options(p, raw):
        action = add(opt["rec"])
        if info.get("baseline_search_complete", True):
            offered.add(action)
    chosen = add(submitted)
    if chosen != "hold":
        offered.add(chosen)

    def record(q):
        from plant import positions

        original = positions(view.queues)
        changed = sorted(j for j, pos in positions(q).items() if pos != original[j])
        return dict(raw, proposal=q, proposal_score=score(view, q), movable=changed, guarded=False)

    for row in info.get("offers", []):
        if row["family"] == "extra_insert":
            existing = next((k for k, v in actions.items() if v.get("proposal") == row["plan"]), None)
            offered.add(existing if existing else add(record(row["plan"])))
    added = 0
    for src, q in enumerate(view.queues):
        for k, j in enumerate(q):
            if j not in movable:
                continue
            for dest, dq in enumerate(view.queues):
                if dest == src or len(dq) >= p.buffer_limit:
                    continue
                for pos in range(len(dq) + 1):
                    if added >= limit:
                        return actions, offered, chosen
                    cand = [s.copy() for s in view.queues]
                    cand[src].pop(k)
                    cand[dest].insert(pos, j)
                    if check_proposal(view, cand, movable):
                        n = len(actions)
                        add(record(cand))
                        added += int(len(actions) > n)
    return actions, offered, chosen


def reference_diagnostics(scene, source, arm, cfg, limit, multiplier):
    if limit <= 0 or cfg["future_count"] < 2 or multiplier < 0 or cfg["fixed_return_s"] is None:
        raise ValueError(
            "Require reference cap, common return, >=2 draws and declared uncertainty multiplier"
        )
    p = arm_shop(scene, "D4", arm, cfg)
    diagnostics = {}

    def inspect(q, scope, i):
        saved = source["calls"][i]
        verify_snapshot(q, saved)
        raw = deepcopy(saved["base_record"])
        actions, offered, chosen = reference_actions(q, raw, recorded(saved), saved["study_choice"], limit)
        estimates = {}
        if len(actions) > 1:
            cache = {}
            draws = common_branches(
                q,
                actions,
                (scene.load, scene.seed, i),
                cfg["future_count"],
                conditional_shop,
                lambda future, action: conditional_loss(future, action, i, cfg, scene.seed, cache),
                extra=cfg["extra_futures"],
            )
            estimates = {a: labels(draws, a) for a in actions if a != "hold"}
        good = {a for a, e in estimates.items() if e["target"] - multiplier * e["se"] > 0}
        changed = changed_at_return(saved)
        applied = (
            chosen != "hold"
            and changed
            and (not saved.get("guarded") or saved.get("live_selection") == "compound")
        )
        residual_rows = []
        for offer in saved["study_choice"].get("offers", []):
            if "observed" not in offer:
                continue
            for key in sorted(offered):
                family = actions[key].get("route_kind") or "extra_insert"
                if (
                    key in estimates
                    and family == offer["family"]
                    and actions[key].get("proposal") == offer["plan"]
                ):
                    residual_rows.append(
                        dict(
                            seed=scene.seed,
                            load=scene.load,
                            slot=i,
                            action=key,
                            observed=offer["observed"],
                            baseline_prediction=offer["combined"]["total"],
                            observed_contrast=-estimates[key]["target"],
                            se=estimates[key]["se"],
                        )
                    )
                    break
        # Cheap online candidate validity is assessed from the live return record.
        diagnostics[i] = dict(
            load=scene.load,
            seed=scene.seed,
            slot=i,
            reference_beneficial=bool(good),
            offered_beneficial=bool(good & offered),
            intervened=applied,
            selected_beneficial=applied and chosen in good,
            changed_at_return=changed,
            estimates=estimates,
            offered=sorted(offered),
            selected=chosen,
            fixed_state_choices=common_state_choices(q, raw, cfg),
            residual_rows=residual_rows,
        )
        return replay_issue(q, saved)

    steps(p, HORIZON, "affected", 1.0, issue=inspect, validator=shop_return)
    return [
        diagnostics.get(
            i,
            dict(
                load=scene.load,
                seed=scene.seed,
                slot=i,
                reference_beneficial=False,
                offered_beneficial=False,
                intervened=False,
                selected_beneficial=False,
                changed_at_return=False,
                status=c["decision"],
            ),
        )
        for i, c in enumerate(source["calls"])
    ]
