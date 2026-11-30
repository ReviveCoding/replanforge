"""Published event loop with a selectable atomic return validator."""
from collections import Counter
from experiment import CFG, EPS, INF, N, make_call, validate


def steps(plant, horizon, scope, scale, replay=None, *, issue=None, start_call=None, validator=validate):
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
            rec.update(validator(plant, rec))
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

