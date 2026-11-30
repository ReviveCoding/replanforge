"""Optional displaced-job rerouting on top of the unchanged published simple policy."""
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))
from policies import CFG, EPS, HORIZON, Plant, best_pair, generate, issue as previous_issue
from optimizer import check_proposal, clock, cpu_clock, validate
from plant import positions, score, scope_jobs
from relieve import projected

KINDS = {
    "insert": ("insert",),
    "exchange": ("exchange",),
    "combined": ("insert", "exchange"),
    "combined_snapshot": ("insert", "exchange"),
}
REFERENCE = {"simple": "fixed_pair", "simple_repeat": "fixed_pair", "fixed": "fixed", "forecast": "fixed_forecast"}


def alternatives(view, simple, machine, lower_slot, low_id, allowed, kinds):
    if view.jobs[low_id].weight == 4:
        return
    for dest, queue in enumerate(simple):
        if dest == machine or not view.up[dest] or view.jobs[low_id].times[dest] <= 0:
            continue
        if "insert" in kinds:
            for slot in range(len(queue) + 1):
                plan = [q.copy() for q in simple]
                assert plan[machine].pop(lower_slot) == low_id
                plan[dest].insert(slot, low_id)
                if check_proposal(view, plan, allowed):
                    yield "insert", dest, slot, None, plan
        if "exchange" in kinds:
            for slot, other in enumerate(queue):
                if other not in allowed or view.jobs[other].times[machine] <= 0:
                    continue
                plan = [q.copy() for q in simple]
                plan[machine][lower_slot], plan[dest][slot] = other, low_id
                if check_proposal(view, plan, allowed):
                    yield "exchange", dest, slot, other, plan


def dominates(value, reference):
    return (value[0] < reference[0] - EPS and value[1] < reference[1] - EPS
            and value[2] <= reference[2] + EPS and value[3] <= reference[3] + EPS)


def choose(view, rec, kinds):
    simple = rec["proposal"]
    original = rec["old_score"]
    machine = rec["pair_machine"]
    low_id, _ = rec["pair"]
    reference = projected(view, simple)
    allowed = scope_jobs(view, "affected")
    legal = qualifying = 0
    choice = key = None
    for kind, dest, slot, other, plan in alternatives(
            view, simple, machine, rec["slot"] + 1, low_id, allowed, kinds):
        legal += 1
        value = projected(view, plan)
        if not dominates(value, reference) or score(view, plan) >= original - EPS:
            continue
        qualifying += 1
        rank = (value[0], value[1], kind, dest, slot)
        if key is None or rank < key:
            key = rank
            choice = dict(kind=kind, dest=dest, slot=slot, other=other, plan=plan, projected=value)
    return choice, legal, qualifying, reference


def augment(view, rec, arm):
    """Preserve the simple fallback and the exact jobs whose snapshot positions change."""
    if not rec.get("pair_submitted", False):
        return rec
    choice, legal, qualifying, reference = choose(view, rec, KINDS[arm])
    rec.update(legal_routes=legal, qualifying_routes=qualifying)
    if choice is None:
        return rec
    old = positions(view.queues)
    new = positions(choice["plan"])
    touched = sorted(j for j in old if old[j] != new[j])
    assert set(touched) <= scope_jobs(view, "affected") and check_proposal(view, choice["plan"], set(touched))
    rec.update(simple_proposal=rec["proposal"], route_kind=choice["kind"], route_dest=choice["dest"],
               route_slot=choice["slot"], route_other=choice["other"], simple_projected=reference,
               route_projected=choice["projected"], movable=touched, proposal=choice["plan"],
               proposal_score=score(view, choice["plan"]), guarded=(arm != "combined_snapshot"))
    return rec


def issue(plant, arm, call):
    if arm in REFERENCE:
        return previous_issue(plant, REFERENCE[arm], call)
    start, cpu = clock(), cpu_clock()
    rec = previous_issue(plant, "fixed_pair", call)
    added = clock()
    if rec.get("pair_submitted"):
        augment(plant.view(), rec, arm)
    rec["route_search_s"] = clock() - added
    rec["compute_cpu_s"] = cpu_clock() - cpu
    rec["compute_wall_s"] = clock() - start
    return rec


class ValidationState:
    """Inputs read by the legacy validator, plus isolated writable queue holders."""
    def __init__(self, source, view):
        self.started = source.started
        self.finished = source.finished
        self.snapshot = view
        self.machines = [SimpleNamespace(queue=q.copy()) for q in view.queues]

    def view(self):
        return self.snapshot


def surviving_route(rec, live_queues, after):
    original = positions(live_queues)
    placed = positions(after)
    low, high = rec["pair"]
    source = rec["pair_machine"]
    other = rec["route_other"]
    if (low not in original or high not in original or original[low][0] != source
            or original[high][0] != source or placed[low][0] != rec["route_dest"] or placed[high][0] != source):
        return False
    return other is None or (other in original and original[other][0] == rec["route_dest"] and placed[other][0] == source)


def return_plan(plant, rec):
    if "route_kind" not in rec or not rec.get("guarded"):
        return validate(plant, rec)
    start = clock()
    view = plant.view()
    compound = validate(ValidationState(plant, view), rec)
    simple_rec = dict(rec, proposal=rec["simple_proposal"], movable=sorted(rec["pair"]))
    simple = validate(ValidationState(plant, view), simple_rec)
    selected = simple
    reason = "route_rejected"
    if compound["decision"] == "applied":
        if not surviving_route(rec, view.queues, compound["after"]):
            reason = "route_changed"
        elif not dominates(projected(view, compound["after"]), projected(view, simple["after"])):
            reason = "lost_projected_advantage"
        else:
            selected = compound
            reason = "compound"
    if selected["decision"] == "applied":
        for m, q in enumerate(selected["after"]):
            plant.machines[m].queue = q.copy()
    return dict(selected, validation_s=clock()-start, live_selection=reason,
                compound_decision=compound["decision"], simple_decision=simple["decision"],
                compound_invalid=compound["invalid"], simple_invalid=simple["invalid"])
