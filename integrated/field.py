"""D7 event-time replay. Input is a JSON object with metadata and ordered events."""

from collections import Counter
from datetime import datetime
import math
from statistics import mean
from zoneinfo import ZoneInfo

REQUIRED = {
    "order": ("order", "due", "weight"),
    "qualify": ("worker", "machine"),
    "assign": ("worker", "machine"),
    "release_worker": ("worker", "machine"),
    "depart": ("worker", "source", "destination"),
    "arrive": ("worker", "machine"),
    "fail": ("machine",),
    "repair": ("machine",),
    "material": ("type", "quantity"),
    "start": ("visit", "order", "worker", "machine", "material"),
    "finish": ("visit", "machine"),
    "rework": ("order", "visit", "parent_visit"),
    "pack": ("batch", "orders"),
    "ship": ("order", "batch"),
}


def seconds(value, zone):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Explicit timestamp offset required")
    if dt.astimezone(zone).utcoffset() != dt.utcoffset():
        raise ValueError("Timestamp differs from site timezone")
    return dt.timestamp()


def replay(doc, stop=None):
    meta = doc["metadata"]
    if meta["time_unit"] != "s":
        raise ValueError("Use seconds for durations")
    zone = ZoneInfo(meta["timezone"])
    end = seconds(stop or meta["observation_end"], zone)
    if end > seconds(meta["observation_end"], zone):
        raise ValueError("Cut after observation end")
    previous = -math.inf
    orders = {}
    visits = {}
    jobs = {}
    failures = {}
    moves = {}
    assigned = {}
    locations = {}
    stock = Counter()
    quals = set()
    packed = {}
    batches = set()
    shipped = {}
    seen = set()
    signatures = set()
    known_rework = {}
    samples = []
    warnings = set()
    processing = {}
    queued_since = {}
    sample_starts = []
    # The site may require an assigned operator throughout a repair. Measure gaps
    # after resolving simultaneous handoffs, so a zero-duration swap is valid.
    unstaffed_repair_s = 0.0

    def sample(kind, start, t, duration, censored=False):
        sample_starts.append(start)
        samples.append((kind, t, duration, censored))

    if type(meta.get("dedicated_repair")) is not bool:
        warnings.add("repair staffing unobserved")

    def fail(msg):
        raise ValueError(f"{msg} at event {e['id']}")

    def pause(m, t):
        if m in processing:
            row = visits[jobs[m]]
            row["productive"] += t - processing.pop(m)

    def resume(m, t):
        if m in jobs and m not in failures and assigned.get(visits[jobs[m]]["worker"]) == m:
            processing.setdefault(m, t)

    for e in doc["events"]:
        t = seconds(e["time"], zone)
        if t < previous:
            fail("Non-monotone time")
        if previous != -math.inf and meta.get("dedicated_repair") is True:
            unstaffed_repair_s += (min(t, end) - previous) * len(failures.keys() - assigned.values())
        if t > end:
            if stop is not None:
                previous = end
                break
            fail("Beyond observation end")
        previous = t
        k = e["kind"]
        if k not in REQUIRED or any(x not in e or e[x] is None for x in REQUIRED[k]):
            fail("Incomplete event")
        sig = (t, k, tuple(repr(e[x]) for x in REQUIRED[k]))
        if e["id"] in seen or sig in signatures:
            fail("Duplicate event")
        seen.add(e["id"])
        signatures.add(sig)
        j = e.get("order")
        m = e.get("machine")
        w = e.get("worker")
        v = e.get("visit")
        if k == "order":
            due = seconds(e["due"], zone)
            if j in orders or due < t or e["weight"] not in (1, 2, 4):
                fail("Invalid original order")
            eligible = e.get("eligible_machines")
            if eligible is None:
                warnings.add("order machine eligibility unobserved")
            elif not isinstance(eligible, list) or not eligible:
                fail("Empty order eligibility")
            orders[j] = dict(release=t, due=due, weight=e["weight"], last=None, eligible=eligible)
            queued_since[j] = t
        elif k == "qualify":
            quals.add((w, m))
        elif k == "assign":
            if (w, m) not in quals or w in assigned or m in assigned.values() or w in moves:
                fail("Invalid assignment")
            if w in locations and locations[w] != m:
                warnings.add("missing worker movement")
            assigned[w] = locations[w] = m
            if m in jobs:
                visits[jobs[m]]["worker"] = w
            resume(m, t)
        elif k == "release_worker":
            if assigned.get(w) != m:
                fail("Unmatched release")
            pause(m, t)
            del assigned[w]
        elif k == "depart":
            if w in assigned or w in moves or locations.get(w, e["source"]) != e["source"]:
                fail("Invalid departure")
            moves[w] = (t, e["destination"])
        elif k == "arrive":
            if w not in moves or moves[w][1] != m:
                fail("Unmatched arrival")
            start, _ = moves.pop(w)
            locations[w] = m
            sample("movement", start, t, t - start)
        elif k == "fail":
            if m in failures:
                fail("Overlapping machine failures")
            pause(m, t)
            failures[m] = t
        elif k == "repair":
            if m not in failures:
                fail("Repair without failure")
            start = failures.pop(m)
            sample("repair", start, t, t - start)
            resume(m, t)
        elif k == "material":
            if type(e["quantity"]) is not int:
                fail("Material unit count required")
            stock[e["type"]] += e["quantity"]
            if stock[e["type"]] < 0:
                fail("Negative stock")
        elif k == "rework":
            parent = e["parent_visit"]
            if (
                j not in orders
                or j in packed
                or orders[j]["last"] != parent
                or parent not in visits
                or visits[parent]["order"] != j
                or not visits[parent]["done"]
                or v in known_rework
                or v in visits
            ):
                fail("Invalid rework parent")
            known_rework[v] = j
            orders[j]["last"] = v
            queued_since[j] = t
        elif k == "start":
            if (
                v in visits
                or j not in orders
                or j in packed
                or m in jobs
                or m in failures
                or assigned.get(w) != m
                or stock[e["material"]] < 1
                or (v in known_rework and known_rework[v] != j)
                or (orders[j]["last"] is not None and known_rework.get(v) != j)
            ):
                fail("Invalid visit start")
            if orders[j]["eligible"] is not None and m not in orders[j]["eligible"]:
                fail("Ineligible machine")
            stock[e["material"]] -= 1
            orders[j]["last"] = v
            visits[v] = dict(order=j, worker=w, done=False, productive=0.0, start=t)
            jobs[m] = v
            processing[m] = t
            start = queued_since.pop(j)
            sample("wait", start, t, t - start)
        elif k == "finish":
            if jobs.get(m) != v or m not in processing:
                fail("Invalid completion")
            pause(m, t)
            visits[v]["done"] = True
            del jobs[m]
            sample("processing", visits[v]["start"], t, visits[v]["productive"])
        elif k == "pack":
            if e["batch"] in batches or not isinstance(e["orders"], list) or not e["orders"]:
                fail("Invalid batch")
            batches.add(e["batch"])
            for order in e["orders"]:
                if (
                    order not in orders
                    or order in packed
                    or not visits.get(orders[order]["last"], {}).get("done")
                ):
                    fail("Invalid batch member")
                packed[order] = e["batch"]
        elif k == "ship":
            if j in shipped or packed.get(j) != e["batch"]:
                fail("Duplicate or unlinked shipment")
            shipped[j] = t
            row = orders[j]
            sample("lead", row["release"], t, t - row["release"])
            sample("tardiness", row["release"], t, max(0.0, t - row["due"]))
    if previous != -math.inf and meta.get("dedicated_repair") is True:
        unstaffed_repair_s += (end - previous) * len(failures.keys() - assigned.values())
        if unstaffed_repair_s > 0:
            warnings.add("dedicated repair coverage gap in recorded assignments")
    for m, start in failures.items():
        sample("repair", start, end, end - start, True)
    for start, _ in moves.values():
        sample("movement", start, end, end - start, True)
    for m, v in jobs.items():
        sample(
            "processing",
            visits[v]["start"],
            end,
            visits[v]["productive"] + end - processing.get(m, end),
            True,
        )
    for j, row in orders.items():
        if j not in shipped:
            sample("lead", row["release"], end, end - row["release"], True)
            sample("tardiness", row["release"], end, max(0.0, end - row["due"]), True)
    for start in queued_since.values():
        sample("wait", start, end, end - start, True)
    return dict(
        orders=orders,
        shipments=shipped,
        unfinished=len(orders) - len(shipped),
        samples=samples,
        sample_starts=sample_starts,
        warnings=sorted(warnings),
        event_count=len(seen),
        unstaffed_repair_machine_s=unstaffed_repair_s if meta.get("dedicated_repair") is True else None,
    )


def survival(durations):
    at_risk = len(durations)
    probability = 1.0
    curve = []
    completed = Counter(d for d, cens in durations if not cens)
    censored_times = Counter(d for d, cens in durations if cens)
    for t in sorted(completed.keys() | censored_times.keys()):
        deaths, censored = completed[t], censored_times[t]
        probability *= 1 - deaths / at_risk
        curve.append(
            dict(duration=t, at_risk=at_risk, completed=deaths, censored=censored, survival=probability)
        )
        at_risk -= deaths + censored
    return curve


def chronological(doc, train_end, calibration_end):
    zone = ZoneInfo(doc["metadata"]["timezone"])
    a, b, c = (seconds(t, zone) for t in (train_end, calibration_end, doc["metadata"]["observation_end"]))
    if not a < b < c:
        raise ValueError("Require chronological development, calibration and evaluation windows")
    early = replay(doc, train_end)
    cal = replay(doc, calibration_end)
    full = replay(doc)
    curves = {
        k: survival([(d, s) for kind, t, d, s in early["samples"] if kind == k])
        for k in ("processing", "repair", "movement", "lead", "tardiness", "wait")
    }
    quantiles = {
        k: {
            name: next((r["duration"] for r in curve if r["survival"] <= tail + 1e-12), None)
            for name, tail in (("p10", 0.9), ("p50", 0.5), ("p90", 0.1))
        }
        for k, curve in curves.items()
    }
    predicted = {k: qs["p50"] for k, qs in quantiles.items()}
    med = predicted["lead"]

    def assess(data, lo, hi):
        samples = [(j, row) for j, row in data["orders"].items() if lo < row["release"] <= hi]
        rows = []
        for j, row in samples:
            actual = data["shipments"].get(j)
            forecast = None if med is None else row["release"] + med
            ship_q = {q: None if d is None else row["release"] + d for q, d in quantiles["lead"].items()}
            rows.append(
                dict(
                    order=j,
                    forecast=forecast,
                    shipment_quantiles=ship_q,
                    tardiness_quantiles={
                        q: None if end is None else max(0.0, end - row["due"]) for q, end in ship_q.items()
                    },
                    observed=actual,
                    censored=actual is None,
                    predicted_tardiness=None if forecast is None else max(0.0, forecast - row["due"]),
                )
            )
        err = [
            abs(r["forecast"] - r["observed"])
            for r in rows
            if r["forecast"] is not None and not r["censored"]
        ]
        spells = {
            k: [
                (d, cens)
                for start, (kind, t, d, cens) in zip(data["sample_starts"], data["samples"], strict=True)
                if kind == k and lo < start <= t <= hi
            ]
            for k in curves
        }
        forecast = {}
        for k, items in spells.items():
            errors = [abs(d - predicted[k]) for d, cens in items if not cens and predicted[k] is not None]
            forecast[k] = dict(
                prior_median=predicted[k],
                prior_quantiles=quantiles[k],
                completed=sum(not cens for _, cens in items),
                censored=sum(cens for _, cens in items),
                mae=mean(errors) if errors else None,
            )
        return dict(
            n=len(rows),
            observed=sum(not r["censored"] for r in rows),
            predicted_and_observed=len(err),
            shipment_mae=mean(err) if err else None,
            orders=rows,
            forecasts=forecast,
            distributions={k: survival(x) for k, x in spells.items()},
        )

    return dict(
        development=curves,
        calibration=assess(cal, a, b),
        evaluation=assess(full, b, c),
        warnings=full["warnings"],
        unstaffed_repair_machine_s=full["unstaffed_repair_machine_s"],
        claim="observed replay and temporal prediction",
    )
