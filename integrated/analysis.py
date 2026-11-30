"""Paired estimation on complete original scenarios, including factorial contrasts."""

from collections import Counter
import math
import random
from statistics import mean, stdev
from .protocol import LOADS

CONTRASTS = {
    "D2": {
        "elapsed-eligible": {"elapsed": 1, "eligible": -1},
        "elapsed-retain": {"elapsed": 1, "retain": -1},
        "eligible-retain": {"eligible": 1, "retain": -1},
    },
    "D3": {
        "static_move-retain": {"static_move": 1, "static_retain": -1},
        "due_time_move-retain": {"due_time_move": 1, "due_time_retain": -1},
        "dispatch_at_retain": {"due_time_retain": 1, "static_retain": -1},
        "dispatch_at_move": {"due_time_move": 1, "static_move": -1},
        "due_time_move-static_retain": {"due_time_move": 1, "static_retain": -1},
        "interaction": {"due_time_move": 1, "due_time_retain": -1, "static_move": -1, "static_retain": 1},
    },
    "D4": {
        "combined": {"C11": 1, "C00": -1},
        "search": {"C10": 1, "C00": -1},
        "score": {"C01": 1, "C00": -1},
        "interaction": {"C11": 1, "C10": -1, "C01": -1, "C00": 1},
    },
    "D5": {a + "-incumbent": {a: 1, "incumbent": -1} for a in ("mean", "conservative", "frequency")},
    "D6": {
        a + "-untrained": {a: 1, "untrained": -1}
        for a in ("utilization", "urgent", "selected", "fully_qualified")
    },
}
CONTRASTS["D5"]["conservative-frequency"] = {"conservative": 1, "frequency": -1}
PRIMARY = {
    "D2": "elapsed-eligible",
    "D3": "interaction",
    "D4": "combined",
    "D5": "conservative-frequency",
    "D6": "selected-untrained",
}


def original_metrics(orders, ship, horizon=42.0):
    by = {}
    finish = {}
    counts = Counter()
    tard = Counter()
    for j in orders:
        if j.id in by:
            raise ValueError("Duplicate original")
        end = ship.get(j.id)
        if end is not None and (not math.isfinite(end) or end < j.release):
            raise ValueError("Invalid shipment")
        at = min(end, horizon) if end is not None else horizon
        at42 = (
            (
                j.weight * max(0.0, at - j.due)
                + 0.05 * (at - j.release)
                + (6 * j.weight if end is None or end > horizon else 0.0)
            )
            if j.release <= horizon
            else 0.0
        )
        by[j.id] = (j.weight, at42)
        counts[j.weight] += 1
        if end is not None:
            late = max(0.0, end - j.due)
            tard[j.weight] += late
            finish[j.id] = j.weight * late + 0.05 * (end - j.release)
    if set(ship) - by.keys():
        raise ValueError("Unknown original shipment")
    return dict(
        clear_loss=sum(finish.values()) if len(finish) == len(by) else None,
        operation_loss=sum(v for _, v in by.values()),
        loss_w4=sum(v for w, v in by.values() if w == 4),
        jobs={str(w): counts[w] for w in (1, 2, 4)},
        tard={str(w): tard[w] for w in (1, 2, 4)},
        unshipped=len(by) - len(finish),
        last_shipment=max(ship.values(), default=None),
    )


def quantile(values, q):
    values = sorted(values)
    h = (len(values) - 1) * q
    i = int(h)
    return values[i] + (h - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def tail5(values):
    ordered = sorted(values, reverse=True)
    mass = 0.05 * len(values)
    if not ordered:
        return None
    whole = int(mass)
    return (sum(ordered[:whole]) + (mass - whole) * ordered[min(whole, len(ordered) - 1)]) / mass


def cohort(protocol, records, attempts=None):
    cases = protocol["cases"]
    arms = protocol["arms"]
    planned_order = {(x["load"], x["seed"]): x["order"] for x in cases}
    expected = set(planned_order)
    if len(expected) != len(cases):
        raise ValueError("Duplicated scheduled case")
    groups = {k: [] for k in LOADS}
    seen = set()
    counts = Counter()
    for rec in records:
        key = (rec["load"], rec["seed"])
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicated scenario")
        if rec.get("order") != planned_order[key]:
            raise ValueError("Scenario arm order differs")
        for field in ("scene_sha256", "physical_scene_sha256"):
            hashes = {row[field] for row in rec["arms"].values() if field in row}
            if len(hashes) > 1:
                raise ValueError("Different exogenous scene across arms")
        seen.add(key)
        if set(rec["arms"]) - set(arms):
            raise ValueError("Unexpected arm")
        complete = True
        for arm in arms:
            row = rec["arms"].get(arm, {})
            status = row.get("status", "missing")
            counts[status] += 1
            if status != "complete" or row["metrics"]["clear_loss"] is None:
                complete = False
        if complete:
            groups[key[0]].append(rec)
    counts["missing"] += len(expected - seen) * len(arms)
    out = dict(
        planned=len(cases),
        complete=sum(map(len, groups.values())),
        arm_denominator=dict(counts),
        attempts=attempts,
        contrasts=None,
    )
    for rows in groups.values():
        rows.sort(key=lambda r: r["seed"])
    return groups, out


def contrasts_for(protocol):
    arms = protocol["arms"]
    contrast = (
        {"A_repeat-A": {"A_repeat": 1, "A": -1}}
        if arms == ["A", "A_repeat"]
        else dict(CONTRASTS[protocol["stage"]])
    )
    if "elapsed_analytic" in arms:
        contrast["residual-analytic"] = {"elapsed": 1, "elapsed_analytic": -1}
    if "C11_analytic" in arms:
        contrast["residual-analytic"] = {"C11": 1, "C11_analytic": -1}
    return contrast


def confirmation_family(protocol):
    family = protocol["settings"]["confirm_contrasts"]
    if family is None:
        return [PRIMARY[protocol["stage"]]]
    if (
        not isinstance(family, list)
        or not family
        or len(family) != len(set(family))
        or not set(family) <= contrasts_for(protocol).keys()
    ):
        raise ValueError("Invalid prespecified confirmatory family")
    return family


def summarize(protocol, records, attempts=None):
    groups, out = cohort(protocol, records, attempts)
    arms = protocol["arms"]
    contrast = contrasts_for(protocol)
    if out["complete"] != out["planned"] or not all(groups.values()):
        out["primary_status"] = "incomplete_cohort" if out["planned"] else "no_scheduled_cases"
        bounds = protocol["settings"].get("incomplete_loss_bounds")
        out["clear_loss_sensitivity"] = None
        if bounds and out["planned"]:
            by_case = {(r["load"], r["seed"]): r["arms"] for r in records}
            intervals = {}
            for name, weights in contrast.items():
                loads = []
                for h in LOADS:
                    sums = [0.0, 0.0]
                    n = 0
                    for c in protocol["cases"]:
                        if c["load"] != h:
                            continue
                        n += 1
                        for arm, w in weights.items():
                            row = by_case.get((h, c["seed"]), {}).get(arm, {})
                            val = (
                                row.get("metrics", {}).get("clear_loss")
                                if row.get("status") == "complete"
                                else None
                            )
                            lower, higher = bounds if val is None else (val, val)
                            sums[0] += min(w * lower, w * higher)
                            sums[1] += max(w * lower, w * higher)
                    if n:
                        loads.append([v / n for v in sums])
                intervals[name] = list(map(mean, zip(*loads))) if len(loads) == len(LOADS) else None
            out["clear_loss_sensitivity"] = dict(assumed_missing_arm_loss=bounds, contrast_bounds=intervals)
        return out

    def table(sample):
        values = {}
        for arm in arms:
            sub = [[r["arms"][arm]["metrics"] for r in g] for g in sample]
            v = {
                key: mean(mean(s[key] for s in g) for g in sub)
                for key in ("clear_loss", "operation_loss", "last_shipment")
            }
            # Planned equal sample sizes per load give equal scenario mass.
            v["absolute_w4_tail"] = tail5([x["loss_w4"] for g in sub for x in g])
            for w in ("1", "2", "4"):
                fractions = [(sum(x["tard"][w] for x in g), sum(x["jobs"][w] for x in g)) for g in sub]
                v["tard_w" + w] = mean(n / d for n, d in fractions) if all(d for n, d in fractions) else None
            values[arm] = v
        return values

    sample = [groups[k] for k in LOADS]
    if len(set(map(len, sample))) != 1:
        raise ValueError("Expected balanced loads for absolute tail")

    def deltas(v):
        return {
            name: {
                k: sum(c * v[a][k] for a, c in weights.items())
                if all(v[a][k] is not None for a in weights)
                else None
                for k in v[arms[0]]
            }
            for name, weights in contrast.items()
        }

    levels = table(sample)
    out["arms"] = levels
    out["contrasts"] = deltas(levels)
    out["by_load_clear_loss"] = {
        h: {
            name: mean(
                sum(w * r["arms"][a]["metrics"]["clear_loss"] for a, w in weights.items()) for r in groups[h]
            )
            for name, weights in contrast.items()
        }
        for h in LOADS
    }
    mix = protocol["settings"].get("load_weights")
    if mix:
        out["demand_weighted_clear_loss"] = {
            name: sum(mix[h] * out["by_load_clear_loss"][h][name] for h in LOADS) for name in contrast
        }
    rng = random.Random(protocol.get("bootstrap_seed", 2751168))
    draws = [
        deltas(table([rng.choices(g, k=len(g)) for g in sample]))
        for _ in range(protocol["settings"]["bootstrap_draws"])
    ]
    out["intervals"] = {}
    for name, row in out["contrasts"].items():
        out["intervals"][name] = {}
        for k in row:
            vals = [d[name][k] for d in draws]
            out["intervals"][name][k] = (
                [quantile(vals, 0.025), quantile(vals, 0.975)] if all(v is not None for v in vals) else None
            )
    if protocol["split"] == "confirmation":
        family = confirmation_family(protocol)
        alpha = 0.05 / (2 * len(family))
        out["confirmation_intervals"] = {}
        for name in family:
            bounds = {}
            for metric in ("clear_loss", "tard_w1", "absolute_w4_tail"):
                values = [d[name][metric] for d in draws]
                bounds[metric] = (
                    [quantile(values, alpha), quantile(values, 1 - alpha)]
                    if all(v is not None for v in values)
                    else None
                )
            out["confirmation_intervals"][name] = bounds
        out["confirmation_family"] = dict(contrasts=family, method="Bonferroni across contrasts", alpha=0.05)
    return out


def precision(differences, counts):
    if any(len(differences[k]) < 2 or counts[k] < 1 for k in LOADS):
        return None
    return 1.96 * math.sqrt(sum(stdev(differences[k]) ** 2 / counts[k] for k in LOADS) / 9)


def adoption(intervals, cfg, integrity):
    keys = ("delta", "m1", "m4")
    if any(cfg[k] is None for k in keys):
        return "unconfigured_margins"
    if (
        not integrity
        or not intervals
        or any(intervals.get(k) is None for k in ("clear_loss", "tard_w1", "absolute_w4_tail"))
    ):
        return "inconclusive"
    return (
        "eligible"
        if intervals["clear_loss"][1] < -cfg["delta"]
        and intervals["tard_w1"][1] <= cfg["m1"]
        and intervals["absolute_w4_tail"][1] <= cfg["m4"]
        else "hold"
    )


def policy_adoption(protocol, report, counts):
    if protocol["split"] != "confirmation":
        return "exploratory"
    cfg = protocol["settings"]
    family = confirmation_family(protocol)
    if protocol["stage"] == "D3":
        contrasts = contrasts_for(protocol)
        # Only an explicitly scheduled candidate (+1) versus baseline (-1)
        # compares deployable arms. An interaction still gets its own interval.
        family = [k for k in (cfg["confirm_contrasts"] or [])
                  if sorted(contrasts[k].values()) == [-1, 1]]
        if not family:
            return "unspecified_direct_contrast"
    if not report["contrasts"]:
        return dict.fromkeys(family, "inconclusive")
    intact = not counts["unresolved"] and not counts["failed"]
    return {k: adoption(report["confirmation_intervals"][k], cfg, intact) for k in family}


def dispatch_diagnostic(pair, orders=None):
    a, b = (pair["arms"][k] for k in ("static", "due_time"))
    changes = b.get("dispatch_changes", [])
    old, new = a.get("customer_completions"), b.get("customer_completions")
    shipments = (
        None
        if old is None or new is None
        else [
            dict(order=i, change=y - x, after42=max(y - 42, 0) - max(x - 42, 0))
            for i, (x, y) in enumerate(zip(old, new, strict=True))
        ]
    )
    calls = zip(a.get("calls", []), b.get("calls", []), strict=True)
    first = next(
        (
            i
            for i, (x, y) in enumerate(calls)
            if any(
                x.get(k) != y.get(k)
                for k in (
                    "snapshot",
                    "snapshot_up",
                    "snapshot_lag",
                    "disturbed",
                    "active_id",
                    "proposal",
                    "result",
                    "selection",
                )
            )
        ),
        None,
    )
    post = None
    if all({"clear_loss", "operation_loss"} <= set(arm.get("summary", {})) for arm in (a, b)):
        post = (
            b["summary"]["clear_loss"]
            - b["summary"]["operation_loss"]
            - a["summary"]["clear_loss"]
            + a["summary"]["operation_loss"]
        )
    if orders is not None and shipments is not None:
        if [j["id"] for j in orders] != list(range(len(shipments))):
            raise ValueError("Original order IDs differ")
        from_orders = 0.0
        for j, row, x, y in zip(orders, shipments, old, new, strict=True):

            def costs(t):
                def loss(end):
                    return j["weight"] * max(0.0, end - j["due"]) + 0.05 * (end - j["release"])

                return loss(t), loss(min(t, 42.0)) + 6 * j["weight"] * (t > 42.0)

            cx, hx = costs(x)
            cy, hy = costs(y)
            row.update(
                clear_loss_change=cy - cx, loss42_change=hy - hx, post42_loss_change=(cy - cx) - (hy - hx)
            )
            from_orders += row["post42_loss_change"]
        if post is not None and not math.isclose(post, from_orders, abs_tol=1e-6):
            raise ValueError("Order metadata disagrees with registered loss summaries")
        post = from_orders
    return dict(
        first_rule_change=next(iter(changes), None),
        first_different_recorded_call=first,
        shipment_changes=shipments,
        post42_loss_change=post,
        attribution="unobserved",
        post42_exposure_unit="seconds",
    )


def plan_precision(differences, counts, target, seed, draws):
    if target <= 0 or draws < 1:
        raise ValueError("Positive half-width and resample count required")
    width = precision(differences, counts)
    if width is None:
        return dict(status="insufficient_development_pairs")
    n = {h: max(2, math.ceil(counts[h] * (width / target) ** 2)) for h in LOADS}
    rng = random.Random(seed)
    means = [mean(mean(rng.choices(differences[h], k=n[h])) for h in LOADS) for _ in range(draws)]
    return dict(
        normal_halfwidth=width,
        suggested=n,
        empirical_width=quantile(means, 0.975) - quantile(means, 0.025),
        target_halfwidth=target,
    )


def first_shipment_change(base, other):
    if len(base) != len(other):
        raise ValueError("Original customer denominators differ")
    changed = [(min(x, y), i, x, y) for i, (x, y) in enumerate(zip(base, other)) if abs(y - x) > 1e-8]
    if not changed:
        return None
    _, j, x, y = min(changed)
    return dict(order=j, reference=x, candidate=y, change_s=y - x)


def holm(pvalues):
    ranked = sorted(pvalues, key=pvalues.get)
    previous = 0.0
    adjusted = {}
    for i, k in enumerate(ranked):
        if not 0 <= pvalues[k] <= 1:
            raise ValueError("Invalid p-value")
        previous = max(previous, min(1.0, (len(ranked) - i) * pvalues[k]))
        adjusted[k] = previous
    return adjusted
