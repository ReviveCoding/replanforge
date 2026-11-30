"""Conditional futures share exogenous inputs across one-decision branches."""

import copy
import math
import random
from dataclasses import replace
from statistics import NormalDist, mean, stdev
from types import SimpleNamespace
from .protocol import keyed, training_seeds
from .models import predict


def feature_view(p, raw, rec):
    baseline = raw.get("proposal_score")
    return dict(
        projected_gain=(raw["old_score"] if baseline is None else baseline) - rec["proposal_score"],
        packing_wait=max(0.0, p.now - p.ready[0][1]) if p.ready else 0.0,
        queue_size=sum(len(a.queue) for a in p.machines),
        high_count=sum(p.jobs[j].weight == 4 for a in p.machines for j in a.queue),
    )


def conditional_shop(prefix, draw_seed):
    from base import Scenario, Job, observed_rate, fixed_hash

    p = copy.deepcopy(prefix)
    jobs = list(p.original.jobs[: p.next_job])
    observed_until = min(38.0, 2 * math.floor((p.now + 1e-8) / 2)) if p.now < 38 else 38.0
    visible = SimpleNamespace(now=observed_until, jobs={j.id: j for j in jobs})
    rate, post = observed_rate(visible)
    arrival = random.Random(keyed(draw_seed, "arrivals"))
    marks = random.Random(keyed(draw_seed, "marks"))
    rising = post is not None and arrival.random() < post
    segments = (
        [(38.0, rate)]
        if post is None
        else [(19.0, 0.82 if rising else 1.45), (38.0, 1.45 if rising else 0.82)]
    )
    t = observed_until
    for stop, hz in segments:
        if stop <= t:
            continue
        while True:
            t += arrival.expovariate(hz)
            if t > stop:
                break
            mask = marks.choice(((0, 1), (0, 2), (1, 2), (0, 1, 2)))
            service = marks.uniform(1.35, 2.8)
            times = tuple(
                round(service * marks.uniform(0.8, 1.32), 5) if m in mask else 0.0 for m in range(3)
            )
            w = marks.choices([1, 2, 4], [5, 3, 2])[0]
            due = t + min(x for x in times if x) * marks.uniform(1.25, 3.1) + marks.uniform(0.2, 2.0)
            jobs.append(Job(len(jobs), t, due, w, times))
        t = stop
    life, repair = [], []
    p.real = {}
    normal = NormalDist()
    for m, a in enumerate(p.machines):
        rng = random.Random(keyed(draw_seed, "machine", m))
        count = a.cycle + max(48, len(jobs) * 2)
        ls = [rng.uniform(*((4.0, 11.0) if i == 0 else (8.0, 17.0))) for i in range(count)]
        lo, hi = p.cfg["repair_bounds"]
        rs = [rng.uniform(lo, hi) for _ in range(count)]
        if a.down:
            e = p.now - p.repair_start[m]
            ls[a.cycle] = a.age
            rs[a.cycle] = rng.uniform(max(lo, e), hi)
            a.repair_at = p.now + rs[a.cycle] - e
        else:
            lower, upper = (4.0, 11.0) if a.cycle == 0 else (8.0, 17.0)
            ls[a.cycle] = rng.uniform(max(a.age, lower), upper)
        life.append(ls)
        repair.append(rs)
        if a.active is not None:
            j = a.active
            nominal = p.jobs[j].times[m]
            q = normal.cdf((math.log(a.service / nominal) + 0.02) / 0.2) if a.service else 0.0
            u = min(1.0 - 1e-15, max(1e-15, q + (1 - q) * rng.random()))
            vals = list(p.jobs[j].times)
            vals[m] = max(
                math.nextafter(a.service, math.inf), nominal * math.exp(0.2 * normal.inv_cdf(u) - 0.02)
            )
            p.real[j] = tuple(vals)
    p.original = Scenario(prefix.original.load, draw_seed, jobs, life, repair)
    p.scenario = Scenario(
        prefix.original.load,
        draw_seed,
        [replace(j, release=min(38.0, math.ceil(j.release / 2) * 2)) for j in jobs],
        life,
        repair,
    )
    p.n = len(jobs)
    p.fail_quality = {
        j.id: (
            p.rework_id(j.id) in p.jobs
            if j.id in p.finished
            else fixed_hash("yield", draw_seed, j.id) / 2**64 < 0.12
        )
        for j in jobs
    }
    return p


def common_branches(prefix, actions, seed, draws, generate, continue_one, *, extra=0):
    if "hold" not in actions or len(actions) < 2 or draws < 1:
        raise ValueError("Need hold and an intervention")
    results = []

    def extend(stop):
        for i in range(len(results), stop):
            future_seed = keyed("conditional", seed, i)
            future = generate(prefix, future_seed)
            losses = {a: continue_one(copy.deepcopy(future), record) for a, record in actions.items()}
            results.append(dict(draw=i, future_seed=future_seed, losses=losses))

    extend(draws)
    winners = {min(r["losses"], key=r["losses"].get) for r in results}
    if len(winners) > 1 and extra:
        extend(draws + extra)
    return results


def labels(draws, action):
    gains = [r["losses"]["hold"] - r["losses"][action] for r in draws]
    return dict(
        target=mean(gains),
        se=stdev(gains) / math.sqrt(len(gains)) if len(gains) > 1 else None,
        futures=len(gains),
    )


def defer(arm, obs, cfg, load, seed, call):
    if arm == "incumbent":
        return False
    if arm == "frequency":
        rate = cfg["hold_frequency"][load]
        if not 0 <= rate <= 1:
            raise ValueError("Invalid control frequency")
        return keyed("hold", load, seed, call) / 2**64 < rate
    model = cfg["deferral_model"]
    if seed in model["training_seeds"] or seed in model.get("calibration_seeds", []):
        raise ValueError("Deferral evaluation overlaps model data")
    gain = predict(model, obs, "deferral")
    if arm == "conservative":
        gain -= cfg["uncertainty_multiplier"] * model["calibrated_error"][load]
    return gain <= cfg["gain_threshold"]


def calibrate(model, rows, allowed, threshold, multiplier, *, opportunities=None):
    if not math.isfinite(threshold) or not 0 <= multiplier < math.inf:
        raise ValueError("Declare finite cutoff and nonnegative uncertainty multiplier")
    ids = training_seeds(rows, allowed, model["training_seeds"])
    if len(ids) != len(rows):
        raise ValueError("Require one labelled anchor per calibration scenario")
    opportunities = rows if opportunities is None else opportunities
    population_seeds = training_seeds(opportunities, allowed, model["training_seeds"])
    if set(ids) != set(population_seeds):
        raise ValueError("Calibration anchor and opportunity scenarios differ")
    if opportunities is not rows:
        if len({(r["seed"], r["call"]) for r in opportunities}) != len(opportunities):
            raise ValueError("Duplicate calibration call")
    errors = {}
    rates = {}
    for load in ("moderate", "transition", "heavy"):
        group = [r for r in rows if r["load"] == load]
        if not group:
            raise ValueError("Missing calibration load " + load)
        predicted = [predict(model, r["observed"], "deferral") for r in group]
        errors[load] = math.sqrt(mean((y - r["target"]) ** 2 for y, r in zip(predicted, group)))
        population = [r for r in opportunities if r["load"] == load]
        if not population:
            raise ValueError("Missing eligible opportunities for " + load)
        rates[load] = mean(
            predict(model, r["observed"], "deferral") - multiplier * errors[load] <= threshold
            for r in population
        )
    return dict(
        model,
        calibrated_error=errors,
        calibration_seeds=sorted(set(ids) | set(population_seeds)),
        calibration_rule=dict(threshold=threshold, multiplier=multiplier, hold_frequency=rates.copy()),
        eligible_calls={h: sum(r["load"] == h for r in opportunities) for h in rates},
    ), rates
