"""Recompute the registered displaced-job comparison from the paired scenario rows."""
import csv
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    protocol = json.loads((ROOT / "records/displaced/design.json").read_text())
    loads = protocol["loads"]
    low, high = protocol["seeds"]
    seeds = list(range(low, high + 1))
    cases = {}
    with (ROOT / "reference/displaced_jobs.csv").open(newline="") as data:
        for row in csv.DictReader(data):
            key = row["load"], int(row["seed"])
            if key in cases:
                raise ValueError(f"Repeated scenario {key}")
            cases[key] = float(row["simple_loss"]), float(row["combined_loss"])
    if set(cases) != {(load, seed) for load in loads for seed in seeds}:
        raise ValueError("Scenario rows differ from the registered cohort")
    means = []
    draws = protocol["bootstrap_draws"]
    bootstrap = np.zeros(draws)
    for index, load in enumerate(loads):
        values = np.array([cases[load, seed] for seed in seeds])
        means.append(values.mean(axis=0))
        delta = values[:, 1] - values[:, 0]
        n = len(delta)
        rng = np.random.default_rng(np.random.SeedSequence([protocol["bootstrap_seed"], index, n]))
        for start in range(0, draws, 256):
            stop = min(start + 256, draws)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=stop - start)
            bootstrap[start:stop] += (weights @ delta) / (n * len(loads))
    simple, combined = np.mean(means, axis=0)
    family = len(protocol["family"]) * len(protocol["joint_metrics"])
    tail = 0.05 / (2 * family)
    lo, hi = np.quantile(bootstrap, [tail, 1 - tail])
    with (ROOT / "records/displaced/results/primary_crosscheck.csv").open(newline="") as data:
        target, = [r for r in csv.DictReader(data) if r["arm"] == "combined" and r["metric"] == "operation_loss"]
    reference = json.loads((ROOT / "reference/expected/recomputed.json").read_text())["historical"]["displaced"]
    for observed, expected in [(simple, reference["simple"]), (combined, reference["combined"]),
                               (combined - simple, target["delta"]), (lo, target["bootstrap_lo"]),
                               (hi, target["bootstrap_hi"])]:
        if not math.isclose(observed, float(expected), rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Archived result differs: {observed} versus {expected}")
    print(json.dumps(dict(paired_scenarios=len(cases), simple=simple, combined=combined,
                          difference=combined - simple, adjusted_interval=[lo, hi],
                          bootstrap_draws=draws)))


if __name__ == "__main__":
    main()
