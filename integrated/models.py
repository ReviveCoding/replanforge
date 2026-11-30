"""Observable feature contracts and a small standardized ridge residual."""

import math
from statistics import mean
from .protocol import training_seeds

FEATURES = {
    "mobility": ("repair_age", "outbound_s", "away", "packing_wait", "qualified", "rework"),
    "shipment": ("advance", "delay", "batch_peer", "expected_rework"),
    "deferral": ("projected_gain", "packing_wait", "queue_size", "high_count"),
}


def vector(kind, obs):
    x = [float(obs[k]) for k in FEATURES[kind]]
    if not all(map(math.isfinite, x)):
        raise ValueError("Non-finite features")
    return x


def ridge(kind, rows, allowed, penalty):
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("Positive ridge penalty required")
    seeds = training_seeds(rows, allowed)
    if kind == "deferral" and len(seeds) != len(rows):
        raise ValueError("Require one labelled anchor per scenario")
    xs = [vector(kind, r["observed"]) for r in rows]

    # Mobility residuals use gain (positive is better); shipment residuals use
    # loss (negative is better). Deferral targets are paired hold-minus-act gains.
    def target(row):
        if "target" in row:
            return float(row["target"])
        if kind == "deferral":
            raise ValueError("A conditional-future gain target is required")
        return float(row["observed_contrast"]) - float(row["baseline_prediction"])

    ys = [target(r) for r in rows]
    if not all(map(math.isfinite, ys)):
        raise ValueError("Non-finite target")
    mu = list(map(mean, zip(*xs)))
    scale = [math.sqrt(mean((x[j] - m) ** 2 for x in xs)) or 1.0 for j, m in enumerate(mu)]
    z = [[(v - m) / s for v, m, s in zip(x, mu, scale)] for x in xs]
    # Positive regularization makes the normal equations positive definite.
    import numpy as np

    a = np.asarray(z)
    y = np.asarray(ys)
    beta = np.linalg.solve(a.T @ a + penalty * np.eye(len(mu)), a.T @ (y - y.mean()))
    return dict(
        kind=kind,
        names=list(FEATURES[kind]),
        center=mu,
        scale=scale,
        coef=beta.tolist(),
        intercept=mean(ys),
        training_seeds=seeds,
        penalty=penalty,
    )


def predict(model, obs, kind):
    if model["kind"] != kind or tuple(model["names"]) != FEATURES[kind]:
        raise ValueError("Residual feature contract mismatch")
    total = float(model["intercept"])
    for v, m, s, b in zip(vector(kind, obs), model["center"], model["scale"], model["coef"], strict=True):
        if not s > 0:
            raise ValueError("Invalid scale")
        total += (v - m) * b / s
    if not math.isfinite(total):
        raise ValueError("Nonfinite prediction")
    return total


def residual_support(elapsed, bounds):
    lo, hi = bounds
    if not (0 <= elapsed < hi and 0 <= lo < hi < math.inf):
        raise ValueError("Outside repair distribution support")
    return max(0.0, lo - elapsed), hi - elapsed


def repair_moments(elapsed, away, bounds):
    """Fixed absence diagnostic: P(R >= away), E[(away-R)+]."""
    if not 0 <= away < math.inf:
        raise ValueError("Invalid absence duration")
    a, b = residual_support(elapsed, bounds)
    probability = max(0.0, min(1.0, (b - away) / (b - a)))
    delay = (max(0.0, away - a) ** 2 - max(0.0, away - b) ** 2) / (2 * (b - a))
    return probability, delay


def mobility_paths(elapsed, outbound, away, bounds):
    """Integrate the three settle_travel paths against the conditional uniform."""
    if not 0 <= 2 * outbound <= away < math.inf:
        raise ValueError("Absence must include both travel legs")
    a, b = residual_support(elapsed, bounds)
    arrival = min(b, max(a, outbound))
    returned = min(b, max(a, away))
    cancel = (arrival - a) / (b - a)
    loan = (returned - arrival) / (b - a)
    after = (b - returned) / (b - a)
    # Repair at arrival cancels; after starting, the worker finishes the loan.
    delay = cancel * (2 * outbound - (a + arrival) / 2) + loan * (away - (arrival + returned) / 2)
    return dict(cancel=cancel, repair_during_loan_or_return=loan, repair_after_return=after,
                expected_home_delay_s=delay)


def mobility_gain(obs, bounds, model=None):
    paths = mobility_paths(obs["repair_age"], obs["outbound_s"], obs["away"], bounds)
    started = paths["repair_during_loan_or_return"] + paths["repair_after_return"]
    gain = started * obs["target_benefit"] - paths["expected_home_delay_s"] * obs["home_cost_per_s"]
    return gain + (predict(model, obs, "mobility") if model and started > 0 else 0.0)


def qualification(matrix):
    if (
        len(matrix) != 2
        or any(
            len(row) != 3 or not all(type(x) in (int, bool) and x in (0, 1) for x in row) for row in matrix
        )
        or not all(map(any, zip(*matrix)))
    ):
        raise ValueError("Expected two workers, three covered machines, binary qualifications")
    return tuple(tuple(bool(x) for x in row) for row in matrix)


def layouts(matrix):
    base = qualification(matrix)
    return {
        f"{w}-{m}": tuple(
            tuple(v or (i, j) == (w, m) for j, v in enumerate(row)) for i, row in enumerate(base)
        )
        for w, row in enumerate(base)
        for m, v in enumerate(row)
        if not v
    }


def choose_layouts(matrix, utilization, urgent_scarcity, paired_dev_loss):
    choices = layouts(matrix)
    if not choices or set(paired_dev_loss) != set(choices):
        raise ValueError("Every equal-budget layout requires development evidence")
    return {
        "utilization": min(choices, key=lambda x: (-utilization[int(x[-1])], x)),
        "urgent": min(choices, key=lambda x: (-urgent_scarcity[int(x[-1])], x)),
        "selected": min(choices, key=lambda x: (paired_dev_loss[x], x)),
    }
