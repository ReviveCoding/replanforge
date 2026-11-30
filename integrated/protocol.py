import hashlib
import itertools
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "design/integrated_protocols.json").read_text())
D1 = json.loads((ROOT / "design/worker_dispatch_v1.json").read_text())
LOADS = CATALOG["loads"]


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(wire(value)).hexdigest()


def keyed(*items):
    return int(digest(items)[:16], 16)


def settings(overrides=None):
    result = CATALOG["settings"].copy()
    if overrides:
        extra = overrides.keys() - result.keys()
        if extra:
            raise ValueError(f"Unknown settings: {sorted(extra)}")
        result.update(overrides)
    if result["dispatch"] not in ("static", "due_time") or result["score_mode"] not in (
        "packing",
        "packing_rework",
    ):
        raise ValueError("Unknown dispatch or shipment scoring rule")
    for key in (
        "round_trip_s",
        "external_budget_s",
        "fixed_return_s",
        "uncertainty_multiplier",
        "delta",
        "m1",
        "m4",
        "training_hours",
    ):
        v = result[key]
        if v is not None and (not math.isfinite(v) or v < 0):
            raise ValueError(key)
    a, b = result["repair_bounds"]
    if not (0 <= a < b < math.inf and 0 < result["skill_speed"] < math.inf):
        raise ValueError("Invalid repair bounds or skill speed")
    for key in ("future_count", "bootstrap_draws", "confirmation_n", "extra_futures"):
        v = result[key]
        if v is not None and (type(v) is not int or v < (0 if key == "extra_futures" else 1)):
            raise ValueError(key)
    if result["mobility_rule"] not in (None, "eligible", "elapsed"):
        raise ValueError("mobility_rule")
    if type(result["dedicated_repair"]) is not bool:
        raise ValueError("dedicated_repair must be boolean")
    if result["qualification_matrix"] is not None:
        from .models import qualification

        qualification(result["qualification_matrix"])
    for key in ("round_trip_s", "bootstrap_draws", "extra_futures", "future_count"):
        if result[key] is None:
            raise ValueError(f"{key} cannot be null")
    if result["rework_probability"] is not None and not 0 <= result["rework_probability"] <= 1:
        raise ValueError("Expected rework probability is outside [0,1]")
    if result["gain_threshold"] is not None and not math.isfinite(result["gain_threshold"]):
        raise ValueError("Nonfinite deferral threshold")
    mix = result["load_weights"]
    if mix is not None and (
        set(mix) != set(LOADS)
        or any(not math.isfinite(v) or v < 0 for v in mix.values())
        or not math.isclose(sum(mix.values()), 1.0, abs_tol=1e-12)
    ):
        raise ValueError("load_weights must give three nonnegative shares summing to one")
    bounds = result["incomplete_loss_bounds"]
    if bounds is not None and (len(bounds) != 2 or not 0 <= bounds[0] <= bounds[1] < math.inf):
        raise ValueError("Invalid bounds for missing arm final loss")
    return result


def plan(stage, split="development", overrides=None, *, arms_override=None):
    cfg = settings(overrides)
    if stage == "D1":
        from . import legacy

        return dict(stage=stage, protocol=D1, cases=legacy.trial().schedule(), command="./g7.sh run")
    if stage in ("D0", "D7"):
        return dict(
            stage=stage,
            cases=[],
            command="./g7.sh storage-check" if stage == "D0" else "field-replay",
            requires=[] if stage == "D0" else ["field ledger, units, timezone and chronological cutoffs"],
        )
    spec = CATALOG["stages"][stage]
    n = CATALOG["replicates_per_load"] if split != "confirmation" else cfg["confirmation_n"]
    missing = []
    if n is None:
        missing.append("confirmation_n")
    elif n > 1000:
        raise ValueError("Scenario count exceeds the reserved seed block")
    required = {
        "D2": [],
        "D3": ["mobility_rule"],
        "D4": ["external_budget_s"],
        "D5": ["deferral_model", "gain_threshold", "uncertainty_multiplier", "hold_frequency"],
        "D6": ["qualification_matrix", "placements"],
    }[stage]
    if split == "aa":
        required = {"D4": ["external_budget_s"], "D6": ["qualification_matrix"]}.get(stage, [])
    if stage == "D4" and split != "aa" and cfg["score_mode"] == "packing_rework":
        required.append("rework_probability")
    missing.extend(k for k in required if cfg[k] is None)
    arms = (arms_override or spec["arms"]) if split != "aa" else ["A", "A_repeat"]
    cases = []
    for h, load in enumerate(LOADS):
        start = spec["first"] + CATALOG["split_offsets"][split] + h * 1000
        rng = random.Random(keyed(CATALOG["order_seed"], stage, split, load))
        # Three arms use every permutation twice in twelve scenarios. Larger
        # designs use randomly relabelled Latin blocks to balance arm positions.
        orders = []
        while len(orders) < (n or 0):
            labels = arms.copy()
            rng.shuffle(labels)
            block = (
                list(itertools.permutations(labels))
                if len(arms) == 3
                else [labels[k:] + labels[:k] for k in range(len(labels))]
            )
            rng.shuffle(block)
            orders.extend(block)
        for i in range(n or 0):
            cases.append(dict(load=load, seed=start + i, order=list(orders[i])))
    random.Random(keyed(stage, split, CATALOG["order_seed"])).shuffle(cases)
    name = spec["name"]
    version = spec.get("version", CATALOG["version"])
    if stage == "D6" and cfg["mobility_rule"]:
        name += "_mobility_v2"
        version = CATALOG["stages"]["D2"]["version"]
    return dict(
        stage=stage,
        name=name + "_" + split,
        split=split,
        arms=arms,
        cases=cases,
        settings=cfg,
        requires=missing,
        solver_limit_s=0.065,
        bootstrap_seed=CATALOG["bootstrap_seed"],
        version=version,
    )


def check_disjoint(groups):
    used = {}
    for name, seeds in groups.items():
        for seed in seeds:
            if seed in used:
                raise ValueError(f"Scenario seed {seed} reused by {used[seed]} and {name}")
            used[seed] = name
    return used


def seed_registry(confirmation_n=None):
    groups = {
        "registered": [x + i for x in D1["loads"].values() for i in range(D1["pairs_per_load"])],
        "non-study": [969901, 900001],
    }
    # Inclusive cohort bounds in the pinned English reproduction guide, section 2.
    ranges = [
        (101, 112),
        (701, 720),
        (2101, 2132),
        (6101, 6164),
        (8101, 8196),
        (9101, 9164),
        (10101, 10420),
        (50001, 50192),
        (52001, 52192),
        (54001, 54192),
        (56001, 56064),
        (58001, 58064),
        (710001, 710100),
        (720001, 720400),
        (730001, 730500),
        (740001, 740064),
        (750001, 750064),
        (760001, 760032),
        (761001, 761032),
        (762001, 762032),
        (770001, 770024),
        (771001, 771024),
        (772001, 772024),
        (780001, 780032),
        (781001, 781064),
        (782001, 782096),
        (790001, 790016),
        (791001, 791016),
        (792001, 792016),
    ]
    groups["historical"] = [s for low, high in ranges for s in range(low, high + 1)]
    for stage in CATALOG["stages"]:
        for split in CATALOG["split_offsets"]:
            p = plan(stage, split, {"confirmation_n": confirmation_n})
            groups[p["name"]] = [r["seed"] for r in p["cases"]]
    return check_disjoint(groups)


def training_seeds(rows, allowed, excluded=()):
    seeds = {r["seed"] for r in rows}
    if not seeds or not seeds <= set(allowed) or seeds.intersection(excluded):
        raise ValueError("Missing or overlapping source scenario split")
    return sorted(seeds)
