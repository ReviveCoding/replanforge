"""Read-only G7 campaign schedule checks and predeclared confirmation sizing."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from statistics import mean
from pathlib import Path

from integrated.__main__ import main as integrated_cli, parser
from integrated.analysis import cohort, contrasts_for, precision, quantile
from integrated.protocol import CATALOG, LOADS, ROOT, digest
from integrated.runner import read_cases, known_seeds
from integrated.legacy import trial

CFG = ROOT / "design/campaign_20261128"
TRIAL = trial()


def read(path):
    return json.loads(path.read_bytes())


def spec():
    protocol = read(CFG / "campaign.json")
    if hashlib.sha256(TRIAL.DESIGN_FILE.read_bytes()).hexdigest() != protocol["registered_sha256"]:
        raise ValueError("Registered D1 input differs")
    if hashlib.sha256(json.dumps(TRIAL.schedule()).encode()).hexdigest() != protocol["schedule_sha256"]:
        raise ValueError("Registered D1 schedule differs")
    catalog = ROOT / "design/integrated_protocols.json"
    if hashlib.sha256(catalog.read_bytes()).hexdigest() != protocol["catalog_sha256"]:
        raise ValueError("Integrated catalog differs")
    return protocol


def cell_plan(cell, config=None):
    _, stage, split, variant, profile = cell
    args = ["plan", stage, "--split", split]
    if config is None:
        profile = {"from_calibration": "base", "from_edge_screen": "d6"}.get(profile, profile)
        config = CFG / f"{profile}.json"
    args.extend(["--config", str(config)])
    if variant:
        args.extend(["--variant", variant])
    return integrated_cli(parser().parse_args(args))


def plans():
    s = spec()
    previous = {seed: "D1" for _, seed, _ in TRIAL.schedule()}
    history = known_seeds(TRIAL.RUNTIME)
    names = set()
    rows = []
    for cell in s["cells"]:
        key, stage, split, variant, profile = cell
        p = cell_plan(cell)
        if p["name"] in names:
            raise ValueError("Result root collision: " + p["name"])
        names.add(p["name"])
        for c in p["cases"]:
            label = (stage, split)
            if (
                previous.setdefault(c["seed"], label) != label
                or c["seed"] in history
                or c["seed"] == 969901
                or sorted(c["order"]) != sorted(p["arms"])
            ):
                raise ValueError(f"Invalid case in {key}: {c}")
        rows.append(
            dict(
                cell=key,
                stage=stage,
                split=split,
                variant=variant,
                profile=profile,
                cases=len(p["cases"]),
                arm_runs=len(p["arms"]) * len(p["cases"]),
                case_order_sha256=digest(p["cases"]),
                arms=p["arms"],
                outputs=p["outputs"],
                requires=p["requires"],
            )
        )
    return dict(campaign=s["id"], cells=rows, confirmation=s["precision"], field_ledger=s["field_ledger"])


def size_confirmation(differences, target, block, maximum, draws, seed):
    """Round to balanced blocks, then verify both widths with scenario-level draws."""
    import numpy as np

    counts = {h: len(differences[h]) for h in LOADS}
    if min(counts.values()) < 2 or len(set(counts.values())) != 1:
        raise ValueError("Balanced complete planning cohort required")
    normal = precision(differences, counts)
    if normal == 0:
        return dict(per_load=None, status="no_observed_within_load_variation")
    base = next(iter(counts.values()))
    n = max(block, block * math.ceil(base * (normal / target) ** 2 / block))
    while n <= maximum:
        rng = np.random.default_rng(seed)
        means = np.zeros(draws)
        for h in LOADS:
            x = np.asarray(differences[h])
            for start in range(0, draws, 128):
                stop = min(start + 128, draws)
                means[start:stop] += rng.choice(x, (stop - start, n)).mean(axis=1) / len(LOADS)
        ordered = sorted(means.tolist())
        empirical = (quantile(ordered, 0.975) - quantile(ordered, 0.025)) / 2
        if empirical <= target:
            return dict(
                per_load=n, empirical_halfwidth=empirical, normal_halfwidth=normal * math.sqrt(base / n)
            )
        n += max(block, block * math.ceil(n * ((empirical / target) ** 2 - 1) / block))
    return dict(per_load=None, status="reserved_seed_block_insufficient", required_at_least=n)


def residual_gate(kind, rows, stage, rule):
    from integrated.models import ridge, predict
    from integrated.protocol import plan

    cases = plan(stage, "development")["cases"]
    by_seed = {c["seed"]: c["load"] for c in cases}
    folds = {}
    for h in LOADS:
        seeds = sorted(seed for seed, load in by_seed.items() if load == h)
        folds.update({seed: i % 2 for i, seed in enumerate(seeds)})
    if any(by_seed.get(row["seed"]) != row["load"] for row in rows):
        raise ValueError("Residual labels must use this stage's development scenarios")
    scores = []
    for fold in (0, 1):
        train = [r for r in rows if folds[r["seed"]] != fold]
        test = [r for r in rows if folds[r["seed"]] == fold]
        if any({r["load"] for r in part} != set(LOADS) for part in (train, test)):
            return dict(status="insufficient_labelled_scenarios", fitted=False)
        fit = ridge(kind, train, {r["seed"] for r in train}, rule["penalty"])
        errors = defaultdict(list)
        for row in test:
            residual = row["observed_contrast"] - row["baseline_prediction"]
            pred = predict(fit, row["observed"], kind)
            errors[row["seed"]].append((residual**2, (residual - pred) ** 2))
        rmse = [
            math.sqrt(
                mean(
                    mean(mean(v[i] for v in vs) for seed, vs in errors.items() if by_seed[seed] == h)
                    for h in LOADS
                )
            )
            for i in (0, 1)
        ]
        scores.append(dict(seeds=len(errors), baseline_rmse=rmse[0], corrected_rmse=rmse[1]))
    go = all(
        x["baseline_rmse"] >= rule["minimum_uncorrected_rmse"] and x["corrected_rmse"] < x["baseline_rmse"]
        for x in scores
    )
    return dict(
        status="evaluate_residual" if go else "development_gate_not_met",
        fitted=go,
        folds=scores,
        model=ridge(kind, rows, by_seed, rule["penalty"]) if go else None,
    )


def confirmation(stage, config=None):
    s = spec()
    plan = s["precision"]
    cell = next(c for c in s["cells"] if c[0] == plan["discovery_sources"][stage])
    if cell[-1].startswith("from_") and config is None:
        raise ValueError("Supply the frozen selection config generated from development/calibration evidence")
    p = cell_plan(cell, config)
    # CLI plan supplies extra display-only fields that are absent in checkpoint protocol locks.
    for name in ("outputs", "declared_seed_registry"):
        p.pop(name)
    records = read_cases(p)
    groups, coverage = cohort(p, records)
    if not p["cases"] or coverage["complete"] != coverage["planned"]:
        return dict(
            status="missing_planning_cohort", complete=coverage["complete"], planned=coverage["planned"]
        )
    if stage == "D3":
        # A joint opportunity in a development scenario is a necessary screen
        # for the proposed dispatch-by-loan interaction, not proof of benefit.
        joint = sum(
            bool(r["arms"]["due_time_move"]["dispatch_changes"])
            and any(x["take"] for x in r["arms"]["due_time_move"]["loan_offers"])
            for r in records
        )
        if joint == 0:
            return dict(status="no_joint_opportunity_in_development", confirmation_n=None)
    weights = contrasts_for(p)
    sizes = {}
    block = 6 if len(p["arms"]) == 3 else len(p["arms"])
    for name in plan["contrasts"][stage]:
        differences = {
            h: [
                sum(w * row["arms"][a]["metrics"]["clear_loss"] for a, w in weights[name].items())
                for row in group
            ]
            for h, group in groups.items()
        }
        sizes[name] = size_confirmation(
            differences,
            plan["target_halfwidth_loss_points"],
            block,
            plan["max_per_load"],
            plan["planning_draws"],
            plan["seed"],
        )
    return dict(
        stage=stage,
        source=p["name"],
        by_contrast=sizes,
        confirmation_n=max(r["per_load"] for r in sizes.values())
        if all(r["per_load"] is not None for r in sizes.values())
        else None,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["plan", "precision"])
    cli.add_argument("--stage", choices=list(CATALOG["stages"]))
    cli.add_argument("--config", type=Path)
    args = cli.parse_args()
    if args.action == "precision" and not args.stage:
        cli.error("precision requires --stage")
    try:
        print(
            json.dumps(
                plans() if args.action == "plan" else confirmation(args.stage, args.config),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, KeyError) as exc:
        cli.exit(1, f"G7 campaign: {exc}\n")
