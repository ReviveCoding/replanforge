"""Plan G7 protocols offline or explicitly start a named research operation."""

import argparse
import json
from pathlib import Path
from .protocol import CATALOG, plan, settings, seed_registry
from .runner import assembled, run_study, analysis, read_cases, roots_for


def read(path):
    return json.loads(Path(path).read_text())


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for name in ("plan", "run", "analyze", "status"):
        p = sub.add_parser(name)
        p.add_argument(
            "stage",
            choices=list(("D0", "D1", *CATALOG["stages"], "D7"))
            if name == "plan"
            else list(CATALOG["stages"]),
        )
        p.add_argument("--split", choices=list(CATALOG["split_offsets"]), default="development")
        p.add_argument("--config", help="JSON settings overrides")
        p.add_argument(
            "--variant",
            choices=[
                "edge-screen",
                "v1-bridge",
                "timing",
                "sensitivity",
                "packing",
                "packing_rework",
                "residual",
            ],
        )
        if name == "analyze":
            p.add_argument(
                "--publish", action="store_true", help="Archive a completed analysis in both stores"
            )
    p = sub.add_parser("branches", help="D5 matched futures from a frozen D4 development or calibration arm")
    p.add_argument("--source-config", required=True)
    p.add_argument(
        "--config", required=True, help="Conditional future settings including the common fixed return time"
    )
    p.add_argument("--split", choices=["development", "calibration"], default="development")
    p.add_argument("--arm", choices=["C00", "C01", "C10", "C11"], default="C00")
    p.add_argument(
        "--source-variant", choices=["timing", "sensitivity", "packing", "packing_rework", "residual"]
    )
    p.add_argument("--reference-limit", type=int, help="D4 diagnostic: additional legal insertions per call")
    p = sub.add_parser("fit", help="Fit a residual on labelled development scenarios")
    p.add_argument("kind", choices=["mobility", "shipment", "deferral"])
    p.add_argument("input")
    p.add_argument("--penalty", type=float, required=True)
    p = sub.add_parser("calibrate", help="Freeze load-specific D5 conservative errors and random hold rates")
    p.add_argument("model")
    p.add_argument("input")
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--multiplier", type=float, required=True)
    p.add_argument("--opportunities", help="All eligible calibration calls when using an external label list")
    p = sub.add_parser("field-replay")
    p.add_argument("input")
    p.add_argument("--train-end")
    p.add_argument("--calibration-end")
    p = sub.add_parser("d1-diagnostic")
    p.add_argument("pair")
    p.add_argument("--orders")
    p = sub.add_parser("mechanisms")
    p.add_argument("input")
    p = sub.add_parser("precision")
    p.add_argument("input")
    return cli


def label_rows(data, kind):
    if isinstance(data, dict) and "anchors" in data:
        return [
            dict(seed=a["seed"], load=a["load"], **a["actions"][a["incumbent"]])
            for a in data["anchors"]
            if a["eligible"]
        ]
    if kind == "shipment" and isinstance(data, dict) and "calls" in data:
        return [row for group in data["calls"] for call in group for row in call.get("residual_rows", [])]
    return data


def main(args):
    action = args.action
    if action in ("plan", "run", "analyze", "status"):
        cfg = settings(read(args.config) if args.config else None)
        p = assembled(args.stage, args.split, cfg, args.variant)
        if action == "plan":
            if "name" in p:
                seed_registry(cfg["confirmation_n"])
                return dict(p, outputs=list(map(str, roots_for(p))), declared_seed_registry="disjoint")
            return p
        if action == "status":
            from .storage import inventory

            roots = roots_for(p)
            return dict(
                planned=len(p["cases"]),
                stores=[dict(path=str(r), parent_available=r.parent.is_dir()) for r in roots],
                **inventory(roots),
            )
        if action == "run":
            return run_study(p)
        if not args.publish:
            return analysis(p)
        from .protocol import digest, wire
        from .storage import read_union, session

        roots = roots_for(p)
        from evidence_io import write_once

        locks = read_union(roots, "protocol.json")
        if not locks:
            raise ValueError("No recorded source cohort to publish")
        stored = json.loads(next(iter(locks.values())))
        if stored["protocol"] != p:
            raise ValueError("Requested design differs from stored design")
        with session(roots, stored):
            report = analysis(p)
            if not p["cases"] or report["complete"] != len(p["cases"]):
                raise ValueError("Full scheduled cohort required for publication")
            for rel, blob in read_union(roots, "cases/*.json").items():
                for root in roots:
                    write_once(root / rel, blob)
            for root in roots:
                write_once(root / "analysis" / (digest(report) + ".json"), wire(report))
            return report
    if action in ("fit", "calibrate"):
        from .models import ridge
        from .futures import calibrate

        kind = args.kind if action == "fit" else "deferral"
        stage = "D2" if kind == "mobility" else "D4"
        split = "development" if action == "fit" else "calibration"
        seeds = {c["seed"]: c["load"] for c in plan(stage, split)["cases"]}
        data = read(args.input)
        rows = label_rows(data, kind)

        def check_loads(items):
            if any("load" in r and seeds.get(r["seed"]) != r["load"] for r in items):
                raise ValueError("Row load does not match its scheduled source seed")

        check_loads(rows)
        if action == "fit":
            return ridge(kind, rows, seeds, args.penalty)
        opportunities = None
        if isinstance(data, dict) and "anchors" in data:
            if any("opportunities" not in a for a in data["anchors"]):
                raise ValueError("Calibration needs the eligible-call features for each source scenario")
            opportunities = [r for a in data["anchors"] for r in a["opportunities"]]
            if args.opportunities:
                raise ValueError("Branch evidence already contains calibration opportunities")
        elif args.opportunities:
            opportunities = read(args.opportunities)
        else:
            raise ValueError("External calibration labels need --opportunities with all eligible calls")
        check_loads(opportunities)
        model, rates = calibrate(
            read(args.model), rows, seeds, args.threshold, args.multiplier, opportunities=opportunities
        )
        return dict(
            deferral_model=model,
            hold_frequency=rates,
            gain_threshold=args.threshold,
            uncertainty_multiplier=args.multiplier,
        )
    if action == "branches":
        p = assembled("D4", args.split, settings(read(args.source_config)), args.source_variant)
        cfg = settings(read(args.config))
        if cfg["fixed_return_s"] is None:
            raise ValueError("fixed_return_s is required")
        sources = read_cases(p)
        from .analysis import cohort

        if cohort(p, sources)[1]["complete"] != len(p["cases"]):
            raise ValueError("Incomplete source cohort")
        from .runner import offline

        return offline(p, sources, args.arm, cfg, args.reference_limit)
    if action == "field-replay":
        from .field import replay, chronological

        doc = read(args.input)
        if bool(args.train_end) != bool(args.calibration_end):
            raise ValueError("Supply both time boundaries")
        return chronological(doc, args.train_end, args.calibration_end) if args.train_end else replay(doc)
    if action == "d1-diagnostic":
        import gzip
        from .analysis import dispatch_diagnostic

        with gzip.open(args.pair, "rt") as f:
            return dispatch_diagnostic(json.load(f), read(args.orders) if args.orders else None)
    if action == "mechanisms":
        from .shipment import mechanism_rates

        data = read(args.input)
        if isinstance(data, dict):
            data = [row for group in data["calls"] for row in group]
        return mechanism_rates(data)
    if action == "precision":
        from .analysis import precision, plan_precision

        obj = read(args.input)
        if "target_halfwidth" in obj:
            return plan_precision(
                obj["differences"], obj["counts"], obj["target_halfwidth"], obj["seed"], obj["draws"]
            )
        return dict(planning_halfwidth=precision(obj["differences"], obj["counts"]))


if __name__ == "__main__":
    cli = parser()
    try:
        print(json.dumps(main(cli.parse_args()), sort_keys=True, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        cli.exit(1, f"G7: {exc}\n")
