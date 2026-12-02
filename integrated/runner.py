"""Explicit research entry points. Module import and protocol planning are read-only."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from .analysis import summarize, policy_adoption, quantile, first_shipment_change, cohort, confirmation_family
from .legacy import trial
from .shipment import changed_at_return
from .protocol import ROOT, LOADS, CATALOG, plan, seed_registry, digest
from .storage import session, checkpoint, inventory, read_union


def roots_for(p):
    t = trial()
    return (t.RESULTS.parent / p["name"], t.MIRROR.parent / p["name"])


def solver_slot():
    return trial().host_solver_slot()


def assembled(stage, split, cfg, variant=None):
    if variant in ("packing", "packing_rework"):
        if stage != "D4":
            raise ValueError("Packing comparisons belong to D4")
        cfg = dict(cfg, score_mode=variant)
    analytic = {"D2": "elapsed_analytic", "D4": "C11_analytic"}.get(stage)
    residual_arms = (
        [*CATALOG["stages"][stage]["arms"], analytic] if variant == "residual" and analytic else None
    )
    p = plan(stage, split, cfg, arms_override=residual_arms)
    if stage not in CATALOG["stages"]:
        return p
    if variant:
        if variant == "edge-screen" and stage == "D6" and split == "development":
            from .models import layouts

            if cfg["qualification_matrix"] is not None:
                arms = ["untrained", *["edge_" + k for k in layouts(cfg["qualification_matrix"])]]
                if len(arms) < 2:
                    raise ValueError("No trainable qualification edge")
                p["arms"] = arms
                for case in p["cases"]:
                    i = case["seed"] % len(arms)
                    case["order"] = arms[i:] + arms[:i]
            p["requires"] = [x for x in p["requires"] if x != "placements"]
        elif variant == "v1-bridge" and stage == "D2" and split == "development":
            p["arms"] = ["retain_v1", "retain_v2"]
            for case in p["cases"]:
                case["order"] = p["arms"] if case["seed"] % 2 else p["arms"][::-1]
        elif variant == "timing" and cfg["fixed_return_s"] is None:
            p["requires"].append("fixed_return_s")
        elif variant == "residual":
            model = {"D2": "mobility_residual", "D4": "shipment_residual"}.get(stage)
            if model is None:
                raise ValueError("Residual comparisons belong to D2 or D4")
            if cfg[model] is None:
                p["requires"].append(model)
        elif variant not in ("timing", "sensitivity", "packing", "packing_rework"):
            raise ValueError("Unsupported variant")
        p["name"] += "_" + variant + "_" + digest(cfg)[:12]
    if stage == "D6" and split == "development" and variant != "edge-screen":
        p["requires"].append("independent split for selected placements (use edge-screen on development)")
    p["variant"] = variant
    if split == "confirmation":
        confirmation_family(p)
    return p


def known_seeds(runtime):
    # All named historical seed archives, plus the ranges specified in the source protocols.
    import re

    registry = ROOT / "reference/historical-seeds.json"
    seeds = set(json.loads(registry.read_text()))
    for f in (runtime / "records").rglob("*.gz"):
        m = re.match(r"(?:moderate|transition|heavy|repair|urgent)_(\d+)(?:\D|$)", f.name)
        if m:
            seeds.add(int(m.group(1)))
    return seeds


def validate_run(p, t):
    if p["requires"]:
        raise ValueError("Unconfigured: " + ", ".join(p["requires"]))
    cfg = p["settings"]
    registry = seed_registry(cfg["confirmation_n"])
    planned = {x["seed"] for x in p["cases"]}
    if planned & known_seeds(t.RUNTIME):
        raise ValueError("Historical seed collision")
    canonical = CATALOG["stages"][p["stage"]]["name"] + "_" + p["split"]
    if any(registry.get(s) != canonical for s in planned):
        raise ValueError("Unexpected split")
    for key in ("mobility_residual", "shipment_residual", "deferral_model"):
        model = cfg[key]
        if model:
            source = "D2" if key == "mobility_residual" else "D4"
            training = set(model["training_seeds"])
            calibration = set(model.get("calibration_seeds", []))
            if (
                not training
                or not training <= {x["seed"] for x in plan(source, "development")["cases"]}
                or not calibration <= {x["seed"] for x in plan(source, "calibration")["cases"]}
                or planned.intersection(training | calibration)
            ):
                raise ValueError("Fitted model intersects evaluation or has an unapproved source split")
            from .models import FEATURES, predict

            kind = {
                "mobility_residual": "mobility",
                "shipment_residual": "shipment",
                "deferral_model": "deferral",
            }[key]
            predict(model, dict.fromkeys(FEATURES[kind], 0.0), kind)
    if p["stage"] == "D6":
        from .models import qualification, layouts

        matrix = qualification(cfg["qualification_matrix"])
        if (
            p["split"] != "aa"
            and p["variant"] != "edge-screen"
            and (
                set(cfg["placements"]) != {"utilization", "urgent", "selected"}
                or not set(cfg["placements"].values()) <= layouts(matrix).keys()
            )
        ):
            raise ValueError("Unfrozen or ineligible training placements")
    if p["stage"] == "D5" and p["split"] != "aa":
        from .models import FEATURES, predict

        model = cfg["deferral_model"]
        predict(model, dict.fromkeys(FEATURES["deferral"], 0.0), "deferral")
        errors = model.get("calibrated_error", {})
        if (
            not model.get("calibration_seeds")
            or set(errors) != set(LOADS)
            or any(not 0 <= error < float("inf") for error in errors.values())
        ):
            raise ValueError("D5 needs frozen load-specific uncertainty from the calibration split")
        if set(cfg["hold_frequency"]) != set(LOADS) or any(
            not 0 <= v <= 1 for v in cfg["hold_frequency"].values()
        ):
            raise ValueError("Invalid frozen load frequencies")
        if model.get("calibration_rule") != dict(
            threshold=cfg["gain_threshold"],
            multiplier=cfg["uncertainty_multiplier"],
            hold_frequency=cfg["hold_frequency"],
        ):
            raise ValueError("Frozen D5 calibration and configured decision rule differ")


def provenance(p, t):
    reference = t.provenance()
    paths = list((ROOT / "integrated").glob("*.py")) + [
        ROOT / "design/integrated_protocols.json",
        ROOT / "design/G7_ReplanForge_Integrated_Experiment_Design_KO.md",
    ]
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return dict(
        protocol=p,
        reference=reference,
        source={str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest() for x in paths},
        python=sys.version,
        hardware=cpu,
        solver_threads=1,
        threads={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
        },
        paths=dict(
            runtime=str(t.RUNTIME),
            checkout=str(ROOT),
            original=str(t.ARCHIVE),
            outputs=list(map(str, roots_for(p))),
        ),
    )


def run_study(p):
    t = trial()
    validate_run(p, t)
    t.load_runtime()
    from .engine import measured_arm

    roots = roots_for(p)
    lock = provenance(p, t)
    warmed = False

    def measure(case, arm):
        nonlocal warmed
        first_measurement = not warmed
        if not warmed:
            t.warm()
            warmed = True
        actual = arm
        if p["split"] == "aa":
            actual = CATALOG["stages"][p["stage"]]["arms"][0]
        scene = t.shop.make(case["load"], case["seed"])
        record = measured_arm(scene, p["stage"], actual, p["settings"])
        record["preceded_by_session_warmup"] = first_measurement
        return record

    with solver_slot(), session(roots, lock) as fingerprint:
        for case in p["cases"]:
            checkpoint(roots, case, fingerprint, measure)
    return inventory(roots)


def read_cases(p):
    roots = roots_for(p)
    locks = read_union(roots, "protocol.json")
    if not locks:
        if any(next(root.glob("cases/*.json"), None) is not None for root in roots):
            raise ValueError("Case evidence without its protocol lock")
        return []
    lock = json.loads(next(iter(locks.values())))
    if lock["protocol"] != p:
        raise ValueError("Requested design differs from stored design")
    records = read_union(roots, "cases/*.json")
    rows = []
    for path in sorted(records):
        row = json.loads(records[path])
        if path.name != f"{row['load']}_{row['seed']}.json":
            raise ValueError("Case filename differs from scenario identity")
        rows.append(row)
    lock_digest = digest(lock)
    if any(r["lock"] != lock_digest for r in rows):
        raise ValueError("Checkpoint lock differs")
    cohort(p, rows)
    if any(
        a.get("replay_verified") is not True or not a.get("scene_sha256")
        for r in rows
        for a in r["arms"].values()
    ):
        raise ValueError("Missing replay verification or scene fingerprint")
    return rows


def analysis(p):
    rows = read_cases(p)
    counts = inventory(roots_for(p))
    if p["variant"] in ("v1-bridge", "edge-screen"):
        return screen(p, rows, counts)
    report = summarize(p, rows, counts)
    if p["stage"] == "D3" or report["contrasts"]:
        report["adoption"] = policy_adoption(p, report, counts)
    if report["contrasts"]:
        cfg = p["settings"]
        report["calls"] = {}
        report["worker_metrics"] = {}
        report["first_changed_shipment"] = {}
        from statistics import mean

        for arm in p["arms"]:
            calls = [c for r in rows for c in r["arms"][arm]["calls"]]
            elapsed = [c["measured_wall_s"] for c in calls if "measured_wall_s" in c]
            selection = [c["selection_wall_s"] for c in calls if "selection_wall_s" in c]
            validation = [s for r in rows for s in r["arms"][arm]["validation_s"]]
            starts = [r["arms"][arm] for r in rows]
            report["worker_metrics"][arm] = {
                k: mean(v["stats"].get(k, 0.0) for v in starts)
                for k in ("travel_handoff_s", "return_wait_s", "substitute_work", "material_consumed")
            }
            if arm != p["arms"][0]:
                report["first_changed_shipment"][arm] = [
                    dict(
                        load=r["load"],
                        seed=r["seed"],
                        first=first_shipment_change(
                            r["arms"][p["arms"][0]]["shipments"], r["arms"][arm]["shipments"]
                        ),
                    )
                    for r in rows
                ]
            report["calls"][arm] = dict(
                total=len(calls),
                proposed=sum(
                    c.get("proposal") is not None and c["proposal"] != c.get("snapshot") for c in calls
                ),
                returns=dict(Counter(c["decision"] for c in calls)),
                selections=dict(Counter(c.get("study_choice", {}).get("status", "busy") for c in calls)),
                by_context=dict(Counter(c.get("study_choice", {}).get("context", "none") for c in calls)),
                applied=sum(map(changed_at_return, calls)),
                solver=dict(Counter(c.get("status") for c in calls)),
                wall_p50_p95=[quantile(elapsed, q) for q in (0.5, 0.95)] if elapsed else None,
                selection_p50_p95=[quantile(selection, q) for q in (0.5, 0.95)] if selection else None,
                validation_p50_p95=[quantile(validation, q) for q in (0.5, 0.95)] if validation else None,
            )
            if p["stage"] == "D5":
                by_load = {}
                for h in LOADS:
                    choices = [
                        c.get("study_choice", {}).get("status")
                        for r in rows
                        if r["load"] == h
                        for c in r["arms"][arm]["calls"]
                    ]
                    held = choices.count("deferred")
                    eligible = held + choices.count("selected")
                    by_load[h] = dict(
                        calls=len(choices),
                        eligible=eligible,
                        deferred=held,
                        hold_rate=held / eligible if eligible else None,
                        share_of_all_calls=held / len(choices) if choices else None,
                    )
                report["calls"][arm]["deferral_by_load"] = by_load
        if p["stage"] == "D6" and p["split"] != "aa":
            report["single_edge_loss_reduction"] = {
                a: -report["contrasts"][a + "-untrained"]["clear_loss"]
                for a in ("utilization", "urgent", "selected")
            }
            report.update(
                training_hours=cfg["training_hours"],
                roi=None,
                fully_qualified_role="diagnostic with a different edge budget",
            )
        if p["split"] == "aa":
            report["chronological_second_minus_first"] = mean(
                r["arms"][r["order"][1]]["metrics"]["clear_loss"]
                - r["arms"][r["order"][0]]["metrics"]["clear_loss"]
                for r in rows
            )
    return report


def screen(p, rows, counts):
    from statistics import mean
    from .models import choose_layouts

    # Reuse scenario-unit estimates without mutating the standard contrast definitions.
    groups, out = cohort(p, rows, counts)
    out["completed"] = out["complete"]
    if out["complete"] != out["planned"] or not all(groups.values()):
        return dict(out, estimate=None)
    ref = p["arms"][0]
    diffs = {
        arm: mean(
            mean(
                r["arms"][arm]["metrics"]["clear_loss"] - r["arms"][ref]["metrics"]["clear_loss"]
                for r in rows
                if r["load"] == load
            )
            for load in LOADS
        )
        for arm in p["arms"][1:]
    }
    out["differences"] = diffs
    if p["variant"] == "edge-screen":
        util = [sum(r["arms"][ref]["machine_work"][i] for r in rows) for i in range(3)]
        urgent = [sum(r["arms"][ref]["urgent_scarcity"][i] for r in rows) for i in range(3)]
        out["placements"] = choose_layouts(
            p["settings"]["qualification_matrix"],
            util,
            urgent,
            {a.removeprefix("edge_"): d for a, d in diffs.items()},
        )
    return out


def offline(p, sources, arm, cfg, limit):
    """Checkpoint auxiliary fork estimates per original source scenario."""
    from .shipment import mechanism_rates

    t = trial()
    if limit is not None and (limit < 1 or cfg["uncertainty_multiplier"] is None or cfg["future_count"] < 2):
        raise ValueError("Set a positive reference limit, >=2 futures and uncertainty_multiplier")
    t.load_runtime()
    from .engine import branch_anchor, reference_diagnostics

    source_lock = read_union(roots_for(p), "protocol.json")
    if not source_lock:
        raise ValueError("Missing source lock")
    spec = dict(
        source=p["name"],
        source_lock=hashlib.sha256(next(iter(source_lock.values()))).hexdigest(),
        arm=arm,
        fixed_return_s=cfg["fixed_return_s"],
        future_count=cfg["future_count"],
        extra_futures=cfg["extra_futures"],
        reference_limit=limit,
        multiplier=cfg["uncertainty_multiplier"],
    )
    prefix = "g7_d5_forks" if limit is None else "g7_d4_reference"
    name = prefix + "_" + p["split"] + "_" + digest(spec)[:12]
    roots = (t.RESULTS.parent / name, t.MIRROR.parent / name)
    params = dict(
        p["settings"],
        fixed_return_s=cfg["fixed_return_s"],
        future_count=cfg["future_count"],
        extra_futures=cfg["extra_futures"],
    )
    output = []
    source_by = {(r["load"], r["seed"]): r for r in sources}

    def evaluate(c, _):
        record = source_by[c["load"], c["seed"]]["arms"][arm]
        scene = t.shop.make(c["load"], c["seed"])
        if digest(scene.export()) != record["scene_sha256"]:
            raise ValueError("Regenerated source scenario differs from checkpoint")
        if limit is not None:
            result = reference_diagnostics(scene, record, arm, params, limit, spec["multiplier"])
        else:
            result = branch_anchor(
                scene,
                record,
                arm,
                params,
                spec["future_count"],
                spec["extra_futures"],
                collect_opportunities=p["split"] == "calibration",
            )
        return dict(status="complete", estimate=result)

    lock = provenance(dict(p, name=name), t)
    stored = json.loads(next(iter(source_lock.values())))
    if any(stored.get(key) != lock[key] for key in ("source", "reference")):
        raise ValueError("Frozen D4 source engine differs from the fork engine")
    lock["fork_design"] = spec
    with solver_slot(), session(roots, lock) as fingerprint:
        for case in p["cases"]:
            c = dict(case, order=[arm])
            rec = checkpoint(roots, c, fingerprint, evaluate)
            output.append(rec["arms"][arm]["estimate"])
    out = dict(
        **spec, scenario_count=len(output), output_roots=list(map(str, roots)), attempts=inventory(roots)
    )
    if limit is None:
        return dict(out, eligible=sum(r["eligible"] for r in output), anchors=output)
    return dict(out, rates=mechanism_rates([r for group in output for r in group]), calls=output)
