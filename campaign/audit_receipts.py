"""Inspect both G7 stores, replay saved calls without solving, and check D1 from shipments."""

import argparse
import hashlib
import json
import math
from statistics import mean
from unittest.mock import patch

from integrated.analysis import original_metrics
from integrated.legacy import trial

T = trial()
FIXED_NAME = "restart-check-1a2d77f769bc49cd9a32c4349d8463c6"
FIXED_PAIR = "c31083db9f6486bd11a4ae3e32a4618aacfd57d4715300449e3bdbede5e56944"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def matching_roots(name, omit_restart_report=False):
    roots = [r.parent / name for r in (T.RESULTS, T.MIRROR)]
    manifests = []
    for root in roots:
        require(root.is_dir(), f"Missing evidence directory: {root}")
        files = {p.relative_to(root).as_posix(): T.digest_file(p) for p in root.rglob("*") if p.is_file()}
        if omit_restart_report:
            files.pop("restart-report.json", None)
        manifests.append(files)
    require(manifests[0] == manifests[1], f"Mirrored evidence differs for {name}")
    return roots, manifests[0]


def check_lock(root, expected_protocol):
    raw = (root / "protocol-lock.json").read_bytes()
    lock = json.loads(raw)
    require(lock == dict(T.provenance(), protocol=expected_protocol), f"Provenance mismatch at {root}")
    return hashlib.sha256(raw).hexdigest()


def check_pair(root, load, seed, order, lock_hash):
    path = root / "pairs" / f"{load}_{seed}.json.gz"
    rec = T.resume_pair(path, load, seed, order, lock_hash)
    scene = T.shop.make(load, seed)
    require(T.shop.digest(scene.export()) == rec["scene_sha256"], f"Scenario hash differs for {seed}")
    rows = {}
    with patch.object(
        T.shop_dispatch, "previous_issue", side_effect=AssertionError("Live solve during replay")
    ):
        for arm, record in rec["arms"].items():
            calls = record["calls"]
            require(
                len(calls) == 14
                and all(c.get("result") == "busy_skip" or c["internal_cap"] == 0.065 for c in calls),
                f"Schedule or solver cap differs for {seed}/{arm}",
            )
            T.verify_episode(record, T.episode(scene, arm, calls))
            ships = dict(enumerate(record["customer_completions"]))
            m = original_metrics(scene.jobs, ships)
            s = record["summary"]
            for key, actual in dict(
                clear_loss=m["clear_loss"],
                operation_loss=m["operation_loss"],
                clear_tard_w1=m["tard"]["1"],
                jobs_w1=m["jobs"]["1"],
                loss_w4=m["loss_w4"],
                last_completion=m["last_shipment"],
            ).items():
                require(math.isclose(s[key], actual, rel_tol=1e-10, abs_tol=2e-7), f"{seed}/{arm}/{key}")
            rows[arm] = dict(
                m, end_to_end_s=s["end_to_end_s"], changes=len(record.get("dispatch_changes", []))
            )
    return rec, rows


def restart(name, mode, *, finish_resumed=False):
    import re

    if name is None and mode == "fixed_response":
        local, mirror = (r.parent for r in (T.RESULTS, T.MIRROR))
        matches = []
        for report in local.glob("restart-check-*/restart-report.json"):
            data = json.loads(report.read_bytes())
            folder = report.parent
            if data.get("solver_mode") == mode and (mirror / folder.name / report.name).is_file():
                lock = json.loads((folder / "protocol-lock.json").read_bytes())
                if lock == dict(T.provenance(), protocol=lock["protocol"]):
                    matches.append(folder.name)
        require(matches, "Run ./g7.sh restart-check on this checkout before auditing the fixed response")
        name = sorted(matches)[0]
    require(isinstance(name, str) and re.fullmatch(r"restart-check-[0-9a-f]{32}", name), "Invalid session name")
    roots, hashes = matching_roots(name, omit_restart_report=finish_resumed)
    root = roots[0]
    protocol = dict(
        T.DESIGN,
        trial=name,
        loads={"heavy": 969901},
        pairs_per_load=1,
        purpose="Non-study publication and restart check",
        order=list(T.ARMS),
        solver_mode=mode,
    )
    lock = check_lock(root, protocol)
    rel = "pairs/heavy_969901.json.gz"
    if mode == "fixed_response" and name == FIXED_NAME:
        require(hashes[rel] == FIXED_PAIR, "Different archived fixed-response receipt")
    ledger = T.attempt_records(roots)
    ends = [json.loads(blob) for path, blob in ledger.items() if path.name == "terminal.json"]
    require(
        sum(p.name == "start.json" for p in ledger) == 1
        and len(ends) == 1
        and ends[0]["status"] == "interrupted"
        and ends[0]["phase"] == "publishing_local",
        "Attempt ledger",
    )
    rec, _ = check_pair(root, "heavy", 969901, T.ARMS, lock)
    if mode == "fixed_response":
        expected = json.loads((T.RUNTIME / "reference/fixed-recovery.json").read_bytes())
        for arm, fields in expected.items():
            record = rec["arms"][arm]
            require(all(record[k] == v for k, v in fields.items()), "Fixed-response trajectory differs")
            require(all(c["proposal"] is None and abs(c["compute_wall_s"] - 0.01) < 1e-10
                        for c in record["calls"]), "Fixed-response solver output differs")
    arms = {
        a: dict(
            calls=len(r["calls"]), events=r["events"], dispatch_changes=len(r.get("dispatch_changes", []))
        )
        for a, r in rec["arms"].items()
    }
    report = dict(
        non_study=True,
        attempts=1,
        interrupted_attempts=1,
        remeasured_pairs=0,
        replay_verified=True,
        load="heavy",
        seed=969901,
        solver_mode=mode,
        stores=list(map(str, roots)),
        protocol_sha256=lock,
        pair_sha256=hashes[rel],
        arms=arms,
    )
    if finish_resumed:
        from evidence_io import write_once

        # The caller just ran the registered resume child, which raises on warmup or measurement.
        require(mode == "live", "Only a live recovery may finish a new report")
        for r in roots:
            if (r / "restart-report.json").exists():
                require(json.loads((r / "restart-report.json").read_bytes()) == report, "Conflicting report")
        for r in roots:
            write_once(r / "restart-report.json", T.json_bytes(report))
        _, hashes = matching_roots(name)
    require(json.loads((root / "restart-report.json").read_bytes()) == report, "Restart report mismatch")
    return dict(
        report=report,
        identical_files=len(hashes),
        report_sha256=hashes["restart-report.json"],
        files_sha256=hashlib.sha256(T.json_bytes(hashes)).hexdigest(),
        independently_replayed=2,
    )


def estimates(groups, protocol):
    import numpy as np

    differences = {
        h: [r["due_time"]["clear_loss"] - r["static"]["clear_loss"] for r in groups[h]]
        for h in protocol["loads"]
    }
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    draws = protocol["bootstrap_replicates"]
    boot = []
    for values in differences.values():
        sample = np.asarray(values)
        indices = rng.integers(len(sample), size=(draws, len(sample)))
        boot.append(sample[indices].mean(axis=1))
    all_rows = [r for group in groups.values() for r in group]
    changes = [v for group in differences.values() for v in group]
    metrics = {}
    for arm in T.ARMS:
        rows = [r[arm] for r in all_rows]
        losses = sorted((r["loss_w4"] for r in rows), reverse=True)
        mass = 0.05 * len(rows)
        n = int(mass)
        tail = (sum(losses[:n]) + (mass - n) * losses[n]) / mass
        low = [
            sum(r[arm]["tard"]["1"] for r in g) / sum(r[arm]["jobs"]["1"] for r in g) for g in groups.values()
        ]
        metrics[arm] = dict(
            clear_loss=mean(r["clear_loss"] for r in rows),
            operation_loss=mean(r["operation_loss"] for r in rows),
            last_completion=mean(r["last_shipment"] for r in rows),
            end_to_end_s=mean(r["end_to_end_s"] for r in rows),
            w1_final_tardiness_per_order=mean(low),
            w4_absolute_42s_worst_5pct=tail,
            dispatch_changes=sum(r["changes"] for r in rows),
        )
    return dict(
        pairs=len(all_rows),
        measured_paths=2 * len(all_rows),
        replay_verified_paths=2 * len(all_rows),
        primary_candidate_minus_static=mean(mean(v) for v in differences.values()),
        by_load={h: mean(v) for h, v in differences.items()},
        paired_95pct_ci=np.quantile(np.mean(boot, axis=0), [0.025, 0.975]).tolist(),
        improved_pairs=sum(v < -1e-8 for v in changes),
        tied_pairs=sum(abs(v) <= 1e-8 for v in changes),
        worsened_pairs=sum(v > 1e-8 for v in changes),
        arm_metrics=metrics,
    )


def compare(expected, actual, key="summary"):
    if isinstance(expected, dict):
        require(expected.keys() == actual.keys(), key)
        for k, v in expected.items():
            compare(v, actual[k], key + "." + k)
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            compare(a, b, f"{key}[{i}]")
    else:
        require(math.isclose(expected, actual, abs_tol=2e-7, rel_tol=1e-10), key)


def registered():
    roots, files = matching_roots(T.DESIGN["trial"])
    lock = check_lock(roots[0], T.DESIGN)
    cases = T.schedule()
    require(
        {f"pairs/{h}_{seed}.json.gz" for h, seed, _ in cases} == {p for p in files if p.startswith("pairs/")},
        "Incomplete or extra D1 pairs",
    )
    groups = {h: [] for h in T.DESIGN["loads"]}
    for h, seed, order in sorted(cases):
        _, rows = check_pair(roots[0], h, seed, order, lock)
        groups[h].append(rows)
    result = estimates(groups, T.DESIGN)
    compare(result, json.loads((roots[0] / "summary.json").read_bytes()))
    return dict(
        summary=result,
        attempts=T.attempt_counts(roots),
        summary_sha256=files["summary.json"],
        files_sha256=hashlib.sha256(T.json_bytes(files)).hexdigest(),
        identical_files=len(files),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fixed", "live", "d1"))
    cli.add_argument("--session", help="Required live restart-check directory name")
    args = cli.parse_args()
    if (args.action == "live") != bool(args.session):
        cli.error("Supply --session only for the live receipt")
    try:
        T.load_runtime()
        result = (
            registered()
            if args.action == "d1"
            else restart(args.session, "live" if args.action == "live" else "fixed_response")
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (KeyError, OSError, AssertionError, ValueError, RuntimeError) as exc:
        cli.exit(1, f"G7 audit: {exc}\n")
