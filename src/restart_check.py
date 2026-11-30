"""Exercise one non-study pair in two fresh processes using the trial runner."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch
import uuid

import worker_trial as trial
from evidence_io import probe_result_stores, write_once

LOAD, SEED = "heavy", 969901
PAIR = Path("pairs") / f"{LOAD}_{SEED}.json.gz"
INTERRUPTED = 75


def fixed_solver_response(stack):
    """Exercise plant and dispatch with a fixed 10 ms return and no proposed move."""
    wall = 0.

    def issue(plant, scope, slot):
        nonlocal wall
        wall += .01
        view = plant.view()
        return dict(snapshot=view.queues, snapshot_up=view.up, snapshot_lag=view.release_lag,
                    disturbed=sorted(view.disturbed), movable=[], proposal=None, status="limit",
                    incumbent_available=False, compute_cpu_s=0., compute_wall_s=.01,
                    model_s=0., solver_s=0., decode_s=0.)

    stack.enter_context(patch.object(trial.shop_dispatch, "previous_issue", side_effect=issue))
    stack.enter_context(patch.object(trial.shop_dispatch, "clock", side_effect=lambda: wall))
    stack.enter_context(patch("optimizer.milp", side_effect=AssertionError("Unexpected MILP")))
    stack.enter_context(patch.object(trial, "warm"))


def child(phase, name, live):
    local, mirror = trial.RESULTS.parent / name, trial.MIRROR.parent / name
    trial.load_runtime()
    cases = [(LOAD, SEED, trial.ARMS)]
    if any(seed == SEED for _, seed, _ in trial.schedule()):
        raise ValueError("Restart seed overlaps the registered schedule")
    protocol = dict(trial.DESIGN, trial=name, loads={LOAD: SEED}, pairs_per_load=1,
                    purpose="Non-study publication and restart check", order=list(trial.ARMS),
                    solver_mode="live" if live else "fixed_response")

    def stop_after_local(path, content):
        write_once(path, content)
        if path == local / PAIR:
            raise InterruptedError("Intentional stop after local pair publication")

    with ExitStack() as stack:
        for key, value in dict(RESULTS=local, MIRROR=mirror, DESIGN=protocol).items():
            stack.enter_context(patch.object(trial, key, value))
        # Only the study schedule and estimator are replaced. The trial owns all
        # locking, paired episodes, replays, attempt evidence and recovery.
        stack.enter_context(patch.object(trial, "load_runtime"))
        stack.enter_context(patch.object(trial, "schedule", return_value=cases))
        stack.enter_context(patch.object(trial, "summarize",
                                         side_effect=lambda rows: dict(non_study_pairs=len(rows))))
        if not live:
            fixed_solver_response(stack)
        if phase == "interrupt":
            stack.enter_context(patch.object(trial, "write_once", side_effect=stop_after_local))
        else:
            stack.enter_context(patch.object(trial, "fit_pair", side_effect=AssertionError("Remeasured pair")))
            stack.enter_context(patch.object(trial, "warm", side_effect=AssertionError("Warmup on recovery")))
        try:
            trial.run()
        except InterruptedError:
            if phase == "interrupt" and (local / PAIR).is_file() and not (mirror / PAIR).exists():
                return INTERRUPTED
            raise
    return 0


def restart_check(live):
    name = "restart-check-" + uuid.uuid4().hex
    roots = [trial.RESULTS.parent / name, trial.MIRROR.parent / name]
    probe_result_stores(*roots)
    for root in roots:
        root.mkdir(exist_ok=False)
    local, mirror = roots
    print(f"Local: {local}\nMirror: {mirror}", flush=True)
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--name", name]
    if live:
        cmd.append("--live-solver")
    stopped = subprocess.run([*cmd, "--phase", "interrupt"])
    if stopped.returncode != INTERRUPTED:
        raise RuntimeError(f"Unexpected first-process exit {stopped.returncode}")
    before = trial.digest_file(local / PAIR)
    if (mirror / PAIR).exists():
        raise RuntimeError("Mirror pair already present before restart")
    subprocess.run([*cmd, "--phase", "resume"], check=True)
    for root in roots:
        if trial.digest_file(root / PAIR) != before:
            raise RuntimeError(f"Recovered pair differs at {root}")
    evidence = trial.attempt_records([local])
    if not evidence or evidence != trial.attempt_records([mirror]):
        raise RuntimeError("Attempt evidence differs between stores")
    terminals = [json.loads(data) for p, data in evidence.items() if p.name == "terminal.json"]
    if (len(terminals) != 1 or terminals[0]["status"] != "interrupted"
            or terminals[0]["phase"] != "publishing_local"
            or sum(p.name == "start.json" for p in evidence) != 1):
        raise RuntimeError("Expected one retained interrupted attempt")
    lock_digest = trial.digest_file(local / "protocol-lock.json")
    if trial.digest_file(mirror / "protocol-lock.json") != lock_digest:
        raise RuntimeError("Protocol locks differ between stores")
    pair = trial.resume_pair(local / PAIR, LOAD, SEED, trial.ARMS, lock_digest)
    report = dict(non_study=True, load=LOAD, seed=SEED, solver_mode="live" if live else "fixed_response",
                  stores=list(map(str, roots)), attempts=1, interrupted_attempts=1, remeasured_pairs=0,
                  pair_sha256=before, protocol_sha256=lock_digest,
                  arms={arm: dict(calls=len(row["calls"]), events=row["events"],
                                  dispatch_changes=len(row.get("dispatch_changes", [])))
                        for arm, row in pair["arms"].items()}, replay_verified=pair["replay_verified"])
    for root in roots:
        write_once(root / "restart-report.json", trial.json_bytes(report))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-solver", action="store_true", help="Use a fresh solve on an eligible timing host")
    parser.add_argument("--phase", choices=("interrupt", "resume"), help=argparse.SUPPRESS)
    parser.add_argument("--name", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    if args.phase or args.name:
        if not args.phase or not re.fullmatch("restart-check-[0-9a-f]{32}", args.name or ""):
            parser.error("Invalid restart session")
        raise SystemExit(child(args.phase, args.name, args.live_solver))
    try:
        restart_check(args.live_solver)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Restart check failed: {exc}\n")
