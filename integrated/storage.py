"""Single-writer, mirrored immutable scenario checkpoints and attempt accounting."""

from contextlib import ExitStack, contextmanager
import fcntl
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import uuid
from .legacy import trial
from .protocol import digest, wire


def iter_union(roots, pattern):
    """Yield unique entries in relative-path order, comparing mirrored bytes."""
    paths = defaultdict(list)
    for root in roots:
        for path in root.glob(pattern):
            paths[path.relative_to(root)].append(path)
    for relative in sorted(paths):
        first, *copies = paths[relative]
        payload = first.read_bytes()
        if any(path.read_bytes() != payload for path in copies):
            raise ValueError(f"Divergent evidence: {relative}")
        yield relative, payload


def read_union(roots, pattern):
    found = {}
    for root in roots:
        for path in root.glob(pattern):
            rel = path.relative_to(root)
            blob = path.read_bytes()
            if rel in found and found[rel] != blob:
                raise ValueError(f"Divergent evidence: {rel}")
            found[rel] = blob
    return found


@contextmanager
def session(roots, lock):
    trial()
    from evidence_io import probe_result_stores, write_once

    probe_result_stores(*roots)
    with ExitStack() as stack:
        for root in sorted(roots):
            root.mkdir(exist_ok=True)
            f = stack.enter_context((root / "session.lock").open("a"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        blob = wire(lock)
        existing = read_union(roots, "protocol.json")
        if any(saved != blob for saved in existing.values()):
            raise ValueError("Incompatible protocol lock")
        for root in roots:
            write_once(root / "protocol.json", blob)
        for rel, blob in read_union(roots, "attempts/*/*/*.json").items():
            for root in roots:
                write_once(root / rel, blob)
        yield digest(lock)


def checkpoint(roots, case, lock_hash, measure, after_local=None):
    from evidence_io import write_once

    key = f"{case['load']}_{case['seed']}"
    rel = Path("cases") / (key + ".json")
    found = read_union(roots, str(rel))
    if found:
        blob = found[rel]
        rec = json.loads(blob)
        if (
            rec["lock"] != lock_hash
            or any(rec[k] != case[k] for k in ("load", "seed", "order"))
            or set(rec["arms"]) != set(case["order"])
            or any(a.get("status") != "complete" for a in rec["arms"].values())
        ):
            raise ValueError("Incompatible checkpoint")
        for root in roots:
            write_once(root / rel, blob)
        return rec
    old = [json.loads(b) for b in read_union(roots, f"attempts/{key}/*/start.json").values()]
    previous = max(old, key=lambda x: x["time_ns"])["id"] if old else None
    ident = uuid.uuid4().hex
    base = Path("attempts") / key / ident

    def save(name, obj):
        for root in roots:
            write_once(root / base / (name + ".json"), wire(obj))

    save("start", dict(id=ident, time_ns=time.time_ns(), retry_of=previous, lock=lock_hash, **case))
    try:
        arms = {}
        for arm in case["order"]:
            save("started-" + arm, dict(arm=arm))
            try:
                arms[arm] = measure(case, arm)
            except BaseException as error:
                status = (
                    "timeout"
                    if isinstance(error, TimeoutError)
                    else "interrupted"
                    if isinstance(error, (KeyboardInterrupt, SystemExit, InterruptedError))
                    else "failed"
                )
                save("arm-" + arm, dict(status=status, error=type(error).__name__, reason=str(error)))
                raise
            save("arm-" + arm, arms[arm])
            if arms[arm]["status"] != "complete":
                raise RuntimeError("Incomplete arm: " + arm)
        rec = dict(**case, lock=lock_hash, arms=arms)
        blob = wire(rec)
        write_once(roots[0] / rel, blob)
        if after_local:
            after_local()
        write_once(roots[1] / rel, blob)
    except BaseException as exc:
        status = (
            "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit, InterruptedError)) else "failed"
        )
        try:
            save("terminal", dict(status=status, error=type(exc).__name__))
        except OSError:
            pass
        raise
    save("terminal", dict(status="completed"))
    return rec


def inventory(roots):
    starts = read_union(roots, "attempts/*/*/start.json")
    ends = read_union(roots, "attempts/*/*/terminal.json")
    states = [json.loads(x)["status"] for x in ends.values()]
    outcomes = read_union(roots, "attempts/*/*/arm-*.json")
    arms = Counter()
    by_arm = defaultdict(Counter)
    reasons = Counter()
    for p, blob in outcomes.items():
        row = json.loads(blob)
        status = row["status"]
        arms[status] += 1
        by_arm[p.stem.removeprefix("arm-")][status] += 1
        if status != "complete":
            reasons[row.get("reason", row.get("error", status))] += 1
    started = read_union(roots, "attempts/*/*/started-*.json")
    return dict(
        attempts=len(starts),
        failed=states.count("failed"),
        interrupted=states.count("interrupted"),
        completed_attempts=states.count("completed"),
        unresolved=sum(p.with_name("terminal.json") not in ends for p in starts),
        retries=sum(json.loads(x)["retry_of"] is not None for x in starts.values()),
        attempted_arm_statuses=dict(arms),
        outcomes_by_arm={arm: dict(counts) for arm, counts in by_arm.items()},
        noncompletion_reasons=dict(reasons),
        unresolved_arms=sum(
            p.with_name(p.name.replace("started-", "arm-", 1)) not in outcomes for p in started
        ),
        completed_cases=len(read_union(roots, "cases/*.json")),
    )
