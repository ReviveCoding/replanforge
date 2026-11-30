"""Run the predeclared paired G7 experiment, replay each arm, and checkpoint by pair."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import fcntl
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import stat
import sys
import time
import uuid
from evidence_io import probe_result_stores, write_once
from integrity import verify_historical

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get("G7_RUNTIME_ROOT", PROJECT)).expanduser().resolve()
FORWARD = RUNTIME / "records" / "forward"
DESIGN_FILE = PROJECT / "design" / "worker_dispatch_v1.json"
DESIGN = json.loads(DESIGN_FILE.read_text())
RESULTS = Path(os.environ.get("G7_RESULTS_ROOT", PROJECT / "results")).expanduser().resolve() / DESIGN["trial"]
MIRROR = Path(os.environ.get("G7_MIRROR_ROOT", PROJECT / "mirror")).expanduser().resolve() / DESIGN["trial"]
archive_path = os.environ.get("G7_HISTORICAL_PACKAGE")
ARCHIVE = Path(archive_path).expanduser().resolve() if archive_path else None
from worker_rule import last_worker_choice

ARMS = tuple(DESIGN["arms"])
# Immutable inputs for the portable reference runtime.
RUNTIME_RECEIPTS = {
    "requirements.txt": "2486250f4e0d173ccdbeeba467d25ed734cbaab5f96c88ba04b582eda5f1e3c9",
    "reference/forward-sha256.json": "c78905b368ecf28ff0d9553c2945fd9135f4dc661f65fee203d1490e63de5966",
    "reference/historical-seeds.json": "f43ce0a65e95f4003e506c9bd7eec3fa6430c2fe8dbbb0201e7196c59e06c950",
    "reference/fixed-recovery.json": "fec8520d9b95023e249bc02f2172ca517bfbb67b8dcd93e97d3ed9327e2e9669"
}


def missing_prerequisites():
    return [str(p) for p in
            (FORWARD / "shop.py", FORWARD / "design/frequency.json", *(RUNTIME / name for name in RUNTIME_RECEIPTS)) if not p.is_file()]


def load_runtime():
    global shop, shop_dispatch, warm, FREQUENCY
    missing = missing_prerequisites()
    if missing:
        raise RuntimeError("Runtime prerequisites unavailable: " + ", ".join(missing))
    if platform.python_version() != "3.12.14":
        raise RuntimeError("The reference runtime requires CPython 3.12.14")
    if ARCHIVE is not None:
        verify_historical(ARCHIVE)
    for name, expected in RUNTIME_RECEIPTS.items():
        if digest_file(RUNTIME / name) != expected:
            raise RuntimeError(f"Runtime receipt differs: {name}")
    expected_files = json.loads((RUNTIME / "reference/forward-sha256.json").read_bytes())
    hashes = forward_hashes()
    if hashes != expected_files:
        changed = sorted(k for k in hashes.keys() | expected_files.keys() if hashes.get(k) != expected_files.get(k))
        raise RuntimeError(f"Runtime files differ from forward evidence: {', '.join(changed)}")
    for requirement in (RUNTIME / "requirements.txt").read_text().splitlines():
        name, expected = requirement.split("==")
        if version(name) != expected:
            raise RuntimeError(f"Runtime package differs from {requirement}")
    if str(FORWARD) in sys.path:
        sys.path.remove(str(FORWARD))
    sys.path.insert(1, str(FORWARD))
    import shop
    import shop_dispatch
    from window_experiment import warm
    FREQUENCY = json.loads((FORWARD / "design/frequency.json").read_text())["act"]


def schedule():
    rng = random.Random(DESIGN["order_seed"])
    cases = []
    count = DESIGN["pairs_per_load"]
    assert count > 0 and count % 2 == 0
    for load, first in DESIGN["loads"].items():
        orders = [ARMS, ARMS[::-1]] * (count // 2)
        rng.shuffle(orders)
        cases.extend((load, first + offset, order) for offset, order in enumerate(orders))
    rng.shuffle(cases)
    return cases


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def forward_hashes():
    paths = set(FORWARD.rglob("*.py")) | set((FORWARD / "engine").rglob("*.json"))
    paths.add(FORWARD / "design/frequency.json")
    return {str(p.relative_to(FORWARD)): digest_file(p) for p in paths}


def provenance():
    files = set((PROJECT / "src").glob("*.py")) | {DESIGN_FILE, PROJECT / "g7.sh"}
    files_hash = {str(p.relative_to(PROJECT)): digest_file(p) for p in files}
    files_hash.update({f"records/forward/{name}": checksum for name, checksum in forward_hashes().items()})
    files_hash.update({name: digest_file(RUNTIME / name) for name in RUNTIME_RECEIPTS})
    return dict(source_sha256=files_hash, protocol=DESIGN, python=sys.version,
                machine=platform.machine(), host=platform.node(), kernel=platform.release(),
                packages={p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas",
                                                   "joblib", "threadpoolctl")})


@contextmanager
def host_solver_slot():
    # One persistent inode for all G7 checkouts on this WSL host. Never unlink
    # a lock file on release: another process may already have opened it.
    path = "/tmp/g7-replanforge-solver.lock"
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            fd = os.open(path, flags)
        else:
            os.fchmod(fd, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError(f"Expected a regular G7 host lock at {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BlockingIOError("Another G7 solver owns the host slot") from exc
        yield
    finally:
        os.close(fd)


@contextmanager
def exclusive_run():
    with ExitStack() as stack:
        stack.enter_context(host_solver_slot())
        probe_result_stores(RESULTS, MIRROR)
        for root in sorted((RESULTS, MIRROR)):
            root.mkdir(exist_ok=True)
            lock = stack.enter_context((root / "session.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"This G7 trial is already running at {root}.")
        yield


def episode(scene, arm, calls=None):
    if arm not in ARMS:
        raise ValueError(arm)
    rule = last_worker_choice if arm == "due_time" else None
    result = shop_dispatch.episode(scene, "static", "resources", FREQUENCY, replay=calls,
                                   dispatch_rule=rule, shop_protocol="v1")
    if arm == "static":
        del result["dispatch_changes"]  # Historical static checkpoints omit this field.
    return result


def verify_episode(record, replay):
    for name in ("calendar_sha256", "clear_sha256", "customer_completions", "shop_at42",
                 "shop_at_clear", "events", "events_at42", "dispatch_changes"):
        if record.get(name) != replay.get(name):
            raise AssertionError(f"Replay differs in {name}")
    for first, second in zip(record["calls"], replay["calls"], strict=True):
        for key in ("result", "selection"):
            if first.get(key) != second.get(key):
                raise AssertionError(f"Replay differs in decision {key}")
    for key, value in record["summary"].items():
        if key not in ("validation_s", "end_to_end_s"):
            if not math.isclose(value, replay["summary"][key], abs_tol=2e-7, rel_tol=1e-10):
                raise AssertionError(f"Replay differs in summary {key}")


def fit_pair(load, seed, order, lock_digest, observe=None):
    observe = observe or (lambda *args: None)
    scene = shop.make(load, seed)
    scene_hash = shop.digest(scene.export())
    arms = {}
    for arm in order:
        observe("measuring", dict(arm=arm))
        arms[arm] = episode(shop.make(load, seed), arm)
        observe("measured", dict(arm=arm, record=arms[arm]))
    for arm, record in arms.items():
        observe("replaying", dict(arm=arm))
        verify_episode(record, episode(shop.make(load, seed), arm, record["calls"]))
        observe("replay_verified", dict(arm=arm))
    return dict(load=load, seed=seed, order=list(order), scene_sha256=scene_hash,
                protocol_sha256=lock_digest, replay_verified=True, arms=arms)


def resume_pair(path, load, seed, order, lock_digest):
    record = json.loads(gzip.decompress(path.read_bytes()))
    if (record["load"] != load or record["seed"] != seed or record["order"] != list(order)
            or record["protocol_sha256"] != lock_digest or set(record["arms"]) != set(ARMS)
            or not record["replay_verified"]):
        raise RuntimeError(f"Incompatible saved pair at {path}")
    return record


def worst_five_percent(values):
    import numpy as np
    ordered = np.sort(values)[::-1]
    mass = 0.05 * len(ordered)
    whole = int(mass)
    return float((ordered[:whole].sum() + (mass - whole) * ordered[whole]) / mass)


def summarize(records):
    groups = defaultdict(list)
    for item in records:
        groups[item["load"]].append(item)
    count = DESIGN["pairs_per_load"]
    if set(groups) != set(DESIGN["loads"]) or any(len(v) != count for v in groups.values()):
        raise ValueError("All predeclared pairs are required for the final estimates.")
    import numpy as np
    rng = np.random.default_rng(DESIGN["bootstrap_seed"])
    boot = np.zeros(DESIGN["bootstrap_replicates"])
    deltas = []
    by_load = {}
    for load in DESIGN["loads"]:
        chunk = sorted(groups[load], key=lambda r: r["seed"])
        d = np.array([r["arms"]["due_time"]["summary"]["clear_loss"]
                      - r["arms"]["static"]["summary"]["clear_loss"] for r in chunk])
        by_load[load] = float(d.mean())
        deltas.extend(d)
        boot += d[rng.integers(0, len(d), size=(len(boot), len(d)))].mean(axis=1) / len(groups)
    metrics = {}
    for arm in ARMS:
        rows = [r["arms"][arm]["summary"] for r in records]
        totals = {k: float(np.mean([row[k] for row in rows])) for k in
                  ("clear_loss", "operation_loss", "last_completion", "end_to_end_s")}
        w1 = []
        for group in groups.values():
            sub = [r["arms"][arm]["summary"] for r in group]
            w1.append(sum(t["clear_tard_w1"] for t in sub) / sum(t["jobs_w1"] for t in sub))
        totals["w1_final_tardiness_per_order"] = float(np.mean(w1))
        totals["w4_absolute_42s_worst_5pct"] = worst_five_percent([r["loss_w4"] for r in rows])
        totals["dispatch_changes"] = sum(len(r["arms"][arm].get("dispatch_changes", [])) for r in records)
        metrics[arm] = totals
    return dict(pairs=len(records), measured_paths=2*len(records), replay_verified_paths=2*len(records),
                primary_candidate_minus_static=float(np.mean(deltas)), by_load=by_load,
                paired_95pct_ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                improved_pairs=sum(x < -1e-8 for x in map(float, deltas)),
                tied_pairs=sum(abs(x) <= 1e-8 for x in map(float, deltas)),
                worsened_pairs=sum(x > 1e-8 for x in map(float, deltas)), arm_metrics=metrics)


def attempt_records(roots=None, pattern="*/*/*.json"):
    """Read the union of local/mirrored evidence; never infer an interruption cause."""
    files = {}
    for root in (RESULTS, MIRROR) if roots is None else roots:
        for path in (root / "attempts").glob(pattern):
            relative = path.relative_to(root)
            content = path.read_bytes()
            if relative in files and files[relative] != content:
                raise RuntimeError(f"Attempt evidence differs at {relative}")
            files[relative] = content
    return files


def attempt_counts(roots=None):
    roots = (RESULTS, MIRROR) if roots is None else roots
    files = attempt_records(roots, "*/*/start.json")
    files.update(attempt_records(roots, "*/*/terminal.json"))
    starts = {p.parent: json.loads(data) for p, data in files.items() if p.name == "start.json"}
    ends = {p.parent: json.loads(data) for p, data in files.items() if p.name == "terminal.json"}
    cases = schedule()
    completed = sum(any((root / "pairs" / f"{load}_{seed}.json.gz").is_file()
                        for root in roots) for load, seed, _ in cases)
    return dict(planned_pairs=len(cases), completed_pairs=completed, attempts=len(starts),
                completed_attempts=sum(e["status"] == "completed" for e in ends.values()),
                failed_attempts=sum(e["status"] == "failed" for e in ends.values()),
                interrupted_attempts=sum(e["status"] == "interrupted" for e in ends.values()),
                unresolved_attempts=sum(p not in ends for p in starts),
                retries=sum(s["retry_of"] is not None for s in starts.values()))


def measured_attempt(load, seed, order, lock_digest, local, mirror):
    previous = [json.loads(data) for data in
                attempt_records(pattern=f"{load}_{seed}/*/start.json").values()]
    previous.sort(key=lambda item: (item["started_ns"], item["attempt_id"]))
    attempt_id = uuid.uuid4().hex
    relative = Path("attempts") / f"{load}_{seed}" / attempt_id
    started = time.monotonic()
    sequence = 0
    phase = "starting"

    def save(name, record):
        wire = json_bytes(record)
        for root in (RESULTS, MIRROR):
            write_once(root / relative / name, wire)

    def observe(kind, detail):
        nonlocal sequence, phase
        phase = kind
        sequence += 1
        save(f"{sequence:03d}-{kind}.json", dict(kind=kind, elapsed_s=time.monotonic()-started, **detail))

    save("start.json", dict(attempt_id=attempt_id, load=load, seed=seed, order=list(order),
                            protocol_sha256=lock_digest, started_ns=time.time_ns(),
                            checkout=str(PROJECT), runtime=str(RUNTIME), package=str(ARCHIVE) if ARCHIVE else None,
                            local=str(RESULTS), mirror=str(MIRROR),
                            state="started", retry_of=previous[-1]["attempt_id"] if previous else None))
    try:
        pair = fit_pair(load, seed, order, lock_digest, observe=observe)
        wire = gzip.compress(json_bytes(pair), mtime=0)
        observe("publishing_local", {})
        write_once(local, wire)
        observe("publishing_mirror", {})
        write_once(mirror, wire)
    except BaseException as exc:
        # Preserve the original exception even if the evidence destination also fails.
        try:
            save("terminal.json", dict(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit,
                                                                               InterruptedError)) else "failed",
                                        phase=phase, error_type=type(exc).__name__,
                                        elapsed_s=time.monotonic()-started))
        except Exception:
            pass  # Any unmatched start remains explicitly unresolved.
        raise
    save("terminal.json", dict(status="completed", phase="published", elapsed_s=time.monotonic()-started))
    return pair, wire


def run():
    load_runtime()
    with exclusive_run():
        lock_bytes = json_bytes(provenance())
        lock_digest = hashlib.sha256(lock_bytes).hexdigest()
        write_once(RESULTS / "protocol-lock.json", lock_bytes)
        write_once(MIRROR / "protocol-lock.json", lock_bytes)
        for relative, content in attempt_records().items():
            for root in (RESULTS, MIRROR):
                write_once(root / relative, content)
        records = []
        warmed = False
        cases = schedule()
        for load, seed, order in cases:
            relative = Path("pairs") / f"{load}_{seed}.json.gz"
            local, mirror = RESULTS / relative, MIRROR / relative
            if mirror.exists() and not local.exists():
                write_once(local, mirror.read_bytes())
            if local.exists():
                pair = resume_pair(local, load, seed, order, lock_digest)
                wire = local.read_bytes()
            else:
                if not warmed:
                    warm()
                    warmed = True
                pair, wire = measured_attempt(load, seed, order, lock_digest, local, mirror)
            write_once(mirror, wire)
            records.append(pair)
            print(f"{len(records)}/{len(cases)} verified pairs: {load} {seed}", flush=True)
        summary = json_bytes(summarize(records))
        for root in (RESULTS, MIRROR):
            write_once(root / "summary.json", summary)
        counts = json_bytes(attempt_counts())
        for root in (RESULTS, MIRROR):
            write_once(root / f"attempt-counts-{hashlib.sha256(counts).hexdigest()}.json", counts)
        print(summary.decode(), end="")


def status():
    cases = schedule()
    saved = sum((RESULTS / "pairs" / f"{load}_{seed}.json.gz").is_file() for load, seed, _ in cases)
    print(f"{saved}/{len(cases)} paired checkpoints. Primary endpoint: final shipment loss.")
    print(f"Workspace: {PROJECT}\nRuntime: {RUNTIME}\nOptional historical package: {ARCHIVE}\nLocal: {RESULTS}\nMirror: {MIRROR}")
    missing = missing_prerequisites()
    print("Runtime prerequisites unavailable: " + ", ".join(missing) if missing
          else "Runtime files present; full verify is still required for readiness.")
    roots = [RESULTS]
    try:
        if MIRROR.is_dir():
            roots.append(MIRROR)
        else:
            print("Archive checkpoints unavailable; counts cover local evidence only.")
    except OSError:
        print("Archive checkpoints unavailable; counts cover local evidence only.")
    print(json.dumps(attempt_counts(roots), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "run", "runtime-python", "runtime-check", "storage-check"])
    args = parser.parse_args()
    if not __debug__:
        parser.error("The original engine requires assertions. Run without -O.")
    try:
        if args.action == "run":
            run()
        elif args.action == "runtime-python":
            missing = missing_prerequisites()
            if missing:
                raise RuntimeError("Runtime prerequisites unavailable: " + ", ".join(missing))
            print(sys.executable)
        elif args.action == "runtime-check":
            load_runtime()
            print(f"Verified reference receipts, executable inputs and pinned packages at {RUNTIME}")
        elif args.action == "storage-check":
            probe_result_stores(RESULTS, MIRROR)
            print(f"Immutable publication verified for {RESULTS} and {MIRROR}")
        else:
            status()
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
