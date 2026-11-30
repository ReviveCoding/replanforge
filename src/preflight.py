"""Verify policy boundaries, the dispatch hook, replay, and interruption/restart."""
from contextlib import ExitStack, redirect_stdout
import argparse
import gzip
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import worker_trial as t
from worker_rule import last_worker_choice


def rule_checks():
    machines = [SimpleNamespace(queue=[0], active=None), SimpleNamespace(queue=[1], active=None),
                SimpleNamespace(queue=[], active=2)]
    jobs = {0: SimpleNamespace(weight=2, due=5.0, times=(1.0, 3.0, 0)),
            1: SimpleNamespace(weight=4, due=4.0, times=(3.0, 1.0, 0))}
    plant = SimpleNamespace(machines=machines, worker_limit=2, jobs=jobs)
    choices = [(0.0, 0), (2.0, 1)]
    assert last_worker_choice(plant, choices, 0) == 1
    assert last_worker_choice(plant, choices[:1], 0) == 0
    machines[2].active = None
    assert last_worker_choice(plant, choices, 0) == 0
    machines[2].active = 2
    jobs[1].due = 5.0
    assert last_worker_choice(plant, choices, 0) == 0
    jobs[1].due, jobs[1].times = 4.0, (0, 1.01, 0)
    assert last_worker_choice(plant, choices, 0) == 0
    jobs[1].times, jobs[1].weight = (3, 1, 0), 2
    assert last_worker_choice(plant, choices, 0) == 0
    jobs[1].weight = jobs[0].weight = 4
    assert last_worker_choice(plant, choices, 0) == 0


@t.host_solver_slot()
def archived_checks():
    t.load_runtime()
    files = sorted((t.FORWARD / "results/shop").glob("*_resources.json.gz"))
    if len(files) != 72:
        raise RuntimeError("Full historical replay requires the release evidence archive (72 resource traces).")
    past = {t.shop.read_gz(p)["seed"] for p in files}
    planned = t.schedule()
    assert not past.intersection(seed for _, seed, _ in planned)
    assert len(planned) == len({seed for _, seed, _ in planned}) == 72
    for load in t.DESIGN["loads"]:
        group = [item for item in planned if item[0] == load]
        assert len(group) == 24 and sum(order[0]=="static" for _, _, order in group) == 12
        p = next(f for f in files if f.name.startswith(load + "_"))
        archived = t.shop.read_gz(p)
        scene = t.shop.make(load, archived["seed"])
        ref = archived["arms"]["static"]
        t.verify_episode(ref, t.shop.episode(scene, "static", "resources", t.FREQUENCY, replay=ref["calls"]))
        t.verify_episode(ref, t.episode(scene, "static", ref["calls"]))
    data = json.loads((t.PROJECT / "descriptive.json").read_text())
    old = max((x for x in data if x["arm"] == "static"),
              key=lambda x: x["clear"].get("low_before_urgent_earlier_due_no_longer", 0))
    scene = t.shop.make(old["load"], old["seed"])
    candidate = t.episode(scene, "due_time")
    t.verify_episode(candidate, t.episode(scene, "due_time", candidate["calls"]))
    assert len(candidate["dispatch_changes"]) > 0
    return dict(unchanged_archive_paths=3, hook_parity_paths=3, candidate_smoke_seed=old["seed"],
                candidate_smoke_replayed=True, candidate_rule_exercised=True)


def restart_check():
    # The data here are fabricated solely to exercise the real checkpoint and summary pipeline.
    def fake_pair(load, seed, order, lock_digest, observe=None):
        summary = dict(clear_loss=200., operation_loss=100., last_completion=80., end_to_end_s=.5,
                       loss_w4=35., clear_tard_w1=6., jobs_w1=3)
        arms = {"static": {"summary": summary}, "due_time": {"summary": dict(summary, clear_loss=198.)}}
        return dict(load=load, seed=seed, order=list(order), protocol_sha256=lock_digest,
                    replay_verified=True, arms=arms)
    with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
        stack.enter_context(patch("evidence_io.require_independent_volumes"))  # one fixture filesystem
        root = Path(folder)
        (root / "archive/baseline").mkdir(parents=True)
        (root / "archive/baseline/G7_Reproduction_Kit_EN.zip").touch()
        for key, val in {"ARCHIVE": root / "archive", "RESULTS": root / "local",
                         "MIRROR": root / "archive/mirror", "DESIGN": dict(t.DESIGN, pairs_per_load=2,
                                                                         bootstrap_replicates=20)}.items():
            stack.enter_context(patch.object(t, key, val))
        stack.enter_context(patch.object(t, "warm"))
        stack.enter_context(patch.object(t, "load_runtime"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        n = 0
        def stop_on_second(*args, **kwargs):
            nonlocal n
            n += 1
            if n == 2:
                raise InterruptedError("intentional fixture interruption")
            return fake_pair(*args, **kwargs)
        with patch.object(t, "fit_pair", side_effect=stop_on_second):
            try:
                t.run()
            except InterruptedError:
                pass
            else:
                raise AssertionError("Fixture interrupt did not occur")
        saved = list((t.RESULTS / "pairs").glob("*.json.gz"))
        assert len(saved) == 1
        saved[0].unlink()  # Recover the complete pair from the E: mirror fixture.
        with patch.object(t, "fit_pair", side_effect=fake_pair) as measured:
            t.run()
            assert measured.call_count == 5
        with patch.object(t, "fit_pair", side_effect=AssertionError("Pair reran")):
            t.run()
        local_report = (t.RESULTS / "summary.json").read_bytes()
        assert local_report == (t.MIRROR / "summary.json").read_bytes()
        summary = json.loads(local_report)
        assert summary["primary_candidate_minus_static"] == -2 and summary["paired_95pct_ci"] == [-2., -2.]
        assert len(list((t.MIRROR / "pairs").glob("*.json.gz"))) == 6
        for item in (t.MIRROR / "pairs").glob("*.json.gz"):
            assert json.loads(gzip.decompress(item.read_bytes()))["replay_verified"]


def pure_checks():
    rule_checks()
    planned = t.schedule()
    assert planned == t.schedule()
    assert len(planned) == len({seed for _, seed, _ in planned}) == 72
    for load in t.DESIGN["loads"]:
        group = [item for item in planned if item[0] == load]
        assert len(group) == 24 and sum(order[0] == "static" for _, _, order in group) == 12


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pure', action='store_true', help='Rule and schedule checks only; not readiness')
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O.")
    pure_checks()
    if args.pure:
        print(json.dumps(dict(rule_boundaries=True, planned_pairs=72, readiness="not_checked")))
        raise SystemExit(0)
    try:
        t.load_runtime()
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    restart_check()
    report = archived_checks()
    print(json.dumps(dict(rule_boundaries=True, checkpoint_restart_and_mirror=True,
                          planned_pairs=72, prospective_paths_executed=0, **report), sort_keys=True))
