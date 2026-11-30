"""Reconstruct every released measurement from its recorded incumbent and elapsed time."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit import audit, close
from experiment import read_scenario
from optimizer import check_proposal
from plant import generate, score, scope_jobs
from window_experiment import (BASE, CFG, ROOT, SPEC, Plant, choose_checkpoints, digest, features,
                               fork_fingerprint, predict, read_lines, record_trace, schedule, steps)

ISSUE_FIELDS = ("snapshot", "snapshot_up", "snapshot_lag", "disturbed", "movable", "proposal",
                "status", "incumbent_available", "old_score", "proposal_score", "compute_cpu_s",
                "compute_wall_s", "model_s", "solver_s", "decode_s", "binary", "variables",
                "rows", "node_count", "mip_gap")


def reconstruct(sc, calls, end, tree=None, fork=None):
    p = Plant(sc)

    def issue(plant, scope, idx):
        ref = calls[idx]
        v = plant.view()
        action = ref.get("chosen_scope", BASE)
        if tree is not None:
            vals = features(v)
            assert vals == ref["features"]
            assert predict(tree, vals) == action
            assert 0 <= ref["routing_wall_s"] <= ref["compute_wall_s"]
        assert ref["snapshot"] == v.queues and ref["snapshot_up"] == v.up
        assert ref["snapshot_lag"] == v.release_lag and ref["disturbed"] == sorted(v.disturbed)
        if fork and idx == fork["call_id"]:
            assert fork_fingerprint(plant) == fork["state_hash"]
        movable = scope_jobs(v, action)
        assert sorted(movable) == ref["movable"]
        close(score(v, v.queues), ref["old_score"])
        proposal = ref["proposal"]
        assert ref["incumbent_available"] == (proposal is not None)
        if proposal is not None:
            assert check_proposal(v, proposal, movable)
            close(score(v, proposal), ref["proposal_score"])
        return {k:ref[k] for k in ISSUE_FIELDS}

    log = steps(p, end, BASE, 1., issue=issue)
    trace = record_trace(p, log, end)
    for actual, saved in zip(log, calls, strict=True):
        for field in ["id", "called_at", "return_at", "apply_at", "decision", "active_id",
                      "before", "after", "invalid", "locked_removed", "window_events"]:
            assert actual.get(field) == saved.get(field), (saved["id"], saved["called_at"], field)
    trace["timing"] = "measured"
    audit(trace, sc, horizon=end)
    return trace


def verify_summary(found, expected):
    assert found.keys() == expected.keys()
    for field in found:
        if field != "validation_s":
            close(found[field], expected[field])


def independently_integrate(jobs, start, end):
    total = 0.
    for j in jobs:
        stop = min(end, j["completed_at"]) if j["completed_at"] is not None else end
        total += j["weight"] * max(0., stop - max(start, j["due"], j["release"]))
        total += CFG["flow_cost"] * max(0., stop - max(start, j["release"]))
    return total


def inspect_phase(out, phase, stats, tree=None):
    prefix = "dev" if phase == "development" else "eval"
    scenarios = {}
    for tape in read_lines(out/f"{prefix}_scenarios.jsonl.gz"):
        key = (tape["load"], tape["seed"])
        assert key not in scenarios and digest(tape) == digest(generate(*key).export())
        scenarios[key] = read_scenario(tape)
    assert set(scenarios) == set(schedule(phase))
    name = "dev_parents" if phase == "development" else "eval_traces"
    parents, eval_keys = {}, set()
    if phase == "evaluation":
        with (out/"evaluation_episodes.csv").open() as f:
            episode_rows = list(csv.DictReader(f))
        by_arm = {(r["load"],int(r["seed"]),r["arm"]):r for r in episode_rows}
        assert len(by_arm) == len(episode_rows)
    for saved in read_lines(out/f"{name}.jsonl.gz"):
        key = (saved["load"], saved["seed"])
        arm = saved.get("arm", BASE)
        trace = reconstruct(scenarios[key], saved["calls"], CFG["horizon_s"],
                            tree if arm == "adaptive" else None)
        assert trace["jobs"] == saved["jobs"] and trace["events"] == saved["events"]
        verify_summary(trace["summary"], saved["summary"])
        stats[prefix+"_full_episodes"] += 1
        stats[prefix+"_full_calls"] += len(saved["calls"])
        stats[prefix+"_full_events"] += len(saved["events"])
        if phase == "development":
            assert key not in parents
            assert set(saved["sampled"]) == choose_checkpoints(key[1], key[0]).keys()
            parents[key] = saved
        else:
            assert (*key, arm) not in eval_keys
            eval_keys.add((*key, arm))
            summary_row = by_arm[(*key,arm)]
            for name, value in saved["summary"].items():
                close(float(summary_row[name]), value)
            selected = Counter(r["chosen_scope"] for r in saved["calls"] if r["status"] != "busy")
            for action in SPEC["actions"]:
                assert selected[action] == int(summary_row["n_"+action])
            close(float(summary_row["routing_wall_s"]), sum(r.get("routing_wall_s",0.) for r in saved["calls"]))
            if arm != "adaptive":
                assert all(r.get("chosen_scope", BASE) == BASE for r in saved["calls"])
    if phase == "evaluation":
        low = SPEC["evaluation_seed_bounds"][0]
        expected = {(*k,arm) for k in scenarios for arm in ["fixed_affected","adaptive"]}
        expected |= {(*k,"fixed_repeat") for k in scenarios if (k[1]-low)%SPEC["repeat_every"] == 0}
        assert eval_keys == expected == by_arm.keys()
        return
    with (out/"window_labels.csv").open() as f:
        labels = {(r["load"], int(r["seed"]), int(r["call_id"]), r["scope"]):r for r in csv.DictReader(f)}
    expected = {(*key, idx, action) for key, parent in parents.items() for idx in parent["sampled"]
                if idx not in parent["busy_sampled"] for action in SPEC["actions"]}
    verified = set()
    for branch in read_lines(out/"dev_forks.jsonl.gz"):
        key = (branch["load"], branch["seed"])
        idx = branch["call_id"]
        item = (*key, idx, branch["scope"])
        assert item not in verified and item in expected
        verified.add(item)
        raw = labels[item]
        assert raw["state_hash"] == branch["state_hash"]
        start = CFG["first_call_s"] + idx*CFG["call_interval_s"]
        end = min(start+SPEC["label_horizon_s"], CFG["horizon_s"])
        close(float(raw["window_end"]), end)
        close(float(raw["call_time"]), start)
        original = parents[key]["calls"]
        suffix = branch["calls"]
        assert suffix[0]["chosen_scope"] == branch["scope"]
        assert all(r.get("chosen_scope", BASE) == BASE for r in suffix[1:])
        calls = original[:idx] + suffix
        trace = reconstruct(scenarios[key], calls, end, fork=branch)
        assert digest(trace["jobs"]) == branch["jobs_hash"] and digest(trace["events"]) == branch["events_hash"]
        verify_summary(trace["summary"], branch["summary"])
        first = suffix[0]
        v = first["snapshot"]
        waiting = sum(map(len, v))
        jobs = {j.id:j for j in scenarios[key].jobs}
        slack = [jobs[j].due - (start + first["snapshot_lag"][m] +
                 sum(jobs[k].times[m] for k in q[:i+1])) for m,q in enumerate(v) for i,j in enumerate(q)]
        affected = {j for q in v for i,k in enumerate(q) if k in first["disturbed"]
                    for j in q[max(0,i-1):i+2]}
        vals = [waiting, sum(first["snapshot_up"]), len(affected)/waiting if waiting else 0., min(slack, default=0.)]
        for feature, value in zip(SPEC["features"], vals, strict=True):
            close(value,float(raw[feature]))
        split = min(first["return_at"],end)
        pre = independently_integrate(trace["jobs"],start,split)
        post = independently_integrate(trace["jobs"],split,end)
        terminal = trace["summary"]["terminal_loss"]
        for field, val in [("pre_return_cost",pre),("post_return_cost",post),
                           ("terminal_penalty",terminal),("terminal_wip",trace["summary"]["wip"]),
                           ("window_loss",pre+post+terminal)]:
            close(float(raw[field]),val)
        assert raw["decision"] == first["decision"] and raw["status"] == first["status"]
        assert (raw["changed_at"] != "") == (raw["decision"] == "applied")
        if raw["changed_at"]:
            close(float(raw["changed_at"]), first["apply_at"])
        stats["forks"] += 1
        stats["suffix_calls"] += len(suffix)
    assert verified == expected == labels.keys()


def verify(out):
    from fit_scope import fit, training_table

    stats = Counter()
    model = json.loads((out/"frozen_tree.json").read_text())
    assert model["training_sha256"] == hashlib.sha256((out/"window_labels.csv").read_bytes()).hexdigest()
    assert model["protocol_sha256"] == hashlib.sha256((ROOT/"adaptive_protocol.json").read_bytes()).hexdigest()
    assert not (set(schedule("development")) & set(schedule("evaluation")))
    states = training_table(out/"window_labels.csv")
    assert fit(states) == model["tree"]
    with (out/"development_fold_predictions.csv").open() as f:
        held_out = {(r["load"],int(r["seed"]),int(r["call_id"])):r for r in csv.DictReader(f)}
    fold_sets = {i: {s["seed"] for s in states
                     if int(held_out[s["load"],s["seed"],s["call_id"]]["fold"]) == i}
                 for i in range(5)}
    assert set.union(*fold_sets.values()) == {s["seed"] for s in states}
    assert sum(map(len,fold_sets.values())) == len(set.union(*fold_sets.values()))
    for i,seeds in fold_sets.items():
        fitted = fit([s for s in states if s["seed"] not in seeds])
        for s in states:
            if s["seed"] in seeds:
                row = held_out[s["load"],s["seed"],s["call_id"]]
                assert predict(fitted,s["x"]) == row["held_out_scope"]
    stats["verified_group_holdout_folds"] = len(fold_sets)
    inspect_phase(out, "development", stats)
    inspect_phase(out, "evaluation", stats, model["tree"])
    stats["feasibility_or_ledger_mismatches"] = 0
    (out/"verification.json").write_text(json.dumps(dict(stats), indent=2)+"\n")
    print(json.dumps(dict(stats)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
