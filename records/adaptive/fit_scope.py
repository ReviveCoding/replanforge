"""Train a depth-limited decision tree on measured losses of all three actions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from window_experiment import BASE, ROOT, SPEC, np, predict, write_csv


def training_table(path):
    groups = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (r["load"], int(r["seed"]), int(r["call_id"]))
            assert r["scope"] not in groups[key]
            groups[key][r["scope"]] = r
    states = []
    for (load, seed, call_id), arms in sorted(groups.items()):
        assert set(arms) == set(SPEC["actions"])
        base = arms[BASE]
        for field in ["state_hash", "window_end", "call_time", "stratum_size"] + SPEC["features"]:
            assert len({r[field] for r in arms.values()}) == 1
        states.append(dict(load=load, seed=seed, call_id=call_id,
                           weight=int(base["stratum_size"]),
                           x=[float(base[f]) for f in SPEC["features"]],
                           losses=[float(arms[a]["window_loss"]) for a in SPEC["actions"]]))
    return states


def fit(states):
    x = np.array([r["x"] for r in states])
    weights = np.array([r["weight"] for r in states])
    costs = np.array([r["losses"] for r in states])
    costs = weights[:, None] * (costs - costs[:, [SPEC["actions"].index(BASE)]])
    scenarios = np.array([r["seed"]*2 + SPEC["loads"].index(r["load"]) for r in states])
    cuts = [np.unique(np.quantile(col, SPEC["quantile_grid"], method="nearest")) for col in x.T]

    def enough(rows):
        return (len(rows) >= SPEC["min_leaf_states"] and
                len(np.unique(scenarios[rows])) >= SPEC["min_leaf_scenarios"])

    def search(rows, levels):
        sums = costs[rows].sum(axis=0)
        action = next(i for i, c in enumerate(sums) if c <= min(sums) + 1e-8)
        best_cost, best_splits = sums[action], 0
        best = dict(action=SPEC["actions"][action], development_states=len(rows))
        if levels and len(rows) >= 2*SPEC["min_leaf_states"]:
            for feature, grid in enumerate(cuts):
                for threshold in grid:
                    mask = x[rows, feature] <= threshold
                    left_ids, right_ids = rows[mask], rows[~mask]
                    if not enough(left_ids) or not enough(right_ids):
                        continue
                    lv, ln, left = search(left_ids, levels-1)
                    rv, rn, right = search(right_ids, levels-1)
                    value, splits = lv+rv, ln+rn+1
                    if value < best_cost-1e-8 or (abs(value-best_cost) <= 1e-8 and splits < best_splits):
                        best_cost, best_splits = value, splits
                        best = dict(feature=feature, threshold=float(threshold), left=left, right=right)
        return best_cost, best_splits, best

    return search(np.arange(len(states)), SPEC["max_depth"])[2]


def describe(tree):
    if "action" in tree:
        return tree["action"]
    return (SPEC["features"][tree["feature"]] + " <= " + f'{tree["threshold"]:.8g}' +
            " ? (" + describe(tree["left"]) + ") : (" + describe(tree["right"]) + ")")


def summarize(rows, column):
    weights = np.array([r["stratum_size"] for r in rows])
    d = np.array([r[column] - r["affected_loss"] for r in rows])
    return dict(weighted_paired_difference=float(np.average(d, weights=weights)),
                weighted_window_loss=float(np.average([r[column] for r in rows], weights=weights)),
                states=len(rows), improved=int(sum(d < -1e-8)), tied=int(sum(abs(d) <= 1e-8)),
                worse=int(sum(d > 1e-8)))


def train(out):
    path = out/"window_labels.csv"
    assert not (out/"frozen_tree.json").exists()
    assert not (out/"eval_traces.jsonl.gz").exists(), "Freeze before any evaluation episode"
    states = training_table(path)
    unique_seeds = sorted({r["seed"] for r in states})
    rng = np.random.default_rng(30247)
    shuffled = rng.permutation(unique_seeds)
    fold_id = {int(seed): idx % 5 for idx, seed in enumerate(shuffled)}
    tree = fit(states)
    trees = [fit([r for r in states if fold_id[r["seed"]] != f]) for f in range(5)]
    checks = []
    for r in states:
        fold = fold_id[r["seed"]]
        seen, held = predict(tree, r["x"]), predict(trees[fold], r["x"])
        losses = dict(zip(SPEC["actions"], r["losses"]))
        checks.append(dict(load=r["load"], seed=r["seed"], call_id=r["call_id"], fold=fold,
                           stratum_size=r["weight"], in_sample_scope=seen, held_out_scope=held,
                           in_sample_loss=losses[seen], held_out_loss=losses[held],
                           hindsight_min_window_loss=min(losses.values()), **{a+"_loss":v for a,v in losses.items()}))
    checksums = {name: hashlib.sha256(path_.read_bytes()).hexdigest()
                 for name,path_ in [("training_sha256",path),("protocol_sha256",ROOT/"adaptive_protocol.json")]}
    model = dict(tree=tree, expression=describe(tree), input_features=SPEC["features"], **checksums)
    (out/"frozen_tree.json").write_text(json.dumps(model, indent=2)+"\n")
    write_csv(out/"development_fold_predictions.csv", checks)
    report = dict(fold_trees=[describe(t) for t in trees],
                  scores={k:summarize(checks,k) for k in ["in_sample_loss","held_out_loss",
                          "affected_loss","minimal_loss","full_loss","hindsight_min_window_loss"]})
    (out/"development_diagnostics.json").write_text(json.dumps(report, indent=2)+"\n")
    print("Frozen:",model["expression"],flush=True)
    print("Out-of-fold mean paired window difference:",report["scores"]["held_out_loss"]["weighted_paired_difference"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    train(parser.parse_args().output)
