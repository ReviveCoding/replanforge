"""Paired full-episode estimates, timing variability, and development mechanism diagnostics."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from window_experiment import BASE, SPEC, np, read_lines, write_csv

METRICS = ["operation_loss","weighted_tardiness_s","terminal_loss","observed_flow_s","tardiness_s",
           "arrivals","completed","wip","throughput_per_s","late_jobs_at_close","compute_wall_s",
           "compute_cpu_s","applied","no_incumbent","limit_hits","limit_with_incumbent",
           "stale_rejected","mandatory_transfers","discretionary_reroutes","discretionary_inversions",
           "scheduled_calls","solver_calls","busy_skips","unfinished_calls","routing_wall_s"]


def pair_estimates(episodes):
    results = []
    for alternative in ["adaptive","fixed_repeat"]:
        for scope in ["both"] + SPEC["loads"]:
            loads = SPEC["loads"] if scope == "both" else [scope]
            paired = []
            for load in loads:
                pairs = sorted((r for (l, seed, arm),r in episodes.items()
                                if l == load and arm == alternative), key=lambda r:int(r["seed"]))
                base = [episodes[load,int(r["seed"]),"fixed_affected"] for r in pairs]
                paired.append((base, pairs))
            rng = np.random.default_rng(SPEC["bootstrap_seed"])
            indices = [rng.integers(0,len(base),size=(SPEC["bootstrap_draws"],len(base)))
                       for base,_ in paired]
            for metric in METRICS:
                first, second, boot_a, boot_b = [], [], [], []
                for (base, tests), ix in zip(paired, indices, strict=True):
                    a = np.array([float(r[metric]) for r in base])
                    b = np.array([float(r[metric]) for r in tests])
                    first.extend(a)
                    second.extend(b)
                    boot_a.append(a[ix].mean(axis=1))
                    boot_b.append(b[ix].mean(axis=1))
                first, second = np.array(first), np.array(second)
                delta = second-first
                a, b = np.mean(boot_a,axis=0), np.mean(boot_b,axis=0)
                lo, hi = np.percentile(b-a,[2.5,97.5])
                r = dict(alternative=alternative, load=scope, metric=metric, n=len(delta),
                         fixed_mean=first.mean(), alternative_mean=second.mean(), delta=delta.mean(),
                         delta_low=lo, delta_high=hi, lower_n=int(sum(delta < -1e-8)),
                         tie_n=int(sum(abs(delta) <= 1e-8)), higher_n=int(sum(delta > 1e-8)),
                         mean_abs_pair_difference=np.abs(delta).mean())
                if metric == "operation_loss":
                    r["relative_loss_reduction_pct"] = 100*(1-second.mean()/first.mean())
                    r["relative_low"],r["relative_high"] = np.percentile(100*(1-b/a),[2.5,97.5])
                else:
                    r.update(relative_loss_reduction_pct=None,relative_low=None,relative_high=None)
                results.append(r)
    return results


def call_diagnostics(out):
    stats = defaultdict(lambda:dict(all=Counter(),nonempty=Counter(),meaningful=Counter(),
                                    decisions=Counter(), status=Counter(), window_events=Counter(),
                                    solved_wall=[], routed_wall=[]))
    for trace in read_lines(out/"eval_traces.jsonl.gz"):
        a = stats[trace["arm"]]
        for r in trace["calls"]:
            a["decisions"][r["decision"]] += 1
            a["status"][r["status"]] += 1
            if r["status"] == "busy":
                continue
            selected = r["chosen_scope"]
            a["all"][selected] += 1
            if "routing_wall_s" in r:
                a["routed_wall"].append(r["routing_wall_s"])
            a["window_events"].update(r["window_events"])
            if r["status"] != "empty":
                a["nonempty"][selected] += 1
                a["solved_wall"].append(r["compute_wall_s"])
            affected = {j for q in r["snapshot"] for i, k in enumerate(q) if k in r["disturbed"]
                        for j in q[max(0,i-1):i+2]}
            if affected != set(r["movable"]):
                a["meaningful"][selected] += 1
    for record in stats.values():
        for key in ["solved_wall","routed_wall"]:
            vals = record.pop(key)
            record[key+"_ms"] = dict(p50=1000*np.median(vals),p95=1000*np.percentile(vals,95),
                                     mean=1000*np.mean(vals)) if vals else None
    return dict(stats)


def window_diagnostics(out):
    by_key = defaultdict(dict)
    with (out/"window_labels.csv").open() as f:
        for r in csv.DictReader(f):
            by_key[r["load"],int(r["seed"]),int(r["call_id"])][r["scope"]] = r
    with (out/"development_fold_predictions.csv").open() as f:
        choices = list(csv.DictReader(f))
    components = {}
    for regime in ["in_sample_scope","held_out_scope"]:
        weighted = Counter()
        for r in choices:
            ar = by_key[r["load"],int(r["seed"]),int(r["call_id"])]
            base, alt = ar[BASE], ar[r[regime]]
            w = float(r["stratum_size"])
            for metric in ["pre_return_cost","post_return_cost","terminal_penalty","terminal_wip","window_loss"]:
                weighted[metric] += w*(float(alt[metric])-float(base[metric]))
            weighted["denominator"] += w
        components[regime] = {k:v/weighted["denominator"] for k,v in weighted.items() if k != "denominator"}
    counts = Counter()
    for arms in by_key.values():
        for r in arms.values():
            counts[r["decision"]] += 1
    return dict(component_differences=components, first_decisions=counts)


def main(out):
    with (out/"evaluation_episodes.csv").open() as f:
        episodes = {(r["load"],int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
    contrasts = pair_estimates(episodes)
    write_csv(out/"paired_metrics.csv", contrasts)
    primary = next(r for r in contrasts if
                   (r["metric"],r["alternative"],r["load"]) == ("operation_loss","adaptive","both"))
    provenance = json.loads((out/"verification.json").read_text())
    eligible = primary["delta_high"] < 0 and provenance["feasibility_or_ledger_mismatches"] == 0
    result = dict(primary=primary, selection="adaptive" if eligible else "fixed_affected",
                  calls=call_diagnostics(out), windows=window_diagnostics(out))
    (out/"analysis.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"selection":result["selection"],"primary":primary}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
