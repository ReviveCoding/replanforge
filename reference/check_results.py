"""Recompute selected published and corrected G7 quantities from episode rows and physical traces."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import sys
import numpy as np

LOADS = ("moderate", "transition", "heavy")

def read_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)

def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def close(value, expected, tolerance=1e-7):
    if not math.isclose(value, expected, rel_tol=0.0, abs_tol=tolerance):
        raise ValueError(f"Observed {value}; expected {expected} ± {tolerance}")

def stratified(groups, draws, seed):
    rng = np.random.default_rng(seed)
    samples = np.zeros(draws)
    for group in groups:
        values = np.array(group)
        for start in range(0, draws, 200):
            end = min(start + 200, draws)
            ids = rng.integers(len(values), size=(end - start, len(values)))
            samples[start:end] += values[ids].mean(axis=1) / len(groups)
    low, high = np.quantile(samples, [.025, .975])
    return [float(np.mean([np.mean(g) for g in groups])), float(low), float(high)]

def verify_report_tables(work):
    fixtures = Path(__file__).resolve().parent / "expected" / "report_contrasts.csv"
    cases = rows(fixtures)
    tables = {}
    for case in cases:
        name = case["table"]
        if name not in tables:
            tables[name] = rows(work / name)
        selector = json.loads(case["select"])
        matched = [row for row in tables[name] if all(row[k] == v for k, v in selector.items())]
        if len(matched) != 1:
            raise ValueError(f"{name} has {len(matched)} rows for {selector}; expected one.")
        for statistic in ("estimate", "lower", "upper"):
            column = case[statistic + "_column"]
            printed = case[statistic]
            decimals = len(printed.partition(".")[2])
            tolerance = 0.5 * 10 ** -decimals + 1e-9
            observed = float(matched[0][column])
            if not math.isclose(observed, float(printed), rel_tol=0.0, abs_tol=tolerance):
                raise ValueError(f"{name} {selector} {column}: observed {observed}, printed {printed}")
    print(f"Matched {3 * len(cases)} printed numbers in {len(cases)} comparisons.", file=sys.stderr)


def historical(work):
    plans = [
        ("scope", "results/episodes.csv", "scope", ("minimal", "affected", "full"),
         {"split":"evaluation", "timing":"measured"}, (521.35,482.50,477.41)),
        ("adaptive", "results/evaluation_episodes.csv", "arm", ("fixed_affected","adaptive"),
         {}, (422.48,433.27)),
        ("pair", "results/episodes.csv", "arm", ("fixed","fixed_pair","fixed_forecast"),
         {}, (480.61,471.97,464.71)),
        ("displaced","results/episodes.csv","arm",("simple","combined"),{},(447.80,441.29)),
        ("learned","analysis/episodes.csv","arm",("insert","static","learned","learned_both"),
         {"clock":"common"},(409.73,407.19,407.15,410.19)),
    ]
    out = {}
    for stage, relative, column, arms, filters, expected in plans:
        selected = [r for r in rows(work/stage/relative)
                    if r["load"] in LOADS and all(r[k]==v for k,v in filters.items())]
        values = {}
        for arm, target in zip(arms, expected, strict=True):
            by_load = defaultdict(list)
            for r in selected:
                if r[column] == arm:
                    by_load[r["load"]].append(float(r["operation_loss"]))
            value = mean(mean(v) for v in by_load.values())
            close(value, target, .0051)
            values[arm] = value
        out[stage] = values
    candidates = defaultdict(list)
    for r in rows(work/"learned/analysis/candidate_outcomes.csv"):
        if r["load"] in LOADS and r["key"] in ("insert","exchange"):
            candidates[(r["load"],r["seed"],r["call"])].append(r)
    assert len(candidates)==368
    published, best_type, best_with_hold = [],[],[]
    for choices in candidates.values():
        static = min(choices,key=lambda r:float(r["static_hat"]))
        best = min(float(r["total"]) for r in choices)
        published.append(float(static["total"]))
        best_type.append(best)
        best_with_hold.append(min(0.,best))
    out["hindsight_per_eligible_state"] = {
        "states":len(candidates), "type_ranking":mean(published)-mean(best_type),
        "additional_hold":mean(best_type)-mean(best_with_hold)}
    close(out["hindsight_per_eligible_state"]["type_ranking"],3.24,.005)
    close(out["hindsight_per_eligible_state"]["additional_hold"],8.06,.005)
    return out

def forward(work):
    root = work/"forward/results"
    contrasts, control, treatment = defaultdict(list),defaultdict(list),defaultdict(list)
    order_delta = defaultdict(list)
    medium_without = []
    for path in sorted((root/"measured").glob("*.json.gz")):
        if path.name.split("_",1)[0] not in LOADS:
            continue
        b = read_record(path)
        load = b["load"]
        a, c = b["arms"]["capacity"], b["arms"]["static"]
        ca, ct = a["summary"]["operation_loss"], c["summary"]["operation_loss"]
        contrasts[load].append(ca-ct)
        treatment[load].append(ca)
        control[load].append(ct)
        later = b["order"].index("capacity") > b["order"].index("static")
        order_delta[load,later].append(ca-ct)
        if load=="moderate" and not (any(r.get("offered") for r in a["calls"]) or
                                     any(r.get("route_kind") for r in c["calls"])):
            medium_without.append(ca-ct)
    assert [len(contrasts[l]) for l in LOADS] == [100,400,500]
    primary = stratified([contrasts[l] for l in LOADS],10000,12395)
    original = json.loads((root/"primary.json").read_text())
    for observed, k in zip(primary,("estimate","lower","upper"),strict=True):
        close(observed,original[k])
    chron, label = defaultdict(list),defaultdict(list)
    for path in sorted((root/"repeat").glob("*.json.gz")):
        b = read_record(path)
        order = b["order"]
        cost = {k:v["summary"]["operation_loss"] for k,v in b["arms"].items()}
        chron[b["load"]].append(cost[order[1]]-cost[order[0]])
        label[b["load"]].append(cost["B"]-cost["A"])
    signed_label = stratified([label[l] for l in LOADS],5000,12395)
    signed_time = stratified([chron[l] for l in LOADS],20000,20261126)
    close(signed_label[0],5.251638039795253)
    close(signed_time[0],-8.329965859438625)
    absolute = np.abs(np.concatenate([chron[l] for l in LOADS]))
    counts = Counter()
    for path in sorted((root/"ablation").glob("*_no_labor.json.gz")):
        changed = read_record(path)
        base = read_record(root/"shop"/path.name.replace("_no_labor", "_resources"))
        assert base["scene"] == changed["scene"]
        a, b = changed["arms"]["static"]["summary"], base["arms"]["static"]["summary"]
        for key in ("operation_loss","clear_loss"):
            counts[key+"_improved"] += int(a[key] < b[key])
        counts["clear_base_sum"] += b["clear_loss"]
        counts["clear_changed_sum"] += a["clear_loss"]
        counts["n"] += 1
    assert (counts["n"],counts["operation_loss_improved"],counts["clear_loss_improved"]) == (24,24,23)
    return {"primary_42s_delta_95":primary,
            "standard_equal_load_means":{"static":mean(map(mean,control.values())),
                                         "capacity":mean(map(mean,treatment.values()))},
            "order_balanced_primary_95":stratified([order_delta[l,o] for l in LOADS for o in (False,True)],20000,20261126),
            "aa_B_minus_A_95":signed_label,"aa_chronological_second_minus_first_95":signed_time,
            "aa_mean_abs_p90_abs_equal":[float(absolute.mean()),float(np.quantile(absolute,.9)),int((absolute<=1e-7).sum())],
            "moderate_no_opportunity_in_either_path":{"n":len(medium_without),
                "share_of_observed_aggregate_decrease":sum(medium_without)/sum(contrasts["moderate"])},
            "labor_2_to_3_clearance":{"n":counts["n"],"two_workers":counts["clear_base_sum"]/24,
                "three_workers":counts["clear_changed_sum"]/24,"better_at_42":counts["operation_loss_improved"],
                "better_at_clearance":counts["clear_loss_improved"]}}

def choice_mechanism(work):
    sys.path.insert(0,str(work/"forward"))
    from base import Plant, make, recorded, options, capacity_pressure, names, snapshot_ok, steps, HORIZON, return_plan, digest
    total = Counter()
    by_load = defaultdict(Counter)
    changed_tapes = set()
    for path in sorted((work/"forward/results/measured").glob("*.json.gz")):
        if path.name.split("_",1)[0] not in LOADS:
            continue
        block = read_record(path)
        load,seed = block["load"],block["seed"]
        arm = block["arms"]["capacity"]
        records = arm["calls"]
        total["calls"] += len(records)
        if not any(row.get("offered") for row in records):
            continue
        plant = Plant(make(load,seed))
        def issue(now,scope,index):
            original = records[index]
            snapshot_ok(now,original)
            replay = dict(recorded(original),internal_cap=original["internal_cap"])
            offered = original.get("offered")
            if not offered:
                return replay
            replay["offered"] = offered
            raw = dict(original,proposal=original.get("simple_proposal",original["proposal"]))
            candidates = options(now,raw)
            assert names(candidates)==offered
            base = capacity_pressure(now,raw["proposal"])
            changes = [4.*(capacity_pressure(now,c["rec"]["proposal"])-base) for c in candidates]
            ranked = [(c["x"]["projected_total"]+delta,c) for c,delta in zip(candidates,changes,strict=True)]
            value,picked = min(ranked,key=lambda item:(item[0],item[1]["rank"]))
            kind = picked["kind"] if value<0 else None
            assert kind==original.get("route_kind")
            total["offered"] += 1
            total["all_zero"] += int(all(abs(v)<=1e-9 for v in changes))
            by_load[load]["offered"] += 1
            if kind!=candidates[0]["kind"]:
                total["hold" if kind is None else "switch"] += 1
                by_load[load]["changed"] += 1
                changed_tapes.add((load,seed))
            return replay
        steps(plant,HORIZON,"affected",1.,issue=issue,validator=return_plan)
        assert digest(plant.events)==arm["calendar_sha256"]
    assert [total[k] for k in ("calls","offered","all_zero","hold","switch")]==[14000,1034,582,26,24]
    assert len(changed_tapes)==50
    return {"counts":dict(total),"by_load":dict(by_load),"changed_tapes":len(changed_tapes)}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--mechanisms",action="store_true",help="Reconstruct offered families on standard capacity paths.")
    parser.add_argument("--verify", action="store_true", help="Check expected/recomputed.json and the 39 comparisons in expected/report_contrasts.csv.")
    args=parser.parse_args()
    work=args.work.resolve()
    report={"historical":historical(work),"forward":forward(work)}
    if args.mechanisms or args.verify:
        report["capacity_same_state"]=choice_mechanism(work)
    if args.verify:
        from check_fit import compare
        reference = Path(__file__).resolve().parent / "expected" / "recomputed.json"
        compare(json.loads(reference.read_text(encoding="utf-8")), report, path="results")
        verify_report_tables(work)
        print("All reconstructed fields match expected/recomputed.json.", file=sys.stderr)
    print(json.dumps(report,indent=2,sort_keys=True))
