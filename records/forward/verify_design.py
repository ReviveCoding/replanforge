"""Verify frozen policy sources, disjoint fresh cohorts and aggregate path counts."""
import json,hashlib
from base import ROOT,save_json
from measured import schedule
from matched import keys
from base import LOADS

def verify():
    def read(p):return json.loads((ROOT/p).read_text())
    def check(name,h):assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    for name,h in read("design/nomination.json")["lock_hashes"].items():check(name,h)
    for phase in ("budget","measured"):
        for name,h in read(f"design/{phase}_lock.json")["source"].items():check(name,h)
    for name,h in read("design/shop_lock.json").items():check(name,h)
    check("shop.py",read("design/ablation_lock.json")["source_hash"])
    check("matched.py",read("design/matched_protocol.json")["frozen_source"])
    check("repeat_control.py",read("design/repeat_protocol.json")["source_hash"])
    sets=[{s for _,s in schedule(p)} for p in ("measured","budget")]
    sets.append({770001+1000*i+j for i in range(3) for j in range(24)})
    sets.append({s for _,s in keys()});sets.append({790001+1000*i+j for i in range(3) for j in range(16)})
    assert len(set.union(*sets))==sum(map(len,sets))==1536
    aa=read("results/audit.json");matched=read("results/matched_audit.json");repeat=read("results/repeat_audit.json")
    parts=[aa[k] for k in ("measured","budget","shop","ablation")]+[matched,repeat]
    n=sum(z["exact_replays"] for z in parts);calls=sum(z["verified_calls"] for z in parts)
    assert n==5976 and calls==14*n and aa["mismatches"]==matched["mismatches"]==repeat["mismatches"]==0
    assert aa["pilot"]["independent_futures"]==768 and aa["pilot"]["forked_action_paths"]==1776
    out=dict(fresh_independent_scenarios=1536,measured_paths=n,exact_replays=n,charged_calls=calls,
             ledger_events=sum(z["ledger_events"] for z in parts),pilot=aa["pilot"],
             policy_hash_mismatch=0,duplicate_seed_across_fresh_cohorts=0,
             intentionally_reused_tapes="24 of 72 shop tapes for the one-component ablations")
    save_json(ROOT/"results/final_verification.json",out)
    return out
if __name__=="__main__":print(verify())

