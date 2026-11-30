"""Independent replays consume frozen decisions and charged elapsed times, with no solver calls."""
from collections import Counter,defaultdict
import math
from base import *
from measured import schedule
from audit import audit
from pilot import anchor,conditional,select_nominee
from shop import episode as shop_episode,LEVELS
from analysis import rows_phase
from ablations import EXTRAS

def close(a,b):assert math.isclose(a,b,abs_tol=2e-7,rel_tol=1e-10),(a,b)

def replay(sc,obj):
    p=Plant(sc);records=obj["calls"]
    def issue(q,scope,i):
        r=records[i];snapshot_ok(q,r)
        row=dict(recorded(r),internal_cap=r["internal_cap"])
        if r.get("offered"):row["offered"]=r["offered"]
        return row
    calls=steps(p,HORIZON,"affected",1.,issue=issue,validator=return_plan)
    assert digest(p.events)==obj["calendar_sha256"] and len(p.events)==obj["events"]
    assert all(c["decision"]==r["result"] and c.get("live_selection")==r.get("selection") for c,r in zip(calls,records,strict=True))
    s,jobs=metrics(p,calls)
    audit(dict(events=p.events,summary=s,jobs=jobs,calls=calls,timing="measured"),sc,HORIZON)
    finish(p,s)
    assert digest(sorted(p.finished.items()))==obj["clear_sha256"]
    for k in s:
        if k not in ("validation_s","end_to_end_s"):close(s[k],obj["summary"][k])
    return len(calls)

def audit_pilot():
    entries=read_gz(ROOT/"data/anchors.json.gz");data=rows_phase("pilot")
    assert Counter(e["load"] for e in data)==dict(moderate=6,transition=18,heavy=24)
    assert len({e["seed"] for e in entries})==48
    dic={x["seed"]:x for x in data};hashes=set();n=0
    for e in entries:
        p,raw,opts=anchor(e);q=dic[e["seed"]];assert names(opts)==q["group"] and len(q["draws"])==16
        for d in q["draws"]:
            sc=conditional(p,e["load"],fixed_hash("replication",e["load"],e["seed"],e["call"],d["draw"]))
            assert digest(sc.scenario.export())==d["future_sha256"] and d["future_sha256"] not in hashes
            hashes.add(d["future_sha256"])
            assert sc.jobs==p.jobs and list(sc.scenario.jobs[:len(sc.jobs)])==[p.jobs[k] for k in sorted(p.jobs)]
            for orig,new in zip(p.machines,sc.machines):
                assert (orig.queue,orig.active,orig.down,orig.age,orig.service,orig.cycle)==(new.queue,new.active,new.down,new.age,new.service,new.cycle)
            for x in d["results"].values():
                close(x["operation_loss"],sum(x[f"loss_w{k}"] for k in (1,2,4)));n+=1
    result=select_nominee(data);locked=json.loads((ROOT/"design/nomination.json").read_text())
    assert result["nominated"]==locked["nominated"]
    for k in result["selection_delta"]:close(result["selection_delta"][k],locked["selection_delta"][k])
    return dict(states=len(entries),independent_futures=len(hashes),forked_action_paths=n)

def main():
    stats=dict(pilot=audit_pilot());seen=set()
    nominee=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    frequencies=json.loads((ROOT/"design/frequency.json").read_text())["act"]
    for phase in ("measured","budget","shop","ablation"):
        files=sorted((ROOT/"results"/phase).glob("*.json.gz"))
        keys=set();episodes=calls=events=0;scene={}
        for f in files:
            b=read_gz(f);l=b["load"];s=b["seed"];level=b.get("level")
            key=(l,s,level);assert key not in keys;keys.add(key)
            sc=make(l,s);assert digest(sc.export())==b["scene"];scene[s]=b["scene"]
            expected={"static","capacity","score","random"} if phase=="measured" else {"fixed","adaptive","random_budget"} if phase=="budget" else {"static",nominee} if phase=="shop" else {"static"}
            assert set(b["arms"])==expected and len(b["order"])==len(expected) and set(b["order"])==expected
            for arm,z in b["arms"].items():
                if phase in ("measured","budget") or level=="base":
                    calls+=replay(sc,z)
                else:
                    rec=shop_episode(sc,arm,level,frequencies,replay=z["calls"])
                    for k in ("calendar_sha256","clear_sha256","customer_completions","shop_at42","shop_at_clear","events"):assert z[k]==rec[k],(key,arm,k)
                    for k,v in rec["summary"].items():
                        if k not in ("end_to_end_s","validation_s"):close(v,z["summary"][k])
                    calls+=len(z["calls"])
                events+=z["events"];episodes+=1
        if phase in ("measured","budget"):assert keys=={(l,s,None) for l,s in schedule(phase)}
        elif phase=="shop":assert keys=={(l,770001+i*1000+j,v) for i,l in enumerate(LOADS) for j in range(24) for v in LEVELS}
        else:assert keys=={(l,770001+i*1000+j,v) for i,l in enumerate(LOADS) for j in range(8) for v in EXTRAS}
        if phase=="ablation":assert set(scene)<=seen
        else:assert seen.isdisjoint(scene);seen.update(scene)
        stats[phase]=dict(scenarios=len(scene),scenario_conditions=len(keys),exact_replays=episodes,verified_calls=calls,
                          ledger_events=events)
        print("Verified",phase,stats[phase],flush=True)
    stats["fresh_unique_scenarios"]=len(seen)
    stats["nominee"]=nominee
    stats["mismatches"]=0
    save_json(ROOT/"results/audit.json",stats)
if __name__=="__main__":main()

