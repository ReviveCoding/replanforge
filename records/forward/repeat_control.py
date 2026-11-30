"""A/A measurement control: identical policy, independent solver calls and elapsed time."""
from collections import Counter
import numpy as np
from analysis import *
from measured import measured_episode
from audit_forward import replay
from window_experiment import warm

def run():
    freq=json.loads((ROOT/"design/frequency.json").read_text())["act"]
    cases=sorted([(l,790001+1000*i+j) for i,l in enumerate(LOADS) for j in range(16)],key=lambda x:fixed_hash("aa",*x));warm()
    for i,(l,s) in enumerate(cases):
        f=ROOT/f"results/repeat/{l}_{s}.json.gz"
        if not f.exists():
            sc=make(l,s);order=sorted(("A","B"),key=lambda k:fixed_hash("aa-order",s,k))
            vals={k:measured_episode(sc,"static","fixed",freq) for k in order}
            write_gz(f,dict(load=l,seed=s,scene=digest(sc.export()),arms=vals,order=order))
    rows=[];buf=[];events=calls=0
    for f in sorted((ROOT/"results/repeat").glob("*.json.gz")):
        b=read_gz(f);sc=make(b["load"],b["seed"]);assert b["scene"]==digest(sc.export())
        for arm in ("A","B"):
            z=b["arms"][arm];calls+=replay(sc,z);events+=z["events"];del z["calls"]
        buf.append(b)
    assert {(b["load"],b["seed"]) for b in buf}==set(cases)
    for g,loads in [("standard",LOADS)]+[(l,[l]) for l in LOADS]:
        for key in ("operation_loss","clear_loss","loss_w4","relief_applied","end_to_end_s"):
            a=values(buf,"B",key);b=values(buf,"A",key)
            delta=np.concatenate([np.array(a[l])-b[l] for l in loads])
            est=paired(a,b,loads,key,5000)
            rows.append(dict(group=g,metric=key,n=len(delta),absolute_mean=float(np.abs(delta).mean()),
                 abs_median=float(np.median(abs(delta))),abs_p90=float(np.quantile(abs(delta),.9)),sd=float(delta.std(ddof=1)),
                 same=int(np.sum(abs(delta)<=1e-7)),**est))
    table("repeat_control.csv",rows)
    save_json(ROOT/"results/repeat_audit.json",dict(scenarios=len(buf),exact_replays=2*len(buf),verified_calls=calls,ledger_events=events,mismatches=0))
if __name__=="__main__":run()

