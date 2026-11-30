"""Post-primary mechanism check: randomize two-guard actions at rates frozen from development OOF scores."""
from collections import defaultdict,Counter
import numpy as np
from trial_core import *
from run_trial import BLOCKS,DESIGN,schedule,sample,summarize
from scenarios import make
from verify_trial import csv_out

def availability(opts):
    kinds="/".join(sorted(o["kind"] for o in opts if o["representative"]))
    extra=next((o["kind"] for o in opts if not o["representative"]),"none")
    return kinds+"/"+extra

def train(m):
    oofs=read_gz(ROOT/"oof.json.gz")
    lookup={(o["load"],o["seed"],o["call"],o["kind"],o["dest"],o["slot"]):o["pred"] for o in oofs}
    cases=defaultdict(list)
    for f in sorted((ROOT/"development").glob("*.gz")):
        for r in read_gz(f)["rows"]:cases[r["load"],r["seed"],r["call"]].append(r)
    groups=defaultdict(Counter)
    th=m["threshold"]
    for state,rows in cases.items():
        eligible=[]
        for r in rows:
            vals=lookup[(*state,r["kind"],r["dest"],r["slot"])]
            total,focal,peer,prob,burden=vals
            if total<0. and focal+peer<=th["class1"] and peer<=th["peer"] and prob<=th["prob"] and burden<=th["burden"]:
                eligible.append((total,r["x"]["projected_total"],r["kind"],r["dest"],r["slot"],r["representative"]))
        a="hold"
        if eligible:
            t=min(eligible);a=t[2] if t[-1] else "additional"
        groups[availability(rows)][a]+=1
    return {key:dict(cnt) for key,cnt in groups.items()}

def draw(opts,freq,load,seed,i):
    if not opts:return None
    group=availability(opts)
    if group in freq:counts=freq[group]
    else:
        # Development-sparse availability classes use the counts for the same representative family.
        family=group.rsplit("/",1)[0]
        counts=Counter()
        for g,c in freq.items():
            if g.rsplit("/",1)[0]==family:counts.update(c)
        if "additional" in counts:counts["hold"]+=counts.pop("additional")
        assert counts
    v=random_u(load,seed,i,17)*sum(counts.values())
    for a in ("hold","insert","exchange","additional"):
        v-=counts.get(a,0)
        if v<0:
            if a=="hold":return None
            return next(o for o in opts if (o["representative"] and o["kind"]==a) or (not o["representative"] and a=="additional"))
    raise AssertionError()

def block(sc,b,freq,new_cache):
    base=b["measured"]["simple"]["records"]
    refs={state_key(i,r["base"]["snapshot"],r["base"]["snapshot_up"],r["base"]["snapshot_lag"],r["base"]["disturbed"]):
          r["base"] for i,r in enumerate(base)}
    original=b["cache"];p=Plant(sc);n=0;actions=Counter()
    def select(q,scope,i):
        nonlocal n
        k=key_of(q,i)
        if k in refs:raw=dict(refs[k])
        elif k in original:raw=dict(original[k])
        else:
            if k not in new_cache:new_cache[k]=recorded(previous_issue(q,"fixed_pair",i))
            raw=dict(new_cache[k])
        opts=candidates(q,raw)
        if opts:n+=1
        picked=draw(opts,freq,sc.load,sc.seed,i)
        if opts:actions["hold" if picked is None else picked["kind"]]+=1
        r=dict(raw if picked is None else picked["rec"]);r["compute_wall_s"]=base[i]["wall"]
        return r
    calls=steps(p,HORIZON,"affected",1.,issue=select,validator=return_plan)
    r=summarize(p,sc,calls)
    return dict(result={k:r[k] for k in ("events_hash","job_hash","clear_hash","decision_hash")},
                metrics={k:r["summary"][k] for k in ("operation_loss","lower_loss","loss_w1","loss_w4","clear_loss","clear_tard_w1","jobs_w1","relief_applied")},
                opportunities=n,action_counts=dict(actions))

def main():
    out=ROOT/"analysis";m=json.loads((ROOT/"frozen_model.json").read_text());freq=train(m)
    path=ROOT/"guard_control_frequencies.json";path.write_text(json.dumps(freq,indent=2)+"\n")
    vals=[];warm()
    for i,(l,s,_) in enumerate(schedule(),1):
        f=ROOT/"guard_control"/f"{l}_{s}.json.gz";b=read_gz(BLOCKS/f.name);sc=make(l,s)
        if not f.exists():
            cache={};r=block(sc,b,freq,cache);write_gz(f,dict(cache=cache,**r))
        saved=read_gz(f);cache=saved["cache"];before=len(cache);rep=block(sc,b,freq,cache)
        assert before==len(cache) and all(rep[k]==saved[k] for k in rep)
        vals.append(dict(load=l,seed=s,extra_solves=len(cache),opportunities=rep["opportunities"],
                         **{k:rep["action_counts"].get(k,0) for k in ("hold","insert","exchange")},**rep["metrics"]))
        if i%160==0:print("Extended random control",i,flush=True)
    csv_out(out/"random_guard_episodes.csv",vals)
    print("Verified",len(vals),"full random-control paths",flush=True)
if __name__=="__main__":main()
