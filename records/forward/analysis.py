"""Paired, stratified inference; state and scenario are the resampling units."""
import csv
from collections import Counter,defaultdict
from statistics import mean
from base import *
import numpy as np

def rows_phase(phase):
    rows=[]
    for f in sorted((ROOT/"results"/phase).glob("*.json.gz")):
        row=read_gz(f)
        if "arms" in row:
            for part in row["arms"].values():
                part.pop("calls",None)
        rows.append(row)
    return rows

def table(file,rows):
    path=ROOT/"tables"/file;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def float_ci(x):
    lo,hi=np.quantile(x,[.025,.975])
    return [float(lo),float(hi)]

def paired(a,b,loads,key,draws=10000,seed=12395):
    rng=np.random.default_rng(seed)
    observed=[];samples=np.zeros(draws)
    for load in loads:
        aa=np.asarray(a[load],float); bb=np.asarray(b[load],float)
        if key=="w1_per_job":
            val=lambda x:x[...,0].sum(axis=-1)/x[...,1].sum(axis=-1)
        else:val=lambda x:x.mean(axis=-1)
        observed.append(val(aa)-val(bb))
        for begin in range(0,draws,200):
            indices=rng.integers(len(aa),size=(min(200,draws-begin),len(aa)))
            samples[begin:begin+len(indices)]+= (val(aa[indices])-val(bb[indices]))/len(loads)
    lo,hi=float_ci(samples)
    return dict(estimate=float(np.mean(observed)),lower=lo,upper=hi)

def mixed_es(values,weights,alpha=.05):
    order=np.argsort(values,kind="stable")[::-1];x=values[order];w=weights[order]
    used=np.clip(alpha-(np.cumsum(w)-w),0,w)
    return float(np.dot(x,used)/alpha)

def tailpair(a,b,loads,draws=10000,seed=42951):
    xa=[np.array(a[l],float) for l in loads];xb=[np.array(b[l],float) for l in loads]
    w=np.concatenate([np.repeat(1/(len(loads)*len(x)),len(x)) for x in xa])
    def scalar(y):return mixed_es(np.concatenate(y),w)
    # Fractional boundary of the fixed-weight mixture. Bootstrap frequencies retain stratum weights.
    rng=np.random.default_rng(seed);means=[]
    for start in range(0,draws,100):
        sizes=min(100,draws-start)
        counts=[rng.multinomial(len(x),np.repeat(1/len(x),len(x)),size=sizes) for x in xa]
        weights=np.concatenate([c/(len(x)*len(loads)) for c,x in zip(counts,xa)],axis=1)
        def batch(y):
            vs=np.concatenate(y);idx=np.argsort(-vs,kind="stable")
            ws=weights[:,idx]
            used=np.minimum(np.maximum(.05-(ws.cumsum(axis=1)-ws),0),ws)
            return (used*vs[idx]).sum(axis=1)/.05
        means.extend(batch(xa)-batch(xb))
    lo,hi=float_ci(means)
    return dict(estimate=scalar(xa)-scalar(xb),lower=lo,upper=hi)

def values(entries,arm,key):
    out=defaultdict(list)
    for e in entries:
        s=e["arms"][arm]["summary"]
        val=[s["clear_tard_w1"],s["jobs_w1"]] if key=="w1_per_job" else s["loss_w4"] if key=="w4_es95" else s[key]
        out[e["load"]].append(val)
    return out

def estimate_mean(a,loads,key):
    if key=="w4_es95":
        x=np.concatenate([a[l] for l in loads]);w=np.concatenate([np.repeat(1/(len(loads)*len(a[l])),len(a[l])) for l in loads])
        return mixed_es(x,w)
    if key=="w1_per_job":return mean(np.sum(a[l],axis=0)[0]/np.sum(a[l],axis=0)[1] for l in loads)
    return mean(np.mean(a[l]) for l in loads)

def primary():
    data=rows_phase("measured"); assert Counter(e["load"] for e in data)==dict(moderate=100,transition=400,heavy=500,urgent=64,repair=64)
    name=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    a=values(data,name,"operation_loss");b=values(data,"static","operation_loss")
    result=paired(a,b,LOADS,"operation_loss")
    result.update(arm=name,comparator="static",bootstrap_draws=10000,baseline=estimate_mean(b,LOADS,"operation_loss"),arm_mean=estimate_mean(a,LOADS,"operation_loss"))
    save_json(ROOT/"results/primary.json",result)

def phase_tables(phase):
    data=rows_phase(phase);keys=["operation_loss","clear_loss","w1_per_job","loss_w1","loss_w2","loss_w4","w4_es95","clear_high","relief_applied","relief_proposals","discretionary_reroutes","compute_cpu_s","solver_s","validation_s","end_to_end_s","limit_hits","no_incumbent"]
    primary_arm=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    labels=list(data[0]["arms"])
    comparator="static" if phase=="measured" else "fixed"
    comparisons=[(x,comparator) for x in sorted(labels) if x!=comparator]
    if phase=="measured":comparisons.extend([(primary_arm,"random"),("capacity","score")])
    else:comparisons.append(("adaptive","random_budget"))
    groupings=[("standard",LOADS)]+[(l,[l]) for l in (LOADS+("urgent","repair") if phase=="measured" else LOADS)]
    contrasts=[];arms=[];distribution=[]
    for group,loads in groupings:
        for key in keys:
            ar={k:values(data,k,key) for k in labels}
            for name,x in ar.items():
                arms.append(dict(group=group,arm=name,metric=key,mean=estimate_mean(x,loads,key),
                                 n=sum(len(x[l]) for l in loads)))
            for test,ref in comparisons:
                # Trial primary and key standard endpoints use 10,000; secondary slice/time summaries use 2,000.
                reps=10000 if group=="standard" and key in ("operation_loss","clear_loss","w1_per_job","loss_w2","w4_es95","relief_applied") else 2000
                r=tailpair(ar[test],ar[ref],loads,reps) if key=="w4_es95" else paired(ar[test],ar[ref],loads,key,reps)
                contrasts.append(dict(group=group,arm=test,reference=ref,metric=key,draws=reps,**r))
        for t,r in comparisons:
            for key in ("operation_loss","clear_loss","loss_w4"):
                d=[e["arms"][t]["summary"][key]-e["arms"][r]["summary"][key] for e in data if e["load"] in loads]
                distribution.append(dict(group=group,arm=t,reference=r,metric=key,episodes=len(d),
                    improved=sum(v < -1e-7 for v in d),unchanged=sum(abs(v)<=1e-7 for v in d),worsened=sum(v>1e-7 for v in d),
                    delta_ge24=sum(v>=24 for v in d),delta_le_minus24=sum(v<=-24 for v in d)))
    table(f"{phase}_means.csv",arms);table(f"{phase}_contrasts.csv",contrasts);table(f"{phase}_counts.csv",distribution)

def pilot_tables():
    data=rows_phase("pilot")
    choices=[];actions=[];summaries=[];mechanism=[]
    for e in data:
        rules=e["rules"];allactions=list(e["draws"][0]["results"])
        for d in e["draws"]:
            for a,row in d["results"].items():
                actions.append(dict(load=e["load"],seed=e["seed"],call=e["call"],family=e["group"],draw=d["draw"],
                                future=d["future_sha256"],urgent_next3=int(d["urgent_next3"]),action=a,**row))
        for reverse in (False,True):
            select=e["draws"][8:] if reverse else e["draws"][:8]
            test=e["draws"][:8] if reverse else e["draws"][8:]
            def choose(items):
                return min(allactions,key=lambda a:(mean(d["results"][a]["operation_loss"] for d in items),a!=rules["static"],a))
            best=choose(select);testbest=choose(test)
            preview={v:choose([d for d in select if d["urgent_next3"]==v]) if any(d["urgent_next3"]==v for d in select) else best for v in (False,True)}
            for arm in ("hold","static","score","capacity","state_choice","urgent_preview"):
                action=rules.get(arm,best if arm in ("state_choice","urgent_preview") else arm)
                out=dict(load=e["load"],seed=e["seed"],call=e["call"],group=e["group"],fold="reverse" if reverse else "forward",
                       arm=arm,train_action=action,validation_optimal=testbest,state_choice=best,preview_off=preview[False],preview_on=preview[True])
                for k in ("operation_loss","clear_loss","loss_w1","loss_w2","loss_w4","clear_tard_w1","clear_high"):
                    out[k]=mean(d["results"][preview[d["urgent_next3"]] if arm=="urgent_preview" else action][k]-d["results"][rules["static"]][k] for d in test)
                choices.append(out)
    for fold in ("forward","reverse"):
        for group,loads in [("standard",LOADS)]+[(l,[l]) for l in LOADS]:
            for arm in ("hold","score","capacity","state_choice","urgent_preview"):
                z=[r for r in choices if r["fold"]==fold and r["arm"]==arm]
                for k in ("operation_loss","clear_loss","loss_w1","loss_w2","loss_w4","clear_tard_w1","clear_high"):
                    x={l:[r[k] for r in z if r["load"]==l] for l in loads};zero={l:np.zeros(len(x[l])) for l in loads}
                    summaries.append(dict(fold=fold,group=group,arm=arm,metric=k,**paired(x,zero,loads,k,5000)))
    for e in data:
        static=e["rules"]["static"]
        for name in ("score","capacity"):
            a=e["rules"][name]
            ds=[d["results"][a]["operation_loss"]-d["results"][static]["operation_loss"] for d in e["draws"]]
            mechanism.append(dict(load=e["load"],seed=e["seed"],group=e["group"],arm=name,decision=a,static=static,
                 train=mean(ds[:8]),check=mean(ds[8:]),mean16=mean(ds),worst=max(ds),best=min(ds)))
    table("pilot_actions.csv",actions);table("pilot_choices.csv",choices);table("pilot_contrasts.csv",summaries);table("pilot_mechanism.csv",mechanism)
if __name__=="__main__":
    for arg in sys.argv[1:]:
        if arg=="primary":primary()
        elif arg=="pilot":pilot_tables()
        else:phase_tables(arg)

