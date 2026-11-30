"""Cross-fitted value of short signals and family-matched action-mix controls; diagnostic only."""
from collections import defaultdict
from statistics import mean
from analysis import *
from pilot import anchor,conditional

def run():
    anchors={e["seed"]:e for e in read_gz(ROOT/"data/anchors.json.gz")}
    states=rows_phase("pilot");out=[];md=[]
    for e in states:
        entry=anchors[e["seed"]]
        p,_,_=anchor(entry);ref=e["rules"]["static"];draws=e["draws"];actions=list(draws[0]["results"])
        for d in draws:
            cond=conditional(p,e["load"],fixed_hash("replication",e["load"],e["seed"],e["call"],d["draw"]))
            assert d["future_sha256"]==digest(cond.scenario.export())
            d["signals"]={"urgent":int(d["urgent_next3"]),
                          "repair":int(any(a.down and a.repair_at<=p.now+3 for a in cond.machines)),
                          "wear":int(any(not a.down and a.active is not None and cond.scenario.life[m][a.cycle]-a.age<=3 for m,a in enumerate(cond.machines)))}
            d["signals"]["urgent_repair"]=2*d["signals"]["urgent"]+d["signals"]["repair"]
        for fold in (0,1):
            train=draws[8*fold:8*fold+8];test=draws[8*(1-fold):8*(1-fold)+8]
            def choose(batch):
                return min(actions,key=lambda a:(mean(v["results"][a]["operation_loss"] for v in batch),a!=ref,a))
            plain=choose(train)
            for signal in ("urgent","repair","wear","urgent_repair"):
                lookup={k:choose([v for v in train if v["signals"][signal]==k]) for k in {v["signals"][signal] for v in train}}
                test_keys={v["signals"][signal] for v in test}
                dd=[v["results"][lookup.get(v["signals"][signal],plain)]["operation_loss"]-v["results"][plain]["operation_loss"] for v in test]
                out.append(dict(load=e["load"],seed=e["seed"],fold=fold,signal=signal,selection_classes=len(lookup),
                       test_classes=len(test_keys),supported_splits=len(set(lookup)&test_keys),changed=sum(lookup.get(v["signals"][signal],plain)!=plain for v in test),
                       delta=mean(dd)))
        for a in actions:
            md.append(dict(seed=e["seed"],load=e["load"],group=e["group"],incumbent=ref,action=a,
                          delta=mean(d["results"][a]["operation_loss"]-d["results"][ref]["operation_loss"] for d in draws[8:])))
    summary=[]
    for signal in ("urgent","repair","wear","urgent_repair"):
        for fold in (0,1):
            z=[x for x in out if x["signal"]==signal and x["fold"]==fold]
            vals={l:[x["delta"] for x in z if x["load"]==l] for l in LOADS}
            summary.append(dict(signal=signal,fold=fold,states=len(z),states_with_two_supported=sum(x["supported_splits"]>=2 for x in z),
                        decisions_changed=sum(x["changed"] for x in z),**paired(vals,{l:np.zeros(len(vals[l])) for l in LOADS},LOADS,"delta",5000)))
    table("pilot_signal_states.csv",out);table("pilot_signal_contrasts.csv",summary)
    # Permute keep / hold / switch labels exactly, within load, available families and incumbent family.
    strata=defaultdict(list)
    for e in states:strata[e["load"],e["group"],e["rules"]["static"]].append(e)
    by={(v["seed"],v["action"]):v["delta"] for v in md};rng=np.random.default_rng(733453); rows=[]
    load_n=Counter(e["load"] for e in states)
    for rule in ("score","capacity"):
        total=np.zeros(10000);observed=0.;mobile=0
        for (l,group,ref),items in strata.items():
            opts=list(items[0]["draws"][0]["results"]);assigned=[q["rules"][rule] for q in items]
            lookup=np.array([[by[q["seed"],a] for a in opts] for q in items])
            tags=np.array([opts.index(a) for a in assigned]);w=1/(3*load_n[l]);ii=np.arange(len(tags))
            observed+=w*lookup[ii,tags].sum()
            if len(set(tags))>1:mobile+=len(tags)
            mixed=rng.permuted(np.tile(tags,(len(total),1)),axis=1)
            total+=w*lookup[ii[None,:],mixed].sum(axis=1)
        lo,hi=float_ci(total)
        rows.append(dict(rule=rule,states_with_permutable_action_labels=mobile,observed_vs_static=observed,
                    random_mean_vs_static=float(total.mean()),policy_minus_random=observed-float(total.mean()),
                    random_p025=lo,random_p975=hi,randomization_p_lower=float((1+sum(total<=observed+EPS))/(1+len(total)))))
    table("pilot_exact_frequency.csv",rows)
if __name__=="__main__":run()

