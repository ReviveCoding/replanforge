"""Independent one-change diagnostics with exact conditional action-count matching."""
import math
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss,roc_auc_score
from trial_core import ROOT,ARMS
from run_trial import DESIGN
from verify_trial import csv_out

OUT=ROOT/"analysis";NAT=["moderate","transition","heavy"]
GROUPS={"standard":NAT,**{l:[l] for l in DESIGN["seed_sets"]},"stress":["urgent","repair"]}

def matched(states,arm,label,rng,draws=20000):
    """Exact empirical expectation; random assignment without replacement preserves each action count."""
    buckets={}
    for s in states:
        options=s["marks"];chosen=s["choices"][arm]
        key=(s["load"],s["group"],options.get("additional",{}).get("which","") if arm.endswith("both") else "")
        buckets.setdefault(key,[]).append((options,chosen,s["seed"]))
    n=sum(map(len,buckets.values()))
    if not n:return None
    obs=expected=0.;perms=np.zeros(draws); effect_by_tape={}
    n_hold=n_insert=n_exchange=n_add=0; stratum_count=0
    for key,rows in buckets.items():
        acts=["hold","insert","exchange"]+(["additional"] if arm.endswith("both") else [])
        code=np.array([acts.index(a) for _,a,_ in rows])
        values=np.array([[0. if a=="hold" else opts.get(a,{}).get("total",0.) for a in acts] for opts,_,_ in rows])
        counts=np.bincount(code,minlength=len(acts));fr=counts/len(rows)
        e=values@fr;o=values[np.arange(len(rows)),code]
        for row,d in zip(rows,o-e):effect_by_tape.setdefault((key[0],row[2]),[]).append(d)
        obs+=o.sum();expected+=e.sum()
        n_hold+=counts[0];n_insert+=counts[1];n_exchange+=counts[2]
        if len(counts)>3:n_add+=counts[3]
        if (counts>0).sum()==1:perms+=o.sum();continue
        stratum_count+=1
        # Independent random orders almost surely have no ties. Sorting gives a uniform exact count permutation.
        for lo in range(0,draws,500):
            hi=min(lo+500,draws);ix=np.argsort(rng.random((hi-lo,len(rows))),axis=1)
            perms[lo:hi]+=values[np.arange(len(rows))[None,:],code[ix]].sum(axis=1)
    permutation_effect=(obs-perms)/n
    p=(1+sum(abs(perms-expected)>=abs(obs-expected)-1.e-9))/(draws+1)
    return dict(group=label,arm=arm,opportunities=n,opportunity_tapes=len(effect_by_tape),hold=n_hold,
                representative_insert=n_insert,representative_exchange=n_exchange,additional=n_add,
                permutable_strata=stratum_count,observed=obs/n,exact_random_expected=expected/n,
                difference=(obs-expected)/n,randomization_lo=float(np.quantile(permutation_effect,.025)),
                randomization_hi=float(np.quantile(permutation_effect,.975)),two_sided_randomization_p=p)

def main():
    rng=np.random.default_rng(71921)
    pr=pd.read_csv(OUT/"candidate_outcomes.csv");op=pd.read_csv(OUT/"opportunities.csv");tim=pd.read_csv(OUT/"measured_calls.csv")
    grouped={k:g for k,g in pr.groupby(["load","seed","call"])}
    states=[]
    for (l,s,i),g in op.groupby(["load","seed","call"]):
        marks={r["key"]:dict(which=r["kind"],total=r["total"]) for _,r in grouped[l,s,i].iterrows()}
        states.append(dict(load=l,seed=s,group=g.iloc[0]["group"],marks=marks,choices=dict(zip(g.arm,g.tag))))
    rand=[];stage=[];scores=[];lat=[];early=[];frequency=[];oracle=[]
    for label,loads in GROUPS.items():
        ss=[s for s in states if s["load"] in loads]
        v=op[op.load.isin(loads)];p=pr[pr.load.isin(loads)];t=tim[tim.load.isin(loads)]
        if not len(p):continue
        for a in ["learned","learned_both"]:
            r=matched(ss,a,label,rng)
            if r:rand.append(r)
        for a in ARMS:
            q=v[v.arm==a];f=q[q.focal_weight==1]
            stage.append(dict(group=label,arm=a,n=len(q),hold=(q.kind=="hold").sum(),insert=(q.kind=="insert").sum(),
                              exchange=(q.kind=="exchange").sum(),additional=(q.tag=="additional").sum(),
                              applied=q.applied.sum(),total=q.total.mean(),w1=q.w1.mean(),peer=q.peer.mean(),
                              focal=q.focal.mean(),w1_focal_n=len(f),focal_on_w1=f.focal.mean(),w4=q.w4.mean(),
                              severe24=(q.w4>=24).mean()*100))
            for fam,z in q.groupby("group"):
                frequency.append(dict(group=label,arm=a,offered=fam,n=len(z),hold=(z.kind=="hold").sum(),
                              insert=(z.kind=="insert").sum(),exchange=(z.kind=="exchange").sum(),applied=z.applied.sum()))
            tt=t[t.arm==a];tt_elig=tt[tt.candidates!="none"];tt_prop=tt[tt.proposed!="hold"]
            lat.append(dict(group=label,arm=a,measured_calls=len(tt),
                  wall_p50_ms=tt.returned_ms.median(),wall_p95_ms=tt.returned_ms.quantile(.95),
                  selector_all_p95_ms=tt.selector_increment_ms.quantile(.95),eligible_calls=len(tt_elig),
                  selector_eligible_p50_ms=tt_elig.selector_increment_ms.median(),selector_eligible_p95_ms=tt_elig.selector_increment_ms.quantile(.95),
                  proposals=len(tt_prop),selector_proposed_p95_ms=tt_prop.selector_increment_ms.quantile(.95)))
        for tag,pp in [("all",p),("representatives",p[p.key!="additional"])]:
            y=(pp.w4_delta>=24).astype(int)
            auc=lambda s:roc_auc_score(y,s) if y.nunique()==2 else float("nan")
            scores.append(dict(group=label,candidate_set=tag,n=len(y),tapes=len(pp[["load","seed"]].drop_duplicates()),
                    severe=int(y.sum()),auc_base=auc(pp.prob_base),auc_probes=auc(pp.prob),
                    brier_base=brier_score_loss(y,pp.prob_base,labels=[0,1]),brier_probes=brier_score_loss(y,pp.prob,labels=[0,1]),
                    prevalence=float(y.mean()),mean_probability=pp.prob.mean(),
                    static_total_mae=abs(pp.total-pp.static_hat).mean(),learned_total_mae=abs(pp.total-pp.total_hat).mean(),
                    focal_mae=abs(pp.focal_delta-pp.focal_hat).mean(),peer_mae=abs(pp.peer_delta-pp.peer_hat).mean()))
        for arm in ["static","rank_only","learned","learned_w1","learned_w4","learned_both"]:
            z=v[v.arm==arm]
            for rnglab,zz in [("early",z[z.call<=6]),("late",z[z.call>=7])]:
                if len(zz):
                    early.append(dict(group=label,arm=arm,period=rnglab,n=len(zz),total=zz.total.mean(),w1=zz.w1.mean(),w4=zz.w4.mean(),hold=(zz.kind=="hold").mean()))
        for allowed in ["representatives","all"]:
            oracle.append(dict(group=label,offers=allowed,n=len(ss),action_or_hold_min=np.mean([min([0.]+[r["total"] for a,r in s["marks"].items() if a!="additional" or allowed=="all"]) for s in ss])))
    for name,rows in [("exact_mix",rand),("one_change_policy",stage),("candidate_prediction",scores),
         ("inference_latency",lat),("by_offered_family",frequency),("early_late",early),("hindsight_ceiling",oracle)]:
        csv_out(OUT/(name+".csv"),rows)
if __name__=="__main__":main()
