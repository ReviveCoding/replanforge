"""Paired block bootstrap, tail metrics and prospectively frozen contrasts."""
import csv
from collections import defaultdict
import numpy as np
from trial_core import ARMS,ROOT,read_gz
from run_trial import BLOCKS,DESIGN
from verify_trial import csv_out

LOADS=list(DESIGN["seed_sets"]); NATURAL=LOADS[:3]
GROUPS={"standard":NATURAL,"old_mix":["moderate","heavy"],**{k:[k] for k in LOADS}}
INDEX={a:i for i,a in enumerate(ARMS)}
N_BOOT=20_000
ADJUST=(.00625,.99375)
MEANS=["operation_loss","lower_loss","loss_w1","loss_w2","loss_w4","clear_loss","clear_lower","clear_high",
       "end_to_end_ms","relief_applied","relief_proposals","inserts_applied","exchanges_applied","live_fallback",
       "clear_tard_w1","jobs_w1","clear_tard_w2","jobs_w2","clear_tard_w4","jobs_w4"]
DERV=["w1_s_per_job","w2_s_per_job","w4_s_per_job"]
HARMS=["severe12_pct","severe24_pct","severe48_pct","severe96_pct"]
PAIRS=[("learned","static"),("learned","insert"),("learned_both","learned"),("learned_both","static"),
       ("learned_both","insert"),("learned","random"),("learned","rank_only"),("rank_only","static"),
       ("static","simple"),("insert","simple"),("static","insert"),("static_w1","static"),
       ("static_w4","static"),("static_both","static"),("learned_w1","learned"),("learned_w4","learned"),
       ("learned_both","learned_w4"),("learned_both","learned_w1"),("static_both","static_w1"),
       ("static_both","static_w4"),("learned_both","simple"),("learned","simple"),("random","static")]
PRIMARY={("learned","static","operation_loss"),("learned","insert","operation_loss"),
         ("learned_both","learned","w1_s_per_job"),("learned_both","learned","severe24_pct")}
PUBLIC=["operation_loss","lower_loss","loss_w1","loss_w2","loss_w4","clear_loss","clear_lower","clear_high",
        "end_to_end_ms","relief_applied","w1_s_per_job","w2_s_per_job","w4_s_per_job"]+HARMS+["tail95_w4"]

def collect():
    episodes=[]
    for path in sorted(BLOCKS.glob("*.json.gz")):
        b=read_gz(path)
        for clock,data in [("common",b["common"]),("measured",{a:v["result"] for a,v in b["measured"].items()})]:
            if clock=="measured" and not b["live_subset"]:continue
            for a,r in data.items():
                summary=dict(r["summary"])
                if a in ("simple","insert","static"):
                    summary["opportunities"]=None
                    summary["extra_options"]=None
                episodes.append(dict(clock=clock,load=b["load"],seed=b["seed"],arm=a,**summary))
    return episodes

def prepared(episodes,mode):
    rng=np.random.default_rng(440018)
    accum={}
    for l in LOADS:
        cases={}; group=[r for r in episodes if r["clock"]==mode and r["load"]==l]
        for r in group:cases[r["seed"],r["arm"]]=r
        seeds=sorted({s for s,_ in cases});n=len(seeds)
        expect=DESIGN["seed_sets"][l][1 if mode=="common" else 2]
        assert n==expect and len(cases)==n*len(ARMS)
        vals=np.array([[[r["end_to_end_s"]*1000 if k=="end_to_end_ms" else r[k] for k in MEANS]
                        for a in ARMS if (r:=cases[s,a])] for s in seeds])
        d4=vals[:,:,MEANS.index("loss_w4")]-vals[:,[INDEX["simple"]],MEANS.index("loss_w4")]
        h=np.stack([100.*(d4>=t) for t in (12,24,48,96)],axis=2)
        v=np.concatenate([vals,h],axis=2)
        counts=np.empty((N_BOOT+1,n),dtype=np.uint16)
        counts[0]=1
        for lo in range(1,N_BOOT+1,500):
            hi=min(lo+500,N_BOOT+1)
            ix=rng.integers(n,size=(hi-lo,n))
            accum_ix=ix+np.arange(hi-lo)[:,None]*n
            counts[lo:hi]=np.bincount(accum_ix.ravel(),minlength=(hi-lo)*n).reshape(hi-lo,n)
        means=(counts.astype(float)@v.reshape(n,-1)/n).reshape(N_BOOT+1,len(ARMS),-1)
        lookup={k:means[:,:,i] for i,k in enumerate(MEANS+HARMS)}
        for w in (1,2,4):
            lookup[f"w{w}_s_per_job"]=lookup[f"clear_tard_w{w}"]/lookup[f"jobs_w{w}"]
        accum[l]=dict(n=n,d4=d4,original=vals,lookup=lookup,counts=counts)
    return accum

def pooled_tail(blocks):
    # Equal-size strata in every multi-stratum group: count units equal throughout.
    assert len({b["n"] for b in blocks})==1
    d=np.concatenate([b["d4"] for b in blocks],axis=0)
    n=len(d);mass=.05*n
    out=np.zeros((N_BOOT+1,len(ARMS)))
    for a in range(len(ARMS)):
        vals=d[:,a];ix=np.argsort(-vals)
        if not np.any(vals):continue
        for i in range(0,N_BOOT+1,512):
            end=min(N_BOOT+1,i+512)
            c=np.concatenate([b["counts"][i:end] for b in blocks],axis=1)[:,ix]
            prev=c.cumsum(axis=1,dtype=np.int32)-c
            weights=np.minimum(c,np.maximum(0.,mass-prev))
            out[i:end,a]=(weights@vals[ix])/mass
    return out

def intervals(v):
    q=np.quantile(v[1:],[.025,.975,*ADJUST])
    return dict(delta=float(v[0]),lo=float(q[0]),hi=float(q[1]),family_lo=float(q[2]),family_hi=float(q[3]))

def analyze(episodes,mode):
    data=prepared(episodes,mode);means=[];results=[];tails=[];interactions=[]
    for group,loads in GROUPS.items():
        blocks=[data[l] for l in loads]
        n=sum(b["n"] for b in blocks)
        metrics={k:sum(b["lookup"][k] for b in blocks)/len(blocks)
                 for k in dict.fromkeys(PUBLIC+MEANS) if k!="tail95_w4"}
        metrics["tail95_w4"]=pooled_tail(blocks)
        for a in ARMS:
            means.append(dict(clock=mode,group=group,tapes=n,arm=a,**{m:float(v[0,INDEX[a]]) for m,v in metrics.items()}))
        for a,b in PAIRS:
            for m in PUBLIC:
                v=metrics[m]
                ans=intervals(v[:,INDEX[a]]-v[:,INDEX[b]])
                results.append(dict(clock=mode,group=group,tapes=n,arm=a,comparator=b,metric=m,
                                    primary=int(mode=="common" and group=="standard" and (a,b,m) in PRIMARY),
                                    arm_mean=float(v[0,INDEX[a]]),comparator_mean=float(v[0,INDEX[b]]),**ans))
        for base in ("static","learned"):
            for metric in ("operation_loss","loss_w1","w1_s_per_job","loss_w4","severe24_pct","tail95_w4"):
                v=metrics[metric];a=INDEX[base];j=INDEX[base+"_w1"];k=INDEX[base+"_w4"];t=INDEX[base+"_both"]
                interactions.append(dict(clock=mode,group=group,ranker=base,metric=metric,
                                         **intervals(v[:,t]-v[:,k]-v[:,j]+v[:,a])))
        for a,b in PAIRS:
            j,k=INDEX[a],INDEX[b];ip=MEANS.index("operation_loss");ih=MEANS.index("loss_w4")
            d=np.concatenate([t["original"][:,j,ip]-t["original"][:,k,ip] for t in blocks])
            h=np.concatenate([t["original"][:,j,ih]-t["original"][:,k,ih] for t in blocks])
            tails.append(dict(clock=mode,group=group,tapes=n,arm=a,comparator=b,best=float(min(d)),
                   worst=float(max(d)),total_wins=int(sum(d< -1e-8)),ties=int(sum(abs(d)<=1e-8)),losses=int(sum(d>1e-8)),
                   high_worst=float(max(h)),high24=int(sum(h>=24)),high48=int(sum(h>=48)),high96=int(sum(h>=96)),
                   high_best=float(min(h)),high_minus24=int(sum(h<=-24))))
    return means,results,tails,interactions

def main():
    out=ROOT/"analysis";out.mkdir(exist_ok=True);episodes=collect()
    assert len(episodes)==10560
    csv_out(out/"episodes.csv",episodes)
    combined=[[],[],[],[]]
    for mode in ("common","measured"):
        for k,rows in enumerate(analyze(episodes,mode)):combined[k].extend(rows)
    for name,rows in zip(("arm_means","paired_contrasts","paired_distribution","interactions"),combined):
        csv_out(out/(name+".csv"),rows)
    primary=[r for r in combined[1] if r["primary"]]
    assert len(primary)==4
    csv_out(out/"primary.csv",primary)
    print("Final primary rows",len(primary),"paired estimates",len(combined[1]),flush=True)
if __name__=="__main__":main()
