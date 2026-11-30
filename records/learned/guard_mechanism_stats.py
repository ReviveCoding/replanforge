from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze_choices import matched
from analyze_trial import GROUPS
from trial_core import ROOT
from verify_trial import csv_out

def tail(x):
    k=x.shape[1]*.05;j=int(k)
    s=np.sort(x,axis=1)[:,::-1]
    return (s[:,:j].sum(axis=1)+(k-j)*s[:,j])/k

def exact_other(out):
    op=pd.read_csv(out/"opportunities.csv");pr=pd.read_csv(out/"candidate_outcomes.csv")
    gpr={k:g for k,g in pr.groupby(["load","seed","call"])};full=[]
    for key,g in op.groupby(["load","seed","call"]):
        full.append((key,g,gpr[key]))
    ans=[];rng=np.random.default_rng(24987322)
    for lab in ("standard","urgent","repair"):
        for metric in ("severe24_pct","w1","w4"):
            ss=[]
            for (l,s,i),g,z in full:
                if l not in GROUPS[lab]:continue
                col=100*(z.w4_delta>=24).astype(float) if metric=="severe24_pct" else z[metric+"_delta"]
                marks={tag:dict(which=kind,total=val) for tag,kind,val in zip(z.key,z.kind,col)}
                ss.append(dict(load=l,seed=s,group=g.iloc[0]["group"],marks=marks,choices=dict(zip(g.arm,g.tag))))
            for a in ("learned","learned_both"):
                r=matched(ss,a,lab,rng,10000)
                if r:ans.append(dict(metric=metric,**r))
    csv_out(out/"exact_mix_by_outcome.csv",ans)

def main():
    out=ROOT/"analysis"
    ep=pd.read_csv(out/"episodes.csv");ep=ep[ep.clock=="common"]
    extra=pd.read_csv(out/"random_guard_episodes.csv")
    extra["arm"]="guard_random";ep=pd.concat([ep,extra],ignore_index=True)
    rng=np.random.default_rng(29271);rows=[]
    for lab in ["standard","moderate","transition","heavy","urgent","repair"]:
        loads=GROUPS[lab];blocks=[]
        for l in loads:
            gr=ep[ep.load==l]
            by={a:g.sort_values("seed") for a,g in gr.groupby("arm")}
            b=by["guard_random"];n=len(b);ix=rng.integers(n,size=(10000,n));ix=np.vstack([np.arange(n),ix])
            blocks.append((by,ix))
        for arm,cmp in [("learned_both","guard_random"),("learned_both","learned"),("static_w4","static")]:
            sums={}; rel=[]; absolute=[]
            for by,ix in blocks:
                aa=by[arm];bb=by[cmp];ref=by["simple"];assert np.array_equal(aa.seed,bb.seed)
                ns=len(ix)
                for k in ["operation_loss","loss_w1","loss_w4","clear_loss","relief_applied","w1_s_per_job","severe24_pct"]:
                    if k=="w1_s_per_job":
                        va=aa.clear_tard_w1.to_numpy()[ix].sum(1)/aa.jobs_w1.to_numpy()[ix].sum(1)
                        vb=bb.clear_tard_w1.to_numpy()[ix].sum(1)/bb.jobs_w1.to_numpy()[ix].sum(1)
                    else:
                        va=aa[k].to_numpy() if k!="severe24_pct" else 100.*((aa.loss_w4.to_numpy()-ref.loss_w4.to_numpy())>=24.)
                        vb=bb[k].to_numpy() if k!="severe24_pct" else 100.*((bb.loss_w4.to_numpy()-ref.loss_w4.to_numpy())>=24.)
                        va=va[ix].mean(1);vb=vb[ix].mean(1)
                    sums.setdefault(k,[]).append((va,vb))
                rel.append(((aa.loss_w4.to_numpy()-ref.loss_w4.to_numpy())[ix],(bb.loss_w4.to_numpy()-ref.loss_w4.to_numpy())[ix]))
                absolute.append((aa.loss_w4.to_numpy()[ix],bb.loss_w4.to_numpy()[ix]))
            for k,values in [("tail95_relative",rel),("tail95_absolute",absolute)]:
                first=np.concatenate([v[0] for v in values],axis=1);second=np.concatenate([v[1] for v in values],axis=1)
                sums[k]=[(np.concatenate([tail(first[j:j+256]) for j in range(0,len(first),256)]),
                          np.concatenate([tail(second[j:j+256]) for j in range(0,len(second),256)]))]
            for k,v in sums.items():
                aa=np.mean([j[0] for j in v],axis=0);bb=np.mean([j[1] for j in v],axis=0);delta=aa-bb
                lo,hi=np.quantile(delta[1:],[.025,.975])
                rows.append(dict(group=lab,arm=arm,comparator=cmp,metric=k,arm_mean=aa[0],comparator_mean=bb[0],delta=delta[0],lo=lo,hi=hi))
    csv_out(out/"guard_random_comparison.csv",rows)
    exact_other(out)
if __name__=="__main__":main()
