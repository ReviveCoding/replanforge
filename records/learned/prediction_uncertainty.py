"""Candidate-level prediction contrasts, with the tape as the resampling unit."""
import numpy as np
import pandas as pd
from trial_core import ROOT
from analyze_trial import GROUPS
from verify_trial import csv_out

def auc_draws(scores,y,w):
    ix=np.argsort(scores);ss=scores[ix]
    first=np.r_[0,np.flatnonzero(ss[1:]!=ss[:-1])+1]
    wp=np.add.reduceat(w[:,ix]*y[ix],first,axis=1)
    wn=np.add.reduceat(w[:,ix]*(1-y[ix]),first,axis=1)
    den=wp.sum(1)*wn.sum(1)
    num=(wp*(wn.cumsum(1)-.5*wn)).sum(1)
    return np.divide(num,den,out=np.full(len(num),np.nan),where=den>0)

def main():
    out=ROOT/"analysis";p=pd.read_csv(out/"candidate_outcomes.csv");sc=pd.read_csv(out/"scenario_checks.csv");rows=[]
    rng=np.random.default_rng(125301)
    for lab,loads in GROUPS.items():
        q=p[p.load.isin(loads)].reset_index(drop=True)
        if len(q)<2:continue
        y=(q.w4_delta.to_numpy()>=24.).astype(float)
        if y.min()==y.max():continue
        vals={"auc":[], "brier":[], "total_mae":[]}
        for start in range(0,5001,250):
            batch=min(250,5001-start);weights=np.zeros((batch,len(q)))
            for l in loads:
                seeds=sc[sc.load==l].seed.to_list();nn=len(seeds)
                draw=rng.multinomial(nn,np.full(nn,1/nn),size=batch)
                if start==0:draw[0]=1
                index=dict(zip(seeds,range(nn)))
                in_group=(q.load.to_numpy()==l)
                weights[:,in_group]=draw[:,[index[s] for s in q.seed.to_numpy()[in_group]]]
            den=weights.sum(1)
            for label,new,base in [("auc",q.prob.to_numpy(),q.prob_base.to_numpy()),
                                  ("brier",(q.prob.to_numpy()-y)**2,(q.prob_base.to_numpy()-y)**2),
                                  ("total_mae",abs(q.total_hat.to_numpy()-q.total.to_numpy()),abs(q.static_hat.to_numpy()-q.total.to_numpy()))]:
                if label=="auc":vec=auc_draws(new,y,weights)-auc_draws(base,y,weights)
                else:vec=np.divide(weights@(new-base),den,out=np.full(batch,np.nan),where=den>0)
                vals[label].extend(vec)
        for metric,v in vals.items():
            a=np.asarray(v);d=a[1:][np.isfinite(a[1:])];ci=np.quantile(d,[.025,.975])
            rows.append(dict(group=lab,metric=metric,point=a[0],lo=ci[0],hi=ci[1],valid_draws=len(d),candidates=len(q)))
    csv_out(out/"candidate_prediction_intervals.csv",rows)
if __name__=="__main__":main()
