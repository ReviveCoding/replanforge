"""Tail-event counts relative to simple, exact paired directional tests, and one-sided rare-event bounds."""
from scipy.stats import beta,binomtest
import pandas as pd
from trial_core import ROOT
from verify_trial import csv_out
from analyze_trial import GROUPS

def main():
    out=ROOT/"analysis";episodes=pd.read_csv(out/"episodes.csv");rows=[];target=[]
    for mode,data in episodes.groupby("clock"):
        for group,loads in GROUPS.items():
            subset=data[data.load.isin(loads)];idx=["load","seed"]
            indexed=subset.pivot(index=idx,columns="arm",values="loss_w4")
            for a in indexed:
                d=indexed[a]-indexed["simple"]
                for threshold in [12,24,48,96]:
                    inc=d>=threshold;k=int(inc.sum());n=len(inc)
                    rows.append(dict(clock=mode,group=group,arm=a,threshold=threshold,events=k,tapes=n,
                          incidence_pct=100.*k/n,exact_one_sided_upper_pct=100*(1. if k==n else beta.ppf(.95,k+1,n-k))))
            for a,b in [("learned_both","learned"),("learned_w4","learned"),("learned_w1","learned"),
                        ("learned","static"),("learned_both","static")]:
                on=(indexed[a]-indexed.simple)>=24;off=(indexed[b]-indexed.simple)>=24
                adverse=int((on&~off).sum());benefit=int((off&~on).sum())
                target.append(dict(clock=mode,group=group,arm=a,comparator=b,tapes=len(on),new_severe=adverse,
                    prevented_severe=benefit,both_severe=int((on&off).sum()),neither=int((~on&~off).sum()),
                    exact_p=binomtest(adverse,adverse+benefit,.5).pvalue if adverse+benefit else 1.))
    csv_out(out/"severe_rates.csv",rows);csv_out(out/"severe_discordance.csv",target)
if __name__=="__main__":main()
