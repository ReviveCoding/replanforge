"""Recompute the six primary estimates independently and check interval sensitivity."""
import csv
import math
from statistics import mean,stdev
from scipy.stats import t
from run_relief import D, OUT
from verify_results import write_csv


def crosscheck():
    with (OUT/"episodes.csv").open() as f:
        episodes={(r["load"],int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
    with (OUT/"policy_effects.csv").open() as f:
        reported={(r["arm"],r["metric"]):r for r in csv.DictReader(f) if r["lo_family"]!=""}
    family_size=len(D["family"])*len(D["joint_metrics"])
    rows=[]
    for a in D["family"]:
        for metric in D["joint_metrics"]:
            means=[];variance=[];sizes=[]
            for load in D["loads"]:
                seeds=sorted(s for l,s,arm in episodes if l==load and arm=="simple")
                pairs=[float(episodes[load,s,a][metric])-float(episodes[load,s,"simple"][metric]) for s in seeds]
                means.append(mean(pairs))
                variance.append(stdev(pairs)**2/len(pairs))
                sizes.append(len(pairs))
            delta=mean(means)
            assert math.isclose(delta,float(reported[a,metric]["delta"]),rel_tol=1e-9,abs_tol=1e-9)
            df=sum(variance)**2/sum(v*v/(n-1) for v,n in zip(variance,sizes))
            se=math.sqrt(sum(variance))/len(D["loads"])
            half=t.ppf(1-.05/(2*family_size),df)*se
            rows.append(dict(arm=a,metric=metric,delta=delta,se=se,df=df,t_lo=delta-half,t_hi=delta+half,
                             bootstrap_lo=reported[a,metric]["lo_family"],bootstrap_hi=reported[a,metric]["hi_family"]))
    write_csv(OUT/"primary_crosscheck.csv",rows)
    print("Independently reproduced primary effects",len(rows))


if __name__=="__main__":
    crosscheck()
