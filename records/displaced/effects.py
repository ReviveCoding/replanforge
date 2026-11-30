"""Paired, load-stratified bootstrap of complete episode outcomes."""
import csv
from functools import lru_cache
from run_relief import D, OUT
from experiment import np
from verify_results import write_csv

METRICS=("operation_loss","lower_loss","loss_w4","loss_w1","loss_w2",
         "weighted_tardiness_s","lower_weighted_tard","high_weighted_tard",
         "tard_s_w1","tard_s_w2","tard_s_w4","open_w1","open_w2","open_w4","terminal_loss",
         "completed","clear_loss","clear_lower","clear_high","last_completion",
         "finish_tard_s_w1","finish_tard_s_w2","finish_tard_s_w4","failures","mandatory_transfers","discretionary_reroutes",
         "compute_wall_s","validation_s","end_to_end_s","compute_cpu_s","search_s",
         "relief_applied","relief_proposals","inserts_applied","exchanges_applied","live_fallback")
COMPARISONS=[(a,"simple") for a in D["family"]] + [
    ("combined","insert"),("combined","exchange"),("exchange","insert"),
    ("fixed","simple"),("forecast","simple"),("simple_repeat","simple"),
    ("combined_snapshot","simple"),("combined","combined_snapshot"),("combined","forecast"),
    ("combined","fixed")]


@lru_cache(maxsize=5)
def weights(load,n):
    rng=np.random.default_rng(np.random.SeedSequence([D["bootstrap_seed"],D["loads"].index(load),n]))
    return rng.multinomial(n,np.full(n,1/n),size=D["bootstrap_draws"]).astype(np.float64)/n


def comparison(data,a,b,metrics=METRICS):
    units={}
    for load in D["loads"]:
        seeds=sorted(s for l,s,arm in data if l==load and arm==a and (l,s,b) in data)
        vals=np.array([[float(data[load,s,a][k]) for k in metrics] for s in seeds])
        base=np.array([[float(data[load,s,b][k]) for k in metrics] for s in seeds])
        dif=vals-base
        units[load]=(vals,base,dif,weights(load,len(seeds))@dif)
    results=[]
    for group in ["both"]+D["loads"]:
        loads=D["loads"] if group=="both" else [group]
        cases=np.concatenate([units[l][2] for l in loads])
        boot=np.mean([units[l][3] for l in loads],axis=0)
        tail=100*.05/(2*len(D["family"])*len(D["joint_metrics"]))
        lower_adj,lower,upper,upper_adj=np.percentile(boot,[tail,2.5,97.5,100-tail],axis=0)
        first=np.mean([units[l][0].mean(axis=0) for l in loads],axis=0)
        second=np.mean([units[l][1].mean(axis=0) for l in loads],axis=0)
        delta=first-second
        for j,k in enumerate(metrics):
            planned=(group=="both" and b=="simple" and a in D["family"] and k in D["joint_metrics"])
            trimmed=[];loo=[]
            for l in loads:
                ds=units[l][2][:,j];n=len(ds);cut=int(.1*n)
                trimmed.append(np.sort(ds)[cut:n-cut].mean())
                loo.extend(delta[j]+(ds.mean()-ds)/(len(loads)*(n-1)))
            results.append(dict(arm=a,reference=b,load=group,metric=k,n=len(cases),mean=first[j],reference_mean=second[j],
                                delta=delta[j],relative_pct=100*delta[j]/second[j] if second[j]!=0 else "",
                                lo95=lower[j],hi95=upper[j],lo_family=lower_adj[j] if planned else "",
                                hi_family=upper_adj[j] if planned else "",lower_n=int(sum(cases[:,j]<-1e-8)),
                                tie_n=int(sum(abs(cases[:,j])<=1e-8)),higher_n=int(sum(cases[:,j]>1e-8)),
                                median=np.median(cases[:,j]),trim10=np.mean(trimmed),mean_abs=np.abs(cases[:,j]).mean(),
                                leave_one_min=min(loo),leave_one_max=max(loo),worst_increase=cases[:,j].max()))
    return results


def analyze():
    with (OUT/"episodes.csv").open() as f:
        data={(r["load"],int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
    rows=[]
    for a,b in COMPARISONS:
        rows.extend(comparison(data,a,b))
    write_csv(OUT/"policy_effects.csv",rows)
    means=[]
    for arm in D["main_arms"]+D["reference_arms"]:
        for group in ["both"]+D["loads"]:
            selected=[r for (l,s,a),r in data.items() if a==arm and (group=="both" or l==group)]
            assert selected
            out=dict(arm=arm,load=group,n=len(selected))
            for k in METRICS:
                out[k]=np.mean([float(r[k]) for r in selected])
            for w in (1,2,4):
                jobs=sum(int(r[f"jobs_w{w}"]) for r in selected)
                for prefix in ("tard_s","finish_tard_s"):
                    out[f"{prefix}_per_job_w{w}"]=sum(float(r[f"{prefix}_w{w}"]) for r in selected)/jobs if jobs else ""
            means.append(out)
    write_csv(OUT/"policy_means.csv",means)
    for r in rows:
        if r["lo_family"]!="":
            print(r["arm"],r["metric"],*[round(r[k],3) for k in ["delta","lo_family","hi_family"]])


if __name__=="__main__":
    analyze()
