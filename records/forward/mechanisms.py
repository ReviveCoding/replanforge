"""Observed action frequency, contribution, process and budget diagnostics."""
from collections import Counter,defaultdict
from statistics import mean
import math
from analysis import *
from shop import LEVELS
from ablations import EXTRAS
def shop_tables():
    data=rows_phase("shop"); extra=rows_phase("ablation")
    assert len(data)==72*4 and len(extra)==24*5
    nom=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    main=[];contr=[];mech=[];sensitivity=[]
    metrics=("operation_loss","clear_loss","w1_per_job","loss_w2","w4_es95","wip","last_completion","relief_applied","end_to_end_s")
    first={(l,770001+i*1000+j) for i,l in enumerate(LOADS) for j in range(8)}
    for level in LEVELS:
        subset=[e for e in data if e["level"]==level]
        for key in metrics:
            a=values(subset,nom,key);b=values(subset,"static",key)
            for n,x in [(nom,a),("static",b)]:main.append(dict(level=level,arm=n,metric=key,mean=estimate_mean(x,LOADS,key)))
            est=tailpair(a,b,LOADS,5000) if key=="w4_es95" else paired(a,b,LOADS,key,5000)
            contr.append(dict(level=level,arm=nom,reference="static",metric=key,**est))
        stats=("rework_visits","pack_batches","pack_members","material_consumed","material_wait_machine_seconds","labor_wait_machine_seconds","external_buffer_job_seconds","buffer_return_rejections")
        for arm in ("static",nom):
            for key in stats:
                for period in ("shop_at42","shop_at_clear"):
                    x=[v["arms"][arm].get(period,{}).get(key,0.) for v in subset]
                    mech.append(dict(level=level,arm=arm,period=period,metric=key,total=sum(x),mean=mean(x),episodes_positive=sum(v>EPS for v in x)))
    # Within-tape contrasts across physical assumptions, using static routing throughout.
    for variant,ref,des in [("duration","base","main"),("quality_batch","duration","main"),("resources","quality_batch","main"),
                            ("quality_only","duration","ablation"),("batch_only","duration","ablation"),
                            ("no_labor","resources","ablation"),("no_material","resources","ablation"),("no_buffer","resources","ablation")]:
        a=sorted((e for e in (data if des=="main" else extra) if e["level"]==variant),key=lambda e:(e["load"],e["seed"]))
        b=sorted((e for e in data if e["level"]==ref and (des=="main" or (e["load"],e["seed"]) in first)),key=lambda e:(e["load"],e["seed"]))
        assert [(v["load"],v["seed"],v["scene"]) for v in a]==[(v["load"],v["seed"],v["scene"]) for v in b]
        for k in metrics:
            va=values(a,"static",k);vb=values(b,"static",k)
            est=tailpair(va,vb,LOADS,5000) if k=="w4_es95" else paired(va,vb,LOADS,k,5000)
            sensitivity.append(dict(design=des,variant=variant,reference=ref,metric=k,n=len(a),**est))
    table("shop_means.csv",main);table("shop_policy_contrasts.csv",contr);table("shop_activity.csv",mech);table("shop_environment_contrasts.csv",sensitivity)

def additional():
    frames=[];mix=defaultdict(Counter);resource=[];nom=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    for phase in ("measured","budget"):
        for f in sorted((ROOT/"results"/phase).glob("*.json.gz")):
            e=read_gz(f)
            for arm,v in e["arms"].items():
                s=v["summary"]
                frames.append(dict(phase=phase,load=e["load"],seed=e["seed"],arm=arm,**s))
                for i,c in enumerate(v["calls"]):
                    g=c.get("offered")
                    if g and g!="none" and phase=="measured":
                        ct=mix[e["load"],arm,g];ct["offered"]+=1;ct["submitted"]+=int(bool(c.get("route_kind")))
                        ct["applied"]+=int(c.get("selection")=="compound" and c["result"]=="applied")
                    if phase=="budget":
                        resource.append(dict(load=e["load"],seed=e["seed"],arm=arm,idx=i,
                            cap=c["internal_cap"],solver=c["solver_s"],cpu=c["compute_cpu_s"],wall=c["compute_wall_s"],
                            status=c["status"],jobs=sum(map(len,c["snapshot"])),up=sum(c["snapshot_up"])))
    table("episode_metrics.csv",frames)
    table("action_frequency.csv",[dict(load=k[0],arm=k[1],family=k[2],offered=c["offered"],submitted=c["submitted"],applied=c["applied"]) for k,c in sorted(mix.items())])
    table("budget_calls.csv",resource)
    precision=[]
    for l in LOADS:
        items={r["seed"]:{} for r in frames if r["phase"]=="measured" and r["load"]==l}
        for r in frames:
            if r["phase"]=="measured" and r["load"]==l:items[r["seed"]][r["arm"]]=r
        d=np.array([v[nom]["operation_loss"]-v["static"]["operation_loss"] for v in items.values()])
        precision.append(dict(load=l,n=len(d),mean=float(d.mean()),paired_sd=float(d.std(ddof=1)),
                              se_contribution=float(d.std(ddof=1)/math.sqrt(len(d))/3)))
    table("precision.csv",precision)
    costs=[]
    main=[v for v in frames if v["phase"]=="measured" and v["load"] in LOADS]
    for coefficient in (0.,5.,10.,15.,20.,40.):
        for arm in ("score","capacity","random"):
            a={l:[x["operation_loss"]+coefficient*x["relief_applied"] for x in main if x["load"]==l and x["arm"]==arm] for l in LOADS}
            b={l:[x["operation_loss"]+coefficient*x["relief_applied"] for x in main if x["load"]==l and x["arm"]=="static"] for l in LOADS}
            costs.append(dict(arm=arm,per_additional_action=coefficient,**paired(a,b,LOADS,"net_loss",5000)))
    table("move_cost_sensitivity.csv",costs)

def pilot_detail():
    data=rows_phase("pilot");per=[];breakdown=[];nom=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    for e in data:
        test=e["draws"][8:];train=e["draws"][:8]
        candidates=list(test[0]["results"]);ref=e["rules"]["static"]
        def mean_k(draws,a,k):return mean(d["results"][a][k] for d in draws)
        def pick(ds):return min(candidates,key=lambda a:(mean_k(ds,a,"operation_loss"),a!=ref,a))
        chosen=pick(train);valid=pick(test);a=e["rules"][nom]
        def gap(ds,x,k):return mean_k(ds,x,k)-mean_k(ds,ref,k)
        effects=[d["results"][a]["operation_loss"]-d["results"][ref]["operation_loss"] for d in test]
        info=dict(load=e["load"],seed=e["seed"],group=e["group"],idx=e["call"],static=ref,pilot_choice=chosen,validation_best=valid,
              nominated_action=a,train_gain=gap(train,chosen,"operation_loss"),heldout_gain=gap(test,chosen,"operation_loss"),
              validation_oracle=gap(test,valid,"operation_loss"),action_stable=(chosen==valid),
              validation_tie=sum(abs(mean_k(test,c,"operation_loss")-mean_k(test,valid,"operation_loss"))<=1e-7 for c in candidates)>1,
              n_urgent_test=sum(d["urgent_next3"] for d in test),nom_mean=float(np.mean(effects)),nom_std=float(np.std(effects,ddof=1)),
              nom_changed=(a!=ref))
        per.append(info)
    for arm in ("score","capacity"):
        rows=[r for e in data for r in [dict(load=e["load"],seed=e["seed"],chosen=e["rules"][arm],static=e["rules"]["static"],
             delta=mean(d["results"][e["rules"][arm]]["operation_loss"]-d["results"][e["rules"]["static"]]["operation_loss"] for d in e["draws"][8:]))]]
        for l in LOADS:
            z=[r for r in rows if r["load"]==l];ordered=sorted([max(0.,r["delta"]) for r in z],reverse=True);positive=sum(ordered)
            breakdown.append(dict(load=l,arm=arm,n=len(z),changed=sum(r["chosen"]!=r["static"] for r in z),
                       costlier=sum(r["delta"]>1e-7 for r in z),better=sum(r["delta"] < -1e-7 for r in z),
                       positive_burden=positive,top3_share=sum(ordered[:3])/positive if positive>0 else None))
    table("pilot_stability.csv",per);table("pilot_concentration.csv",breakdown)
if __name__=="__main__":
    for arg in sys.argv[1:]:
        if arg=="pilot":pilot_detail()
        elif arg=="shop":shop_tables()
        elif arg=="extra":additional()

