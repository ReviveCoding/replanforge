"""Grouped out-of-fold calibration, then frozen compact policy fit on development tapes only."""
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,brier_score_loss
from trial_core import *

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def fit(rows,names,target,binary=False):
    X=np.asarray([[r["x"][k] for k in names] for r in rows]); y=np.asarray([target(r) for r in rows])
    scaler=StandardScaler().fit(X)
    est=(LogisticRegression(C=.2,max_iter=1000) if binary else Ridge(alpha=30.)).fit(scaler.transform(X),y)
    c=est.coef_.ravel()/scaler.scale_
    b=float(np.asarray(est.intercept_).ravel()[0]-c@scaler.mean_)
    return dict(names=names,coef=c.tolist(),intercept=b)

def models(rows):
    reps=[r for r in rows if r["representative"]]
    return dict(recourse=fit(reps,FEATS,lambda r:r["total"]-r["x"]["projected_total"]),
                focal=fit([r for r in rows if r["weight"]==1],LOW,lambda r:r["focal_loss"]-r["x"]["focal_proj"]),
                peer=fit(rows,LOW,lambda r:r["peer"]-r["x"]["peer_proj"]),
                severe=fit(rows,HIGH,lambda r:int(r["high"]>=24.),True),
                excess=fit([r for r in rows if r["high"]>=24.],HIGH,lambda r:r["high"]-24.),
                simple_risk=fit(rows,FEATS,lambda r:int(r["high"]>=24.),True))

def run():
    files=sorted((ROOT/"development").glob("*.json.gz"))
    assert len(files)==228
    blocks=[read_gz(path) for path in files]
    rows=[r for b in blocks for r in b["rows"]]
    groups=np.array([r["seed"] for r in rows])
    oof=[None]*len(rows);p0=[None]*len(rows)
    split=GroupKFold(n_splits=5,shuffle=True,random_state=7851)
    for tr,te in split.split(rows,groups=groups):
        assert not set(groups[tr])&set(groups[te])
        m=models([rows[k] for k in tr])
        for k in te:
            oof[k]=predictions(rows[k],m)
            p0[k]=1/(1+math.exp(-linear(m["simple_risk"],rows[k]["x"])))
    estimates=np.array(oof)
    threshold=dict(class1=0.,peer=float(max(0.,np.quantile(estimates[:,2],.80))),
                   prob=float(np.quantile(estimates[:,3],.80)),burden=float(np.quantile(estimates[:,4],.80)))
    states=defaultdict(list)
    for i,r in enumerate(rows):
        if r["representative"]:states[r["load"],r["seed"],r["call"]].append(i)
    freq=defaultdict(lambda:[0,0,0])
    for indices in states.values():
        group="both" if len(indices)==2 else rows[indices[0]]["kind"]
        freq[group][0]+=1
        idx=min(indices,key=lambda k:oof[k][0])
        if oof[idx][0]<0:
            freq[group][1]+=1;freq[group][2]+=int(rows[idx]["kind"]=="insert")
    frequencies={g:dict(n=n,actions=a,act=a/n,insert_share=i/a if a else 0.) for g,(n,a,i) in freq.items()}
    m=models(rows);m.update(threshold=threshold,frequency=frequencies)
    write_json(ROOT/"frozen_model.json",m)
    truth=[int(r["high"]>=24) for r in rows]
    write_json(ROOT/"development_summary.json",dict(paths=len(files),seeds=len(set(groups)),states=len(states),
              rows=len(rows),reps=sum(r["representative"] for r in rows),new_solves=sum(len(b["new_solves"]) for b in blocks),
              severe_rows=sum(truth),auc_base=roc_auc_score(truth,p0),auc_probe=roc_auc_score(truth,estimates[:,3]),
              brier_base=brier_score_loss(truth,p0),brier_probe=brier_score_loss(truth,estimates[:,3]),
              total_mae_static=float(np.mean([abs(r["x"]["projected_total"]-r["total"]) for r in rows])),
              total_mae_oof=float(np.mean([abs(x[0]-r["total"]) for x,r in zip(oof,rows)])),
              states_by_load={g:sum(k[0]==g for k in states) for g in ("moderate","heavy")},threshold=threshold,frequency=frequencies))
    write_gz(ROOT/"oof.json.gz",[dict(load=r["load"],seed=r["seed"],call=r["call"],kind=r["kind"],dest=r["dest"],slot=r["slot"],
             pred=p,baseline_probability=p0[i]) for i,(r,p) in enumerate(zip(rows,oof))])
    print((ROOT/"development_summary.json").read_text(),flush=True)

if __name__=="__main__":run()
