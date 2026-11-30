"""Independent tabular checks, leave-one-tape sensitivity and bootstrap replication of the four tests."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd
from trial_core import ROOT,ARMS
from analyze_trial import GROUPS
from run_trial import DESIGN
from verify_trial import csv_out

def main():
    out=ROOT/"analysis";prs=pd.read_csv(out/"primary.csv")
    data=pd.read_csv(out/"episodes.csv")
    assert not data.duplicated(["clock","load","seed","arm"]).any()
    assert len(prs)==4
    assert np.allclose(data.loss_w1+data.loss_w2+data.loss_w4,data.operation_loss)
    assert np.allclose(data.lower_loss,data.loss_w1+data.loss_w2)
    assert np.allclose(data.clear_loss,data.clear_lower+data.clear_high)
    assert np.allclose(data.end_to_end_s,data.compute_wall_s+data.validation_s)
    check=pd.read_csv(out/"scenario_checks.csv");assert len(check)==check.seed.nunique()==704
    assert all(check.groupby("load").size()[load]==size for load,(_,size,_) in DESIGN["seed_sets"].items())
    audit=json.loads((out/"audit.json").read_text());dev=json.loads((ROOT/"development_audit.json").read_text())
    assert audit["all_common_policy_paths"]==8448 and audit["all_subset_measured_paths"]==2112
    assert audit["measured_replays"]+audit["additional_common_replays"]==10384
    assert dev["candidate_replays"]==621
    pr=pd.read_csv(out/"candidate_outcomes.csv");opp=pd.read_csv(out/"opportunities.csv")
    at=pd.read_csv(out/"job_attribution.csv")
    assert len(pr)==len(at)==audit["single_change_replays"]
    assert len(opp)==audit["state_opportunities"]*12
    assert np.allclose(at.future4+at.known_transfer4+at.known_other4,at.w4)
    assert np.allclose(at.future1+at.known_peer1+at.focal1,at.w1)
    freeze=json.loads((ROOT/"trial_freeze.json").read_text())
    for file,code in freeze["sha256"].items():
        assert sha256((ROOT/file).read_bytes()).hexdigest()==code,file
    rng=np.random.default_rng(742519); rows=[]
    ref=data[(data.clock=="common") & data.load.isin(GROUPS["standard"])]
    indices={k:rng.integers(0,192,size=(5000,192)) for k in GROUPS["standard"]}
    for _,r in prs.iterrows():
        sims=[];means=[];jack=[]
        for l in GROUPS["standard"]:
            g=ref[ref.load==l]
            aa=g[g.arm==r.arm].sort_values("seed");bb=g[g.arm==r.comparator].sort_values("seed")
            ss=g[g.arm=="simple"].sort_values("seed");n=len(aa)
            assert n==192 and aa.seed.tolist()==bb.seed.tolist()==ss.seed.tolist()
            ix=indices[l]
            if r.metric=="w1_s_per_job":
                d=aa.clear_tard_w1.to_numpy()-bb.clear_tard_w1.to_numpy()
                w=aa.jobs_w1.to_numpy()
                assert np.array_equal(w,bb.jobs_w1.to_numpy())
                mu=d.sum()/w.sum();draw=d[ix].sum(axis=1)/w[ix].sum(axis=1)
                loo=(d.sum()-d)/(w.sum()-w)
            else:
                if r.metric=="severe24_pct":
                    a=(aa.loss_w4.to_numpy()-ss.loss_w4.to_numpy()>=24).astype(float)
                    b=(bb.loss_w4.to_numpy()-ss.loss_w4.to_numpy()>=24).astype(float)
                    d=100.*(a-b)
                else:d=aa.operation_loss.to_numpy()-bb.operation_loss.to_numpy()
                mu=d.mean();draw=d[ix].mean(axis=1);loo=(d.sum()-d)/(n-1)
            sims.append(draw);means.append(mu);jack.append(loo)
        mu=np.mean(means);assert abs(mu-r.delta)<1e-8,(r.metric,mu,r.delta)
        bound=np.quantile(np.mean(sims,axis=0),[.00625,.99375])
        leaves=np.concatenate([mu+(loo-m)/3 for m,loo in zip(means,jack)])
        rows.append(dict(arm=r.arm,comparator=r.comparator,metric=r.metric,point=mu,
            exclude_one_min=leaves.min(),exclude_one_max=leaves.max(),independent_5000_lo=bound[0],independent_5000_hi=bound[1],
            primary_20000_lo=r.family_lo,primary_20000_hi=r.family_hi))
    csv_out(out/"robustness.csv",rows)
    summary=dict(immutable_source_hashes=len(freeze["sha256"]),development_candidate_replays=dev["candidate_replays"],
        fresh_candidate_replays=len(pr),raw_unique_tapes=len(check),counted_condition_policy_rows=len(data),
        physical_paths_replayed=10384,checked_primary_estimates=len(rows),
        independent_bootstrap_replicates=5000,primary_bootstrap_replicates=20000,discrepancies=0)
    (out/"final_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)
if __name__=="__main__":main()
