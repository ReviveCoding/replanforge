"""Partition the original operating loss by the published job weight."""
from policies import CFG
from run import D,OUT
from analyze import read_blocks,csv_write
from experiment import np

def partition():
    records={}
    for block in read_blocks():
        sc=block["scenario"]
        for tr in block["arms"]:
            parts={w:0. for w in (1,2,4)}
            for j in tr["jobs"]:
                w=j["weight"]
                parts[w]+=w*j["observed_tardiness"]+CFG["flow_cost"]*j["observed_flow"]
                if j["completed_at"] is None:
                    parts[w]+=CFG["unfinished_penalty_per_weight"]*w
            assert abs(sum(parts.values())-tr["summary"]["operation_loss"])<1e-7
            records[sc["load"],sc["seed"],tr["arm"]]=parts
    rows=[]
    for arm in D["arms"]:
        if arm=="fixed":continue
        for group in ["both"]+D["loads"]:
            loads=D["loads"] if group=="both" else [group]
            rng=np.random.default_rng(D["bootstrap_seed"])
            ids=[rng.integers(0,D["seeds"][1]-D["seeds"][0]+1,(D["bootstrap_draws"],D["seeds"][1]-D["seeds"][0]+1))
                 for l in loads]
            for weights in [(1,),(2,),(4,),(1,2)]:
                ds=[]
                for l in loads:
                    ds.append(np.array([sum(records[l,s,arm][w]-records[l,s,"fixed"][w] for w in weights)
                                        for s in range(D["seeds"][0],D["seeds"][1]+1)]))
                boot=np.mean([d[i].mean(axis=1) for d,i in zip(ds,ids)],axis=0)
                lo,hi=np.percentile(boot,[2.5,97.5])
                rows.append(dict(arm=arm,reference="fixed",load=group,weights="+".join(map(str,weights)),
                                 delta=np.mean([d.mean() for d in ds]),lo95=lo,hi95=hi))
    csv_write(OUT/"priority.csv",rows)
    for r in rows:
        if r["load"]=="both" and r["arm"] in ("fixed_pair","fixed_forecast"):
            print(r["arm"],r["weights"],*[round(r[k],3) for k in ("delta","lo95","hi95")])

if __name__=="__main__":
    partition()
