"""Within-cohort experiments isolating physical mechanisms on 24 predeclared tapes."""
from base import *
from shop import episode
EXTRAS=("quality_only","batch_only","no_labor","no_material","no_buffer")
def run():
    freq=json.loads((ROOT/"design/frequency.json").read_text())["act"]
    config=dict(levels=list(EXTRAS),per_load=8,policy="static",subset="first eight E4 seeds per load",source_hash=hashlib.sha256((ROOT/"shop.py").read_bytes()).hexdigest())
    path=ROOT/"design/ablation_lock.json"
    if path.exists():assert json.loads(path.read_text())==config
    else:save_json(path,config)
    cases=sorted([(l,770001+i*1000+j) for i,l in enumerate(LOADS) for j in range(8)],key=lambda k:fixed_hash("ablation",*k))
    for i,(l,s) in enumerate(cases,1):
        sc=make(l,s)
        for level in sorted(EXTRAS,key=lambda v:fixed_hash("mechanism",s,v)):
            p=ROOT/f"results/ablation/{l}_{s}_{level}.json.gz"
            if p.exists():continue
            z=episode(sc,"static",level,freq)
            write_gz(p,dict(load=l,seed=s,level=level,scene=digest(sc.export()),order=["static"],arms={"static":z}))
        if i%4==0:print("resource and process ablations",i,"/24",flush=True)
if __name__=="__main__":run()

