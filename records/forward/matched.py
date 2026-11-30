"""New paired secondary trial matching the nominated capacity rule's historical keep/hold/switch frequencies."""
import csv,gzip,io,zipfile,random
from collections import Counter,defaultdict
from base import *
from measured import compact_calls
from audit import audit
from analysis import paired,values,estimate_mean,tailpair,table
from audit_forward import replay
from experiment import read_scenario
from window_experiment import warm

def group(opts):
    return names(opts)+"/"+opts[0]["kind"]

def prepare(archive):
    counts=defaultdict(Counter);rows=[]
    with zipfile.ZipFile(archive) as parent, zipfile.ZipFile(io.BytesIO(parent.read("prior/G7_Displaced_Job_Evidence.zip"))) as z:
        for f in z.namelist():
            if not f.startswith("results/blocks/") or not f.endswith("gz"):continue
            b=json.loads(gzip.decompress(z.read(f)));sc=read_scenario(b["scenario"])
            records=next(a["calls"] for a in b["arms"] if a["arm"]=="simple")
            p=Plant(sc)
            def inspect(q,_,i):
                raw=recorded(records[i]);snapshot_ok(q,raw)
                if raw.get("pair_submitted"):
                    opts=options(q,raw)
                    if opts:
                        r=decision(q,raw,"capacity",sc.seed,i)
                        chosen=r.get("route_kind")
                        tag="hold" if chosen is None else "keep" if chosen==opts[0]["kind"] else "switch"
                        key=group(opts); counts[key][tag]+=1
                        rows.append(dict(load=sc.load,seed=sc.seed,call=i,group=key,tag=tag))
                return raw
            steps(p,HORIZON,"affected",1.,issue=inspect,validator=return_plan)
    assert sum(sum(v.values()) for v in counts.values())==397
    save_json(ROOT/"design/capacity_frequency.json",counts)
    table("capacity_development_choices.csv",rows)

def choose(p,raw,seed,i,ct):
    opts=options(p,raw)
    if not opts:return dict(raw)
    g=group(opts);n=ct[g];v=fixed_hash("capacity-placebo",seed,i)/2**64*sum(n.values())
    tag="hold" if v<n.get("hold",0) else "switch" if v<n.get("hold",0)+n.get("switch",0) else "keep"
    a=opts[0] if tag=="keep" else opts[1] if tag=="switch" else None
    return dict(a["rec"] if a else raw,offered=names(opts))

def episode(sc,arm,ct):
    p=Plant(sc)
    def issue(q,scope,i):
        begin,cpu=clock(),cpu_clock()
        raw=previous_issue(q,"fixed_pair",i)
        r=decision(q,raw,"capacity",sc.seed,i) if arm=="capacity" else choose(q,raw,sc.seed,i,ct)
        return dict(r,internal_cap=.065,compute_cpu_s=cpu_clock()-cpu,compute_wall_s=clock()-begin)
    c=steps(p,HORIZON,"affected",1.,issue=issue,validator=return_plan)
    s,jobs=metrics(p,c);audit(dict(events=p.events,summary=s,jobs=jobs,calls=c,timing="measured"),sc,HORIZON)
    n=len(p.events);h=digest(p.events);finish(p,s)
    return dict(summary=s,calendar_sha256=h,clear_sha256=digest(sorted(p.finished.items())),events=n,calls=compact_calls(c))

def keys():return [(l,780001+i*1000+j) for i,(l,n) in enumerate(zip(LOADS,(32,64,96))) for j in range(n)]

def run():
    ct=json.loads((ROOT/"design/capacity_frequency.json").read_text())
    cases=sorted(keys(),key=lambda k:fixed_hash("capacity-control-order",*k))
    warm()
    for i,(l,s) in enumerate(cases,1):
        path=ROOT/f"results/matched/{l}_{s}.json.gz"
        if not path.exists():
            sc=make(l,s);order=sorted(("capacity","matched_random"),key=lambda a:fixed_hash(a,s,"order"))
            arms={a:episode(sc,a,ct) for a in order}
            write_gz(path,dict(load=l,seed=s,scene=digest(sc.export()),arms=arms,order=order))
        if i%16==0:print("capacity-matched control",i,"/192",flush=True)

def analyze():
    seen=set();entries=[];events=calls=0
    for f in sorted((ROOT/"results/matched").glob("*.json.gz")):
        obj=read_gz(f);key=(obj["load"],obj["seed"]);assert key not in seen;seen.add(key)
        sc=make(*key);assert obj["scene"]==digest(sc.export())
        for part in obj["arms"].values():
            calls+=replay(sc,part);events+=part["events"];del part["calls"]
        entries.append(obj)
    assert seen==set(keys())
    save_json(ROOT/"results/matched_audit.json",dict(scenarios=len(seen),exact_replays=2*len(seen),verified_calls=calls,ledger_events=events,mismatches=0))
    rows=[]
    for g,loads in [("standard",LOADS)]+[(l,[l]) for l in LOADS]:
        for k in ("operation_loss","clear_loss","w1_per_job","loss_w2","loss_w4","w4_es95","relief_applied","relief_proposals","end_to_end_s"):
            a=values(entries,"capacity",k);b=values(entries,"matched_random",k)
            est=tailpair(a,b,loads,5000) if k=="w4_es95" else paired(a,b,loads,k,5000)
            rows.append(dict(group=g,metric=k,capacity=estimate_mean(a,loads,k),matched_random=estimate_mean(b,loads,k),**est))
    table("capacity_matched_comparison.csv",rows)
if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare(sys.argv[2])
    elif sys.argv[1]=="run":run()
    else:analyze()

