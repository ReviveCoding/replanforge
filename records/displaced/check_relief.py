"""Focused tests of snapshot eligibility and atomic return behavior."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
from relief_policy import (ROOT, EPS, HORIZON, Plant, choose, best_pair, return_plan, score,
                           check_proposal, generate)
from plant import Job, View
from policies import switched
from experiment import steps as original_steps, read_scenario
from run_relief import episode, D


class TestPlant:
    def __init__(self, view):
        self.v=view
        self.started={}
        self.finished={}
        self.machines=[SimpleNamespace(queue=q.copy()) for q in view.queues]

    def view(self):
        return View(self.v.time,self.v.jobs,[m.queue.copy() for m in self.machines],
                    self.v.up,self.v.release_lag,self.v.disturbed)


def check_returns():
    jobs={0:Job(0,0.,0.,1,(2.,1.,2.)),1:Job(1,0.,0.,4,(2.,2.,2.))}
    q=[[0,1],[],[]]
    original=View(10.,jobs,q,[True,True,True],[0.,0.,0.],{0,1})
    simple=[[1,0],[],[]]
    compound=[[1],[0],[]]
    rec=dict(proposal=compound,simple_proposal=simple,snapshot=q,guarded=True,route_kind="insert",
             route_dest=1,route_other=None,pair=[0,1],pair_machine=0,movable=[0,1])
    checks=[(original,"compound",compound),
            (View(10.,jobs,q,[True,False,True],[0.,0.,0.],set()),"route_rejected",simple),
            (View(10.,jobs,q,[True,True,True],[0.,4.,0.],set()),"lost_projected_advantage",simple)]
    for v,why,expected in checks:
        p=TestPlant(v)
        result=return_plan(p,rec)
        assert result["before"]==q and result["after"]==expected and p.view().queues==expected
        assert result["live_selection"]==why and result["decision"]=="applied"

    jobs={0:Job(0,0.,0.,1,(4.,1.,0.)),1:Job(1,0.,0.,4,(2.,2.,0.)),
          2:Job(2,0.,100.,1,(1.,8.,0.)),3:Job(3,10.,12.,4,(1.,1.,0.))}
    snapshot=[[0,1],[2],[]];full=[[1,2],[0],[]];simple=[[1,0],[2],[]]
    exchange=dict(proposal=full,simple_proposal=simple,snapshot=snapshot,guarded=True,route_kind="exchange",
                  route_dest=1,route_other=2,pair=[0,1],pair_machine=0,movable=[0,1,2])
    p=TestPlant(View(10.,{j:jobs[j] for j in (0,1,2)},snapshot,[True]*3,[0.]*3,{0,1,2}))
    assert return_plan(p,exchange)["live_selection"]=="compound" and p.view().queues==full
    p=TestPlant(View(10.,jobs,[[0,1],[2,3],[]],[True]*3,[0.]*3,{3}))
    assert return_plan(p,exchange)["live_selection"]=="compound" and p.view().queues==[[1,2],[0,3],[]]
    p=TestPlant(View(10.,{j:jobs[j] for j in (0,1)},[[0,1],[],[]],[True]*3,[0.,1.,0.],set()))
    p.started[2]=(10.,1)
    res=return_plan(p,exchange)
    assert res["live_selection"]=="route_changed" and p.view().queues==[[1,0],[],[]]
    p=TestPlant(View(10.,{j:jobs[j] for j in (0,1,2)},[[],[2,0,1],[]],[False,True,True],[0.]*3,set()))
    before=p.view().queues
    res=return_plan(p,exchange)
    assert res["live_selection"]=="route_rejected" and res["decision"]!="applied" and p.view().queues==before


def check_archived(file):
    with ZipFile(file) as z:
        rows=list(csv.DictReader(io.TextIOWrapper(z.open("results/relief_candidates.csv"))))
        expected={(r["load"],int(r["seed"]),int(r["call"])):r for r in rows}
        found=set()
        for name in z.namelist():
            if not name.startswith("results/blocks/"):continue
            b=json.loads(gzip.decompress(z.read(name)))
            sc=read_scenario(b["scenario"])
            tr=next(t for t in b["arms"] if t["arm"]=="fixed")
            p=Plant(sc)
            def replay(now,_scope,i):
                c=tr["calls"][i]
                key=(sc.load,sc.seed,i)
                v=now.view()
                raw=c["proposal_score"]
                pair=best_pair(v) if raw is None or c["old_score"]-raw<=EPS else None
                if pair is not None:
                    r=dict(proposal=switched(v.queues,pair),pair=[pair.first,pair.second],pair_machine=pair.machine,
                           slot=pair.slot,old_score=c["old_score"])
                    both,legal,n,_=choose(v,r,("insert","exchange"));a=choose(v,r,("insert",));b2=choose(v,r,("exchange",))
                    target=expected[key]
                    assert legal==int(target["legal"])==a[1]+b2[1] and n==int(target["dominant"])==a[2]+b2[2]
                    assert (both["kind"] if both else "")==target["move"]
                    if both:
                        assert both["plan"]==(a if both["kind"]=="insert" else b2)[0]["plan"]
                    found.add(key)
                return {k:v for k,v in c.items() if k not in ("id","called_at","event_start","return_at")}
            original_steps(p,HORIZON,"affected",1.,issue=replay)
            assert p.events==tr["events"]
        assert found==expected.keys() and len(found)==184
    return len(found)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--previous-evidence",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    check_returns()
    if args.previous_evidence:
        print("Reproduced prior candidates",check_archived(args.previous_evidence),flush=True)
    if args.smoke:
        sc=generate("heavy",417329)
        for arm in D["main_arms"]+D["reference_arms"]:
            t=episode(sc,arm)
            assert len(t["calls"])==14 and t["summary"]["busy_skips"]==0
        print("Full policies smoke-tested",len(D["main_arms"])+len(D["reference_arms"]),flush=True)
    print("Atomic return sentinels passed")
