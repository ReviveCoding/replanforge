"""Focused checks for the pair score, live mobility and forecast information boundary."""
from copy import deepcopy
from policies import (HORIZON,Plant,generate,issue,best_pair,switched,score,completion_cost,
                      breakdown_gains,check_proposal)
from experiment import steps


def check():
    cases=0
    for seed in (240001,240002):
        plant=Plant(generate("heavy",seed))
        def call(p,_scope,i):
            nonlocal cases
            v=p.view()
            pair=best_pair(v)
            if pair:
                plan=switched(v.queues,pair)
                assert check_proposal(v,plan,{pair.first,pair.second})
                assert abs(score(v,v.queues)-score(v,plan)-pair.raw_gain)<1e-7
                def closed(queues):
                    total=0.
                    for m,q in enumerate(queues):
                        t=v.time+v.release_lag[m]
                        for j in q:
                            t+=v.jobs[j].times[m]
                            total+=completion_cost(v.jobs[j],t,HORIZON)
                    return total
                assert abs(closed(v.queues)-closed(plan)-pair.finite_gain)<1e-7
                if not cases:
                    expected=breakdown_gains(p,v,pair,plan,i)
                    hidden=deepcopy(p)
                    hidden.scenario=None
                    for a in hidden.machines:a.repair_at=float("nan")
                    assert breakdown_gains(hidden,v,pair,plan,i)==expected
                cases+=1
            return issue(p,"pair_only",i)
        steps(plant,HORIZON,"affected",1.,issue=call)
    assert cases>0
    print("Verified eligible pair states",cases)


if __name__=="__main__":
    check()
