from dataclasses import replace
import random
from trial_core import CFG
from plant import generate,Scenario

def make(load,seed):
    if load in ("moderate","heavy"):return generate(load,seed)
    if load=="transition":
        # Thin a homogeneous fast stream on one side of a fixed change point.
        CFG["arrival_rate_per_s"]["transition"]=1.45
        CFG["initial_jobs"]["transition"]=7
        raw=generate("transition",seed+300_000)
        rng=random.Random(790000+seed)
        jobs=[]
        for job in raw.jobs:
            low_phase=(job.release<19.)==(seed%2==0)
            if job.release>0 and low_phase and rng.random()>.82/1.45:continue
            jobs.append(replace(job,id=len(jobs)))
        return Scenario(load,seed,jobs,raw.life,raw.repair)
    raw=generate("heavy",seed+400_000)
    machine=seed%3
    jobs=[]
    if load=="urgent":
        for job in raw.jobs:
            if 19.<=job.release<=32. and job.id%2==seed%2:
                service=job.times[machine] or min(t for t in job.times if t)
                jobs.append(replace(job,weight=4,times=tuple(service if m==machine else 0. for m in range(3)),
                                    due=job.release+1.3*service))
            else:jobs.append(job)
    else:
        assert load=="repair"
        # Exposures are consumed under productive work, not at fixed wall times.
        backup=(machine+1)%3
        raw.life[machine][:2]=[7.,5.];raw.repair[machine][:2]=[5.,7.]
        for job in raw.jobs:
            if job.release<23. and job.id%4==seed%4:
                short=min(t for t in job.times if t)
                times=tuple(short if m==machine else 1.35*short if m==backup else 0. for m in range(3))
                jobs.append(replace(job,weight=4,times=times,due=job.release+2.2*short))
            else:jobs.append(job)
    return Scenario(load,seed,jobs,raw.life,raw.repair)
