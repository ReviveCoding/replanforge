"""Synthetic nested shop extensions. The policy observes nominal visit durations; the physical engine owns realized work."""
from collections import Counter,defaultdict
from dataclasses import replace
import random
from base import *
from plant import positions
from optimizer import validate
from audit import audit

LEVELS=("base","duration","quality_batch","resources")
BUFFER=3
WORKERS=2

class Shop(Plant):
    def __init__(self,sc,level,*,shop_protocol="v1"):
        if shop_protocol not in ("v1", "v2"):
            raise ValueError(f"Unknown shop protocol: {shop_protocol}")
        self.shop_protocol = shop_protocol
        self.dispatch_rule = None
        self.dispatch_changes = []
        self.original=sc;self.level=level
        self.limited=level in ("resources","no_labor","no_material","no_buffer")
        self.batched=self.limited or level in ("quality_batch","batch_only")
        self.yield_on=self.limited or level in ("quality_batch","quality_only")
        self.worker_limit=3 if level=="no_labor" else WORKERS
        self.buffer_limit=3*len(sc.jobs) if level=="no_buffer" else BUFFER
        self.material_on=self.limited and level!="no_material"
        releases=[replace(j,release=min(38.,math.ceil(j.release/2.)*2.)) for j in sc.jobs] if self.batched else sc.jobs
        super().__init__(Scenario(sc.load,sc.seed,releases,sc.life,sc.repair))
        self.n=len(sc.jobs)
        self.ship={};self.ready=[];self.pack=[];self.packed_at=INF
        self.material=[3,3,3];self.next_delivery=4. if self.material_on else INF
        self.real={}
        self.fail_quality={j.id:self.yield_on and fixed_hash("yield",sc.seed,j.id)/2**64<.12 for j in sc.jobs}
        self.stats=Counter()

    def parent_id(self, visit):
        if self.shop_protocol == "v2":
            return -1 - visit if visit < 0 else visit
        return visit % self.n

    def rework_id(self, parent):
        return -1 - parent if self.shop_protocol == "v2" else self.n + parent

    def real_times(self,j):
        if j not in self.real:
            job=self.jobs[j]
            vals=[]
            for m,t in enumerate(job.times):
                rng=random.Random(fixed_hash("duration",self.original.seed,j,m))
                vals.append(t*math.exp(.20*rng.gauss(0.,1.)-.5*.20**2) if t else 0.)
            self.real[j]=tuple(vals)
        return self.real[j]

    def physical_lag(self,m):
        a=self.machines[m]
        return max(0.,self.real_times(a.active)[m]-a.service) if a.active is not None else 0.

    def place(self,j,source=None):
        if not self.limited:return super().place(j,source)
        job=self.jobs[j]
        eligible=[m for m,a in enumerate(self.machines) if not a.down and job.times[m]>0 and len(a.queue)<self.buffer_limit]
        if eligible:
            dest=min(eligible,key=lambda m:(self.lag(m)+sum(self.jobs[k].times[m] for k in self.machines[m].queue)+job.times[m],m))
            self.machines[dest].queue.append(j)
        else:
            dest=None;self.held.add(j)
        self.disturbed.add(j)
        if source is not None and source!="buffer":
            self.repair_attempts+=1
            self.repair_moves+=int(source!="hold" or dest is not None)
        self.log("place",job=j,source=source,dest=dest)

    def fill_buffers(self):
        if not self.limited:return
        def ordering(visit):
            parent = self.parent_id(visit)
            return self.jobs[visit].release, visit != parent, parent
        for j in sorted(self.held,key=ordering):
            if any(not a.down and len(a.queue)<self.buffer_limit and self.jobs[j].times[m] for m,a in enumerate(self.machines)):
                self.held.remove(j);self.place(j,"buffer")

    def pack_if_ready(self):
        if not self.batched or self.pack or not self.ready:return
        if len(self.ready)<3 and self.now<self.ready[0][1]+1.5-EPS:return
        self.pack=self.ready[:3];self.ready=self.ready[3:]
        self.packed_at=self.now+.35+.12*len(self.pack)
        self.log("pack_start",orders=[j for j,t in self.pack],end=self.packed_at)
        self.stats["pack_batches"]+=1;self.stats["pack_members"]+=len(self.pack)

    def dispatch(self):
        if not self.limited:
            super().dispatch()
        else:
            self.fill_buffers()
            while sum(a.active is not None for a in self.machines)<self.worker_limit:
                choices=[(self.jobs[a.queue[0]].release,m) for m,a in enumerate(self.machines) if
                         not a.down and a.active is None and a.queue and (not self.material_on or self.material[self.parent_id(a.queue[0])%3]>0)]
                if not choices:break
                _, m = min(choices)
                if self.dispatch_rule is not None:
                    chosen = self.dispatch_rule(self, choices, m)
                    if chosen != m:
                        previous_job = self.machines[m].queue[0]
                        next_job = self.machines[chosen].queue[0]
                        self.dispatch_changes.append(dict(time=self.now, previous_machine=m,
                                                          chosen_machine=chosen, previous_job=previous_job,
                                                          chosen_job=next_job))
                        m = chosen
                a=self.machines[m];j=a.queue.pop(0);typ=self.parent_id(j)%3
                assert j not in self.started
                if self.material_on:
                    self.material[typ]-=1;self.stats["material_consumed"]+=1
                a.active,a.service=j,0.;self.started[j]=(self.now,m)
                self.log("start",job=j,machine=m,material=typ)
                self.fill_buffers()
        self.pack_if_ready()

    def next_event(self):
        vals=[self.next_delivery,self.packed_at]
        if self.next_job<self.n:vals.append(self.scenario.jobs[self.next_job].release)
        if self.batched and self.ready and not self.pack:vals.append(max(self.now,self.ready[0][1]+1.5))
        for m,a in enumerate(self.machines):
            if a.down:vals.append(a.repair_at)
            elif a.active is not None:
                vals.extend((self.now+self.physical_lag(m),self.now+max(0.,self.scenario.life[m][a.cycle]-a.age)))
        return min(vals,default=INF)

    def advance(self,t):
        dt=max(0.,t-self.now)
        if self.limited:
            self.stats["external_buffer_job_seconds"]+=dt*len(self.held)
            assigned=sum(a.active is not None for a in self.machines)
            for m,a in enumerate(self.machines):
                if not a.down and a.active is None and a.queue:
                    can_supply=(not self.material_on or self.material[self.parent_id(a.queue[0])%3]>0)
                    if not can_supply:self.stats["material_wait_machine_seconds"]+=dt
                    if assigned==self.worker_limit:self.stats["labor_wait_machine_seconds"]+=dt
        super().advance(t)

    def visit_done(self,j):
        parent=self.parent_id(j)
        if self.yield_on and j==parent and self.fail_quality[parent]:
            k=self.rework_id(parent)
            assert k not in self.jobs
            ref=self.original.jobs[parent]
            self.jobs[k]=Job(k,self.now,ref.due,ref.weight,tuple(t*.45 for t in ref.times))
            self.log("rework",job=k,parent=parent)
            self.stats["rework_visits"]+=1
            return k
        if self.batched:
            self.ready.append((parent,self.now));self.log("pack_ready",job=parent)
        else:
            assert parent not in self.ship
            self.ship[parent]=self.now;self.log("ship",job=parent)
        return None

    def physical(self):
        sc=self.scenario;reroute=[];released=[];repaired=False
        for m,a in enumerate(self.machines):
            if a.down:continue
            if a.active is not None and self.physical_lag(m)<=EPS:
                j=a.active;self.finished[j]=self.now;a.active,a.service=None,0.
                self.log("finish",job=j,machine=m)
                nxt=self.visit_done(j)
                if nxt is not None:released.append(nxt)
            if a.age>=sc.life[m][a.cycle]-EPS:
                a.down=True;a.repair_at=self.now+sc.repair[m][a.cycle]
                invalid=a.queue[:];a.queue.clear()
                self.log("fail",machine=m,cycle=a.cycle,job=a.active,invalid_queue=invalid,productive_age=a.age)
                reroute.extend((j,m) for j in invalid)
        for m,a in enumerate(self.machines):
            if a.down and a.repair_at<=self.now+EPS:
                a.down,a.repair_at,a.age=False,INF,0.;a.cycle+=1
                self.log("repair",machine=m,resumed=a.active);repaired=True
        for j,m in reroute:self.place(j,m)
        if repaired and self.limited and self.shop_protocol == "v2":
            self.fill_buffers()
        if repaired and not self.limited:
            held=sorted(self.held);self.held.clear()
            for j in held:self.place(j,"hold")
        if self.next_delivery<=self.now+EPS:
            self.material=[min(4,n+1) for n in self.material];self.next_delivery+=4.
            self.log("delivery",stock=self.material.copy());self.stats["material_deliveries"]+=1
        if self.pack and self.packed_at<=self.now+EPS:
            for j,_ in self.pack:
                assert j not in self.ship
                self.ship[j]=self.now;self.log("ship",job=j)
            self.pack=[];self.packed_at=INF
        for k in released:self.place(k)
        while self.next_job<self.n and sc.jobs[self.next_job].release<=self.now+EPS:
            job=sc.jobs[self.next_job];self.next_job+=1;self.jobs[job.id]=job
            self.log("arrival",job=job.id);self.place(job.id)
        self.dispatch();self.check()

    def check(self):
        if not self.limited:
            return super().check()
        owned=list(self.finished)+list(self.held)
        for m,a in enumerate(self.machines):
            assert len(a.queue)<=self.buffer_limit and not (a.queue and a.down)
            if a.active is not None:
                assert self.started[a.active][1]==m and a.active not in self.finished;owned.append(a.active)
            assert all(self.jobs[j].times[m]>0 and j not in self.started for j in a.queue)
            owned.extend(a.queue)
        assert len(owned)==len(set(owned)) and set(owned)==self.jobs.keys()
        assert all(0<=v<=4 for v in self.material) and sum(a.active is not None for a in self.machines)<=self.worker_limit
        self.checks+=1

def shop_return(p, rec, *, protect_recovered=True):
    start = clock()
    recovered = set()
    if protect_recovered and rec["window_events"].get("fail") and rec["proposal"] is not None:
        for event in p.events[rec["event_start"]:]:
            if event["kind"] == "fail":
                recovered.update(event["invalid_queue"])
    limited = getattr(p, "limited", False)
    result = return_plan(p, rec)

    def reject_conflict(candidate):
        before, after = candidate["before"], candidate["after"]
        if before == after:
            return None
        if limited and any(len(q) > p.buffer_limit for q in after):
            reason = "buffer_rejected"
        elif recovered:
            old, new = positions(before), positions(after)
            moved = sorted(j for j in recovered & old.keys() if old[j] != new[j])
            if not moved:
                return None
            candidate["invalid"].extend(dict(constraint="reservation_invalidated", job=j,
                                             handling="reject") for j in moved)
            reason = "stale_rejected"
        else:
            return None
        for machine, queue in zip(p.machines, before):
            machine.queue = queue.copy()
        candidate.update(decision=reason, after=before, live_selection=reason,
                         moved_jobs=0, order_inversions=0)
        return reason

    reason = reject_conflict(result)
    if reason == "buffer_rejected":
        p.stats["buffer_return_rejections"] += 1
    if reason and rec.get("guarded") and rec.get("simple_proposal") is not None:
        simple = dict(rec, proposal=rec["simple_proposal"], movable=sorted(rec["pair"]))
        result = validate(p, simple)
        result["live_selection"] = "buffer_fallback" if reason == "buffer_rejected" else "recovery_fallback"
        reject_conflict(result)
    result["validation_s"] = clock() - start
    return result

def customer_rows(p,horizon):
    rows=[]
    for job in p.original.jobs:
        end=p.ship.get(job.id,horizon);late=max(0.,end-job.due)
        rows.append(dict(job=job.id,weight=job.weight,completed_at=p.ship.get(job.id),observed_tardiness=late,observed_flow=end-job.release))
    return rows

def check_shop(p):
    # Independent reconstruction from chronological shop events, verifying resources, work, quality and shipment.
    active=[None]*3;up=[True]*3;queue=[[] for _ in range(3)];stock=[3]*3
    work=Counter();age=[0.]*3;cycles=[0]*3;repairs=[INF]*3
    done={};made=set();released=set();packed=set();ship={};vtime=0.;batch=set()
    ready=[];packed_at=INF
    rework_visits = {}
    for e in p.events:
        t=e["time"];dt=t-vtime;assert dt>=-EPS;vtime=t
        for m,jj in enumerate(active):
            if up[m] and jj is not None:work[jj]+=dt;age[m]+=dt
        k=e["kind"];j=e.get("job");m=e.get("machine")
        if k=="arrival":
            assert j not in released and abs(t-p.scenario.jobs[j].release)<2e-7;released.add(j)
        elif k=="rework":
            assert e["parent"] in done and p.fail_quality[e["parent"]] and j not in released;released.add(j)
            assert e["parent"] not in rework_visits
            rework_visits[e["parent"]] = j
        elif k=="place":
            if e["dest"] is not None:
                dest=e["dest"];assert up[dest] and j in released and p.jobs[j].times[dest]>0
                queue[dest].append(j)
        elif k=="start":
            assert active[m] is None and up[m] and j not in made and queue[m].pop(0)==j
            made.add(j);active[m]=j
            if p.material_on:
                stock[e["material"]]-=1;assert min(stock)>=0
            if p.limited:assert sum(v is not None for v in active)<=p.worker_limit
        elif k=="finish":
            assert active[m]==j and up[m] and abs(work[j]-p.real_times(j)[m])<2e-7
            active[m]=None;done[j]=t
        elif k=="fail":
            assert up[m] and abs(age[m]-p.scenario.life[m][cycles[m]])<2e-7 and queue[m]==e["invalid_queue"]
            assert e["job"] == active[m] and e["cycle"] == cycles[m]
            up[m]=False;queue[m]=[];repairs[m]=t+p.scenario.repair[m][cycles[m]]
        elif k=="repair":
            assert not up[m] and abs(t-repairs[m])<2e-7
            assert e["resumed"] == active[m]
            up[m]=True;age[m]=0.;cycles[m]+=1
        elif k=="delivery":
            stock=[min(4,n+1) for n in stock];assert stock==e["stock"]
        elif k=="pack_ready":
            assert p.batched and (rework_visits.get(j) if p.fail_quality[j] else j) in done and j not in packed
            packed.add(j);ready.append((j,t))
        elif k=="pack_start":
            assert p.batched and not batch and ready
            assert len(ready)>=3 or t>=ready[0][1]+1.5-EPS
            assert e["orders"]==[jj for jj,_ in ready[:3]]
            packed_at=t+.35+.12*len(e["orders"])
            assert abs(e["end"]-packed_at)<=EPS
            ready=ready[3:]
            batch=set(e["orders"])
        elif k=="ship":
            if p.batched:
                assert j in batch and packed_at<=t+EPS;batch.remove(j)
            else:assert (rework_visits.get(j) if p.fail_quality[j] else j) in done
            assert j not in ship;ship[j]=t
        elif k=="decision":
            c=p.calls[e["call"]];assert queue==c["before"]
            orig=positions(queue);after=positions(c["after"]);assert orig.keys()==after.keys()
            for jj,(mm,ss) in after.items():
                assert up[mm] and p.jobs[jj].times[mm]>0 and jj not in made
                if jj not in c["movable"]:assert orig[jj]==(mm,ss)
            queue=[x[:] for x in c["after"]]
        else:raise AssertionError(k)
        if p.limited:assert max(map(len,queue))<=p.buffer_limit
    assert ship==p.ship and len(ship)==p.n and set(done)==set(p.jobs)==released and all(not q for q in queue)
    assert not ready and not batch
    assert len(released)==p.n+(sum(p.fail_quality.values()) if p.yield_on else 0)
    return len(p.events)

def compact_calls(calls, shop_protocol=None):
    rows = []
    for call in calls:
        if call["decision"] == "busy_skip":
            row = {k: call[k] for k in ("id", "called_at", "active_id", "status")}
        else:
            row = dict(recorded(call), internal_cap=call["internal_cap"],
                       offered=call.get("offered"), selection=call.get("live_selection"))
        if shop_protocol is not None:
            row["shop_protocol"] = shop_protocol
        rows.append(dict(row, result=call["decision"]))
    return rows


def episode(sc,arm,level,frequencies,replay=None,dispatch_rule=None,*,shop_protocol=None):
    legacy_replay = False
    if replay is not None:
        versions = {row.get("shop_protocol") for row in replay}
        if len(versions) != 1:
            raise ValueError("Replay must include a complete schedule from one shop protocol")
        saved_version = versions.pop()
        legacy_replay = saved_version is None
        saved_version = "v1" if legacy_replay else saved_version
        if shop_protocol is not None and shop_protocol != saved_version:
            raise ValueError("Replay shop protocol differs from the requested protocol")
        shop_protocol = saved_version
    elif shop_protocol is None:
        shop_protocol = "v1"
    if shop_protocol not in ("v1", "v2"):
        raise ValueError(f"Unknown shop protocol: {shop_protocol}")
    p = Plant(sc) if level == "base" else Shop(sc,level,shop_protocol=shop_protocol)
    if level != "base":
        p.dispatch_rule = dispatch_rule
    def issue(q,scope,i):
        if replay is not None:
            if i >= len(replay) or replay[i].get("result") == "busy_skip":
                raise ValueError(f"Replay does not contain an issued call at slot {i}")
            data=replay[i];snapshot_ok(q,data)
            row=dict(recorded(data),internal_cap=data["internal_cap"])
            if data.get("offered"):row["offered"]=data["offered"]
            return row
        start,cpu=clock(),cpu_clock()
        raw=previous_issue(q,"fixed_pair",i)
        rec=decision(q,raw,arm,sc.seed,i,frequencies)
        return dict(rec,internal_cap=.065,compute_cpu_s=cpu_clock()-cpu,compute_wall_s=clock()-start)
    def validator(plant, record):
        return shop_return(plant, record, protect_recovered=not legacy_replay)
    old_cap = CFG["solver_limit_s"]
    try:
        CFG["solver_limit_s"] = .065
        calls=steps(p,HORIZON,"affected",1.,issue=issue,validator=validator)
    finally:
        CFG["solver_limit_s"] = old_cap
    rows = compact_calls(calls, None if legacy_replay else shop_protocol)
    if replay is not None:
        if len(rows) != len(replay):
            raise ValueError("Replay schedule length differs")
        for i, (row, saved) in enumerate(zip(rows, replay)):
            keys = ("result", "selection")
            if row["result"] == "busy_skip":
                keys += ("id", "called_at", "active_id", "status")
            if any(row.get(key) != saved.get(key) for key in keys):
                raise ValueError(f"Replay decision differs at slot {i}")
    p.calls=calls
    s,jobs=metrics(p,calls)
    if level == "base":
        audit(dict(events=p.events, summary=s, jobs=jobs, calls=calls, timing="measured"), sc, HORIZON)
        calendar_hash, count = digest(p.events), len(p.events)
        finish(p, s)
        return dict(summary=s, calendar_sha256=calendar_hash, events=count, calls=rows,
                    clear_sha256=digest(sorted(p.finished.items())))
    orders=customer_rows(p,HORIZON);s.update(priority_metrics(orders))
    s["operation_loss"]=sum(s[f"loss_w{w}"] for w in (1,2,4))
    s["completed"]=len(p.ship);s["arrivals"]=p.n;s["wip"]=p.n-len(p.ship)
    # Discard visit-specific, upstream-endpoint fields whose definitions differ from customer-level outcomes.
    keep="arrivals completed wip loss_w1 loss_w2 loss_w4 jobs_w1 jobs_w2 jobs_w4 lower_loss operation_loss relief_applied relief_proposals discretionary_reroutes solver_s compute_cpu_s end_to_end_s validation_s".split()
    s={k:s[k] for k in keep}
    cutoff=p.stats.copy();close_events=len(p.events)
    while len(p.ship)<p.n:
        t=p.next_event();assert math.isfinite(t) and t<1000
        p.advance(t);p.physical()
    clear=customer_rows(p,p.now)
    terms=priority_metrics(clear)
    s["clear_loss"]=sum(terms[f"loss_w{w}"] for w in (1,2,4));s["clear_high"]=terms["loss_w4"]
    s["clear_tard_w1"]=terms["tard_s_w1"];s["last_completion"]=max(p.ship.values())
    assert len(p.finished)==len(p.jobs) and not p.ready and not p.pack
    n_events=check_shop(p)
    return dict(summary=s,dispatch_changes=p.dispatch_changes,shop_at42=dict(cutoff),shop_at_clear=dict(p.stats),events=n_events,events_at42=close_events,
                calendar_sha256=digest(p.events),clear_sha256=digest(sorted(p.ship.items())),calls=rows,
                customer_completions=[p.ship[j] for j in range(p.n)])

def run():
    freq=json.loads((ROOT/"design/frequency.json").read_text())["act"];nom=json.loads((ROOT/"design/nomination.json").read_text())["nominated"]
    freeze={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ("shop.py","base.py","design/nomination.json","design/protocol.json","design/shop_protocol.json")}
    lock=ROOT/"design/shop_lock.json"
    if lock.exists():assert json.loads(lock.read_text())==freeze
    else:save_json(lock,freeze)
    cases=[(l,770001+i*1000+j) for i,l in enumerate(LOADS) for j in range(24)]
    random.Random(43209).shuffle(cases)
    for i,(l,seed) in enumerate(cases,1):
        sc=make(l,seed)
        for level in LEVELS:
            path=ROOT/f"results/shop/{l}_{seed}_{level}.json.gz"
            if path.exists():continue
            order=sorted(("static",nom),key=lambda a:fixed_hash("shoporder",a,seed,level))
            arms={a:episode(sc,a,level,freq) for a in order}
            write_gz(path,dict(load=l,seed=seed,level=level,scene=digest(sc.export()),arms=arms,order=order))
        if i%4==0 or i==1:print("shop",i,"/72",flush=True)
if __name__=="__main__":run()

