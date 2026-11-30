"""Small addressed counterexamples. All work is local to this process."""
import itertools
import unittest
from unittest.mock import patch

from experiment import steps, outcome
from plant import CFG, Job, Plant, Scenario, View, generate, scope_jobs, score
from optimizer import optimize, validate


def tiny(jobs, life=100., repair=2.):
    return Scenario("fixture", 0, jobs, [[life,100.,100.],[100.],[100.]], [[repair,2.],[2.],[2.]])


def at(p, t):
    while p.next_event() <= t:
        p.advance(p.next_event())
        p.physical()
    p.advance(t)
    p.physical()


def job(j, times=(1.,0.,0.), release=0., due=5., weight=1):
    return Job(j, release, due, weight, times)


class Rules(unittest.TestCase):
    def test_idle_has_no_wear_and_interrupted_service_resumes(self):
        machines = []
        for start in (0., 2.):
            p = Plant(tiny([job(0,(3.,0.,0.),start),job(1,(2.,2.,0.),start+1.)],1.5,2.))
            at(p,10.)
            fail = next(e for e in p.events if e["kind"]=="fail")
            self.assertAlmostEqual(fail["time"], start+1.5)
            self.assertAlmostEqual(p.finished[0],start+5.)
            self.assertAlmostEqual(p.work[0],3.)
            machines.append(fail["productive_age"])
        self.assertEqual(machines,[1.5,1.5])

    def test_shared_repair_reroutes_and_holds(self):
        p = Plant(tiny([job(0,(4.,0.,0.)),job(1,(4.,0.,0.)),job(2,(1.,20.,0.))],1.,2.))
        at(p,1.1)
        self.assertEqual(p.held,{1})
        self.assertEqual(p.machines[0].active,0)
        self.assertEqual(p.machines[1].active,2)
        e = next(e for e in p.events if e["kind"]=="fail")
        self.assertEqual(e["invalid_queue"],[1,2])
        at(p,3.)
        self.assertEqual(p.machines[0].queue,[1])
        self.assertFalse(p.held)

    def test_local_milp_matches_bruteforce(self):
        jobs = {j.id:j for j in [job(0,(2.,3.,0.),due=2.), job(1,(1.,2.,0.),due=1.,weight=4),
                                  job(2,(4.,1.,0.),due=2.)]}
        view = View(0.,jobs,[[0,1],[2],[]],[True,True,False],[.2,0.,0.],{2})
        for movable in [set(), {1,2}, set(jobs)]:
            proposals = []
            for seq in itertools.permutations(jobs):
                for cut in range(4):
                    plan = [list(seq[:cut]),list(seq[cut:]),[]]
                    pins = {j:(m,k) for m,q in enumerate(plan) for k,j in enumerate(q)}
                    if all(j in movable or pins[j]==(m,k) for m,q in enumerate(view.queues) for k,j in enumerate(q)):
                        proposals.append(score(view,plan))
            plan, result = optimize(view,movable)
            self.assertEqual(result["status"],"optimal")
            self.assertAlmostEqual(score(view,plan),min(proposals),places=6)

    def test_nested_scopes_and_visible_fields(self):
        jobs = {j:job(j) for j in range(5)}
        view = View(0.,jobs,[[0,1,2,3,4],[],[]],[True]*3,[0.]*3,{1})
        self.assertEqual(scope_jobs(view,"minimal"),set())
        self.assertEqual(scope_jobs(view,"affected"),{0,1,2})
        self.assertEqual(scope_jobs(view,"full"),set(jobs))
        self.assertEqual(set(vars(view)),{"time","jobs","queues","up","release_lag","disturbed"})

    def test_live_projection_preserves_arrivals_and_started_jobs(self):
        p = Plant(tiny([]))
        p.jobs = {j:job(j,(2.,0.,0.),due=20. if j!=2 else 0.,weight=4 if j==2 else 1) for j in range(4)}
        p.machines[0].active = 0
        p.started = {0:(0.,0)}
        p.machines[0].queue = [1,2,3]
        rec = dict(snapshot=[[0,1,2],[],[]],proposal=[[2,1,0],[],[]],movable=[0,1,2])
        v = validate(p,rec)
        self.assertEqual(v["decision"],"applied")
        self.assertEqual(v["after"],[[2,1,3],[],[]])
        self.assertEqual(v["locked_removed"],[0])
        self.assertEqual(v["invalid"][0]["constraint"],"already_started")

    def test_stale_machine_rejections_and_frozen_slots(self):
        p = Plant(tiny([]))
        p.jobs = {j:job(j,(1.,1.,0.)) for j in range(3)}
        rec = dict(snapshot=[[0,1],[],[]],proposal=[[0],[1],[]],movable=[1])
        p.machines[0].queue = [0,1,2]
        v = validate(p,rec)
        self.assertEqual(v["decision"],"stale_rejected")
        self.assertEqual(v["invalid"][0]["constraint"],"frozen_live_slot")
        p.machines[1].down=True
        self.assertEqual(validate(p,rec)["invalid"][0]["constraint"],"destination_down")
        p.machines[1].down=False
        p.machines[0].queue=[0,2]
        p.machines[1].queue=[1]
        self.assertEqual(validate(p,rec)["invalid"][0]["constraint"],"source_repaired")

    def test_single_flight_events_and_horizon_expiry(self):
        p=Plant(tiny([job(0,(4.,0.,0.)),job(1,(1.,2.,0.),release=2.)],3.,2.))
        def slow(plant,scope):
            view=plant.view()
            return dict(snapshot=view.queues,proposal=None,movable=[],compute_wall_s=4.2,status="limit")
        with patch("experiment.make_call",side_effect=slow):
            calls=steps(p,9.,"minimal",1.)
        self.assertEqual([c["decision"] for c in calls],["no_candidate","busy_skip","pending_at_horizon"])
        self.assertEqual(calls[0]["window_events"]["arrival"],1)
        self.assertEqual(calls[0]["window_events"]["fail"],1)
        self.assertEqual(calls[0]["window_events"]["repair"],1)
        self.assertAlmostEqual(calls[0]["apply_at"],5.7)

    def test_hand_calculated_wip_loss(self):
        p = Plant(tiny([job(0,(3.,0.,0.),due=2.,weight=2),job(1,(4.,0.,0.),release=1.,due=2.,weight=4)]))
        at(p,4.)
        row, jobs = outcome(p,[],4.)
        self.assertEqual((row["completed"],row["wip"],row["tardiness_s"]),(1,1,3.))
        self.assertAlmostEqual(row["operation_loss"],2*1+4*2+.05*(3+3)+6*4)
        self.assertEqual(jobs[1]["status"],"running")

    def test_repeated_hold_is_an_attempt_only(self):
        p=Plant(tiny([]))
        p.jobs={0:job(0)}
        p.machines[0].down=True
        p.place(0,source="hold")
        self.assertEqual((p.repair_attempts,p.repair_moves),(1,0))
        p.machines[0].down=False
        p.held.clear()
        p.place(0,source="hold")
        self.assertEqual((p.repair_attempts,p.repair_moves),(2,1))

    def test_future_tape_invisible_before_call(self):
        a=generate("heavy",9701)
        b=generate("heavy",9701)
        b.jobs=[j for j in b.jobs if j.release<=1.5]
        b.life=[[v[0]+100.]+v[1:] for v in b.life]
        b.repair=[[72.]*len(x) for x in b.repair]
        pa,pb=Plant(a),Plant(b)
        at(pa,1.5)
        at(pb,1.5)
        self.assertEqual(pa.view(),pb.view())


if __name__=="__main__":
    unittest.main(verbosity=2)
