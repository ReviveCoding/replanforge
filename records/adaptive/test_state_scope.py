import copy
import unittest

from experiment import steps
from plant import Job, Plant, View, generate
from test_reference import at, tiny
from window_experiment import features, fork_fingerprint, predict, window_label


class StateScopeTests(unittest.TestCase):
    def test_observed_slack_includes_queue_and_service_progress(self):
        jobs = {0: Job(0,0.,8.,1,(2.,3.,0.)), 1: Job(1,0.,5.,2,(1.,3.,0.))}
        view = View(3., jobs, [[0,1],[],[]], [True,False,True], [1.,0.,0.], {0})
        self.assertEqual(features(view), [2,2,1.,-2.])
        self.assertEqual(features(View(9.,{},[[],[],[]],[False,False,False],[0.]*3,set())),[0,0,0.,0.])

    def test_selection_does_not_observe_future_tape(self):
        a = generate("heavy",17831)
        b = copy.deepcopy(a)
        b.jobs = [j for j in b.jobs if j.release <= 1.5]
        b.repair = [[89.]*len(r) for r in b.repair]
        b.life = [[v+100. for v in r] for r in b.life]
        pa,pb = Plant(a),Plant(b)
        at(pa,1.5)
        at(pb,1.5)
        self.assertEqual(features(pa.view()),features(pb.view()))

    def test_pending_return_is_not_an_application(self):
        plant = Plant(tiny([Job(0,0.,1.,2,(6.,0.,0.)),Job(1,1.,3.,1,(2.,0.,0.))]))
        at(plant,1.5)
        before = fork_fingerprint(plant)
        branch = copy.deepcopy(plant)
        def slow(p, scope, idx):
            return dict(snapshot=p.view().queues, proposal=None, movable=[], compute_wall_s=9.,
                        compute_cpu_s=0.02, status="limit", incumbent_available=False)
        calls = steps(branch,3., "affected", 1., issue=slow, start_call=0)
        row = window_label(branch,calls[0],1.5,3.)
        self.assertEqual(row["decision"],"pending_at_horizon")
        self.assertIsNone(row["checked_at"])
        self.assertIsNone(row["changed_at"])
        self.assertAlmostEqual(row["pre_return_cost"],3.+.05*3.)
        self.assertEqual(row["post_return_cost"],0.)
        self.assertEqual(row["terminal_penalty"],18.)
        self.assertAlmostEqual(row["window_loss"],21.15)
        self.assertEqual(before,fork_fingerprint(plant))

    def test_cut_boundary_uses_left_child(self):
        node = dict(feature=1,threshold=2,left={"action":"minimal"},right={"action":"full"})
        self.assertEqual(predict(node,[4,2,.8,-1.]),"minimal")
        self.assertEqual(predict(node,[4,3,.8,-1.]),"full")


if __name__ == "__main__":
    unittest.main(verbosity=2)
