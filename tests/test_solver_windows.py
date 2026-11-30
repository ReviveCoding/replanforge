"""Small deterministic DES regressions using a restored forward engine and a fake solver."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / "records/forward/base.py").is_file():
    sys.path.append(str(ROOT / "records/forward"))
HAS_ENGINE = importlib.util.find_spec("base") is not None


@unittest.skipUnless(HAS_ENGINE, "requires restored G7 forward engine on PYTHONPATH")
class SolverWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import shop_dispatch
        cls.engine = shop_dispatch

    def job(self, i, duration=1., release=0., due=10., weight=1):
        return self.engine.Job(i, release, due, weight, (duration, 0., 0.))

    def scene(self, jobs, wear=100., repair=1.5, seed=42):
        return self.engine.Scenario("fixture", seed, jobs, [[wear, 100.], [100.], [100.]],
                                    [[repair, 2.], [2.], [2.]])

    def measure(self, scene, delays, level="resources", swap=False, **options):
        wall = 0.
        issued = []
        def issue(plant, arm, i):
            nonlocal wall
            v = plant.view()
            movable, plan = [], None
            if swap and i == 1:
                movable = list(v.queues[0])
                plan = [movable[::-1], [], []]
            issued.append(i)
            wall += delays.get(i, .01)
            return dict(snapshot=v.queues, snapshot_up=v.up, snapshot_lag=v.release_lag,
                        disturbed=sorted(v.disturbed), movable=movable, proposal=plan,
                        status="limit", solver_s=0., incumbent_available=plan is not None,
                        compute_cpu_s=0., compute_wall_s=0., model_s=0., decode_s=0.)
        with patch("optimizer.milp", side_effect=AssertionError("unexpected MILP")), \
             patch.object(self.engine, "clock", side_effect=lambda: wall), \
             patch.object(self.engine, "previous_issue", side_effect=issue):
            result = self.engine.episode(scene, "static", level, {}, **options)
        return result, issued

    def replay(self, scene, level, calls, **options):
        with patch.object(self.engine, "previous_issue", side_effect=AssertionError("unexpected solve")), \
             patch("optimizer.milp", side_effect=AssertionError("unexpected MILP")):
            return self.engine.episode(scene, "static", level, {}, replay=calls, **options)

    def test_recreated_reservations_stay_fixed(self):
        jobs = [self.job(0, 12.), self.job(1, release=4., due=15.),
                self.job(2, release=4., due=1., weight=4)]
        for wear, expected in [(5., "stale_rejected"), (100., "applied")]:
            scene = self.scene(jobs, wear)
            result, _ = self.measure(scene, {1: 2.1}, swap=True)
            self.assertEqual(result["calls"][1]["result"], expected)
            replay = self.replay(scene, "resources", result["calls"])
            self.assertEqual(replay["calendar_sha256"], result["calendar_sha256"])

    def test_busy_and_pending_slots_round_trip(self):
        scene = self.scene([self.job(0, 9.)], wear=3., repair=2.)
        result, issued = self.measure(scene, {0: 4.2, 13: 4.2})
        rows = json.loads(json.dumps(result["calls"]))
        self.assertEqual(len(rows), 14)
        self.assertEqual(issued, [0, *range(2, 14)])
        self.assertEqual((rows[1]["id"], rows[1]["called_at"], rows[1]["active_id"],
                          rows[1]["result"]), (1, 4.5, 0, "busy_skip"))
        self.assertEqual(rows[-1]["result"], "pending_at_horizon")
        replay = self.replay(scene, "resources", rows)
        self.assertEqual(replay["calls"], rows)
        self.assertEqual(replay["calendar_sha256"], result["calendar_sha256"])
        rows[1]["active_id"] = 9
        with self.assertRaises(ValueError):
            self.replay(scene, "resources", rows)

    def test_guarded_compound_and_simple_recheck_recovered_slot(self):
        # Job 2 was invalidated and returned to its source. The compound
        # plan would shift it by inserting job 0 before it.
        e = self.engine
        jobs = [e.Job(0, 0., 100., 1, (4., .2, 0.)), self.job(1, due=0., weight=4),
                e.Job(2, 0., 100., 1, (1., 1., 0.))]
        for recovered, expected in [([2], "applied"), ([0, 2], "stale_rejected")]:
            p = e.Shop(self.scene(jobs), "resources")
            p.jobs = {j.id: j for j in jobs}
            p.machines[0].queue, p.machines[1].queue = [0, 1], [2]
            p.events = [dict(kind="fail", invalid_queue=recovered)]
            rec = dict(snapshot=[[0, 1], [2], []], proposal=[[1], [0, 2], []],
                       movable=[0, 1, 2], simple_proposal=[[1, 0], [2], []],
                       guarded=True, pair=[0, 1], pair_machine=0, route_kind="insert",
                       route_dest=1, route_other=None, window_events={"fail": 1}, event_start=0)
            result = e.shop_return(p, rec)
            self.assertEqual(result["decision"], expected)
            self.assertEqual(p.machines[1].queue, [2])
            self.assertEqual(p.machines[0].queue, [1, 0] if expected == "applied" else [0, 1])
            self.assertEqual(result["live_selection"],
                             "recovery_fallback" if expected == "applied" else "stale_rejected")

    def test_untagged_record_replays_original_return_semantics(self):
        scene = self.scene([self.job(0, 12.), self.job(1, release=4., due=15.),
                            self.job(2, release=4., due=1., weight=4)], wear=5.)
        original = self.engine.shop_return
        def legacy_return(p, record, **kwargs):
            return original(p, record, protect_recovered=False)
        with patch.object(self.engine, "shop_return", side_effect=legacy_return):
            archived, _ = self.measure(scene, {1: 2.1}, swap=True)
        rows = archived["calls"]
        for row in rows:
            del row["shop_protocol"]
        self.assertEqual(rows[1]["result"], "applied")
        replay = self.replay(scene, "resources", rows)
        self.assertEqual(replay["calls"], rows)
        self.assertEqual(replay["calendar_sha256"], archived["calendar_sha256"])

    def test_forged_interrupted_visit(self):
        p = self.engine.Shop(self.scene([self.job(0, 4.)], wear=1.), "resources")
        while not p.ship:
            p.advance(p.next_event())
            p.physical()
        self.engine.check_shop(p)
        for kind, key in [("fail", "job"), ("repair", "resumed")]:
            event = next(e for e in p.events if e["kind"] == kind)
            with patch.dict(event, {key: 999}), self.assertRaises(AssertionError):
                self.engine.check_shop(p)

    def test_completion_at_failure_precedes_return(self):
        scene = self.scene([self.job(0, 5.)], repair=1.5)
        p = self.engine.Shop(scene, "resources")
        p.fail_quality[0] = False
        p.advance(p.next_event())
        p.physical()
        duration = p.real_times(0)[0]
        scene.life[0][0] = duration
        def issue(plant, scope, i):
            return dict(snapshot=plant.view().queues, proposal=None, movable=[],
                        compute_wall_s=duration-1.5 if i == 0 else .01)
        p.calls = self.engine.steps(p, duration+1.98, "affected", 1., issue=issue,
                                    validator=self.engine.shop_return)
        tied = [e for e in p.events if abs(e["time"]-duration) < self.engine.EPS]
        kinds = [e["kind"] for e in tied]
        self.assertLess(kinds.index("finish"), kinds.index("fail"))
        self.assertLess(kinds.index("fail"), kinds.index("decision"))
        self.assertIsNone(next(e["job"] for e in tied if e["kind"] == "fail"))
        self.assertIsNone(next(e["resumed"] for e in p.events if e["kind"] == "repair"))
        self.engine.check_shop(p)

    def test_delay_is_not_added_to_customer_loss(self):
        scene = self.scene([self.job(0, duration=9., due=1., weight=4)], wear=3., repair=2.)
        fast, _ = self.measure(scene, {})
        slow, _ = self.measure(scene, {0: 4.2, 13: 4.2})
        self.assertEqual(fast["customer_completions"], slow["customer_completions"])
        end, = slow["customer_completions"]
        self.assertAlmostEqual(slow["summary"]["operation_loss"], 4*(end-1.) + .05*end)
        self.assertEqual(fast["summary"]["clear_loss"], slow["summary"]["clear_loss"])
        self.assertGreater(slow["summary"]["end_to_end_s"], fast["summary"]["end_to_end_s"])

    def test_repair_and_arrival_fifo_is_versioned(self):
        scene = self.scene([self.job(i, 14., release=0. if i < 5 else 8.)
                            for i in range(6)], wear=5., repair=3.)
        for version, queue in [("v1", [5, 1, 2]), ("v2", [1, 2, 3])]:
            p = self.engine.Shop(scene, "resources", shop_protocol=version)
            while p.now < 8.:
                p.advance(p.next_event())
                p.physical()
            self.assertEqual(p.machines[0].queue, queue)
            p.check()

    def test_rework_prefix_survives_future_arrival(self):
        prefix = [self.job(0), self.job(1, 5.)]
        observed = []
        for jobs in [prefix, prefix + [self.job(2, release=20.)]]:
            scene = self.scene(jobs, seed=4)
            p = self.engine.Shop(scene, "resources", shop_protocol="v2")
            while not p.stats["rework_visits"]:
                p.advance(p.next_event())
                p.physical()
            k = next(e["job"] for e in p.events if e["kind"] == "rework")
            observed.append((p.view(), p.real_times(k)))
            result, _ = self.measure(scene, {}, shop_protocol="v2")
            self.assertEqual(result["calendar_sha256"],
                             self.replay(scene, "resources", result["calls"])["calendar_sha256"])
            with self.assertRaises(ValueError):
                self.replay(scene, "resources", result["calls"], shop_protocol="v1")
        self.assertEqual(observed[0], observed[1])

    def test_base_replay_uses_saved_calls(self):
        scene = self.scene([self.job(0, 2.)])
        result, _ = self.measure(scene, {0: 4.2}, level="base")
        replay = self.replay(scene, "base", result["calls"])
        self.assertEqual(replay["calendar_sha256"], result["calendar_sha256"])
        self.assertEqual(replay["clear_sha256"], result["clear_sha256"])
        self.assertEqual(replay["calls"], result["calls"])
