"""Fixed inputs only. No research generator, full episode, warmup or live solver."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from integrated.protocol import ROOT, plan, settings, seed_registry, check_disjoint, LOADS
from integrated.legacy import trial
from integrated import analysis, models, shipment, futures, field, storage
from integrated.runner import assembled

T = trial()


class PlanTest(unittest.TestCase):
    def test_fingerprint_and_split(self):
        self.assertEqual(
            hashlib.sha256(T.DESIGN_FILE.read_bytes()).hexdigest(),
            "883af0206406fea5621ea6938d6773964955878f50375606b86a7efded03f604",
        )
        cases = plan("D1")["cases"]
        self.assertEqual(
            hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
            "ac81318ee6b94fda665aed8d3e161e57492b9b427be7a4bf73c0b5c696d70503",
        )
        registry = seed_registry(24)
        self.assertNotEqual(registry[960001], registry[980001])
        with self.assertRaises(ValueError):
            check_disjoint({"a": [1], "b": [1]})
        from collections import Counter

        for stage in ("D2", "D3"):
            p = plan(stage)
            for load in LOADS:
                group = [c["order"] for c in p["cases"] if c["load"] == load]
                for column in zip(*group):
                    self.assertEqual(len(set(Counter(column).values())), 1)
                if stage == "D2":
                    self.assertEqual(set(Counter(map(tuple, group)).values()), {2})
        self.assertIn("external_budget_s", plan("D4")["requires"])
        self.assertIn("confirmation_n", plan("D2", "confirmation")["requires"])

    def test_all_plans_side_effect_free(self):
        from integrated.__main__ import main, parser

        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, G7_RESULTS_ROOT=root, G7_MIRROR_ROOT=root))
            for name in ("load_runtime", "run", "episode", "fit_pair", "write_once"):
                stack.enter_context(patch.object(T, name, side_effect=AssertionError(name)))
            stack.enter_context(
                patch("integrated.__main__.run_study", side_effect=AssertionError("research"))
            )
            for stage in [f"D{i}" for i in range(8)]:
                result = main(parser().parse_args(["plan", stage]))
                self.assertEqual(result["stage"], stage)
            self.assertEqual(list(Path(root).iterdir()), [])


class StoreTest(unittest.TestCase):
    def test_foreign_mirror_lock_does_not_poison_local_or_restore_incomplete_case(self):
        from integrated.protocol import wire
        from integrated.runner import solver_slot

        self.enterContext(patch("evidence_io.require_independent_volumes"))
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / side for side in ("left", "right")]
            roots[1].mkdir()
            (roots[1] / "protocol.json").write_bytes(wire({"fixture": "foreign"}))
            with (
                self.assertRaisesRegex(ValueError, "Incompatible"),
                storage.session(roots, {"fixture": "new"}),
            ):
                self.fail("acquired conflicting lock")
            self.assertFalse((roots[0] / "protocol.json").exists())
            case = dict(load="fixture", seed=-1, order=["a", "b"])
            with storage.session(roots, {"fixture": "foreign"}) as lock:
                (roots[1] / "cases").mkdir()
                (roots[1] / "cases/fixture_-1.json").write_bytes(
                    wire(dict(case, lock=lock, arms={"a": {"status": "complete"}}))
                )
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    storage.checkpoint(roots, case, lock, lambda *_: self.fail())
            self.assertFalse((roots[0] / "cases/fixture_-1.json").exists())
            with solver_slot():
                with self.assertRaises(BlockingIOError), solver_slot():
                    self.fail("overlapping solvers")
            with solver_slot():
                pass

    def test_process_loss_after_first_publication(self):
        script = """
import os, sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from integrated.legacy import trial
from integrated.storage import checkpoint, session
trial()
roots = list(map(Path, sys.argv[1:3]))
volume_check = nullcontext() if sys.argv[3] == 'mounted' else patch('evidence_io.require_independent_volumes')
with volume_check, session(roots, {'fixture': True}) as lock:
    checkpoint(roots, {'load':'fixture','seed':-2,'order':['arm']}, lock,
               lambda c,a: {'status':'complete'}, lambda: os._exit(73))
"""
        mounted = os.environ.get("G7_TEST_MOUNTED_RECOVERY") == "1"
        parents = [T.RESULTS.parent, T.MIRROR.parent] if mounted else [None, None]
        with ExitStack() as stack:
            if not mounted:
                stack.enter_context(patch("evidence_io.require_independent_volumes"))
            roots = [Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".g7-recovery-", dir=p)))
                     for p in parents]
            proc = subprocess.run([sys.executable, "-B", "-c", script, *roots,
                                   "mounted" if mounted else "fixture"], cwd=ROOT)
            self.assertEqual(proc.returncode, 73)
            self.assertTrue((roots[0] / "cases/fixture_-2.json").is_file())
            self.assertFalse((roots[1] / "cases/fixture_-2.json").exists())
            with storage.session(roots, {"fixture": True}) as lock:
                storage.checkpoint(
                    roots,
                    dict(load="fixture", seed=-2, order=["arm"]),
                    lock,
                    lambda *_: self.fail("Published case measured again"),
                )
            counts = storage.inventory(roots)
            self.assertEqual((counts["attempts"], counts["unresolved"], counts["completed_cases"]), (1, 1, 1))

            def receipts(root):
                return {
                    f.relative_to(root): hashlib.sha256(f.read_bytes()).digest()
                    for f in root.rglob("*")
                    if f.is_file()
                }

            self.assertEqual(receipts(roots[0]), receipts(roots[1]))

    def test_single_side_interrupt_recovery_and_collision(self):
        self.enterContext(patch("evidence_io.require_independent_volumes"))
        case = dict(load="fixture", seed=-91, order=["a", "b"])
        with tempfile.TemporaryDirectory() as d:
            roots = [Path(d) / x for x in ("left", "right")]

            def measure(c, arm):
                return dict(status="complete", fixture=arm)

            def stop():
                raise InterruptedError("fixture")

            with storage.session(roots, {"fixture": True}) as lock:
                with self.assertRaises(InterruptedError):
                    storage.checkpoint(roots, case, lock, measure, stop)
            self.assertFalse((roots[1] / "cases/fixture_-91.json").exists())
            with storage.session(roots, {"fixture": True}) as lock:
                storage.checkpoint(roots, case, lock, lambda *_: self.fail("remeasurement"))
            self.assertEqual(storage.inventory(roots)["interrupted"], 1)

            def hashes(root):
                return {
                    p.relative_to(root): hashlib.sha256(p.read_bytes()).digest()
                    for p in root.rglob("*")
                    if p.is_file()
                }

            self.assertEqual(hashes(roots[0]), hashes(roots[1]))
            f = roots[1] / "cases/fixture_-91.json"
            f.write_text("collision")
            with self.assertRaisesRegex(ValueError, "Divergent"):
                storage.checkpoint(roots, case, lock, measure)
            self.assertEqual(f.read_text(), "collision")

    def test_partial_attempt_and_retry(self):
        self.enterContext(patch("evidence_io.require_independent_volumes"))
        case = dict(load="fixture", seed=-1, order=["a", "b"])
        with tempfile.TemporaryDirectory() as d:
            roots = [Path(d) / x for x in ("l", "m")]
            with storage.session(roots, {"id": "fixture"}) as h:
                with self.assertRaises(RuntimeError):
                    storage.checkpoint(
                        roots, case, h, lambda c, a: dict(status="timeout" if a == "b" else "complete")
                    )
                self.assertEqual(storage.inventory(roots)["attempted_arm_statuses"]["timeout"], 1)
                storage.checkpoint(roots, case, h, lambda *_: dict(status="complete"))
            self.assertEqual(storage.inventory(roots)["retries"], 1)


class ArithmeticTest(unittest.TestCase):
    def test_cohort_order_independence_load_mix_and_missing_bounds(self):
        p = plan(
            "D3",
            overrides={
                "bootstrap_draws": 5,
                "incomplete_loss_bounds": [0.0, 30.0],
                "load_weights": dict(zip(LOADS, [0.5, 0.5, 0.0])),
            },
        )
        p["cases"] = [
            dict(load=h, seed=i * 3 + n, order=p["arms"]) for i, h in enumerate(LOADS) for n in range(2)
        ]
        metrics = analysis.original_metrics([NS(id=0, release=0.0, due=1, weight=1)], {0: 1.0})
        rows = [
            dict(
                c,
                arms={
                    arm: dict(status="complete", metrics=dict(metrics, clear_loss=(c["seed"] + 1) * i))
                    for i, arm in enumerate(p["arms"])
                },
            )
            for c in p["cases"]
        ]
        complete = analysis.summarize(p, rows)
        self.assertEqual(complete, analysis.summarize(p, list(reversed(rows))))
        self.assertEqual(complete["contrasts"]["dispatch_at_move"]["clear_loss"], 9.0)
        self.assertEqual(complete["demand_weighted_clear_loss"]["dispatch_at_move"], 6.0)
        del rows[0]["arms"]["due_time_move"]
        partial = analysis.summarize(p, rows)
        self.assertIsNone(partial["contrasts"])
        low, high = partial["clear_loss_sensitivity"]["contrast_bounds"]["dispatch_at_move"]
        self.assertAlmostEqual(high - low, 5.0)
        with self.assertRaises(ValueError):
            analysis.summarize(p, rows[:-1] + rows[:1])

    def test_screen_rejects_duplicate_and_holds_partial_candidate(self):
        from integrated.runner import screen

        cfg = settings({"qualification_matrix": [[1, 1, 0], [0, 1, 1]]})
        p = assembled("D6", "development", cfg, "edge-screen")
        p["cases"] = p["cases"][:2]
        rows = [
            dict(c, arms={a: dict(status="complete", metrics=dict(clear_loss=1)) for a in p["arms"]})
            for c in p["cases"]
        ]
        with self.assertRaisesRegex(ValueError, "duplicated"):
            screen(p, [rows[0], rows[0]], {})
        del rows[1]["arms"][p["arms"][1]]
        out = screen(p, rows, {})
        self.assertEqual(out["complete"], 1)
        self.assertNotIn("placements", out)
        self.assertTrue(any("independent" in x for x in assembled("D6", "development", cfg)["requires"]))

    def test_d1_summary_post42_and_matched_residual_arms(self):
        arms = {
            "static": {"summary": {"clear_loss": 10, "operation_loss": 9}},
            "due_time": {"summary": {"clear_loss": 14, "operation_loss": 8}},
        }
        self.assertEqual(analysis.dispatch_diagnostic({"arms": arms})["post42_loss_change"], 5)
        for stage, raw, corrected in (("D2", "elapsed_analytic", "elapsed"), ("D4", "C11_analytic", "C11")):
            p = assembled(stage, "selection", settings({"bootstrap_draws": 2}), "residual")
            cases = [next(c for c in p["cases"] if c["load"] == h) for h in LOADS]
            p["cases"] = cases
            metric = analysis.original_metrics([NS(id=0, release=0, due=1, weight=1)], {0: 1})
            rows = [
                dict(
                    c,
                    arms={
                        a: dict(status="complete", metrics=dict(metric, clear_loss=1.0 if a == raw else 2.0))
                        for a in c["order"]
                    },
                )
                for c in cases
            ]
            self.assertIn(corrected, p["arms"])
            self.assertEqual(analysis.summarize(p, rows)["contrasts"]["residual-analytic"]["clear_loss"], 1.0)

    def test_calibration_counts_every_eligible_opportunity(self):
        obs = dict.fromkeys(models.FEATURES["deferral"], 0.0)
        model = dict(
            kind="deferral",
            names=list(obs),
            coef=[1, 0, 0, 0],
            scale=[1] * 4,
            center=[0] * 4,
            intercept=0,
            training_seeds=[-10],
        )
        labels = [dict(seed=i, load=h, target=0.0, observed=obs) for i, h in enumerate(LOADS)]
        population = [
            dict(r, call=i, observed=dict(obs, projected_gain=i)) for r in labels for i in (0, 1, 2)
        ]
        calibrated, rates = futures.calibrate(model, labels, range(3), 0.0, 1.0, opportunities=population)
        self.assertEqual(rates, dict.fromkeys(LOADS, 1 / 3))
        self.assertEqual(calibrated["eligible_calls"], dict.fromkeys(LOADS, 3))
        with self.assertRaisesRegex(ValueError, "Duplicate calibration call"):
            futures.calibrate(model, labels, range(3), 0.0, 1.0, opportunities=population + population[:1])

    def test_conditional_and_model_arithmetic(self):
        p, delay = models.repair_moments(1, 2, [1.5, 4.8])
        self.assertAlmostEqual(p, 1.8 / 3.3)
        self.assertAlmostEqual(delay, 1.5**2 / 6.6)
        self.assertEqual(models.repair_moments(3, 2, [1.5, 4.8])[0], 0)
        obs = dict(
            repair_age=1, outbound_s=0, away=2, packing_wait=0, qualified=1, rework=0,
            target_benefit=10, home_cost_per_s=2
        )
        model = dict(
            kind="mobility",
            names=list(models.FEATURES["mobility"]),
            center=[0] * 6,
            scale=[1] * 6,
            coef=[0] * 6,
            intercept=2,
        )
        self.assertAlmostEqual(models.mobility_gain(obs, [1.5, 4.8], model), 10 - 2 * delay + 2)
        with self.assertRaises(ValueError):
            models.repair_moments(4.8, 2, [1.5, 4.8])
        with self.assertRaises(ValueError):
            models.ridge("mobility", [dict(seed=7, observed=obs, target=3)], {9}, 1)
        # Verify fit routing and standardization without estimating a model in this Goal.
        import numpy

        with patch("numpy.linalg.solve", return_value=numpy.zeros(6)) as solve:
            stub = models.ridge("mobility", [dict(seed=-2, observed=obs, target=3)], {-2}, 1)
            self.assertEqual(stub["intercept"], 3)
            solve.assert_called_once()

    def test_orders_and_matched_four_arms(self):
        orders = [NS(id=1, release=0, due=1, weight=4), NS(id=2, release=3, due=44, weight=1)]
        m = analysis.original_metrics(orders, {1: 3, 2: 45})
        self.assertAlmostEqual(m["clear_loss"], 11.25)
        self.assertAlmostEqual(m["operation_loss"], 16.1)
        self.assertIsNone(analysis.original_metrics(orders, {1: 1})["clear_loss"])
        self.assertAlmostEqual(analysis.tail5([100, 40] + [0] * 28), 80.0)
        for stage, values in (("D3", [5, 7, 9, 6]), ("D4", [5, 9, 7, 6])):
            p = plan(stage, overrides={"bootstrap_draws": 3})
            p["cases"] = [dict(load=load, seed=i, order=p["arms"]) for i, load in enumerate(LOADS)]
            rec = [
                dict(
                    **c,
                    arms={
                        a: dict(status="complete", metrics=dict(m, clear_loss=x))
                        for a, x in zip(c["order"], values)
                    },
                )
                for c in p["cases"]
            ]
            s = analysis.summarize(p, rec)
            self.assertEqual(s["contrasts"]["interaction"]["clear_loss"], -5)
            self.assertEqual(s["intervals"]["interaction"]["clear_loss"], [-5.0, -5.0])
            self.assertIsNone(analysis.summarize(p, rec[:2])["contrasts"])
            rec[-1]["arms"][p["arms"][0]] = {"status": "aborted"}
            self.assertEqual(analysis.summarize(p, rec)["arm_denominator"]["aborted"], 1)
        self.assertEqual(analysis.adoption({}, settings(), True), "unconfigured_margins")

    def test_pack_decomposition_and_insertion(self):
        a = shipment.pack_times([(1, 0), (2, 0.2)], [(3, 1.0)], 0, 0)
        self.assertEqual(len(set(a.values())), 1)
        self.assertAlmostEqual(a[1], 1.71)
        b = shipment.pack_times([(1, 0), (2, 0.2)], [(3, 2.0)], 0, 0)
        self.assertGreater(b[3], b[1])
        orders = {i: NS(weight=1, release=0, due=0) for i in a}
        d = shipment.decomposition(orders, a, b, {3})
        self.assertAlmostEqual(sum(x["delta"] for x in d["rows"]), d["batch_peer"] + d["delay"])
        view = NS(
            time=3,
            release_lag=[0] * 3,
            up=[True] * 3,
            queues=[[1], [], []],
            jobs={1: NS(times=(3, 2, 1), weight=4, due=1)},
        )

        def legal(v, q, m):
            return q[1] == [] and set(sum(q, [])) == m

        self.assertEqual(shipment.insertion(view, {1}, 3, 1, lambda: 0, legal), ([[], [], [1]], "discovered"))
        self.assertEqual(shipment.insertion(view, {1}, 3, 1, lambda: 2, legal)[1], "timeout")
        self.assertIsNone(shipment.mechanism_rates([])["precision"]["rate"])
        self.assertTrue(
            shipment.changed_at_return(dict(before=[[1, 2], [], []], after=[[2, 1], [], []], moved_jobs=0))
        )
        self.assertFalse(shipment.changed_at_return(dict(decision="busy_skip")))

    def test_common_futures_deferral_and_qualifications(self):
        def generate(prefix, seed):
            return [seed % 7]

        def follow(f, a):
            f.append(a)
            return sum(f)

        def run_fixture():
            return futures.common_branches([], {"hold": 2, "insert": 1}, -3, 3, generate, follow)

        rows = run_fixture()
        self.assertEqual(run_fixture(), rows)
        self.assertEqual(futures.labels(rows, "insert")["target"], 1)
        obs = {k: 0.0 for k in models.FEATURES["deferral"]}
        mod = dict(
            kind="deferral",
            names=list(obs),
            coef=[0] * 4,
            scale=[1] * 4,
            center=[0] * 4,
            intercept=1,
            training_seeds=[-7],
        )
        fixtures = [dict(load=load, seed=i, observed=obs, target=0) for i, load in enumerate(LOADS)]
        mod, rates = futures.calibrate(mod, fixtures, range(3), 0.25, 1)
        cfg = dict(deferral_model=mod, hold_frequency=rates, gain_threshold=0.25, uncertainty_multiplier=1)
        self.assertFalse(futures.defer("mean", obs, cfg, "heavy", -9, 2))
        self.assertTrue(futures.defer("conservative", obs, cfg, "heavy", -9, 2))
        self.assertTrue(futures.defer("frequency", obs, cfg, "heavy", -9, 2))
        with self.assertRaises(ValueError):
            futures.defer("mean", obs, cfg, "heavy", 0, 2)
        matrix = [[1, 1, 0], [0, 0, 1]]
        choices = models.layouts(matrix)
        self.assertTrue(all(sum(map(sum, v)) == 4 for v in choices.values()))
        self.assertEqual(
            models.choose_layouts(matrix, [4, 2, 1], [0, 1, 2], {k: i for i, k in enumerate(choices)})[
                "urgent"
            ],
            "0-2",
        )
        with self.assertRaises(ValueError):
            models.qualification([[1, 0, 0], [1, 0, 0]])


class PhysicalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only imports verified engine definitions. No load-time experiment, warmup or generator.
        sys.path.insert(1, str(T.FORWARD))
        import shop_dispatch as shop
        from integrated.operators import MobilityShop

        cls.ref = shop
        cls.new = MobilityShop

    def fixture(
        self,
        move="eligible",
        roundtrip=1.0,
        home_repair=1.6,
        dest_wear=0.5,
        dest_repair=0.6,
        dispatch="static",
    ):
        J = self.ref.Job
        sc = self.ref.Scenario(
            "fixture",
            -37,
            [J(0, 0, 3, 1, (8, 0, 0)), J(1, 0, 9, 1, (0, 9, 0)), J(2, 0, 4, 4, (0, 0, 1))],
            [[0.5, 20.0], [20.0], [dest_wear, 20.0]],
            [[home_repair, 2.0], [2.0], [dest_repair, 2.0]],
        )
        p = self.new(sc, settings({"round_trip_s": roundtrip}), dispatch, move)
        p.real_times = lambda j: p.jobs[j].times
        p.fail_quality = {i: False for i in range(3)}
        p.physical()
        return p

    def event(self, p, t):
        self.assertAlmostEqual(p.next_event(), t)
        p.advance(t)
        p.physical()

    def test_retain_equivalence_and_prefix_replay(self):
        for version in ("v1", "v2"):
            point = self.fixture(move="retain")
            new = self.new(point.original, settings(), "static", "retain", protocol=version)
            old = self.ref.Shop(point.original, "resources", shop_protocol=version)
            for p in (new, old):
                p.real_times = lambda j, p=p: p.jobs[j].times
                p.fail_quality = {i: False for i in range(3)}
                p.physical()
                for t in (0.5, 2.1, 4.0):
                    self.event(p, t)
            self.assertEqual(old.events, new.events)
            self.assertEqual(old.material, new.material)
            self.assertEqual(old.view(), new.view())
            self.assertEqual(old.work, new.work)

    def test_outbound_repair_abort_and_reserved_destination(self):
        p = self.fixture(home_repair=0.3)
        self.event(p, 0.5)
        self.assertEqual(p.workers[0].phase, "outbound")
        self.event(p, 0.8)
        self.assertIsNone(p.events[-1]["resumed"])
        self.event(p, 1.0)
        self.assertEqual(p.workers[0].phase, "returning")
        self.event(p, 1.5)
        self.assertEqual(p.workers[0].phase, "home")
        self.assertEqual(p.work[0], 0.5)
        self.assertEqual(p.machines[2].age, 0.0)
        self.assertEqual(p.stats["material_consumed"], 2)
        self.assertAlmostEqual(p.stats["return_wait_s"], 0.7)

    def test_two_repairs_then_return_validator_at_same_time(self):
        p = self.fixture()
        for t in (0.5, 1.0, 1.5, 2.1):
            self.event(p, t)
        self.assertEqual(p.workers[0].phase, "loan")
        self.assertEqual(p.work[0], 0.5)
        self.assertEqual([e["resumed"] for e in p.events if e["kind"] == "repair"], [None, 2])
        state = p.view()
        rec = dict(
            snapshot=state.queues,
            snapshot_up=state.up,
            proposal=None,
            window_events={"fail": 1},
            event_start=0,
        )
        from integrated.engine import shop_return

        self.assertEqual(shop_return(p, rec)["decision"], "no_candidate")
        self.event(p, 2.6)
        self.event(p, 3.1)
        self.assertEqual(p.stats["material_consumed"], 3)
        self.assertEqual(p.workers[0].phase, "home")
        self.assertAlmostEqual(p.stats["return_wait_s"], 1.0)
        self.assertAlmostEqual(p.work[2], 1.0)
        with patch.object(p.workers[1], "home", 0), self.assertRaises(AssertionError):
            p.check()

    def test_scheduler_runs_physical_events_before_tied_mock_return(self):
        from integrated.engine import steps, shop_return

        p = self.fixture()

        def issue(q, scope, i):
            view = q.view()
            return dict(
                snapshot=view.queues,
                snapshot_up=view.up,
                snapshot_lag=view.release_lag,
                disturbed=sorted(view.disturbed),
                movable=[],
                proposal=None,
                status="fixture",
                compute_wall_s=2.1,
            )

        def at_return(q, rec):
            self.assertAlmostEqual(q.now, 2.1)
            self.assertEqual((rec["window_events"]["fail"], rec["window_events"]["repair"]), (2, 2))
            self.assertEqual(q.workers[0].phase, "loan")
            self.assertEqual(q.work[0], 0.5)
            return shop_return(q, rec)

        # Resume a hand-built prefix with one pending mock response. Stop well before the first delivery.
        calls = steps(p, 2.11, "affected", 1.0, issue=issue, start_call=0, validator=at_return)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0]["apply_at"] - calls[0]["called_at"], 2.1)
        self.assertAlmostEqual(p.now, 2.11)
        self.assertFalse(p.ship)

    def test_rework_loan_zero_cost_and_dedicated_repair(self):
        p = self.fixture(roundtrip=0.0, dest_wear=20.0)
        # At the fixture boundary the third head is a released rework visit.
        parent = p.jobs[2]
        rw = p.rework_id(2)
        p.jobs[rw] = self.ref.Job(rw, 0, parent.due, parent.weight, (0, 0, 0.45))
        p.finished[2] = 0.0
        p.started[2] = (-1.0, 2)
        p.machines[2].queue = [rw]
        self.event(p, 0.5)
        self.assertEqual(p.machines[2].active, rw)
        self.event(p, 0.95)
        self.assertEqual(p.workers[0].phase, "home")
        self.assertEqual(p.stats["travel_handoff_s"], 0)
        self.assertEqual([j for j, t in p.ready], [2])
        self.event(p, 2.1)
        self.event(p, 2.45)
        self.event(p, 2.92)
        self.assertEqual(sum(e["kind"] == "ship" and e["job"] == 2 for e in p.events), 1)
        other = self.fixture()
        other.cfg["dedicated_repair"] = True
        self.event(other, 0.5)
        self.assertEqual(other.workers[0].phase, "home")

    def test_elapsed_choices_only_observed_inputs(self):
        a = self.fixture(move="elapsed", home_repair=1.5)
        b = self.fixture(move="elapsed", home_repair=4.8)
        self.event(a, 0.5)
        self.event(b, 0.5)
        self.assertEqual(a.loan_offers, b.loan_offers)
        self.assertFalse(
            {"repair_at", "actual_duration", "shipment", "quality"} & a.loan_offers[0]["observed"].keys()
        )

    def test_departure_arrival_and_return_ties(self):
        for repair, phases, delay in (
            (0, ["home"], 0), (.5, ["outbound", "returning", "home"], .5),
            (1.0, ["outbound", "loan", "loan", "returning", "home"], 1.0),
            (2.0, ["outbound", "loan", "returning", "home"], 0),
        ):
            plant = self.fixture(home_repair=repair, dest_wear=20)
            observed = []
            for _ in phases:
                self.event(plant, plant.next_event())
                observed.append(plant.workers[0].phase)
            self.assertEqual(observed, phases)
            self.assertAlmostEqual(plant.stats["return_wait_s"], delay)

    def test_elapsed_dispatch_after_three_seconds_of_repair(self):
        for hidden_duration in (4.1, 4.8):
            plant = self.fixture(move="retain", home_repair=hidden_duration, dest_wear=20)
            self.event(plant, .5)
            self.assertGreater(plant.next_event(), 3.5)
            plant.advance(3.5)
            plant.movement = "elapsed"
            plant.physical()
            offer, = plant.loan_offers
            # Late W4 target gains 4.05 per second advanced. Once started,
            # E[R-.5 | R>.5] is .65 s. Original W1 delay costs 1.05 per second.
            self.assertAlmostEqual(offer["gain"], (13/18) * 4.05 * .65 - 1.05 * 1.48/1.8)
            self.assertEqual(plant.workers[0].phase, "outbound")

    def test_d4_four_cells_and_budget_fallback(self):
        from integrated.shipment import select
        from plant import positions, score

        p = self.fixture(move="retain")
        p.machines[2].queue = []
        # Waiting original with a shorter, compatible alternative. One call only.
        j = self.ref.Job(3, 0, 1, 4, (8, 0, 0.5))
        p.jobs[3] = j
        p.machines[0].queue = [3]
        p.disturbed = {3}
        v = p.view()
        raw = dict(
            snapshot=v.queues,
            snapshot_up=v.up,
            snapshot_lag=v.release_lag,
            disturbed=[3],
            movable=[3],
            proposal=None,
            old_score=score(v, v.queues),
            proposal_score=None,
        )
        # Observable projection uses original IDs. Update the handcrafted prefix's parent mapping.
        cfg = settings({"external_budget_s": 0.01})
        for arm in ("C00", "C01", "C10", "C11"):
            r, log = select(p, raw, arm, cfg, clock=lambda: 0)
            if arm in ("C00", "C01"):
                self.assertIsNone(r["proposal"])
            else:
                self.assertEqual(positions(r["proposal"])[3][0], 2)
            if arm == "C11":
                self.assertIn("packing", log["offers"][0])
        r, log = select(p, raw, "C11", settings({"external_budget_s": 0}), clock=lambda: 0)
        self.assertEqual(log["status"], "timeout")
        self.assertIsNone(r["proposal"])

    def test_common_future_redraws_hidden_state(self):
        # Only generate a conditional input for a tiny observed prefix. No rollout.
        from copy import deepcopy

        p = self.fixture(move="retain")
        self.event(p, 0.5)
        q = deepcopy(p)
        q.machines[0].repair_at = 100.0
        q.fail_quality[0] = not q.fail_quality[0]
        q.real[0] = (900, 0, 0)
        q.original.jobs = q.original.jobs + [self.ref.Job(3, 35, 40, 4, (1, 1, 1))]
        # End customer arrivals in this deterministic fixture with a stub RNG.
        with patch("random.Random.expovariate", return_value=1000.0):
            a = futures.conditional_shop(p, 17)
            b = futures.conditional_shop(q, 17)
        self.assertEqual(a.original.export(), b.original.export())
        self.assertEqual(a.fail_quality, b.fail_quality)
        self.assertEqual(a.real, b.real)
        self.assertEqual(a.machines[0].repair_at, b.machines[0].repair_at)
        self.assertGreater(a.real[0][0], p.machines[0].service)

    def test_fixed_candidate_pool_and_reference_denominators(self):
        from integrated.engine import reference_actions
        from plant import score

        p = self.fixture(move="retain")
        p.machines[2].queue = []
        p.jobs[3] = self.ref.Job(3, 0, 1, 4, (8, 0, 0.5))
        p.machines[0].queue = [3]
        p.disturbed = {3}
        v = p.view()
        raw = dict(
            snapshot=v.queues,
            snapshot_up=v.up,
            snapshot_lag=v.release_lag,
            disturbed=[3],
            movable=[3],
            proposal=None,
            old_score=score(v, v.queues),
            proposal_score=None,
        )
        cfg = settings({"external_budget_s": 0.01, "fixed_return_s": 0.015})
        four = shipment.common_state_choices(p, raw, cfg)
        self.assertEqual(set(four), {"C00", "C01", "C10", "C11"})
        self.assertEqual({x["common_return_s"] for x in four.values()}, {0.015})
        self.assertNotEqual(four["C10"]["plan"], four["C00"]["plan"])
        action, info = shipment.select(p, raw, "C10", cfg, clock=lambda: 0.0)
        actions, offered, chosen = reference_actions(p, raw, action, info, 1)
        self.assertIn(chosen, offered)
        self.assertIn(chosen, actions)
        self.assertNotEqual(chosen, "hold")
        rows = [
            dict(
                reference_beneficial=True,
                offered_beneficial=True,
                intervened=True,
                selected_beneficial=True,
                changed_at_return=True,
            ),
            dict(
                reference_beneficial=True,
                offered_beneficial=False,
                intervened=False,
                selected_beneficial=False,
                changed_at_return=False,
            ),
        ]
        stats = shipment.mechanism_rates(rows)
        self.assertEqual(
            [stats[k]["rate"] for k in ("discovery", "precision", "live_valid")], [0.5, 1.0, 0.5]
        )

    def test_first_eligible_anchor_with_mock_continuation(self):
        from integrated import engine

        p = self.fixture(move="retain")
        v = p.view()
        raw = dict(
            snapshot=v.queues,
            snapshot_up=v.up,
            snapshot_lag=v.release_lag,
            disturbed=sorted(v.disturbed),
            proposal_score=None,
            old_score=5.0,
            proposal=None,
        )
        source = {"calls": [dict(raw, base_record=raw) for _ in range(3)]}
        cfg = settings({"fixed_return_s": 0.01})
        opts = [dict(kind="insert", rec=dict(raw, proposal_score=3.0))]

        def two_calls(plant, horizon, scope, scale, issue, validator):
            for i in range(3):
                issue(plant, scope, i)

        def loss(future, action, index, config, seed, cache):
            self.assertEqual(index, 1)
            return future["value"] + int(action["proposal_score"] is None)

        with (
            patch.object(engine, "arm_shop", return_value=p),
            patch.object(engine, "steps", side_effect=two_calls),
            patch.object(engine, "options", side_effect=[[], opts]) as offered,
            patch.object(engine, "conditional_shop", side_effect=lambda q, s: {"value": s % 5}) as generated,
            patch.object(engine, "conditional_loss", side_effect=loss),
        ):
            row = engine.branch_anchor(p.original, source, "C00", cfg, 2)
        self.assertEqual(
            (row["call"], row["incumbent"], row["actions"]["insert"]["target"]), (1, "insert", 1.0)
        )
        self.assertEqual((offered.call_count, generated.call_count), (2, 2))
        with (
            patch.object(engine, "arm_shop", return_value=p),
            patch.object(engine, "steps", side_effect=two_calls),
            patch.object(engine, "options", side_effect=[[], opts, opts]),
            patch.object(engine, "conditional_shop", return_value={"value": 1}) as generated,
            patch.object(engine, "conditional_loss", side_effect=loss),
        ):
            row = engine.branch_anchor(p.original, source, "C00", cfg, 2, collect_opportunities=True)
        self.assertEqual([r["call"] for r in row["opportunities"]], [1, 2])
        self.assertEqual((row["call"], generated.call_count), (1, 2))

    def test_qualification_applies_in_d2_and_d3_and_replay_drops_outcome(self):
        from integrated import engine

        cfg = settings({"qualification_matrix": [[1, 1, 0], [0, 1, 1]], "mobility_rule": "eligible"})
        for stage, arm in (("D2", "eligible"), ("D3", "static_move")):
            p = engine.arm_shop(self.fixture().original, stage, arm, cfg)
            self.assertFalse(p.matrix[0][2])
            p.physical()
            self.event(p, 0.5)
            self.assertEqual(p.workers[0].phase, "home")
            v = p.view()
            saved = dict(
                snapshot=v.queues,
                snapshot_lag=v.release_lag,
                snapshot_up=v.up,
                disturbed=sorted(v.disturbed),
                proposal=None,
                decision="applied",
                after=["corrupt"],
                compute_wall_s=0.123,
            )
            issue = engine.replay_issue(p, saved)
            self.assertFalse({"after", "decision"} & issue.keys())
            self.assertEqual(issue["compute_wall_s"], 0.123)

    def test_expired_deadline_does_not_run_optional_search(self):
        import base

        p = self.fixture()
        raw = dict(pair_submitted=True, proposal=p.view().queues)
        for arm in ("C00", "C01", "C10", "C11"):
            with patch.object(base, "decision", side_effect=AssertionError("out-of-budget search")):
                selected, info = shipment.select(
                    p, raw, arm, settings({"external_budget_s": 0}), clock=lambda: 1.0
                )
            self.assertIs(selected, raw)
            self.assertEqual((info["status"], info["baseline_search_complete"]), ("timeout", False))

    def test_simple_fallback_counts_live_change_but_not_compound_intervention(self):
        from integrated import engine

        p = self.fixture()
        v = p.view()
        raw = dict(
            snapshot=v.queues, snapshot_up=v.up, snapshot_lag=v.release_lag, disturbed=sorted(v.disturbed)
        )
        saved = dict(
            raw,
            base_record=raw,
            study_choice={},
            decision="applied",
            before=[[0, 1], [], []],
            after=[[1, 0], [], []],
            guarded=True,
            live_selection="recovery_fallback",
        )
        draws = [dict(losses={"hold": 5.0, "extra": 1.0})] * 2

        def prefix(q, h, scope, scale, issue, validator):
            issue(q, scope, 0)

        with (
            patch.object(engine, "arm_shop", return_value=p),
            patch.object(engine, "steps", side_effect=prefix),
            patch.object(
                engine, "reference_actions", return_value=({"hold": {}, "extra": {}}, {"extra"}, "extra")
            ),
            patch.object(engine, "common_branches", return_value=draws),
            patch.object(engine, "common_state_choices", return_value={}),
        ):
            rows = engine.reference_diagnostics(
                p.original,
                {"calls": [saved]},
                "C11",
                settings({"fixed_return_s": 0.01, "future_count": 2}),
                1,
                1.0,
            )
            stats = shipment.mechanism_rates(rows)
            self.assertEqual(stats["live_valid"]["numerator"], 1)
            self.assertEqual(stats["precision"]["denominator"], 0)

    def test_alternative_repair_support_preserves_uniform_pairs(self):
        from integrated.engine import arm_shop
        from dataclasses import replace

        scene = replace(self.fixture().original, repair=[[1.5, 3.15, 4.8]] * 3)
        cfg = settings({"repair_bounds": [2.0, 4.0]})
        for a in ("retain", "eligible", "elapsed"):
            p = arm_shop(scene, "D2", a, cfg)
            self.assertEqual(p.original.repair[0], [2.0, 3.0, 4.0])
        self.assertEqual(scene.repair[0], [1.5, 3.15, 4.8])


class FieldTest(unittest.TestCase):
    def test_rework_id_ownership_and_dedicated_repair_coverage(self):
        doc, ts = self.fixture()
        doc["metadata"]["dedicated_repair"] = True
        doc["events"].append(dict(id="off", time=ts(15), kind="release_worker", worker="w", machine="m"))
        self.assertEqual(field.replay(doc)["unstaffed_repair_machine_s"], 3.0)
        self.assertEqual(field.replay(doc, ts(13))["unstaffed_repair_machine_s"], 0.0)
        doc["events"] = doc["events"][:8] + [
            dict(id="r", time=ts(5), kind="rework", order="a", parent_visit="v", visit="reserved"),
            dict(id="b", time=ts(5), kind="order", order="b", weight=1, due=ts(12)),
            dict(
                id="conflict",
                time=ts(6),
                kind="start",
                order="b",
                visit="reserved",
                machine="m",
                worker="w",
                material="a",
            ),
        ]
        with self.assertRaisesRegex(ValueError, "Invalid visit start"):
            field.replay(doc)

    def test_round_trip_and_unreturned_worker(self):
        doc, ts = self.fixture()
        events = doc["events"][:8]

        def add(t, kind, **payload):
            events.append(dict(id=str(len(events)), time=ts(t), kind=kind, **payload))

        add(5, "release_worker", worker="w", machine="m")
        add(5, "depart", worker="w", source="m", destination="b")
        add(6, "arrive", worker="w", machine="b")
        add(7, "depart", worker="w", source="b", destination="m")
        doc["events"] = events
        result = field.replay(doc)
        self.assertEqual(
            [(d, c) for k, t, d, c in result["samples"] if k == "movement"], [(1.0, False), (11.0, True)]
        )
        add(8, "arrive", worker="w", machine="m")
        add(8, "assign", worker="w", machine="m")
        self.assertNotIn("missing worker movement", field.replay(doc)["warnings"])

    def fixture(self):
        def ts(t):
            return "2020-01-01T00:00:%02d+00:00" % t

        rows = []

        def add(t, k, **v):
            rows.append(dict(id=str(len(rows)), time=ts(t), kind=k, **v))

        add(0, "qualify", worker="w", machine="m")
        add(0, "assign", worker="w", machine="m")
        add(0, "material", type="a", quantity=2)
        add(0, "order", order="a", due=ts(4), weight=1)
        add(1, "start", order="a", visit="v", machine="m", worker="w", material="a")
        add(2, "fail", machine="m")
        add(4, "repair", machine="m")
        add(5, "finish", visit="v", machine="m")
        add(6, "pack", batch="b", orders=["a"])
        add(7, "ship", order="a", batch="b")
        add(8, "order", order="b", due=ts(12), weight=4)
        add(10, "fail", machine="m")
        add(14, "order", order="c", due=ts(15), weight=2)
        return dict(metadata=dict(timezone="UTC", time_unit="s", observation_end=ts(18)), events=rows), ts

    def test_validation_censor_temporal(self):
        from copy import deepcopy

        doc, ts = self.fixture()
        result = field.replay(doc)
        self.assertEqual(result["unfinished"], 2)
        self.assertIn(
            ("processing", field.seconds(ts(5), field.ZoneInfo("UTC")), 2.0, False), result["samples"]
        )
        self.assertTrue(any(k == "repair" and d == 8 and cens for k, t, d, cens in result["samples"]))
        out = field.chronological(doc, ts(7), ts(12))
        self.assertEqual(out["evaluation"]["orders"][0]["order"], "c")
        self.assertEqual(out["development"]["lead"][0]["duration"], 7)
        self.assertEqual(out["calibration"]["n"], 1)
        forecast = out["evaluation"]["orders"][0]
        self.assertEqual(
            forecast["shipment_quantiles"]["p90"], field.seconds(ts(14), field.ZoneInfo("UTC")) + 7.0
        )
        self.assertEqual(forecast["tardiness_quantiles"]["p50"], 6.0)
        for transform in (
            lambda d: d["events"].append(d["events"][-1]),
            lambda d: d["events"][0].update(time=ts(10)),
            lambda d: d["events"][0].update(time="2020-01-01T00:00:00"),
            lambda d: d["events"][-1].update(kind="ship", order="a", batch="b"),
            lambda d: d["metadata"].update(time_unit="min"),
        ):
            bad = deepcopy(doc)
            transform(bad)
            with self.assertRaises(ValueError):
                field.replay(bad)


class IntegrationBoundaryTest(unittest.TestCase):
    def test_rejects_changed_frozen_threshold_and_bad_confirmation_family(self):
        from integrated.runner import validate_run

        with self.assertRaisesRegex(ValueError, "confirmatory family"):
            assembled("D3", "confirmation", settings({"confirmation_n": 4, "confirm_contrasts": ["typo"]}))
        training = plan("D4", "development")["cases"][0]["seed"]
        cal = plan("D4", "calibration")["cases"]
        obs = dict.fromkeys(models.FEATURES["deferral"], 0.0)
        model = dict(
            kind="deferral",
            names=list(obs),
            coef=[0] * 4,
            scale=[1] * 4,
            center=[0] * 4,
            intercept=1,
            training_seeds=[training],
        )
        labels = [
            dict(c, observed=obs, target=0.0) for c in (next(x for x in cal if x["load"] == h) for h in LOADS)
        ]
        model, rates = futures.calibrate(model, labels, [c["seed"] for c in cal], 0.0, 1.0)
        cfg = settings(
            {
                "deferral_model": model,
                "hold_frequency": rates,
                "gain_threshold": 0.0,
                "uncertainty_multiplier": 1.0,
            }
        )
        with patch("integrated.runner.known_seeds", return_value=set()):
            validate_run(assembled("D5", "selection", cfg), T)
            with self.assertRaisesRegex(ValueError, "calibration and configured"):
                validate_run(assembled("D5", "selection", dict(cfg, gain_threshold=0.25)), T)

    def test_cli_reads_paired_receipts_and_mirrors_before_publication(self):
        from integrated.__main__ import parser, main
        from integrated.protocol import digest, wire

        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / side for side in ("a", "b")]
            cfg = settings({"bootstrap_draws": 2})
            p = assembled("D2", "selection", cfg)
            p["cases"] = [dict(load=h, seed=-i - 1, order=p["arms"]) for i, h in enumerate(LOADS)]
            metric = analysis.original_metrics([NS(id=0, release=0, due=2, weight=1)], {0: 3})
            lock = {"protocol": p}
            (roots[0] / "cases").mkdir(parents=True)
            (roots[0] / "protocol.json").write_bytes(wire(lock))
            for c in p["cases"]:
                arms = {
                    a: dict(
                        status="complete",
                        metrics=metric,
                        replay_verified=True,
                        scene_sha256=str(c["seed"]),
                        calls=[],
                        stats={},
                        shipments=[3.0],
                        validation_s=[],
                    )
                    for a in c["order"]
                }
                (roots[0] / "cases" / f"{c['load']}_{c['seed']}.json").write_bytes(
                    wire(dict(c, arms=arms, lock=digest(lock)))
                )
            args = parser().parse_args(["analyze", "D2", "--split", "selection", "--publish"])
            with (
                patch("evidence_io.require_independent_volumes"),
                patch("integrated.__main__.assembled", return_value=p),
                patch("integrated.__main__.roots_for", return_value=roots),
                patch("integrated.runner.roots_for", return_value=roots),
                patch.object(T, "load_runtime", side_effect=AssertionError("unexpected execution")),
            ):
                report = main(args)
                self.assertEqual(report["complete"], 3)
                self.assertEqual(report["attempts"]["attempts"], 0)
                self.assertEqual(main(args), report)

            def files(root):
                return {f.relative_to(root): f.read_bytes() for f in root.rglob("*") if f.is_file()}

            self.assertEqual(files(roots[0]), files(roots[1]))

    def test_plan_import_boundary_in_clean_interpreter(self):
        code = """
import os, sys
from integrated.__main__ import main, parser
for stage in ('D0','D1','D2','D3','D4','D5','D6','D7'):
    main(parser().parse_args(['plan',stage]))
assert not {'integrated.engine','integrated.operators','scipy','shop','optimizer','numpy'}.intersection(sys.modules)
"""
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, G7_RESULTS_ROOT=d, G7_MIRROR_ROOT=d, G7_RUNTIME_ROOT=d)
            subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, env=env, check=True)
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_equal_budget_screen_and_confirmation_inputs(self):
        from integrated.runner import screen, validate_run

        cfg = settings({"qualification_matrix": [[1, 1, 0], [0, 0, 1]]})
        p = assembled("D6", "development", cfg, "edge-screen")
        self.assertEqual(p["requires"], [])
        rows = [
            dict(
                **c,
                arms={
                    a: dict(
                        status="complete",
                        metrics=dict(clear_loss=i),
                        machine_work=[1, 3, 1],
                        urgent_scarcity=[3, 1, 0],
                    )
                    for i, a in enumerate(p["arms"])
                },
            )
            for c in p["cases"]
        ]
        summary = screen(p, rows, {})
        self.assertEqual(set(summary["placements"]), {"utilization", "urgent", "selected"})
        cfg = dict(cfg, placements=summary["placements"], confirmation_n=4)
        with patch("integrated.runner.known_seeds", return_value=set()):
            validate_run(assembled("D6", "confirmation", cfg), T)
            bad = dict(cfg, shipment_residual={"training_seeds": [880001]})
            with self.assertRaisesRegex(ValueError, "source split"):
                validate_run(assembled("D6", "confirmation", bad), T)
        self.assertEqual(
            assembled("D4", "development", settings(), "packing_rework")["settings"]["score_mode"],
            "packing_rework",
        )
        self.assertIn("mobility_residual", assembled("D2", "development", settings(), "residual")["requires"])

    def test_four_arm_orchestration_uses_fixed_callback_and_replay(self):
        # Stub the scheduler and clearance completely. Exercise wiring without an episode.
        sys.path.insert(1, str(T.FORWARD))
        from integrated import engine
        import shop_dispatch

        scene = shop_dispatch.Scenario(
            "fixture", -27, [shop_dispatch.Job(0, 0, 2, 1, (1, 1, 1))], [[9], [9], [9]], [[2], [2], [2]]
        )

        def boundary(p, horizon, scope, scale, issue, validator):
            p.physical()
            rec = issue(p, scope, 0)
            rec.update(event_start=0, window_events={}, called_at=0, id=0)
            outcome = validator(p, rec)
            self.assertEqual(outcome["decision"], "no_candidate")
            rec.update(outcome)
            return [rec]

        def clearance_stub(p):
            p.ship[0] = 45.0
            p.events.append(dict(kind="ship", job=0, time=45.0))
            p.finished[0] = 1.0
            p.work[0] = 1.0

        def mock_solver(p, scope, i):
            v = p.view()
            return dict(
                snapshot=v.queues,
                snapshot_up=v.up,
                snapshot_lag=v.release_lag,
                disturbed=sorted(v.disturbed),
                movable=[],
                proposal=None,
                old_score=0.0,
                proposal_score=None,
                status="empty",
                solver_s=0.0,
                compute_wall_s=0.0,
                compute_cpu_s=0.0,
            )

        cfg = settings({"mobility_rule": "eligible", "fixed_return_s": 0.013})
        with (
            patch.object(engine, "steps", side_effect=boundary),
            patch.object(engine, "drain", side_effect=clearance_stub),
            patch.object(engine, "previous_issue", side_effect=mock_solver) as issued,
            patch("optimizer.milp", side_effect=AssertionError("live solver")),
        ):
            for arm in plan("D3")["arms"]:
                rec = engine.measured_arm(scene, "D3", arm, cfg)
                self.assertTrue(rec["replay_verified"])
                self.assertEqual(rec["calls"][0]["compute_wall_s"], 0.013)
            self.assertEqual(issued.call_count, 4)

    def test_existing_d4_candidates_rerank_and_hold(self):
        sys.path.insert(1, str(T.FORWARD))
        import base

        class P:
            original = NS(seed=-1)

            def view(self):
                return NS(queues=[[1], [2], []])

        p = P()
        raw = dict(pair_submitted=True, proposal=[[2], [1], []])
        opts = [
            dict(kind=k, rec=dict(raw, route_kind=k, proposal=x))
            for k, x in [("insert", [[1, 2], [], []]), ("exchange", [[], [1, 2], []])]
        ]
        cfg = settings({"external_budget_s": 0.01})
        with (
            patch.object(base, "decision", return_value=opts[0]["rec"]),
            patch.object(base, "options", return_value=opts),
        ):
            for corrected, expected in [(True, "exchange"), (False, "insert")]:
                with patch.object(shipment, "estimated_gain", side_effect=[(1.0, {}), (2.0, {})]):
                    rec, info = shipment.select(p, raw, "C01" if corrected else "C00", cfg, clock=lambda: 0.0)
                    self.assertEqual(rec["route_kind"], expected)
            with patch.object(shipment, "estimated_gain", return_value=(-1.0, {})):
                rec, info = shipment.select(p, raw, "C11", cfg, clock=lambda: 0.0)
                self.assertIs(rec, raw)
                self.assertEqual(info["status"], "deferred")

    def test_adaptive_draws_and_diagnostics(self):
        from integrated.analysis import dispatch_diagnostic

        ticks = iter([0, 1, 2, 3])

        def make(p, s):
            return next(ticks)

        def follow(q, a):
            return q % 2 if a == 0 else 1 - q % 2

        r = futures.common_branches(None, {"hold": 0, "insert": 1}, -10, 2, make, follow, extra=2)
        self.assertEqual(len(r), 4)
        self.assertEqual(len(set(x["future_seed"] for x in r)), 4)
        d = dispatch_diagnostic(
            {
                "arms": {
                    k: dict(customer_completions=[v], calls=[])
                    for k, v in (("static", 44.0), ("due_time", 41.0))
                }
            },
            [dict(id=0, weight=4, due=40, release=0)],
        )
        self.assertAlmostEqual(d["post42_loss_change"], 15.9)
        self.assertEqual(analysis.holm({"a": 0.03, "b": 0.05}), {"a": 0.06, "b": 0.06})
        self.assertEqual(
            analysis.plan_precision({h: [0.0, 0.0] for h in LOADS}, dict.fromkeys(LOADS, 2), 1, 7, 3)[
                "empirical_width"
            ],
            0.0,
        )

    def test_field_missing_movement_rework_and_use_after_cut(self):
        doc, ts = FieldTest().fixture()
        r = doc["events"]
        r[:] = r[:8]

        def add(t, kind, **v):
            r.append(dict(id=str(len(r)), time=ts(t), kind=kind, **v))

        add(5, "rework", order="a", visit="v2", parent_visit="v")
        add(5, "release_worker", worker="w", machine="m")
        add(5, "qualify", worker="w", machine="m2")
        add(6, "assign", worker="w", machine="m2")
        add(6, "start", order="a", visit="v2", worker="w", machine="m2", material="a")
        add(7, "finish", visit="v2", machine="m2")
        add(8, "pack", batch="b", orders=["a"])
        add(9, "ship", batch="b", order="a")
        out = field.replay(doc)
        self.assertEqual(len(out["shipments"]), 1)
        self.assertIn("missing worker movement", out["warnings"])
        partial = field.replay(doc, ts(3))
        self.assertEqual(partial["shipments"], {})
        self.assertEqual([x[-1] for x in partial["samples"] if x[0] == "repair"], [True])
