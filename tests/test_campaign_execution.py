"""Fixture-only checks of the admitted campaign and the independent receipt estimator."""

from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

from campaign import admitted, audit_receipts as audit, prepare
from integrated.protocol import LOADS


class CampaignTest(TestCase):
    def test_residual_gate_requires_independent_dev_scenarios_and_repeated_error(self):
        from integrated.models import FEATURES

        rule = prepare.spec()["conditional_residual"]
        # Planning IDs identify the folds; test labels and features are constants.
        cell = next(c for c in prepare.spec()["cells"] if c[0] == "d4_timing_dev")
        cases = prepare.cell_plan(cell)["cases"]
        rows = [
            dict(
                seed=c["seed"],
                load=c["load"],
                observed=dict.fromkeys(FEATURES["shipment"], 0.0),
                observed_contrast=4.0,
                baseline_prediction=0.0,
            )
            for c in cases
        ]
        self.assertEqual(
            prepare.residual_gate("shipment", [], "D4", rule)["status"], "insufficient_labelled_scenarios"
        )
        with patch("integrated.models.ridge", return_value={"fixture": True}):
            with patch("integrated.models.predict", return_value=4.0):
                self.assertTrue(prepare.residual_gate("shipment", rows, "D4", rule)["fitted"])
            with patch("integrated.models.predict", return_value=0.0):
                self.assertFalse(prepare.residual_gate("shipment", rows, "D4", rule)["fitted"])
        with self.assertRaises(ValueError):
            prepare.residual_gate("shipment", [dict(rows[0], seed=-1)], "D4", rule)

    def test_plan_has_disjoint_roots_and_explicit_unfitted_inputs(self):
        with patch("integrated.__main__.run_study", side_effect=AssertionError("live run")):
            rows = prepare.plans()["cells"]
        self.assertEqual(len(rows), 19)
        self.assertEqual(sum(c["cases"] for c in rows), 684)
        self.assertEqual(sum(c["arm_runs"] for c in rows), 2304)
        self.assertEqual(len({p for c in rows for p in c["outputs"]}), 2 * len(rows))
        missing = {c["cell"] for c in rows if c["requires"]}
        self.assertEqual(missing, {"d5_independent", "d6_placements"})

    def test_precision_reproducible_block_limit_and_unobserved_variance(self):
        vals = {h: [-3, -1, 2, 4] for h in LOADS}
        result = prepare.size_confirmation(vals, 1.0, 4, 1000, 30, 18)
        self.assertEqual(result, prepare.size_confirmation(vals, 1.0, 4, 1000, 30, 18))
        self.assertEqual(result["per_load"] % 4, 0)
        self.assertLessEqual(max(result["empirical_halfwidth"], result["normal_halfwidth"]), 1.0)
        self.assertIsNone(prepare.size_confirmation(vals, 0.0005, 4, 1000, 30, 18)["per_load"])
        flat = dict.fromkeys(LOADS, [0, 0])
        self.assertIsNone(prepare.size_confirmation(flat, 1.0, 4, 1000, 30, 18)["per_load"])

    def test_independent_summary_and_registered_resampling(self):
        data = {}
        baseline = []
        for i, load in enumerate(LOADS):
            data[load] = []
            for j in range(2):
                rows, records = {}, {}
                for arm, movement in (("static", 0), ("due_time", 1)):
                    gain = 2 * i - 3 * j
                    value = 20 + j + gain * movement
                    jobs, tard = j + 1, i + j + movement
                    rows[arm] = dict(
                        clear_loss=value,
                        operation_loss=value / 2,
                        jobs={"1": jobs},
                        tard={"1": tard},
                        loss_w4=value + i,
                        last_shipment=9,
                        end_to_end_s=0.5,
                        changes=movement,
                    )
                    summary = dict(
                        clear_loss=value,
                        operation_loss=value / 2,
                        jobs_w1=jobs,
                        clear_tard_w1=tard,
                        loss_w4=value + i,
                        last_completion=9,
                        end_to_end_s=0.5,
                    )
                    records[arm] = dict(summary=summary, dispatch_changes=[{}] * movement)
                data[load].append(rows)
                baseline.append(dict(load=load, seed=-10 + j, arms=records))
        protocol = dict(audit.T.DESIGN, pairs_per_load=2, bootstrap_replicates=28)
        independent = audit.estimates(data, protocol)
        with patch.object(audit.T, "DESIGN", protocol):
            audit.compare(independent, audit.T.summarize(baseline))
        self.assertEqual(independent["primary_candidate_minus_static"], 0.5)
        self.assertEqual(independent["arm_metrics"]["due_time"]["dispatch_changes"], 6)
        with self.assertRaises(ValueError):
            audit.compare([1.0, 2.0], [1.0, 3.0])

    def test_failed_readiness_never_reaches_live_or_d1(self):
        with (
            patch.object(admitted.TRIAL, "load_runtime"),
            patch.object(admitted, "restart"),
            patch.object(
                admitted.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "fixture")
            ) as run,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                admitted.registered_trial(Mock())
            self.assertEqual([c.args[0] for c in run.call_args_list], [["./g7.sh", "verify"]])

    def test_resume_published_live_pair_before_d1(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            roots = [Path(tmp) / label / "worker_dispatch_v1" for label in ("local", "mirror")]
            name = "restart-check-" + "a" * 32
            for root in roots:
                r = root.parent / name
                (r / "pairs").mkdir(parents=True)
                (r / "protocol-lock.json").write_text('{"protocol":{"solver_mode":"live"}}')
            (roots[0].parent / name / "pairs/heavy_969901.json.gz").touch()
            for key, value in zip(("RESULTS", "MIRROR"), roots):
                stack.enter_context(patch.object(admitted.TRIAL, key, value))
            stack.enter_context(patch.object(admitted.TRIAL, "load_runtime"))
            audit_mock = stack.enter_context(patch.object(admitted, "restart"))
            stack.enter_context(patch.object(admitted, "registered", return_value={"fixture": True}))
            calls = stack.enter_context(patch.object(admitted.subprocess, "run"))
            admitted.registered_trial(Mock())
            commands = [c.args[0] for c in calls.call_args_list]
            self.assertEqual(commands[0], ["./g7.sh", "verify"])
            self.assertIn("resume", commands[1])
            self.assertEqual(commands[2:], [["./g7.sh", "run"]])
            audit_mock.assert_any_call(name, "live", finish_resumed=True)

    def test_followup_dependency_outputs_feed_independent_splits(self):
        archive = Mock()
        archive.get.return_value = {"verified": True}
        archive.put.side_effect = lambda name, obj: obj
        cal = {
            "deferral_model": {"fixture": True},
            "hold_frequency": dict.fromkeys(LOADS, 0.5),
            "uncertainty_multiplier": 1,
            "gain_threshold": 0,
        }
        edges = {"selected": "0-2", "urgent": "1-0", "utilization": "0-2"}
        seen = []

        def command(action, *args):
            if action == "plan":
                return {"outputs": ["fixture-local", "fixture-mirror"]}
            if action == "branches":
                return {"calls": []}
            if action == "run":
                cfg = json.loads(Path(args[args.index("--config") + 1]).read_bytes())
                seen.append((args[0], args[args.index("--split") + 1], cfg))
            if action == "analyze":
                return dict(complete=36, planned=36, placements=edges)
            if action == "calibrate":
                return cal
            return {"fixture": True}

        with (
            patch.object(admitted.TRIAL, "load_runtime"),
            patch.object(admitted, "registered", return_value={"verified": True}),
            patch.object(admitted, "cli", side_effect=command),
            patch.object(admitted, "confirmation", return_value={"confirmation_n": 12}),
        ):
            admitted.followups(prepare.spec(), archive)
        self.assertIn(("D5", "selection", cal), seen)
        matrices = [cfg for stage, split, cfg in seen if stage == "D6" and split == "selection"]
        self.assertEqual(matrices[0]["placements"], edges)
        confirms = [cfg for stage, split, cfg in seen if split == "confirmation"]
        self.assertEqual(len(confirms), 5)
        self.assertTrue(all(cfg["confirmation_n"] == 12 and cfg["m4"] is None for cfg in confirms))
