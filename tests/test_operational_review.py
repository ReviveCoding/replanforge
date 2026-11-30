"""Pre-experiment checks. All measurements are explicit callbacks on negative fixture IDs."""

import base64
from contextlib import ExitStack
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from integrated import models, runner
from integrated.legacy import trial
from integrated.protocol import LOADS, ROOT, settings
from integrated.shipment import conditional_target_benefit

T = trial()


def mock_runner(kind, root, hold):
    """Child process: run the real orchestration with only fixture producers."""
    from integrated.__main__ import main, parser

    root = Path(root)
    for side in ("local", "mirror"):
        (root / side).mkdir(parents=True, exist_ok=True)
    case = dict(load="fixture", seed=-41, order=["a"])
    p = dict(stage="D2", split="development", name="fixture", settings={}, cases=[case])

    def warm():
        (root / "warmed").touch()

    def measure(*args, **kwargs):
        (root / "measured").touch()
        if hold:
            print("entered fixture measurement", flush=True)
            sys.stdin.readline()
        return dict(status="complete")

    with ExitStack() as stack:
        for name, value in dict(
            RESULTS=root / "local/d1",
            MIRROR=root / "mirror/d1",
            load_runtime=lambda: None,
            warm=warm,
            shop=SimpleNamespace(make=lambda *args: None),
            fit_pair=measure,
            schedule=lambda: [("fixture", -41, ["a"])],
            provenance=lambda: {"fixture": True},
            summarize=lambda records: {"fixture_pairs": len(records)},
        ).items():
            stack.enter_context(patch.object(T, name, value, create=True))
        stack.enter_context(patch("evidence_io.require_independent_volumes"))
        stack.enter_context(patch("integrated.__main__.assembled", return_value=p))
        stack.enter_context(patch.object(runner, "validate_run"))
        stack.enter_context(patch.object(runner, "provenance", return_value={"fixture": True}))
        stack.enter_context(
            patch.dict(sys.modules, {"integrated.engine": SimpleNamespace(measured_arm=measure)})
        )
        try:
            if kind == "D1":
                T.run()
            else:
                main(parser().parse_args(["run", "D2"]))
        except BlockingIOError as exc:
            if "host slot" not in str(exc):
                raise
            return 42
    return 0


class HostLockTest(unittest.TestCase):
    def check_contention(self, first, second, kill):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(os.environ, PYTHONPATH=str(ROOT / "tests"))
            cmd = [
                sys.executable,
                "-B",
                "-c",
                "import sys; from test_operational_review import mock_runner; "
                "sys.exit(mock_runner(sys.argv[1], sys.argv[2], sys.argv[3] == 'hold'))",
            ]
            other = cmd + [second, str(root / "competitor"), "probe"]
            with subprocess.Popen(
                cmd + [first, str(root / "holder"), "hold"],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            ) as holder:
                try:
                    self.assertTrue(select.select([holder.stdout], [], [], 10)[0])
                    self.assertEqual(holder.stdout.readline().strip(), "entered fixture measurement")
                    refused = subprocess.run(other, cwd=ROOT, env=env, capture_output=True, timeout=10)
                    self.assertEqual(refused.returncode, 42, refused.stderr)
                    self.assertEqual([p for p in (root / "competitor").rglob("*") if p.is_file()], [])
                    if kill:
                        holder.kill()
                    holder.communicate(input=None if kill else "\n", timeout=10)
                    self.assertEqual(holder.returncode, -9 if kill else 0)
                finally:
                    if holder.poll() is None:
                        holder.kill()
                        holder.wait(timeout=10)
            acquired = subprocess.run(other, cwd=ROOT, env=env, capture_output=True, timeout=10)
            self.assertEqual(acquired.returncode, 0, acquired.stderr)
            self.assertTrue((root / "competitor/warmed").exists())
            self.assertTrue((root / "competitor/measured").exists())
            self.assertEqual(len(list((root / "competitor").rglob("start.json"))), 2)

    def test_d1_holds_integrated_refused_then_normal_release(self):
        self.check_contention("D1", "D2", False)

    def test_integrated_holds_d1_refused_then_sigkill_release(self):
        self.check_contention("D2", "D1", True)

    def test_d1_sigkill_releases_for_integrated(self):
        self.check_contention("D1", "D2", True)

    def test_integrated_exit_releases_for_d1(self):
        self.check_contention("D2", "D1", False)

    def test_checkpoint_locks_still_exclude_independent_publishers(self):
        import fcntl
        from integrated.storage import session

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            roots = [Path(temp) / name for name in ("local", "mirror")]
            for key, value in zip(("RESULTS", "MIRROR"), roots):
                stack.enter_context(patch.object(T, key, value))
            stack.enter_context(patch("evidence_io.require_independent_volumes"))
            with T.exclusive_run():
                for root in roots:
                    with (root / "session.lock").open("a") as handle, self.assertRaises(BlockingIOError):
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError), session(roots, {"fixture": True}):
                    self.fail("checkpoint writer overlapped")


class MirrorTest(unittest.TestCase):
    def test_native_fallback_creation_and_racing_publishers(self):
        import errno
        import evidence_io as io
        from pathlib import PureWindowsPath

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            link_new = os.link
            racing_bytes = None

            def transport(argv, **kwargs):
                if argv[0] == "wslpath":
                    return SimpleNamespace(returncode=0, stdout="E:\\fixture\n")
                self.assertEqual(argv[0], "powershell.exe")
                self.assertIn("[IO.File]::Move($src, $dst)", base64.b64decode(argv[-1]).decode("utf-16le"))
                paths = [PureWindowsPath(base64.b64decode(p).decode()) for p in kwargs["input"].splitlines()]
                self.assertTrue(all(str(p.parent) == "E:\\fixture" for p in paths))
                src, dst = [root / p.name for p in paths]
                if racing_bytes is not None:
                    dst.write_bytes(racing_bytes)
                try:
                    link_new(src, dst)  # emulate native no-replace in this fixture
                except FileExistsError:
                    return SimpleNamespace(returncode=73)
                src.unlink()
                return SimpleNamespace(returncode=0)

            with (
                patch.object(io.os, "link", side_effect=PermissionError(errno.EPERM, "fixture")),
                patch("ctypes.CDLL") as libc,
                patch("ctypes.get_errno", return_value=errno.EINVAL),
                patch.object(io, "_windows_drive", return_value="E:"),
                patch.object(io.subprocess, "run", side_effect=transport),
            ):
                libc.return_value.renameat2.return_value = -1
                io.write_once(root / "첫 checkpoint", b"first")
                self.assertEqual((root / "첫 checkpoint").read_bytes(), b"first")
                racing_bytes = b"won"
                with self.assertRaisesRegex(RuntimeError, "differs"):
                    io.write_once(root / "collision", b"lost")
                self.assertEqual((root / "collision").read_bytes(), b"won")
                io.write_once(root / "identical", b"won")
                self.assertEqual((root / "identical").read_bytes(), b"won")

    def test_native_transport_failure_preserves_files(self):
        import evidence_io as io

        with tempfile.TemporaryDirectory() as temp:
            source, target = [Path(temp) / name for name in ("source", "final")]
            source.write_bytes(b"new")
            with (
                patch.object(io, "_windows_drive", return_value="E:"),
                patch.object(
                    io.subprocess,
                    "run",
                    side_effect=[
                        SimpleNamespace(returncode=0, stdout="E:\\fixture\n"),
                        SimpleNamespace(returncode=1, stdout="", stderr="no interop"),
                    ],
                ),
                self.assertRaisesRegex(OSError, "no interop"),
            ):
                io._drvfs_move_new(source, target)
            self.assertFalse(target.exists())
            self.assertEqual(source.read_bytes(), b"new")


class MobilityTest(unittest.TestCase):
    def test_departure_information_and_counterexample(self):
        obs = dict(repair_age=3, away=2, outbound_s=0.5, target_benefit=100, home_cost_per_s=0.05)
        paths = models.mobility_paths(3, 0.5, 2, [1.5, 4.8])
        self.assertAlmostEqual(paths["cancel"], 5 / 18)
        self.assertAlmostEqual(paths["repair_during_loan_or_return"], 13 / 18)
        self.assertEqual(paths["repair_after_return"], 0)
        # Cancellation: integral_0^.5 (1-r) = .375. Started: integral_.5^1.8 (2-r) = 1.105.
        delay = (0.375 + 1.105) / 1.8
        self.assertAlmostEqual(paths["expected_home_delay_s"], delay)
        self.assertAlmostEqual(models.repair_moments(3, 2, [1.5, 4.8])[1], 1.1)
        self.assertAlmostEqual(models.mobility_gain(obs, [1.5, 4.8]), 100 * 13 / 18 - 0.05 * delay)
        self.assertLess(models.mobility_gain(dict(obs, home_cost_per_s=100), [1.5, 4.8]), 0)

    def test_support_on_each_side_and_zero_travel(self):
        for leg, bounds, probabilities, delay in [
            (0.5, [0, 0.5], (1, 0, 0), 0.75),
            (0.5, [0.5, 2], (0, 1, 0), 0.75),
            (0.5, [2, 3], (0, 0, 1), 0),
            (0, [0, 4], (0, 0.5, 0.5), 0.5),
        ]:
            p = models.mobility_paths(0, leg, 2, bounds)
            self.assertEqual(
                (p["cancel"], p["repair_during_loan_or_return"], p["repair_after_return"]), probabilities
            )
            self.assertEqual(p["expected_home_delay_s"], delay)
        obs = dict(repair_age=0, outbound_s=0.5, away=2, target_benefit=100, home_cost_per_s=2)
        with patch.object(models, "predict", side_effect=AssertionError("certain cancellation")):
            self.assertEqual(models.mobility_gain(obs, [0, 0.5], {"fixture": True}), -1.5)

    def test_fifo_gain_integrates_shipments_at_each_repair_time(self):
        order = SimpleNamespace(id=7, due=2, release=0, weight=4)
        # Two waiting orders. R <= 1.5 fills a triple at R, shipping at R+.71.
        # Later repairs miss the partial batch and ship the target alone at R+1.97.
        # With R uniform [.5,2.5] and an immediate departure arriving at .5:
        # mean shipment advance = (.5*1 + 2.76*1)/2; tardiness has a kink at 1.29.
        gain = conditional_target_benefit(order, [(1, 0), (2, 0)], 0, 0, 0, 0.5, [0, 2.5])
        self.assertAlmostEqual(gain, 0.05 * 1.63 + 4 * (0.21**2 / 2 + 1.97) / 2)
        self.assertEqual(conditional_target_benefit(order, [], 0, 0, 0, 0.5, [0, 0.5]), 0)

    def test_versioned_output_and_old_residual_rejected(self):
        for stage in ("D2", "D3"):
            p = runner.assembled(stage, "selection", settings())
            self.assertTrue(p["name"].endswith("_v2_selection"))
            self.assertEqual(p["version"], "g7-integrated-v1.2")
        old = {"kind": "mobility", "names": ["repair_age", "away", "packing_wait", "qualified", "rework"]}
        with self.assertRaisesRegex(ValueError, "feature contract"):
            models.predict(old, {}, "mobility")


class AdoptionTest(unittest.TestCase):
    direct = "due_time_move-static_retain"

    def report(self, family, values=(100, 120, 110, 125), low=0, tail=0, partial=False, **cfg):
        config = settings(
            dict(
                confirmation_n=1,
                mobility_rule="elapsed",
                bootstrap_draws=3,
                confirm_contrasts=family,
                **(dict(delta=1, m1=0, m4=0) | cfg),
            )
        )
        p = runner.assembled("D3", "confirmation", config)
        p["cases"] = [dict(load=h, seed=-1 - i, order=p["arms"]) for i, h in enumerate(LOADS)]
        rows = []
        for case in p["cases"]:
            arms = {}
            for i, (arm, value) in enumerate(zip(p["arms"], values)):
                metrics = dict(
                    clear_loss=value,
                    operation_loss=value,
                    last_shipment=5,
                    jobs=dict.fromkeys(("1", "2", "4"), 1),
                    tard={"1": low if i == 3 else 0, "2": 0, "4": 0},
                    loss_w4=tail if i == 3 else 0,
                )
                arms[arm] = dict(
                    metrics=metrics, status="complete", calls=[], stats={}, shipments=[], validation_s=[]
                )
            rows.append(dict(case, arms=arms))
        if partial:
            del rows[0]["arms"]["due_time_move"]
        with (
            patch.object(runner, "read_cases", return_value=rows),
            patch.object(runner, "inventory", return_value={"unresolved": 0, "failed": 0}),
        ):
            return runner.analysis(p)

    def test_paradox_and_explicit_interaction_only(self):
        for family in (None, ["interaction"]):
            r = self.report(family)
            self.assertEqual(r["contrasts"]["interaction"]["clear_loss"], -5)
            self.assertEqual(r["confirmation_intervals"]["interaction"]["clear_loss"], [-5, -5])
            self.assertEqual(r["adoption"], "unspecified_direct_contrast")
        r = self.report(["interaction", "static_move-retain", "due_time_move-retain"])
        self.assertEqual(r["adoption"], {"static_move-retain": "hold", "due_time_move-retain": "hold"})

    def test_direct_improvement_and_guardrails(self):
        for low, tail, status in [(0, 0, "eligible"), (1, 0, "hold"), (0, 1, "hold")]:
            r = self.report(["interaction", self.direct], (100, 120, 110, 94), low, tail)
            self.assertEqual(r["adoption"], {self.direct: status})
            self.assertEqual(r["confirmation_intervals"][self.direct]["clear_loss"], [-6, -6])

    def test_incomplete_and_unconfigured(self):
        r = self.report([self.direct], partial=True)
        self.assertEqual(r["primary_status"], "incomplete_cohort")
        self.assertEqual(r["arm_denominator"]["missing"], 1)
        self.assertEqual(r["adoption"], {self.direct: "inconclusive"})
        self.assertEqual(
            self.report([self.direct], m4=None)["adoption"], {self.direct: "unconfigured_margins"}
        )
