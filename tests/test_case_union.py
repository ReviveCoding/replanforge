import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from integrated import runner
from integrated.protocol import digest


class CaseUnionTests(unittest.TestCase):
    def test_streamed_mirrors_preserve_identity_and_byte_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / side for side in ("first", "second")]
            lock = {"protocol": {"cases": []}}
            for root in roots:
                (root / "cases").mkdir(parents=True)
                (root / "protocol.json").write_text(json.dumps(lock))
            def row(seed):
                return dict(seed=seed, load="L", lock=digest(lock), arms={"A": dict(
                    replay_verified=True, scene_sha256="abc")})
            one, two = row(1), row(2)
            (roots[1] / "cases/L_2.json").write_text(json.dumps(two))
            for root in roots:
                (root / "cases/L_1.json").write_text(json.dumps(one))
            with patch.object(runner, "roots_for", return_value=roots), patch.object(runner, "cohort"):
                self.assertEqual(runner.read_cases(lock["protocol"]), [one, two])
                (roots[1] / "cases/L_1.json").write_text(json.dumps(one, indent=2))
                with self.assertRaisesRegex(ValueError, "Divergent evidence"):
                    runner.read_cases(lock["protocol"])
                (roots[1] / "cases/L_1.json").unlink()
                (roots[1] / "cases/L_2.json").write_text(json.dumps(dict(two, lock="other")))
                with self.assertRaisesRegex(ValueError, "Checkpoint lock"):
                    runner.read_cases(lock["protocol"])
