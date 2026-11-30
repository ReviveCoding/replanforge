"""Run the archived unit suites, allowing the three-job enumeration check to prove optimality."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


def main():
    sys.path.insert(0, str(Path.cwd()))
    import test_reference
    from plant import CFG

    modules = sys.argv[1:] or ["test_reference"]
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    name = "test_local_milp_matches_bruteforce"
    oracle = getattr(test_reference.Rules, name)
    unbounded_oracle = patch.dict(CFG, {"solver_limit_s": float("inf")})(oracle)
    original_limit = CFG["solver_limit_s"]
    with patch.object(test_reference.Rules, name, unbounded_oracle):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if CFG["solver_limit_s"] != original_limit:
        raise RuntimeError("The enumeration check changed the solver limit for other calls.")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
