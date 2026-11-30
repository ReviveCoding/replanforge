"""Load the current checkout without changing the registered D1 lock inputs."""

import sys
from .protocol import ROOT


def trial():
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import worker_trial

    return worker_trial
