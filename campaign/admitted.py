"""Run the registered worker-dispatch study or its conditional follow-up protocols."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .prepare import CFG, ROOT, TRIAL, confirmation, plans, read, residual_gate, spec
from .audit_receipts import registered, restart
from integrated.__main__ import main as cli_main, parser
from integrated.protocol import digest, wire
from integrated.storage import session, read_union


def cli(*args):
    return cli_main(parser().parse_args(list(map(str, args))))


def campaign_lock(s):
    inputs = [
        *CFG.glob("*.json"),
        *Path(__file__).resolve().parent.glob("*.py"),
        *ROOT.glob("integrated/*.py"),
        ROOT / "design/integrated_protocols.json",
        ROOT / "design/G7_ReplanForge_Integrated_Experiment_Design_KO.md",
    ]
    return dict(
        id=s["id"],
        reference=TRIAL.provenance(),
        source={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    )


class Archive:
    def __init__(self, s):
        self.roots = [r.parent / s["id"] for r in (TRIAL.RESULTS, TRIAL.MIRROR)]
        self.lock = campaign_lock(s)

    def get(self, name):
        from evidence_io import write_once

        rel = name + ".json"
        with session(self.roots, self.lock):
            item = read_union(self.roots, rel)
            if not item:
                return None
            blob = item[Path(rel)]
            for root in self.roots:
                write_once(root / rel, blob)
            return json.loads(blob)

    def put(self, name, obj):
        from evidence_io import write_once

        with session(self.roots, self.lock):
            rel = name + ".json"
            blob = wire(obj)
            if any(existing != blob for existing in read_union(self.roots, rel).values()):
                raise ValueError(f"Conflicting campaign evidence: {name}")
            for root in self.roots:
                write_once(root / rel, blob)
        return obj


def registered_trial(archive):
    TRIAL.load_runtime()
    restart(None, "fixed_response")
    subprocess.run(["./g7.sh", "verify"], cwd=ROOT, check=True)
    candidates = set()
    parents = [r.parent for r in (TRIAL.RESULTS, TRIAL.MIRROR)]
    for parent in parents:
        for f in parent.glob("restart-check-*/protocol-lock.json"):
            if read(f)["protocol"].get("solver_mode") == "live":
                name = f.parent.name
                if any((p / name / "pairs/heavy_969901.json.gz").is_file() for p in parents):
                    candidates.add(name)
    if not candidates:
        subprocess.run(["./g7.sh", "restart-check", "--live-solver"], cwd=ROOT, check=True)
        candidates = {
            f.parent.name
            for f in TRIAL.RESULTS.parent.glob("restart-check-*/restart-report.json")
            if read(f).get("solver_mode") == "live"
        }
    if not candidates:
        raise ValueError("No live D0 receipt published")
    for name in sorted(candidates):
        if not all((p / name / "restart-report.json").exists() for p in parents):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "src/restart_check.py"),
                    "--name",
                    name,
                    "--phase",
                    "resume",
                    "--live-solver",
                ],
                cwd=ROOT,
                check=True,
            )
            restart(name, "live", finish_resumed=True)
        archive.put("d0-" + name, restart(name, "live"))
    subprocess.run(["./g7.sh", "run"], cwd=ROOT, check=True)
    archive.put("registered-verified", registered())


def followups(s, archive):
    TRIAL.load_runtime()
    if registered() != archive.get("registered-verified"):
        raise ValueError("D1 verification receipt missing or differs")
    cells = {c[0]: c for c in s["cells"]}
    failures = {}
    held = {}
    analyses = {}
    with tempfile.TemporaryDirectory(prefix="g7-campaign-config-") as tmp:

        def derived(name, obj):
            frozen = archive.put("config-" + name, obj)
            path = Path(tmp) / (name + ".json")
            path.write_bytes(wire(frozen))
            return path

        def run_cell(key, config=None, override_split=None, override_variant=None):
            _, stage, split, variant, profile = cells[key]
            split = override_split or split
            variant = override_variant or variant
            args = [stage, "--split", split, "--config", config or CFG / (profile + ".json")]
            if variant:
                args += ["--variant", variant]
            cli("run", *args)
            report = cli("analyze", *args, "--publish")
            if report["complete"] != report["planned"] or not report["planned"]:
                raise ValueError(f"Incomplete cohort for {key}")
            outputs = cli("plan", *args)["outputs"]
            analyses["/".join((key, split, variant or "base"))] = dict(
                planned=report["planned"],
                complete=report["complete"],
                attempts=report.get("attempts"),
                contrasts=report.get("contrasts"),
                intervals=report.get("intervals"),
                adoption=report.get("adoption"),
                confirmation_intervals=report.get("confirmation_intervals"),
                published=[str(Path(p) / "analysis" / (digest(report) + ".json")) for p in outputs],
                report_sha256=digest(report),
            )
            return report

        def attempt(key, action):
            try:
                return action()
            except (OSError, ValueError, RuntimeError, AssertionError, KeyError, TypeError) as exc:
                failures[key] = str(exc)
                print(f"G7 {key} stopped: {exc}", file=sys.stderr, flush=True)
                return None

        def run_keys(keys):
            finished = [attempt(key, lambda: run_cell(key)) is not None for key in keys]
            return all(finished)

        ok = {}
        bridge = run_keys(["d2_bridge"])
        d2_base = bridge and run_keys(["d2_1s"])
        ok["D2"] = d2_base and run_keys(
            k for k in cells if k.startswith("d2_") and k not in ("d2_bridge", "d2_1s")
        )
        ok["D3"] = d2_base and run_keys(k for k in cells if k.startswith("d3_"))
        residual = s["conditional_residual"]
        held["D2-residual"] = "No registered same-departure paired gain labels."
        model_cfg = matrix_cfg = None
        fork_cfg = CFG / "forks.json"
        src_cfg = CFG / "d4_timing.json"

        def branch(split, arm, limit=None):
            args = [
                "branches",
                "--split",
                split,
                "--source-config",
                src_cfg,
                "--source-variant",
                "timing",
                "--config",
                fork_cfg,
                "--arm",
                arm,
            ]
            if limit is not None:
                args += ["--reference-limit", str(limit)]
            return cli(*args)

        def deferral():
            design = s["d5_forks"]
            paths = {}
            for which in ("development", "calibration"):
                data = branch(which, design["arm"])
                paths[which] = derived("forks-" + which, data)
            model = cli("fit", "deferral", paths["development"], "--penalty", design["penalty"])
            model_path = derived("d5-model", model)
            rule = cli(
                "calibrate",
                model_path,
                paths["calibration"],
                "--threshold",
                design["threshold"],
                "--multiplier",
                design["multiplier"],
            )
            return derived("d5-rule", rule)

        timing_ok = run_keys(("d4_timing_dev", "d4_timing_cal"))
        reference = None
        if timing_ok:
            ref = s["d4_reference"]
            reference = attempt(
                "d4-reference",
                lambda: archive.put(
                    "d4-reference", branch("development", ref["arm"], ref["reference_limit"])
                ),
            )
        ok["D4"] = timing_ok and run_keys(k for k in cells if k.startswith("d4_") and "timing" not in k)
        if reference is not None and ok["D4"]:
            labels = [
                r for group in reference["calls"] for call in group for r in call.get("residual_rows", [])
            ]
            gate = attempt("d4-residual-screen", lambda: residual_gate("shipment", labels, "D4", residual))
            if gate:
                archive.put("d4-residual-screen", gate)
                if gate["fitted"]:
                    cfg = derived("d4-residual", dict(read(CFG / "d4.json"), shipment_residual=gate["model"]))
                    attempt(
                        "d4-residual", lambda: run_cell("d4_wall_packing", cfg, override_variant="residual")
                    )
                else:
                    held["D4-residual"] = gate["status"]
        if timing_ok:
            model_cfg = attempt("d5-fit-calibrate", deferral)
        ok["D5"] = bool(
            model_cfg and attempt("d5_independent", lambda: run_cell("d5_independent", model_cfg))
        )
        if d2_base:
            edge = attempt("d6_edges", lambda: run_cell("d6_edges"))
            if edge:
                matrix_cfg = derived(
                    "d6-placements", dict(read(CFG / "d6.json"), placements=edge["placements"])
                )
        ok["D6"] = bool(
            matrix_cfg and attempt("d6_placements", lambda: run_cell("d6_placements", matrix_cfg))
        )

        for stage, ready in ok.items():
            if not ready:
                held[stage] = "incomplete prerequisite or failed stage"
                continue
            base = s["precision"]["discovery_sources"][stage]
            cfg = {"D5": model_cfg, "D6": matrix_cfg}.get(stage) or CFG / (cells[base][-1] + ".json")
            sizing = attempt(stage + "-precision", lambda: confirmation(stage, cfg))
            if sizing is None:
                continue
            archive.put(stage + "-precision", sizing)
            if not sizing.get("confirmation_n"):
                held[stage + "-confirmation"] = sizing
                continue
            contrasts = s["precision"]["contrasts"][stage]
            confirm_cfg = derived(
                stage + "-confirmation",
                dict(
                    read(cfg),
                    confirmation_n=sizing["confirmation_n"],
                    confirm_contrasts=contrasts,
                    **s["service_margins"],
                ),
            )
            attempt(stage + "-confirmation", lambda: run_cell(base, confirm_cfg, "confirmation"))

    status = dict(complete=ok, held=held, errors=failures, field_ledger=s["field_ledger"])
    archive.put("followup-status-" + digest(status)[:16], status)
    if failures:
        raise RuntimeError(json.dumps(failures))
    archive.put("followups-reviewed", dict(status, analyses=analyses))


if __name__ == "__main__":
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("scope", choices=("registered", "followups"))
    args = app.parse_args()
    os.chdir(ROOT)
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[k] = "1"
    try:
        s = spec()
        plans()
        archive = Archive(s)
        if args.scope == "registered":
            registered_trial(archive)
        else:
            followups(s, archive)
    except (OSError, ValueError, RuntimeError, AssertionError, subprocess.CalledProcessError) as exc:
        app.exit(1, f"G7: {exc}\n")
