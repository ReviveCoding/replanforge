"""Score a candidate schedule change or replay the frozen recourse trial."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "records/learned"
sys.path.insert(0, str(STUDY))
import trial_core as core
from scenarios import make

OUTPUTS = ("total_hat", "focal_hat", "peer_hat", "prob", "expected")


def checked(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path.name}")


def replay(path, model):
    spec = json.loads((ROOT / "reference/evidence.json").read_bytes())
    checked(path, spec["sha256"])
    scores = {}
    choices = 0
    blocks = 0
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name == "records/learned/analysis/candidate_outcomes.csv":
                with archive.extractfile(member) as data:
                    reference = list(csv.DictReader(io.StringIO(data.read().decode())))
            if not member.name.startswith("records/learned/blocks/") or not member.isfile():
                continue
            with archive.extractfile(member) as data:
                block = json.loads(gzip.decompress(data.read()))
            blocks += 1
            saved = block["measured"]["simple"]["records"]
            states = {s["call"]: s for s in block["one_change"]}
            load, seed = block["load"], block["seed"]

            def issue(plant, scope, index):
                raw = dict(saved[index]["base"])
                raw["compute_wall_s"] = saved[index]["wall"]
                options = core.candidates(plant, raw)
                if options:
                    state = states.pop(index)
                    pick = core.choose_rows(options, "learned", model, load, seed, index)
                    if state["learned"] != (pick["kind"] if pick else "hold"):
                        raise ValueError(f"Action mismatch for {load}/{seed}/{index}")
                    for opt in options:
                        tag = opt["kind"] if opt["representative"] else "additional"
                        scores[load, seed, index, tag] = core.predictions(opt, model)
                return raw

            core.steps(core.Plant(make(load, seed)), core.HORIZON, "affected", 1.,
                       issue=issue, validator=core.return_plan)
            if states:
                raise ValueError("Incomplete replay")
            choices += len(block["one_change"])
    if (blocks, choices, len(scores), len(reference)) != (704, 532, 818, 818):
        raise ValueError("Incomplete cohort")
    errors = []
    for row in reference:
        values = scores.pop((row["load"], int(row["seed"]), int(row["call"]), row["key"]))
        for key, value in zip(OUTPUTS, values):
            target = float(row[key])
            if not math.isclose(target, value, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"{key} differs for seed {row['seed']}")
            errors.append(abs(value - target))
    print(f"{blocks} scenarios, {choices} choices, {len(errors)} scores, max error {max(errors):.3g}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=STUDY / "frozen_model.json")
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replay", type=Path)
    modes.add_argument("--input", type=Path)
    modes.add_argument("--example", action="store_true")
    args = cli.parse_args()
    checked(args.weights, json.loads((STUDY / "trial_freeze.json").read_bytes())["sha256"]["frozen_model.json"])
    model = json.loads(args.weights.read_bytes())
    keys = sorted({key for part in model.values() for key in part.get("names", [])}
                  | {"projected_total", "focal_proj", "peer_proj"})
    if args.replay:
        replay(args.replay, model)
    elif args.example:
        print(json.dumps({"weight": 1, "x": dict.fromkeys(keys, 0.)}))
    else:
        record = json.loads(args.input.read_text(encoding="utf8"))
        if record["weight"] not in (1, 2) or not all(math.isfinite(record["x"][k]) for k in keys):
            cli.error("Expected weight 1 or 2 and finite candidate features")
        print(json.dumps(dict(zip(OUTPUTS, core.predictions(record, model))), allow_nan=False))


if __name__ == "__main__":
    main()
