"""Build a new, independently writable run directory; archived measurements remain in the extracted releases."""
import argparse
from pathlib import Path
import shutil

CHOICES = ("scope","adaptive","pair","displaced","learned","refit","labels","forward","pilot")

def copy(source, destination, name):
    src = source/name
    dst = destination/name
    dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_dir():
        shutil.copytree(src,dst,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    else:
        shutil.copyfile(src,dst)

def prepare(work, mode, destination):
    source_stage = {"refit":"learned","labels":"learned","pilot":"forward"}.get(mode,mode)
    source = work/source_stage
    if not source.is_dir() or not (work/"forward/engine/frozen_model.json").is_file():
        raise SystemExit("Choose the records directory from the release checkout.")
    if destination == work or work in destination.parents:
        raise SystemExit("Choose a run directory outside the extracted evidence tree.")
    if destination.exists():
        raise SystemExit(f"Use a new run directory: {destination}")
    destination.mkdir(parents=True)
    for path in sorted(source.glob("*.py")):
        copy(source,destination,path.name)
    names = {
        "scope":["protocol.json"],
        "adaptive":["protocol.json","adaptive_protocol.json"],
        "pair":["baseline","design.json"],
        "displaced":["upstream","design.json"],
        "learned":["source","design_trial.json","frozen_model.json","development","oof.json.gz",
                   "development_audit.json","development_summary.json","guard_control_frequencies.json"],
        "refit":["source","design_trial.json","development"],
        "labels":["source","design_trial.json"],
        "forward":["engine","data","requirements.txt","design/protocol.json","design/frequency.json",
                   "design/shop_protocol.json","design/matched_protocol.json","design/capacity_frequency.json",
                   "design/repeat_protocol.json","design/nomination.json","results/pilot"],
        "pilot":["engine","data","requirements.txt","design/protocol.json","design/frequency.json"],
    }
    for name in names[mode]:
        copy(source,destination,name)
    print(f"Prepared {mode} at {destination}")
    if mode in ("learned","labels"):
        print(f"Historical development records for audit: {work/'displaced/results'}")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("stage",choices=CHOICES)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    prepare(args.work.resolve(),args.stage,args.destination.resolve())
