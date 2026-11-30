"""Extract just the required historical tapes, retaining the original zip for integrity."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import shutil

root=Path(__file__).resolve().parent
archive=root/"prior/G7_Displaced_Job_Evidence.zip"
expected="83ceb979d43de9657458127e809966e59782e1a5b010784c442f50247d9ec3de"
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
with ZipFile(archive) as z:
    names=z.namelist()
    marker=next(n for n in names if n.endswith("results/matched_calls.csv"))
    prefix=marker[:-len("results/matched_calls.csv")]
    for name in names:
        if not name.startswith(prefix+"results/"):continue
        relative=name[len(prefix):]
        if relative=="results/matched_calls.csv" or relative.startswith(("results/blocks/","results/synchronized_cache/")):
            path=root/"prior"/"recovered"/relative
            if name.endswith("/"):continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,path.open("wb") as dest:shutil.copyfileobj(src,dest)
