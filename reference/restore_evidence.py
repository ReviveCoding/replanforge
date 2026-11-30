"""Restore the checksum-verified release evidence without replacing existing observations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evidence_io import write_once


def restore(archive):
    spec = json.loads((ROOT / "reference/evidence.json").read_text())
    seen = set()
    counts = Counter()
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Evidence archive checksum differs from the release")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|gz") as contents:
            for member in contents:
                path = PurePosixPath(member.name)
                if (not member.isfile() or path.as_posix() != member.name or len(path.parts) < 3
                        or path.parts[0] != "records" or path.parts[1] not in spec["files_by_study"]
                        or ".." in path.parts or path.suffix not in (".csv", ".gz") or path in seen):
                    raise ValueError(f"Unexpected evidence member {member.name!r}")
                seen.add(path)
                destination = ROOT / path
                if any(parent.is_symlink() for parent in (destination, *destination.parents) if parent != ROOT and ROOT in parent.parents):
                    raise ValueError(f"Symlink in destination {path}")
                with contents.extractfile(member) as item:
                    write_once(destination, item.read())
                counts[path.parts[1]] += 1
    if dict(counts) != spec["files_by_study"] or len(seen) != spec["members"]:
        raise ValueError("Evidence inventory differs from the release")
    print(f"Verified {len(seen)} files across {len(counts)} historical studies.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    restore(parser.parse_args().archive)
