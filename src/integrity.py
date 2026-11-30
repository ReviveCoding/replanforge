"""Verify the release inventory and optional independently archived reference package."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re

PROJECT = Path(__file__).resolve().parents[1]
HISTORICAL_RECEIPT = 'c4fcff57e889650d2de409786de705b6c8d8c3e2b0f4deeceb8a1cc88900221b'
BASELINE = {'G7_Reproduction_Kit_EN.zip': 'e9eca8eb993f617eeddc43431e35cc415f32157e6a8604a86b98eb98ffdb8762',
            'G7_Reproduction_Guide_EN.md': 'a1258e3912ea058b57ad2f53243cb4c6fc92899a10d81dc54395cbc0e6f0fb93'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked_file(root, name):
    path = root / name
    if any(p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents):
        raise ValueError(f'Symlink in manifest path: {name}')
    if not path.is_file():
        raise ValueError(f'Integrity check failed: {name}')
    return path


def verify_manifest(root, receipt):
    root = Path(root).resolve()
    seen = set()
    for line in Path(receipt).read_text().splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        if not match:
            raise ValueError('Malformed checksum entry')
        expected, name = match.groups()
        relative = PurePosixPath(name)
        if (relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name
                or relative.as_posix() != name or name in ('.', '') or name in seen):
            raise ValueError(f'Unsafe or duplicate manifest path: {name}')
        seen.add(name)
        path = checked_file(root, name)
        if digest(path) != expected:
            raise ValueError(f'Integrity check failed: {name}')
    if not seen:
        raise ValueError('Empty manifest')
    return len(seen)


def verify_historical(root):
    root = Path(root).resolve()
    receipt = checked_file(root, 'handoff.sha256')
    if digest(receipt) != HISTORICAL_RECEIPT:
        raise ValueError('Unexpected historical handoff receipt')
    count = verify_manifest(root, receipt)
    for name, expected in BASELINE.items():
        if digest(checked_file(root, 'baseline/' + name)) != expected:
            raise ValueError(f'Unexpected audited baseline: {name}')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=PROJECT)
    parser.add_argument('--historical-package', type=Path)
    args = parser.parse_args()
    try:
        count = verify_manifest(args.workspace, args.workspace / 'reference/source.sha256')
        print(f'Release inventory: {count} entries verified.')
        if args.historical_package:
            count = verify_historical(args.historical_package)
            print(f'Historical package: {count} handoff entries and both pinned baselines verified.')
        else:
            print('Historical full package: not checked; supply --historical-package PATH.')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Verification failed: {exc}\n')


if __name__ == '__main__':
    main()
