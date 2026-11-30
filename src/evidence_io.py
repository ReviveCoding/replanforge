"""Publish completed bytes without replacing existing evidence."""
import argparse
import base64
import errno
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _windows_drive(path):
    """DrvFs aliases of E: can have different Linux device numbers."""
    dev = path.stat().st_dev
    number = f"{os.major(dev)}:{os.minor(dev)}"
    for entry in Path("/proc/self/mountinfo").read_text().splitlines():
        mount, backend = entry.split(" - ", 1)
        kind, source = backend.split()[:2]
        if mount.split()[2] == number and kind in ("9p", "drvfs") and source[1:2] == ":":
            return source[:2].upper()
    return None


def _volume(path):
    drive = _windows_drive(path)
    if drive:
        return drive
    dev = path.stat().st_dev
    disk = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}").resolve()
    return disk.parent if (disk / "partition").exists() else disk


def require_independent_volumes(local, mirror):
    if _volume(local) == _volume(mirror):
        raise ValueError(f"Local and mirror require independent volumes: {local} and {mirror}")


def _drvfs_move_new(temporary, path):
    # File.Move(source, destination) has no overwrite option in .NET Framework.
    # Both files are in the same directory, so this is a same-volume rename.
    directory = path.parent.resolve()
    if temporary.parent.resolve() != directory:
        raise ValueError("Native checkpoint publication requires a sibling temporary file")
    mapped = subprocess.run(["wslpath", "-w", str(directory)], capture_output=True, text=True)
    if mapped.returncode:
        raise OSError(errno.EOPNOTSUPP, f"Cannot map DrvFs directory: {mapped.stderr.strip()}", directory)
    parent = mapped.stdout.rstrip("\r\n")
    names = (temporary.name, path.name)
    if parent[:2].upper() != _windows_drive(path.parent) or any(
        any(char in name for char in '\\/:*?"<>|') or name.endswith((" ", ".")) for name in names
    ):
        raise ValueError(f"Ambiguous Windows checkpoint path: {path}")
    script = """
    $ErrorActionPreference = 'Stop'
    function ReadPath { [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::ReadLine())) }
    try { $src = ReadPath; $dst = ReadPath; [IO.File]::Move($src, $dst); exit 0 }
    catch {
        $errorCode = $_.Exception.GetBaseException().HResult -band 65535
        if ($errorCode -in 80, 183) { exit 73 }
        [Console]::Error.WriteLine($_.Exception.GetBaseException().Message); exit 1
    }
    """
    args = ["powershell.exe", "-NoProfile", "-NoLogo", "-NonInteractive", "-EncodedCommand",
            base64.b64encode(script.encode("utf-16le")).decode("ascii")]
    paths = [base64.b64encode((parent + "\\" + name).encode()).decode("ascii") for name in names]
    result = subprocess.run(args, input="\n".join(paths) + "\n", capture_output=True, text=True,
                            errors="replace")
    if result.returncode == 73:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), path)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise OSError(errno.EOPNOTSUPP, f"DrvFs native no-replace move unavailable ({result.returncode}): {detail}", path)


def _verify_existing(path, source):
    if not path.is_symlink() and path.is_file():
        source.seek(0)
        with path.open("rb") as existing:
            while True:
                block = source.read(1 << 20)
                if existing.read(1 << 20) != block:
                    break
                if not block:
                    return
    raise RuntimeError(f'Existing record differs at {path}')


def _install_new(temporary, path, *, restore_copy=False):
    try:
        os.link(temporary, path)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS) or sys.platform != "linux":
            raise
        # The WSL archive can be exFAT. Request an atomic no-replace rename
        # when the filesystem cannot create a hard link.
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, "renameat2", None)
        at_fdcwd, rename_noreplace = -100, 1
        if rename is not None:
            if rename(at_fdcwd, os.fsencode(temporary), at_fdcwd, os.fsencode(path), rename_noreplace) == 0:
                return
            error = ctypes.get_errno()
        else:
            error = errno.ENOSYS
        if error not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
            raise OSError(error, os.strerror(error), path)
        if not restore_copy:
            if _windows_drive(path.parent):
                return _drvfs_move_new(temporary, path)
            raise OSError(error, os.strerror(error), path)
        # WSL 9p can lack both operations. Only pinned restore inputs allow
        # this path. An interrupted copy must fail the next integrity check.
        with temporary.open("rb") as data, path.open("xb") as dest:
            shutil.copyfileobj(data, dest)
            dest.flush()
            os.fsync(dest.fileno())


def _publish_stream(path, source, *, restore_copy=False):
    path = Path(path)
    if path.exists() or path.is_symlink():
        _verify_existing(path, source)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            shutil.copyfileobj(source, out)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            try:
                _install_new(temporary, path, restore_copy=restore_copy)
            except FileExistsError:
                _verify_existing(path, source)
        finally:
            temporary.unlink(missing_ok=True)


def write_once(path, content):
    with io.BytesIO(content) as source:
        _publish_stream(path, source)


def copy_checked(origin, destination):
    with Path(origin).open("rb") as source:
        _publish_stream(destination, source, restore_copy=True)


def probe_result_stores(local, mirror):
    """Exercise the same installation primitive in each configured filesystem."""
    local, mirror = Path(local).resolve(), Path(mirror).resolve()
    if local == mirror or local in mirror.parents or mirror in local.parents:
        raise ValueError("Local and mirror destinations must be separate directories")
    if (local.exists() and mirror.exists() and local.samefile(mirror)) or (
            local.name == mirror.name and local.parent.is_dir() and mirror.parent.is_dir()
            and local.parent.samefile(mirror.parent)):
        raise ValueError("Local and mirror destinations refer to the same directory")
    parents = [p if p.exists() else p.parent for p in (local, mirror)]
    if all(p.is_dir() for p in parents):
        require_independent_volumes(*parents)
    for destination in (local, mirror):
        parent = destination if destination.exists() else destination.parent
        try:
            with tempfile.TemporaryDirectory(prefix=".g7-probe-", dir=parent) as stage:
                target = Path(stage) / "checkpoint"
                write_once(target, b"first")
                competitor = Path(stage) / "competitor"
                competitor.write_bytes(b"second")
                try:
                    _install_new(competitor, target)
                except FileExistsError:
                    pass
                else:
                    raise RuntimeError(f"Store replaced an existing checkpoint at {parent}")
                _verify_existing(target, io.BytesIO(b"first"))
        except OSError as exc:
            raise RuntimeError(f"Result store cannot publish immutable checkpoints at {parent}: {exc}") from exc


def fresh_destinations(destinations):
    paths = [Path(p).absolute() for p in destinations]
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError('Output destinations must be distinct')
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Use a new output directory: {path}')
    return paths


def publish_outputs(outputs, destinations):
    """Reserve fresh directories only after all producers have succeeded."""
    paths = fresh_destinations(destinations)
    for name in outputs:
        if Path(name).name != name or name in ('', '.', '..'):
            raise ValueError(f'Unsafe output name: {name}')
    for path in paths:
        path.mkdir(parents=True, exist_ok=False)
    for path in paths:
        for name, content in outputs.items():
            write_once(path / name, content)


def run_receipts(commands, destinations):
    fresh_destinations(destinations)
    outputs = {name: subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
               for name, command in commands.items()}
    publish_outputs(outputs, destinations)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('archive_output_dir', type=Path)
    args = parser.parse_args()
    run_receipts({'published.json': [sys.executable, '-B', 'kit/check_results.py', 'records', '--verify'],
                  'readiness.json': ['./g7.sh', 'verify']},
                 [args.output_dir, args.archive_output_dir])
