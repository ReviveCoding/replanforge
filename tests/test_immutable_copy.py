"""Exercise the installer entry point with synthetic trust anchors and runtime stubs."""
import ctypes
import errno
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import evidence_io


class RestoreCopyTests(unittest.TestCase):
    def test_9p_restore_uses_exclusive_create(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, dest = root / "original", root / "restored"
            source.write_bytes(b"historical")
            def unsupported_rename(*args):
                ctypes.set_errno(errno.EINVAL)
                return -1
            with patch.object(os, "link", side_effect=OSError(errno.EPERM, "9p")), \
                 patch("ctypes.CDLL") as lib:
                lib.return_value.renameat2.side_effect = unsupported_rename
                evidence_io.copy_checked(source, dest)
                self.assertEqual(dest.read_bytes(), source.read_bytes())
                dest.write_bytes(b"concurrent")
                with self.assertRaises(FileExistsError):
                    evidence_io._install_new(source, dest, restore_copy=True)
                self.assertEqual(dest.read_bytes(), b"concurrent")
                with self.assertRaises(OSError):
                    evidence_io.write_once(root / "checkpoint", b"complete")
                self.assertFalse((root / "checkpoint").exists())

    def test_filesystem_without_hard_links(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, dest = root / "original", root / "restored"
            source.write_bytes(b"historical")
            with patch.object(os, "link", side_effect=OSError(errno.EOPNOTSUPP, "fixture")):
                evidence_io.copy_checked(source, dest)
                self.assertEqual(dest.read_bytes(), b"historical")
                with self.assertRaises(FileExistsError):
                    evidence_io._install_new(source, dest)
                self.assertTrue(source.exists())


    def test_copy_race_preserves_winner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, dest = root / "original", root / "restored"
            source.write_bytes(b"historical")
            link = os.link
            def competing_write(temp, target):
                target.write_bytes(b"concurrent")
                link(temp, target)
            with patch.object(os, "link", side_effect=competing_write), self.assertRaises(RuntimeError):
                evidence_io.copy_checked(source, dest)
            self.assertEqual(dest.read_bytes(), b"concurrent")
            self.assertEqual(set(root.iterdir()), {source, dest})
            other = root / "second"
            evidence_io.copy_checked(source, other)
            evidence_io.copy_checked(source, other)
            self.assertEqual(other.read_bytes(), b"historical")

