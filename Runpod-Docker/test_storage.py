"""Run with python3 -B -m unittest discover -s Runpod-Docker."""

import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import storage


class StorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        paths = patch.multiple(storage, WORKSPACE=base / "workspace", LOCAL=base / "local",
                               RUNTIME=base / "runtime", SOURCE=base / "source")
        paths.start()
        self.addCleanup(paths.stop)
        storage.WORKSPACE.mkdir()
        storage.RUNTIME.symlink_to(storage.WORKSPACE)
        storage.SOURCE.mkdir()
        (storage.SOURCE / "wgp.py").write_text("seed")
        (storage.SOURCE / ".git").mkdir()
        self.app = storage.RUNTIME / "Wan2GP"

    def test_standard_restart(self):
        storage.prepare("auto")
        self.assertEqual(storage.RUNTIME.resolve(), storage.WORKSPACE)
        self.assertTrue((self.app / ".git").is_dir())
        (self.app / "wgp.py").write_text("live update")
        storage.prepare("standard")
        self.assertEqual((self.app / "wgp.py").read_text(), "live update")
        self.assertFalse(storage.LOCAL.exists())

    def test_global(self):
        old = storage.WORKSPACE / "Wan2GP"
        old.mkdir()
        (old / "wgp.py").write_text("partial")
        (storage.WORKSPACE / "config").mkdir()
        saved = storage.WORKSPACE / "config/wgp_config.json"
        saved.write_text('{"old": true}')
        with patch("os.chmod", side_effect=PermissionError(errno.EPERM, "denied")):
            storage.prepare("auto")
        self.assertEqual(storage.RUNTIME.resolve(), storage.LOCAL)
        self.assertEqual((self.app / "wgp.py").read_text(), "seed")
        self.assertEqual((old / "wgp.py").read_text(), "partial")
        current = self.app / "wgp_config.json"
        self.assertEqual(current.read_text(), saved.read_text())
        for name in ("ckpts", "loras", "outputs"):
            (self.app / name / "example").write_text("data")
            self.assertEqual((storage.WORKSPACE / name / "example").read_text(), "data")
        current.write_text('{"new": true}')
        storage.prepare("global")
        with patch("signal.signal"), patch("threading.Event") as event:
            event.return_value.is_set.return_value = True
            storage.sync_config()
        self.assertEqual(saved.read_text(), '{"new": true}')
        self.assertFalse(list(storage.WORKSPACE.glob(".wan2gp-probe-*")))

        # A replacement container must recover even after a truncated write.
        saved.write_text('{"new":')
        with patch.object(storage, "LOCAL", storage.LOCAL.with_name("replacement")):
            storage.prepare("global")
            self.assertEqual(current.read_text(), '{"new": true}')
            self.assertEqual((self.app / "ckpts/example").read_text(), "data")

    def test_ignored_chmod_and_overrides(self):
        with patch("os.chmod"):
            self.assertEqual(storage.storage_mode("auto"), "global")
            self.assertEqual(storage.storage_mode("standard"), "standard")
        with self.assertRaises(ValueError):
            storage.storage_mode("unknown")
        with patch("os.chmod", side_effect=OSError(errno.EIO, "IO error")):
            with self.assertRaises(OSError):
                storage.storage_mode("auto")
