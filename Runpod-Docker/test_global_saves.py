"""Exercise Python's actual cross-device move fallback on a simulated mount."""

from contextlib import chdir
import errno
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from global_volume import sitecustomize


class GlobalSaveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        workspace = self.root / "workspace"
        (workspace / "outputs").mkdir(parents=True)
        (self.root / "outputs").symlink_to(workspace / "outputs")
        self.src = self.root / "wangp_stream_example.mp4"
        self.src.write_bytes(b"video bytes")
        self.dest = self.root / "outputs" / "video [1].mp4"
        self.addCleanup(setattr, shutil, "copystat", shutil.copystat)
        self.workspace = workspace

    def test_cross_device_move(self):
        with patch("os.rename", side_effect=OSError(errno.EXDEV, "different devices")), \
             patch("os.utime", side_effect=PermissionError(errno.EPERM, "denied")) as utime:
            # Reproduce the original failure after copyfile has succeeded.
            with self.assertRaises(PermissionError):
                shutil.move(self.src, self.dest)
            self.assertTrue(self.src.exists())
            sitecustomize.install(self.workspace)
            with chdir(self.root):
                shutil.move(self.src, self.dest.relative_to(self.root))
            self.assertEqual(utime.call_count, 1)
        self.assertFalse(self.src.exists())
        self.assertEqual(self.dest.read_bytes(), b"video bytes")

    def test_failed_write_preserves_source(self):
        sitecustomize.install(self.workspace)
        with patch("os.rename", side_effect=OSError(errno.EXDEV, "different devices")), \
             patch("shutil.copyfile", side_effect=OSError(errno.ENOSPC, "full")):
            with self.assertRaises(OSError) as error:
                shutil.move(self.src, self.dest)
        self.assertEqual(error.exception.errno, errno.ENOSPC)
        self.assertTrue(self.src.exists())

    def test_local_metadata_errors_still_propagate(self):
        sitecustomize.install(self.workspace)
        with patch("os.utime", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                shutil.copy2(self.src, self.root / "workspace-local.mp4")

    def test_checkpoint_finalization(self):
        original = Mock()
        hub = SimpleNamespace(_chmod_and_move=original)
        sitecustomize.install_hub_moves(self.workspace, hub)
        (self.workspace / "ckpts").mkdir()
        (self.root / "ckpts").symlink_to(self.workspace / "ckpts")
        with chdir(self.root):
            src = Path("ckpts/.cache/huggingface/download/vidu_s3/model.incomplete")
            src.parent.mkdir(parents=True)
            dst = Path("ckpts/vidu_s3/model.safetensors")
            dst.parent.mkdir()
            src.write_bytes(b"weights")
            with patch("os.chmod", side_effect=PermissionError) as chmod:
                hub._chmod_and_move(src, dst)
                chmod.assert_not_called()
            original.assert_not_called()
            self.assertEqual(dst.read_bytes(), b"weights")
            self.assertFalse(src.exists())
            with self.assertRaises(FileNotFoundError):
                hub._chmod_and_move(src, dst)
            hub._chmod_and_move(self.src, self.root / "local")
            original.assert_called_once_with(self.src, self.root / "local")

    def test_wgp_startup_scope(self):
        for script, mode, expected in (("wgp.py", "true", "sitecustomize"),
                                       ("wgp.py", "false", "shutil"),
                                       ("other.py", "true", "shutil")):
            entry = self.root / script
            entry.write_text("import shutil; print(shutil.copystat.__module__)")
            env = dict(os.environ, WAN2GP_GLOBAL_STORAGE=mode,
                       PYTHONPATH=str(Path(__file__).parent / "global_volume"))
            result = subprocess.check_output([sys.executable, "-B", str(entry)], env=env, text=True)
            self.assertEqual(result.strip(), expected)
