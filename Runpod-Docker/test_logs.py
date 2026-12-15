import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mirror_logs


class LogTests(unittest.TestCase):
    def test_global_logs(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            local = Path(tmp) / "local"
            workspace = Path(tmp) / "workspace"
            local.mkdir()
            workspace.mkdir()
            with patch.multiple(mirror_logs, LOCAL=local, WORKSPACE=workspace, MAX_BYTES=16):
                with patch("signal.signal"), patch("threading.Event") as event:
                    event.return_value.is_set.return_value = True
                    mirror_logs.main()
                for name in ("wan2gp.log", "supervisord.log"):
                    source = local / name
                    dest = workspace / name
                    self.assertEqual(dest.read_bytes(), b"")
                    source.write_bytes(b"first\n")
                    with patch.object(Path, "open", side_effect=PermissionError):
                        with self.assertRaises(PermissionError):
                            mirror_logs.mirror(name)
                    mirror_logs.mirror(name)
                    mirror_logs.mirror(name)
                    with dest.open("rb") as tail:
                        self.assertEqual(tail.read(), b"first\n")
                        with source.open("ab") as out:
                            out.write(b"second\n")
                        source.rename(local / (name + ".1"))
                        source.write_bytes(b"third\n")
                        mirror_logs.mirror(name)
                        self.assertEqual(tail.read(), b"second\nthird\n")
                    with source.open("ab") as out:
                        out.write(b"fourth\n")
                    mirror_logs.mirror(name)
                    self.assertEqual(dest.read_bytes(), b"fourth\n")
