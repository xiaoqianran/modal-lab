"""Offline wheel reuse across separately deployable 3D workers; no Modal or GPU."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

APPS = (
    ("005-v2-pixal3d-l40s", "_install_sm89_wheels"),
    ("005-v3-pixal3d-pro6000", "_install_sm120_wheels"),
    ("021-trellis2", "_install_wheels"),
)
ROOT = Path(__file__).resolve().parents[1]


def bind_install(exp, fn, root):
    spec = importlib.util.spec_from_file_location("lab_wheel_test", ROOT / exp / "app.py")
    app = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modal=MagicMock()):
        spec.loader.exec_module(app)
    if exp == "021-trellis2":
        return lambda: getattr(app, fn)(root)
    app._wheel_cache_dir = lambda: root
    return getattr(app, fn)


class TestWarmInstall(unittest.TestCase):
    def test_container_and_wheel_set_lifecycle(self):
        for exp, fn in APPS:
            with self.subTest(exp=exp), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                wheel = root / "example-1-py3-none-any.whl"
                wheel.write_bytes(b"first")
                with patch.object(subprocess, "check_call") as pip:
                    install = bind_install(exp, fn, root)
                    self.assertEqual(install(), [wheel.name])
                    self.assertEqual(install(), [wheel.name])
                    self.assertEqual(pip.call_count, 1)
                    self.assertIn("--force-reinstall", pip.call_args.args[0])
                    self.assertIn("--no-deps", pip.call_args.args[0])
                    wheel.write_bytes(b"new build")
                    pip.side_effect = subprocess.CalledProcessError(1, "pip")
                    with self.assertRaises(subprocess.CalledProcessError):
                        install()
                    pip.side_effect = None
                    install()
                    self.assertEqual(pip.call_count, 3)
                    bind_install(exp, fn, root)()  # fresh worker; same wheel files
                    self.assertEqual(pip.call_count, 4)
                    wheel.unlink()
                    with self.assertRaises(RuntimeError):
                        install()


if __name__ == "__main__":
    unittest.main()
