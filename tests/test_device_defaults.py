"""Exercise hardware defaults and host buffer handling without loading a GPU runtime."""
import argparse
import ctypes
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


class DeviceDefaultsTests(unittest.TestCase):
    def test_las2_default_and_legacy_auto_skip_device_discovery(self):
        class FakeTorch(types.ModuleType):
            def __getattr__(self, name):
                raise AssertionError(f"Unexpected torch.{name} access")

        with patch.dict(sys.modules, {"torch": FakeTorch("torch")}):
            with patch.object(sys, "path", [str(EXPERIMENTS / "stereo-calib"), *sys.path]):
                runner = runpy.run_path(str(EXPERIMENTS / "stereo-calib/examples/run_lite_stereo_rocm.py"))
                seen = {}

                def capture(parser):
                    seen.update(device=parser.get_default("device"), compile=parser.get_default("compile"))
                    raise SystemExit

                with patch.object(argparse.ArgumentParser, "parse_args", capture), self.assertRaises(SystemExit):
                    runner["main"]()
                self.assertEqual(seen, {"device": "cpu", "compile": False})

                with tempfile.TemporaryDirectory() as path:
                    missing = Path(path) / "missing.pth"
                    for kwargs in ({}, {"device": "auto"}):
                        with self.assertRaises(FileNotFoundError):
                            runner["StereoDepth"](Path(path), missing, 0.5, 192, **kwargs)

    def test_migraphx_copies_only_the_reported_host_tensor(self):
        runner = runpy.run_path(str(EXPERIMENTS / "FoundationStereo/migraphx_runner.py"))
        copy_output = runner["_copy_host_output"]
        storage = (ctypes.c_float * 4)(1, 2, 3, 4)
        dtype = np.dtype("float32")
        args = (ctypes.addressof(storage), ctypes.sizeof(storage), dtype)
        result = copy_output(*args, (2, 2), (4, 8))
        storage[0] = 99
        np.testing.assert_array_equal(result, [1, 3, 2, 4])
        with self.assertRaises(ValueError):
            copy_output(*args, (5,), (4,))
        self.assertEqual(copy_output(None, 0, dtype, (0,), (4,)).size, 0)


if __name__ == "__main__":
    unittest.main()
