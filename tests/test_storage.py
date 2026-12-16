"""Single-device CUDA checkpoint callbacks, including tensor storage aliasing."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from metalport.compat import run_script
from metalport.runtime import Unsupported


class StorageTests(unittest.TestCase):
    def run_project(self, code, placement, device="cpu"):
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory) / "main.py"
            entry.write_text("import torch\n" + code)
            return run_script(entry, [], device, placement=placement)

    def test_checkpoint_callback(self):
        original = torch.cuda.current_device
        for device in (["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]):
            for placement in ("dynamic", "source"):
                with self.subTest(device=device, placement=placement):
                    report = self.run_project("""
from torch.cuda import current_device as ordinal
import io
idx = ordinal()
assert type(idx) is int and idx == 0
assert not torch.cuda.is_available()
for legacy in (False, True):
    buffer = io.BytesIO()
    x = torch.arange(14, dtype=torch.float32)
    torch.save((x, x[2:7]), buffer, _use_new_zipfile_serialization=not legacy)
    buffer.seek(0)
    tags = []
    def move(storage, tag):
        tags.append(tag)
        return storage.cuda(idx, non_blocking=False)
    a, b = torch.load(buffer, map_location=move, weights_only=True)
    assert tags == ['cpu']
    assert a.device.type == '""" + device + """'
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    torch.testing.assert_close(a.cpu(), x)
    torch.testing.assert_close(b.cpu(), x[2:7])
""", placement, device)
                    self.assertEqual(report["calls"]["current_device/single"], 1)
                    self.assertEqual(report["calls"]["storage.cuda"], 2)
                    self.assertIs(torch.cuda.current_device, original)

    def test_invalid_index_and_live_cuda(self):
        for placement in ("dynamic", "source"):
            with self.assertRaises(Unsupported):
                self.run_project("torch.ones(1).untyped_storage().cuda(1)", placement)
            with patch("torch.cuda.is_initialized", return_value=True), self.assertRaises(Unsupported):
                self.run_project("torch.cuda.current_device()", placement)

    def test_unrelated_calls(self):
        for placement in ("dynamic", "source"):
            report = self.run_project("""
class Object:
    def cuda(self, device):
        return device
assert Object().cuda(7) == 7
from torch.cuda import current_device
current_device = lambda: 17
assert current_device() == 17
""", placement)
            self.assertNotIn("current_device/single", report["calls"])
            self.assertNotIn("storage.cuda", report["calls"])
