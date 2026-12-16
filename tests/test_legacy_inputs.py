"""Legacy tensor type strings and optional exact NumPy input conversion."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from metalport.compat import run_script
from metalport.placement import _exact_float_input
from metalport.runtime import Unsupported


class LegacyInputs(unittest.TestCase):
    def project(self, code, mode, device="cpu", exact=False):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "main.py"
            p.write_text("import torch, numpy as np\n" + code)
            return run_script(p, [], device, placement=mode, exact_fp32_inputs=exact)

    def test_legacy_type_names(self):
        for mode in ("dynamic", "source"):
            result = self.project("""
x = torch.arange(4)
y = x.type('torch.cuda.FloatTensor', non_blocking=True)
assert y.dtype == torch.float32 and y.device.type == 'cpu'
assert torch.equal(y.type(dtype='torch.cuda.LongTensor'), x)
assert y.type() == 'torch.FloatTensor'
assert y.type(torch.float64).dtype == torch.float64
assert y.type('torch.FloatTensor') is y
assert y.type('torch.cuda.FloatTensor') is y
""", mode)
            self.assertEqual(result["calls"]["tensor.type/device"], 3)

    def test_unrelated_types(self):
        for mode in ("dynamic", "source"):
            result = self.project("""
class Record:
    def type(self, name):
        return name
assert Record().type('torch.cuda.FloatTensor') == 'torch.cuda.FloatTensor'
assert torch.tensor(1).type('torch.IntTensor').dtype == torch.int32
""", mode)
            self.assertNotIn("tensor.type/device", result["calls"])
            with self.assertRaises((TypeError, ValueError, RuntimeError)):
                self.project("torch.zeros(1).type('torch.cuda.NotARealTensor')", mode)

    def test_exact_numpy_values(self):
        x = np.array([0., -0., 1.5, -16., 2.**24])[::1]
        y = _exact_float_input(x)
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_array_equal(y.astype(np.float64).view(np.uint64), x.view(np.uint64))
        self.assertIsNone(_exact_float_input(x[::-1]))
        self.assertIsNone(_exact_float_input(y))
        self.assertIsNone(_exact_float_input(torch.tensor(0.1, dtype=torch.float64)))
        for number in (np.nan, np.inf, -np.inf, 2.**24+1, 0.1, 1.e300, 1.e-260):
            with self.assertRaises(Unsupported):
                _exact_float_input(np.array([number]))

    def test_explicit_cpu_preserved(self):
        for mode in ("dynamic", "source"):
            row = self.project("""
a = np.array([0.1])
assert torch.tensor(a, device='cpu').dtype == torch.float64
assert torch.as_tensor(a, device='cuda').dtype == torch.float64
""", mode, exact=True)
            self.assertNotIn("input/exact_fp32", row["calls"])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    def test_mps_type_round_trip(self):
        for mode in ("dynamic", "source"):
            row = self.project("""
x = torch.ones(4).cuda()
grid = torch.arange(4).type(x.type())
assert grid.dtype == x.dtype and grid.device == x.device
assert torch.equal(grid.cpu(), torch.arange(4, dtype=torch.float32))
assert x.type('torch.cuda.HalfTensor').dtype == torch.float16
""", mode, "mps")
            self.assertEqual(row["calls"]["tensor.type/device"], 2)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    def test_mps_input_scope(self):
        for mode in ("dynamic", "source"):
            row = self.project("""
a = np.array([1.5, -2.0])
x = torch.as_tensor(a, device='cuda')
y = torch.tensor(data=a, device=x.device)
assert x.is_mps and x.dtype == torch.float32 and torch.equal(x, y)
assert torch.as_tensor(a).dtype == torch.float64
assert torch.as_tensor(a, device='cpu').dtype == torch.float64
assert torch.as_tensor(a, device=x.device, dtype=torch.float32).dtype == torch.float32
""", mode, "mps", exact=True)
            self.assertEqual(row["calls"]["input/exact_fp32"], 2)
            with self.assertRaises(Unsupported):
                self.project("torch.as_tensor(np.array([0.1]), device='cuda')", mode, "mps", True)
            for explicit, exact in [("", False), (", dtype=torch.float64", True)]:
                with self.assertRaises((TypeError, RuntimeError)):
                    self.project("torch.as_tensor(np.array([1.]), device='cuda'" + explicit + ")",
                                 mode, "mps", exact)
