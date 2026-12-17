"""Exercise packed lengths independently of scalar packing thresholds."""

import importlib.util
import shutil
import unittest
import torch
from metalport.compiler import cuda
from metalport.runtime import Unsupported


@unittest.skipUnless(
    shutil.which("clang++")
    and importlib.util.find_spec("llvmlite")
    and torch.backends.mps.is_available(),
    "requires MPS and Clang",
)
class Metadata(unittest.TestCase):
    @torch.inference_mode()
    def test_large_write_set(self):
        for count in (9, 10, 14, 17):
            params = ",".join(f"float *y{i}" for i in range(count))
            stores = "".join(f"y{i}[j]=scale*{i}+j;" for i in range(count))
            source = (
                'extern "C" __global__ void apply(int n,float scale,int offset,'
                + params
                + "){int j=threadIdx.x+offset; if(j<n){"
                + stores
                + "}}"
            )
            if count == 17:
                with self.assertRaisesRegex(Unsupported, "Unsupported launch ABI"):
                    cuda(source, "apply")
                continue
            op = cuda(source, "apply")
            self.assertEqual(op.packed_sizes, count >= 10)
            outputs = [torch.zeros(7, device="mps") for i in range(count)]
            op.launch((1,), (7,), [7, 1.5, 0, *outputs], full=True)
            for i, y in enumerate(outputs):
                torch.testing.assert_close(y.cpu(), torch.arange(7) + 1.5 * i)
            prior = [y.clone() for y in outputs]
            with self.assertRaisesRegex(Unsupported, "out of bounds"):
                op.launch((1,), (7,), [7, 2.0, 0, *outputs[:-1], outputs[-1][:6]])
            for a, b in zip(prior, outputs):
                torch.testing.assert_close(a, b)
