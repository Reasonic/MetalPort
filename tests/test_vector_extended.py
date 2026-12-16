"""Additional checked vector plans. Exercise all programs, including the last one."""
import tempfile
import unittest
from pathlib import Path

import torch

from metalport.compat import prepare, transform
from metalport.runtime import Unsupported, session


BASE = """import triton
import triton.language as tl

@triton.jit
def f(src, a, b, n, B: tl.constexpr):
    p = tl.program_id(0)
    idx = tl.arange(0, B) + p * B
    valid = idx < n
    x = tl.load(idx + src, mask=valid, other=0)
"""
POINT = BASE + """    y = tl.where(x < 0, tl.maximum(x, -1), tl.minimum(x, 2))
    tl.store(a + idx, y, mask=valid)
    tl.store(idx + b, -x, mask=valid)
"""
SWAP = BASE.replace("src, a, b,", "src, a,") + """    y = tl.load(a + idx, mask=valid)
    tl.store(a + idx, x, mask=valid)
    tl.store(idx + src, y, mask=valid)
"""
SCAN = BASE + """    tile = tl.reshape(x.to(tl.float32), (4, 8))
    rows = tl.sum(tile, axis=1)
    z = tl.sum(rows, 0)
    values = tl.cumsum(tile, axis=0)
    flat = tl.reshape(values, (32,))
    tl.store(a + p, z)
    tl.store(idx + b, flat, mask=valid)
"""


class Extended(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"ext.py"

    def compile(self, src):
        self.path.write_text(src)
        self.assertEqual(prepare(self.path)["review_count"], 0)
        scope = {}
        exec(transform(self.path)[0], scope)
        return scope["f"]

    def run_cases(self, device):
        point, swap = self.compile(POINT), self.compile(SWAP)
        scans = [self.compile(SCAN), self.compile(SCAN.replace("tl.sum(rows, 0)", "tl.sum(tile)"))]
        with session(device):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for n in (1, 32, 67, 135):
                    ref = torch.arange(n).remainder(9).sub(4).to(dtype)
                    blocks = (n+31)//32
                    grid = (blocks,)
                    x = ref.to(device, copy=True)
                    a = x.new_full((n,), 99)
                    b = x.new_full((n+2,), 99)
                    point[grid](x, a, b[1:-1], n, 32)
                    torch.testing.assert_close(a.cpu(), ref.clamp(-1, 2))
                    torch.testing.assert_close(b[1:-1].cpu(), -ref)
                    tile = torch.nn.functional.pad(ref.float(), (0, -n%32)).view(blocks, 4, 8)
                    for scan in scans:
                        sums = x.new_full((blocks+2,), 99)
                        scan[grid](x, sums[1:-1], b[1:-1], n, 32)
                        torch.testing.assert_close(sums[1:-1].cpu(), tile.sum((1,2)).to(dtype))
                        torch.testing.assert_close(b[1:-1].cpu(), tile.cumsum(1).flatten()[:n].to(dtype))
                        self.assertTrue((sums.cpu()[[0,-1]] == 99).all())
                        self.assertTrue((b.cpu()[[0,-1]] == 99).all())
                    swap[grid](x, a, n, 32)
                    torch.testing.assert_close(a.cpu(), ref)
                    torch.testing.assert_close(x.cpu(), ref.clamp(-1, 2))

    def test_cpu(self):
        self.run_cases("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_mps(self):
        self.run_cases("mps")

    def test_rejections(self):
        for src in (POINT.replace("-x,", "tl.load(idx + src, mask=valid),"),
                    POINT.replace("idx + b", "idx + a"), POINT.replace("a + idx", "a + idx + 1"),
                    SCAN.replace("axis=1", "axis=2"), SCAN.replace("4, 8", "3, 8"),
                    SCAN.replace(", other=0", "")):
            self.path.write_text(src)
            self.assertGreater(prepare(self.path)["review_count"], 0)
        with session("cpu"):
            a = torch.full((8,), 42.)
            x = torch.ones_like(a)
            point = self.compile(POINT)
            for b in (a, x, a[:3]):
                with self.assertRaises(Unsupported):
                    point[(1,)](x, a, b, 8, 8)
            with self.assertRaises(Unsupported):
                self.compile(SCAN)[(1,)](x, a[:1], torch.empty_like(x), 8, 8)
            self.assertTrue((a == 42).all() and (x == 1).all())
