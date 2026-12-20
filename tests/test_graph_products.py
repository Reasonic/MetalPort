"""Guarded matrix inference should retain the same rank, dtype and reduction order."""

import unittest
import torch
from metalport.graph import capture_with_backend


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class Products(unittest.TestCase):
    @torch.inference_mode()
    def test_shapes(self):
        for fn, shapes in (
            (torch.matmul, ((3, 4, 5, 6), (1, 4, 6, 8))),
            (torch.mm, ((4, 5), (5, 7))),
            (torch.bmm, ((2, 4, 5), (2, 5, 7))),
            (torch.mv, ((4, 5), (5,))),
            (torch.addmm, ((7,), (4, 5), (5, 7))),
            (torch.baddbmm, ((2, 4, 7), (2, 4, 5), (2, 5, 7))),
            (torch.addmv, ((4,), (4, 5), (5,))),
            (torch.outer, ((4,), (5,))),
            (torch.dot, ((5,), (5,))),
        ):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                with self.subTest(op=fn.__name__, dtype=dtype):
                    xs = [torch.randn(s, device="mps", dtype=dtype) for s in shapes]
                    graph, y = capture_with_backend("aten", fn, *xs)
                    ptr = y.data_ptr()
                    for _ in range(3):
                        xs[-1].normal_()
                        graph.replay()
                        self.assertEqual(y.data_ptr(), ptr)
                        self.assertEqual(y.dtype, dtype)
                        self.assertTrue(torch.equal(y, fn(*xs)))
