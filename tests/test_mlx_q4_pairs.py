"""Coverage, dispatch and numerical tests for the optional paired scheduler."""

from itertools import combinations_with_replacement
import importlib.util
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from metalport.mlx_q4_experts import routed_q4_swiglu
from metalport.mlx_q4_pairs import eligible


class PairScheduler(unittest.TestCase):
    def test_mapping(self):
        for experts in range(1, 7):
            for n in range(1, 11):
                for ids in combinations_with_replacement(range(experts), n):
                    starts = [None] * ((n + experts) // 2)
                    expect = []
                    for e in range(experts):
                        indices = [i for i, x in enumerate(ids) if x == e]
                        for i in indices[::2]:
                            dest = (i + e) // 2
                            self.assertIsNone(starts[dest])
                            starts[dest] = i
                    for i in starts:
                        if i is not None:
                            expect.append(i)
                            if i + 1 < n and ids[i + 1] == ids[i]:
                                expect.append(i + 1)
                    self.assertEqual(expect, list(range(n)))

    def test_eligibility(self):
        mx = SimpleNamespace(
            __version__="0.32.5",
            gpu=1,
            default_device=lambda: 1,
            device_info=lambda: dict(device_name="Apple M2"),
        )
        shape = (1024, 256, 2048, 512, 2048)
        self.assertTrue(eligible(mx, *shape))
        self.assertFalse(eligible(mx, *shape[:-1], 516))
        for i, bad in enumerate((1023, 257, 1984, 640, 2049)):
            args = list(shape)
            args[i] = bad
            self.assertFalse(eligible(mx, *args))
        self.assertFalse(eligible(mx, 2**28, 256, 2048, 512, 2048))
        self.assertFalse(eligible(mx, 16384, 4096, 8192, 8192, 8192))
        mx.device_info = lambda: dict(device_name="Apple M5")
        self.assertFalse(eligible(mx, *shape))
        mx.device_info = lambda: dict(device_name="Apple M2")
        mx.__version__ = "unverified"
        self.assertFalse(eligible(mx, *shape))


@unittest.skipUnless(
    os.getenv("METALPORT_TEST_Q4_MPS") == "1" and importlib.util.find_spec("mlx"),
    "Opt-in MLX GPU tests",
)
class PairMetal(unittest.TestCase):
    def test_synthetic(self):
        import mlx.core as mx
        import numpy as np
        from metalport.mlx_q4_pairs import _paired

        if not eligible(mx, 1024, 256, 2048, 512, 2048):
            self.skipTest("Requires validated M2 and MLX combination")
        rng = np.random.default_rng(4321)
        for ne, k, h, d, tokens, slots in [
            (5, 512, 512, 512, 343, 3),
            (1, 1024, 512, 1024, 1025, 1),
            (17, 1536, 1024, 1536, 213, 5),
            (4, 512, 512, 516, 257, 4),
            (4, 512, 512, 520, 257, 4),
            (3, 3072, 512, 3072, 259, 4),
        ]:

            def bank(rows, cols):
                mat = rng.standard_normal((ne, rows, cols), dtype=np.float32) * 0.03
                return mx.quantize(
                    mx.array(mat).astype(mx.bfloat16), group_size=64, bits=4
                )

            banks = bank(h, k), bank(h, k), bank(d, h)
            x = mx.array(rng.standard_normal((tokens, k + 1), dtype=np.float32)).astype(
                mx.bfloat16
            )[:, 1:]
            # Exercise odd runs, empty experts, duplicates and all slots on the last expert.
            ids = rng.integers(0, ne, (tokens, slots + 1), dtype=np.uint32)
            ids[ids == 0] = ne - 1
            for routes in (
                mx.array(ids)[:, 1:],
                mx.full((tokens, slots), ne - 1, dtype=mx.uint32),
            ):
                ref = routed_q4_swiglu(x, routes, *banks, reuse=True)
                with patch("metalport.mlx_q4_pairs._paired", wraps=_paired) as fn:
                    got = routed_q4_swiglu(x, routes, *banks, reuse=True, paired=True)
                    if d == 516:
                        fn.assert_not_called()
                    else:
                        fn.assert_called_once()
                self.assertEqual(got.shape, (tokens, slots, d))
                diff = mx.sum(ref.view(mx.uint16) != got.view(mx.uint16)).item()
                self.assertEqual(diff, 0, (ne, k, h, d, tokens, slots))
            with self.assertRaises(ValueError):
                routed_q4_swiglu(x, routes + 1, *banks, reuse=True, paired=True)
            with self.assertRaises(ValueError):
                routed_q4_swiglu(x, routes, *banks, paired=True)
            with patch("metalport.mlx_q4_pairs._paired") as fn:
                routed_q4_swiglu(x[:1], routes[:1], *banks, reuse=True, paired=True)
                fn.assert_not_called()
