"""Optional end-to-end check of per-slot order against individual MLX products."""

import importlib.util
import os
import unittest

from metalport.mlx_q4_experts import routed_q4_swiglu, try_routed_q4_swiglu


@unittest.skipUnless(
    os.getenv("METALPORT_TEST_Q4_MPS") == "1" and importlib.util.find_spec("mlx"),
    "Opt-in MLX GPU tests",
)
class RoutedQ4Test(unittest.TestCase):
    def test_slot_mapping_and_errors(self):
        import mlx.core as mx

        def bank(rows, cols, offset):
            v = mx.arange(5 * rows * cols).reshape(5, rows, cols)
            data = (((v * 13 + v // 17 + offset) % 31 - 15) * 0.015625).astype(
                mx.bfloat16
            )
            return mx.quantize(data, group_size=64, bits=4)

        banks = bank(128, 64, 0), bank(128, 64, 2), bank(64, 128, 1)
        for n in (1, 85, 86, 157):
            x = (((mx.arange(n * 64).reshape(n, 64) % 41) - 20) * 0.03125).astype(
                mx.bfloat16
            )
            ids = mx.array([[i % 5, 3, (2 * i) % 5] for i in range(n)], dtype=mx.uint32)
            ref = routed_q4_swiglu(x, ids, *banks)
            got = routed_q4_swiglu(x, ids, *banks, reuse=True)
            trial = try_routed_q4_swiglu(x, ids, *banks)
            if n <= 85:
                self.assertIsNone(trial)
            else:
                self.assertTrue(
                    mx.array_equal(trial.view(mx.uint16), ref.view(mx.uint16)).item()
                )
            self.assertEqual(got.shape, (n, 3, 64))
            self.assertTrue(
                mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
            )

            # Compare one assignment outside the gather implementation.
            def proj(t, p):
                return mx.quantized_matmul(t, *(a[3] for a in p), group_size=64, bits=4)

            g = proj(x[:1], banks[0])
            y = proj(g * mx.sigmoid(g) * proj(x[:1], banks[1]), banks[2])
            self.assertTrue(
                mx.array_equal(y.view(mx.uint16), got[:1, 1, :].view(mx.uint16)).item()
            )
        for bad in (ids.astype(mx.int32), ids + 5, ids[:-1]):
            with self.assertRaises(ValueError):
                routed_q4_swiglu(x, bad, *banks, reuse=True)
        with self.assertRaises(ValueError):
            routed_q4_swiglu(x, ids, *banks[::-1])
