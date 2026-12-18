"""No checkpoints required for the optional 4-bit Metal dispatch checks."""
import unittest
from unittest.mock import patch

try:
    import mlx.core as mx
except ModuleNotFoundError:
    mx = None


@unittest.skipIf(mx is None, "Install MLX to exercise 4-bit projections")
class Q4Tests(unittest.TestCase):
    def test_unsupported_stack_and_failed_probe(self):
        from metalport import mlx_q4
        with patch("metalport.mlx_rotary.supported", return_value=False), \
             patch.object(mlx_q4, "_probe") as probe:
            self.assertFalse(mlx_q4.available())
            probe.assert_not_called()
        with patch("metalport.mlx_rotary.supported", return_value=True), \
             patch.object(mx.metal, "is_nax_available", return_value=True, create=True), \
             patch.object(mlx_q4, "_probe", side_effect=OSError("headers missing")):
            self.assertFalse(mlx_q4.available())

    def test_shape_guards(self):
        from metalport import mlx_q4
        x = mx.zeros((2048, 4096), dtype=mx.bfloat16)
        w = mx.zeros((1024, 512), dtype=mx.uint32)
        s = mx.ones((1024, 64), dtype=x.dtype)
        with patch.object(mlx_q4, "available") as check:
            for args in ((x[:1], w, s, s), (x, w[:, :-1], s, s), (x, w, s, s[:, :32]),
                         (x, w, s.astype(mx.float32), s), (x.astype(mx.float16), w, s, s),
                         (x, w[:-1], s[:-1], s[:-1]), (x, w.astype(mx.int32), s, s),
                         (x, w, s[:, ::2], s[:, ::2]), (x, w[None], s, s)):
                self.assertIsNone(mlx_q4.try_q4_matmul(*args))
            check.assert_not_called()
            check.return_value = False
            self.assertIsNone(mlx_q4.try_q4_matmul(x, w, s, s))
            check.assert_called_once()

    def test_multiple_batches_and_partial_last_tile(self):
        from metalport import mlx_q4
        from metalport.mlx_rotary import supported
        if mx.default_device() != mx.gpu or not supported():
            self.skipTest("Needs the pinned M5 stack")
        self.assertTrue(mlx_q4.available())
        for shape, n in [((2048, 4096), 1024), ((2, 1025, 4160), 1088)]:
            x = mx.random.normal(shape, key=mx.random.key(23)).astype(mx.bfloat16)
            w, s, b = mx.quantize(x.reshape(-1, shape[-1])[:n], bits=4, group_size=64)
            expected = mx.quantized_matmul(x, w, s, b, bits=4, group_size=64)
            got = mlx_q4.try_q4_matmul(x, w, s, b)
            self.assertIsNotNone(got)
            self.assertEqual(got.shape, expected.shape)
            self.assertTrue(mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item())
