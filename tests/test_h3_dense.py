"""Exactness and dispatch boundaries for the optional dense video paths."""
from unittest.mock import patch
import unittest

try:
    import mlx.core as mx
except ModuleNotFoundError:
    mx = None


@unittest.skipIf(mx is None, "Install MLX for dense attention checks")
class DenseTests(unittest.TestCase):
    def test_unsupported_stack(self):
        from metalport import mlx_dense
        with patch("metalport.mlx_rotary.supported", return_value=False), \
             patch.object(mlx_dense, "_probe") as probe:
            self.assertFalse(mlx_dense.available(mx.bfloat16))
            probe.assert_not_called()
        with patch("metalport.mlx_rotary.supported", return_value=True), \
             patch.object(mx.metal, "is_nax_available", return_value=True, create=True), \
             patch.object(mlx_dense, "_probe", side_effect=RuntimeError("Compilation failed")):
            self.assertFalse(mlx_dense.available(mx.bfloat16))

    def test_head_and_length_guards(self):
        from metalport.mlx_dense import padded_attention
        q = mx.zeros((1, 128, 3, 128), dtype=mx.bfloat16)
        for length in (0, 64, 129, 128.5):
            with self.assertRaises(ValueError):
                padded_attention(q, q, q, length)
        for k in (q[:, :127], q.astype(mx.float16), q[..., :64]):
            with self.assertRaises(ValueError):
                padded_attention(q, k, q, 97)

    def test_mask_and_padding(self):
        from metalport.mlx_dense import padded_attention, available
        from metalport.mlx_ops import full_attention_by_head
        from metalport.mlx_packed import prepare_qkv
        from metalport.mlx_rotary import supported
        if mx.default_device() != mx.gpu or not supported():
            self.skipTest("Needs the validated M5 stack")
        self.assertTrue(available(mx.bfloat16))
        self.assertTrue(available(mx.float16))
        for n in (31, 32, 33, 63, 64, 65, 257, 1025):
            packed = mx.random.normal((1, n, 3 * 384), key=mx.random.key(n)).astype(mx.bfloat16)
            w = mx.linspace(.01, 1.5, 128).astype(packed.dtype)
            c = mx.ones((n, 96), dtype=packed.dtype)
            args = (packed, w, w, c, -c)
            ref = prepare_qkv(*args, delta=packed)
            padded = prepare_qkv(*args, delta=packed, pad64=True)
            for before, after in zip(ref, padded):
                self.assertEqual(after.shape[1], n + (-n % 64))
                self.assertTrue(mx.array_equal(after[:, :n], before).item())
                if n % 64:
                    self.assertTrue(mx.all(after[:, n:] == 0).item())
            got = padded_attention(*padded, n)
            want = full_attention_by_head(*ref)
            self.assertTrue(mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item())

    def test_transposed_projection(self):
        import mlx.nn as nn
        from metalport.mlx_ops import InputMajorLinear
        layer = nn.Linear(512, 128, bias=True)
        with self.assertRaises(ValueError):
            InputMajorLinear(layer)
        layer.set_dtype(mx.float16)
        x = mx.random.normal((1, 379, 512), key=mx.random.key(1)).astype(mx.float16)
        got = InputMajorLinear(layer)(x)
        self.assertTrue(mx.array_equal(got.view(mx.uint16), layer(x).view(mx.uint16)).item())
