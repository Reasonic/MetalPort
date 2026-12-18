"""H3 kernel parity without any checkpoints or downloads."""
import unittest

import numpy as np

try:
    import mlx.core as mx
except ModuleNotFoundError:
    mx = None


@unittest.skipIf(mx is None, "Install metalport[mlx] to exercise H3 operators")
class PackedTests(unittest.TestCase):
    def test_automatic_selection(self):
        from unittest.mock import patch
        from metalport.mlx_packed import packed_available
        with patch("metalport.mlx_rotary.supported", return_value=False), \
             patch("metalport.mlx_packed._probe_packed") as probe:
            self.assertFalse(packed_available())
            probe.assert_not_called()
        with patch("metalport.mlx_rotary.supported", return_value=True), \
             patch("metalport.mlx_packed._probe_packed", side_effect=RuntimeError("Metal compile failed")):
            self.assertFalse(packed_available())

    def test_head_major_qkv(self):
        from metalport.mlx_packed import prepare_qkv, split_rotary
        from metalport.mlx_ops import attention
        if mx.default_device() != mx.gpu:
            self.skipTest("Requires Metal")
        mx.random.seed(83)
        for n, heads in [(17, 3), (261, 56)]:
            qkv = mx.random.normal((1, n, heads * 384)).astype(mx.bfloat16)
            qw, kw = (mx.random.normal((128,)).astype(mx.bfloat16) for _ in range(2))
            rope = tuple(mx.random.normal((n, 96)).astype(mx.bfloat16) for _ in range(2))
            q, k, v = [part.reshape(1, n, heads, 128) for part in mx.split(qkv, 3, axis=-1)]
            want = (split_rotary(mx.fast.rms_norm(q, qw, 1e-5), *rope),
                    split_rotary(mx.fast.rms_norm(k, kw, 1e-5), *rope), v)
            got = prepare_qkv(qkv, qw, kw, *rope)
            for a, b in zip(want, got):
                self.assertTrue(mx.array_equal(a, b).item())
            self.assertTrue(mx.array_equal(attention(*want), attention(*got)).item())
            delta = mx.random.normal(qkv.shape).astype(qkv.dtype)
            expected = prepare_qkv(qkv + delta, qw, kw, *rope)
            fused = prepare_qkv(qkv, qw, kw, *rope, delta=delta)
            for a, b in zip(expected, fused):
                self.assertTrue(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())
            self.assertIsNone(prepare_qkv(qkv, qw, kw, *rope, delta=delta[:, 1:]))
            self.assertIsNone(prepare_qkv(qkv, qw, kw, *rope, delta=delta.astype(mx.float32)))
            self.assertIsNone(prepare_qkv(qkv, qw, kw, rope[0][:, :48], rope[1]))
            self.assertIsNone(prepare_qkv(qkv.astype(mx.float32), qw, kw, *rope))

    def test_decoder_norm_and_rotation(self):
        from metalport.mlx_packed import decoder_qk, split_rotary
        if mx.default_device() != mx.gpu:
            self.skipTest("Requires Metal")
        mx.random.seed(138)
        for n in [17, 1797]:
            x = mx.random.normal((1, n, 32, 64)).astype(mx.float16)
            x32 = x.astype(mx.float32)
            c, s = [mx.random.normal((n, 48)) for _ in range(2)]
            norm = x32 * mx.rsqrt(mx.mean(mx.square(x32), axis=-1, keepdims=True) + 1e-5)
            want = split_rotary(norm.astype(x.dtype), c, s).swapaxes(1, 2)
            got = decoder_qk(x, c[None, :, None], s[None, :, None])
            self.assertTrue(mx.array_equal(got, want).item())
            with self.assertRaises(ValueError):
                decoder_qk(x32, c, s)

    def test_partial_rotary(self):
        from metalport.mlx_packed import split_rotary
        for dtype in (mx.bfloat16, mx.float32):
            x = mx.random.normal((2, 37, 7, 128)).astype(dtype)
            c, s = (mx.random.normal((37, 96)) for _ in range(2))
            other = mx.concatenate([-x[..., 48:96], x[..., :48]], axis=-1)
            want = (x[..., :96] * c.astype(dtype)[None, :, None]
                    + other * s.astype(dtype)[None, :, None])
            got = split_rotary(x, c, s)
            self.assertTrue(mx.array_equal(got[..., :96], want).item())
            self.assertTrue(mx.array_equal(got[..., 96:], x[..., 96:]).item())
            with self.assertRaises(ValueError):
                split_rotary(x, c[:, 1:], s[:, 1:])

    def test_noncontiguous_tables(self):
        from metalport.mlx_packed import packed_affine, packed_residual
        for dtype in (mx.bfloat16, mx.float32):
            x, y = (mx.random.normal((1, 127, 5376)).astype(dtype) for _ in range(2))
            ids = (mx.arange(127) * 7) % 21
            t = mx.random.normal((21, 3 * 5376)).astype(dtype)
            shift, scale, gate = mx.split(t, 3, axis=1)
            affine = x * (1.0 + scale[ids]) + shift[ids]
            residual = x + gate[ids] * y
            self.assertTrue(mx.array_equal(packed_affine(x, ids, scale, shift), affine).item())
            self.assertTrue(mx.array_equal(packed_residual(x, ids, gate, y), residual).item())

    def test_two_clocks(self):
        from metalport.h3 import _clocks
        video, audio = _clocks(4, 12), _clocks(4, 3)
        np.testing.assert_allclose(video, [0, 1/37, 1/13, 1/5, 1])
        np.testing.assert_allclose(audio, [0, 1/10, 1/4, 1/2, 1])

    def test_gate_and_adapter_rounding(self):
        import mlx.nn as nn
        from metalport.mlx_ops import swiglu, adapter_swiglu
        for dtype in (mx.float16, mx.bfloat16):
            for shape in ((2, 31, 258), (1, 1025, 1536)):
                base, delta = (mx.random.normal(shape).astype(dtype) for _ in range(2))
                gate, up = mx.split(base, 2, axis=-1)
                got = swiglu(gate, up)
                expected = nn.silu(gate) * up
                self.assertTrue(mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item())
                got = adapter_swiglu(gate, up, *mx.split(delta, 2, axis=-1))
                gate, up = mx.split(base + delta, 2, axis=-1)
                expected = nn.silu(gate) * up
                self.assertTrue(mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_long_sequence_dispatch(self):
        from unittest.mock import patch
        from metalport import mlx_ops
        if mx.default_device() != mx.gpu:
            self.skipTest("Requires Metal")
        for dtype in (mx.float16, mx.bfloat16):
            q, k, v = (mx.random.normal((1, 3, 10000, 128)).astype(dtype).swapaxes(1, 2)
                       for _ in range(3))
            with patch("metalport.mlx_rotary.supported", return_value=True), patch.object(
                    mlx_ops, "full_attention_by_head", wraps=mlx_ops.full_attention_by_head) as split:
                got = mlx_ops.dense_self_attention(q, k, v)
                split.assert_called_once()
                ref = mlx_ops.attention(q, k, v)
                self.assertTrue(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item())
                split.reset_mock()
                mlx_ops.dense_self_attention(q[:, :17], k[:, :17], v[:, :17])
                mlx_ops.dense_self_attention(q, k[:, :71], v[:, :71])
                split.assert_not_called()
            with patch("metalport.mlx_rotary.supported", return_value=False), patch.object(
                    mlx_ops, "full_attention_by_head") as split:
                mlx_ops.dense_self_attention(q, k, v)
                split.assert_not_called()

    def test_incomplete_turbo_adapter_fails_closed(self):
        from metalport.h3 import _check_adapter
        with self.assertRaisesRegex(ValueError, "adapter layout"):
            _check_adapter({"blocks.0.attn.out_proj.lora_A.weight": None}, ["blocks.0"])

    def test_quantized_lora(self):
        from metalport.h3 import _Transformer
        net = _Transformer.__new__(_Transformer)
        x = mx.random.normal((1, 37, 128)).astype(mx.bfloat16)
        w, s, b = mx.quantize(mx.random.normal((64, 128)).astype(x.dtype), bits=4, group_size=64)
        a = mx.random.normal((16, 128)).astype(x.dtype)
        u = mx.random.normal((64, 16)).astype(x.dtype)
        net.weights = {"x.weight": w, "x.scales": s, "x.biases": b}
        net.adapter = {"x.lora_A.weight": a, "x.lora_B.weight": u}
        want = mx.quantized_matmul(x, w, s, b, group_size=64, bits=4) + (x @ a.T) @ u.T
        self.assertTrue(mx.array_equal(net.linear("x", x), want).item())


if __name__ == "__main__":
    unittest.main()
