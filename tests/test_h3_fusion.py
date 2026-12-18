"""Exact fused low-rank inference, no checkpoint or network required."""
import unittest
from unittest.mock import patch

try:
    import mlx.core as mx
except ModuleNotFoundError:
    mx = None


@unittest.skipIf(mx is None, "Install MLX for fusion checks")
class FusionTests(unittest.TestCase):
    def test_layout_guards(self):
        from metalport import mlx_fusion as fusion
        a = mx.zeros((1, 1024, 2048), mx.bfloat16)
        x = a[..., :64]
        w = mx.zeros((2048, 64), mx.bfloat16)
        t = a[0, :3]
        ids = mx.arange(1024) % 3
        with patch.object(fusion, "_available") as ok:
            for args in [(a, x[..., :48], w[:, :48]), (a, x, w.astype(mx.float16)),
                         (a[:, :1], x[:, :1], w), (a, x, w[:-1]),
                         (a, x, w, (a, ids[:-1], t)), (a, x, w, (a, ids, t[:, :-1])),
                         (a, x, w, (a, ids.astype(mx.float32), t))]:
                self.assertIsNone(fusion.try_adapter(*args))
            self.assertIsNone(fusion.try_modulation(a, a[0, 0], ids, t, t))
            ok.assert_not_called()
            ok.return_value = False
            self.assertIsNone(fusion.try_adapter(a, x, w))

    def test_failed_probe(self):
        from metalport import mlx_fusion as fusion
        with patch("metalport.mlx_rotary.supported", return_value=True), \
             patch.object(mx.metal, "is_nax_available", return_value=True, create=True), \
             patch.object(fusion, "_probe", side_effect=OSError("missing header")):
            self.assertFalse(fusion._available("residual", 64))

    def _require_m5(self):
        from metalport.mlx_rotary import supported
        if mx.default_device() != mx.gpu or not supported():
            self.skipTest("Needs the validated M5 stack")

    def _equal(self, got, want):
        self.assertIsNotNone(got)
        self.assertEqual(got.shape, want.shape)
        self.assertTrue(mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item())

    def test_projection_and_residual(self):
        from metalport.mlx_fusion import try_adapter
        from metalport.mlx_ops import adapter_swiglu
        from metalport.mlx_packed import packed_residual
        self._require_m5()
        for n, rank in ((1024, 64), (1031, 128), (1089, 64)):
            def rand(*shape):
                return mx.random.normal(shape, key=mx.random.key(sum(shape))).astype(mx.bfloat16)
            low, weight = rand(1, n, rank), rand(2048, rank)
            base, x = rand(1, n, 2048), rand(1, 2048, n).swapaxes(-1, -2)
            gate = rand(7, 4096)[:, ::2]
            residual = (x, mx.arange(n) % 7, gate)
            delta = low @ weight.T
            self._equal(try_adapter(base, low, weight, residual), packed_residual(*residual, base + delta))
            self._equal(try_adapter(base, low, weight),
                        adapter_swiglu(*mx.split(base, 2, axis=-1), *mx.split(delta, 2, axis=-1)))

    def test_wide_modulation(self):
        from metalport.mlx_fusion import try_modulation
        from metalport.mlx_packed import packed_affine
        self._require_m5()
        n = 1033
        for width in (4096, 5376, 8192):
            key = mx.random.key(width)
            a = mx.random.normal((1, n, width), key=key)
            x = (a * mx.exp(mx.random.uniform(-4, 3, shape=a.shape, key=key))).astype(mx.bfloat16)
            w = mx.linspace(.01, 1.5, width).astype(x.dtype)
            ids = mx.arange(n) % 5
            c, s = mx.split(mx.random.normal((5, 2*width), key=key).astype(x.dtype), 2, axis=1)
            self._equal(try_modulation(x, w, ids, c, s),
                        packed_affine(mx.fast.rms_norm(x, w, 1.e-5), ids, c, s))

    def test_adapter_qkv(self):
        from metalport.mlx_fusion import try_adapter_qkv
        from metalport.mlx_packed import prepare_qkv
        self._require_m5()
        for rank, heads, n in ((64, 3, 1041), (128, 7, 1054)):
            def data(*shape):
                return mx.random.normal(shape, key=mx.random.key(sum(shape))).astype(mx.bfloat16)
            base = data(1, n, 384 * heads)
            low, w = data(1, n, rank), data(rank, 384 * heads).T
            qw, kw = data(128), data(256)[::2]
            c, s = mx.split(data(n, 192), 2, axis=-1)
            for pad in (True, False):
                got = try_adapter_qkv(base, low, w, qw, kw, c, s, pad64=pad)
                want = prepare_qkv(base, qw, kw, c, s, delta=low @ w.T, pad64=pad)
                self.assertIsNotNone(got)
                for a, b in zip(got, want, strict=True):
                    self._equal(a, b)
            for args in ((qw, kw, c[:, :48], s), (qw, kw[:-1], c, s), (qw, kw, c, s.astype(mx.float16))):
                self.assertIsNone(try_adapter_qkv(base, low, w, *args))
