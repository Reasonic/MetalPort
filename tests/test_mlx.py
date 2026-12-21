import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/".cache/wan-mlx"))
try:
    from metalport.mlx_ops import mx, Linear, attention, rotary
except ModuleNotFoundError as exc:
    if exc.name != "mlx":
        raise
    mx = None


@unittest.skipIf(mx is None, "Install metalport[mlx] for optional MLX tests")
class MLXTests(unittest.TestCase):
    def test_dense_and_packed(self):
        rng = np.random.default_rng(5)
        for width, out in [(128,256),(256,128)]:
            w = rng.normal(0,.1,(out,width)).astype("float16")
            b = rng.normal(0,.1,out).astype("float16")
            x = rng.normal(0,1,(2,13,width)).astype("float16")
            # Use independent, higher-precision accumulation for the CPU oracle.
            ref = np.einsum("bti,oi->bto", x, w, dtype=np.float64) + b
            self.assertTrue(np.isfinite(ref).all())
            for bits,limit in ((16,.001),(8,.01)):
                op = Linear(mx.array(w),mx.array(b),bits=bits)
                y = np.array(op(mx.array(x)))
                self.assertLess(np.linalg.norm(y-ref)/np.linalg.norm(ref),limit)
                if bits == 8:
                    self.assertLess(op.nbytes,w.nbytes)
        with self.assertRaises(ValueError):
            Linear(mx.zeros((127,63),mx.float16),bits=8)

    def test_attention(self):
        rng = np.random.default_rng(10)
        for n,m,d in [(91,91,64),(93,35,128)]:
            q,k,v = [rng.normal(size=(2,t,3,d)).astype("float16") for t in (n,m,m)]
            ref = torch.nn.functional.scaled_dot_product_attention(
                *(torch.from_numpy(z).float().transpose(1,2) for z in (q,k,v))).transpose(1,2)
            y = attention(*map(mx.array,(q,k,v)))
            np.testing.assert_allclose(np.array(y),ref.numpy(),atol=.002,rtol=.001)
        with self.assertRaises(ValueError):
            attention(*map(mx.array,(q,k,q)))

    def test_rotary(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(2,19,3,64)).astype("float16")
        pos = rng.normal(size=(1,19,1,32)).astype("float32")
        y = rotary(mx.array(x),mx.array(np.cos(pos)),mx.array(np.sin(pos)))
        ref = (x[...,::2]+1j*x[...,1::2])*np.exp(1j*pos)
        np.testing.assert_allclose(np.array(y),np.stack([ref.real,ref.imag],-1).reshape(x.shape),
                                   atol=.002,rtol=.001)

    def test_head_batches(self):
        from metalport.mlx_ops import full_attention_by_head, head_major_chunks
        rng = np.random.default_rng(48)
        for b,n,m,h,d in ((1,144,193,12,128),(2,131,177,5,64),(1,64,127,3,128)):
            q,k,v = [mx.array(rng.normal(size=(b,t,h,d)).astype('float16')) for t in (n,m,m)]
            pk,pv = [head_major_chunks([a[:,:71],a[:,71:]]) for a in (k,v)]
            np.testing.assert_array_equal(np.array(pk),np.array(k))
            ref=np.array(attention(q,k,v))
            for group in (1,2,4,h):
                np.testing.assert_array_equal(np.array(full_attention_by_head(q,pk,pv,group)),ref)
        for bad in (0,-1,1.5):
            with self.assertRaises(ValueError):
                full_attention_by_head(q,pk,pv,bad)
        with self.assertRaises(ValueError):
            head_major_chunks([])
        with self.assertRaises(ValueError):
            full_attention_by_head(q,pk,pv[:,:,:1])

    def test_rotary_trials(self):
        from unittest.mock import patch
        from metalport import mlx_rotary as r

        self.addCleanup(r._capable.cache_clear)
        for chip in ("Apple M1", "Apple M2 Pro", "Apple M3 Max", "Apple M4", "Unknown"):
            with (
                self.subTest(chip=chip),
                patch.object(mx, "device_info", return_value={"device_name": chip}),
            ):
                r._capable.cache_clear()
                with patch.object(r, "_probe", side_effect=[True, False]) as probe:
                    self.assertFalse(r.available())
                    self.assertFalse(r.available(trial=True))
                    self.assertEqual(probe.call_count, 2)
                r._capable.cache_clear()
                with (
                    patch.object(r, "_probe", return_value=True) as probe,
                    patch.object(r, "_faster", return_value=False),
                ):
                    self.assertFalse(r.available())
                    self.assertTrue(r.available(trial=True))
                    self.assertEqual(
                        [c.args[0] for c in probe.call_args_list], [1, 144, 8184, 8192]
                    )
                with patch.object(r, "_faster", return_value=True):
                    self.assertTrue(r.available())

    def test_fused_rotary_contract(self):
        from metalport.mlx_rotary import fused_rms_rotary
        x = mx.zeros((1, 5, 1536), dtype=mx.float16)
        w = mx.ones((1536,), dtype=x.dtype)
        c = mx.ones((1, 5, 1, 64), dtype=mx.float32)
        s = mx.zeros_like(c)
        for inputs in ((x, w, c, s, 24), (x, w, c, s[:, :4], 12),
                       (x, w, c.astype(x.dtype), s, 12), (x, w[:128], c, s, 12),
                       (x.astype(mx.float32), w, c, s, 12)):
            self.assertIsNone(fused_rms_rotary(*inputs))

    def test_fused_rotary_rounding(self):
        from metalport.mlx_rotary import fused_rms_rotary, available
        if not available(trial=True):
            self.skipTest("Requires the validated GPU and compiler")
        # Include the partial chunks from 480p and 720p and sliced position arrays.
        rng = np.random.default_rng(108)
        for n in (1, 144, 8184, 8192):
            x = mx.array(rng.standard_normal((1, n, 1536), dtype=np.float32)).astype(mx.float16)
            w = mx.array(rng.standard_normal((1536,), dtype=np.float32)).astype(mx.float16)
            pos = mx.array(rng.standard_normal((1, n, 1, 128), dtype=np.float32))
            c, s = mx.cos(pos)[..., ::2], mx.sin(pos)[..., ::2]
            ref = rotary(mx.fast.rms_norm(x, w, 1e-6).reshape(1, n, 12, 128), c, s)
            got = fused_rms_rotary(x, w, c, s, 12, trial=True)
            self.assertIsNotNone(got)
            self.assertEqual(got.dtype, ref.dtype)
            np.testing.assert_array_equal(np.array(got).view(np.uint16), np.array(ref).view(np.uint16))
