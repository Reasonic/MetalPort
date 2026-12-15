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
