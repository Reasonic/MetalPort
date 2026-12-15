import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/".cache/wan-mlx"))
try:
    from metalport.language import KV,grouped_attention,mx
except ModuleNotFoundError as exc:
    if exc.name!="mlx":
        raise
    mx = None


@unittest.skipIf(mx is None,"MLX optional")
class Language(unittest.TestCase):
    def test_cached(self):
        rng = np.random.default_rng(13)
        q,k,v = [rng.normal(size=(1,n,12,64)).astype(np.float16) for n in (4,2,2)]
        ref = torch.nn.functional.scaled_dot_product_attention(
            torch.from_numpy(q).float(),*(torch.from_numpy(z).float().repeat_interleave(2,1)
            for z in (k,v)),is_causal=True)
        cache = KV(12)
        parts = []
        for start,end in ((0,9),(9,11),(11,12)):
            a,b = cache.append(mx.array(k[:,:,start:end]),mx.array(v[:,:,start:end]))
            parts.append(grouped_attention(mx.array(q[:,:,start:end]),a,b,mask="causal"))
        np.testing.assert_allclose(np.array(mx.concatenate(parts,axis=2)),ref.numpy(),atol=.003)
        with self.assertRaises(ValueError):
            cache.append(a,b)
        with self.assertRaises(ValueError):
            grouped_attention(mx.array(q[:,:3]),a,b)
