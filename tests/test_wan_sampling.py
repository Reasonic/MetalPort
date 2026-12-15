"""Compare chunking with full masked attention on an irregular sequence."""
import unittest
import numpy as np
import torch
from metalport.sampling import stratified_indices

try:
    from wan_mlx import Block, mx, modulate
except ModuleNotFoundError as exc:
    if exc.name != "mlx":
        raise
    mx = None


@unittest.skipIf(mx is None, "Requires MLX")
class WanSamplingTests(unittest.TestCase):
    def test_chunked_vs_masked(self):
        # Use the actual Wan projection and RoPE paths with identity linears.
        b=Block.__new__(Block)
        b.heads=2
        b.other={"attn1.norm_"+k+".weight":mx.ones((128,),mx.float16) for k in "qk"}
        b.other["scale_shift_table"]=mx.zeros((1,6,128))
        b.linears={"attn1.to_"+k:lambda x:x for k in "qkv"}
        b.finish=lambda part,y,*args:y
        n,rows=143,57
        rng=np.random.default_rng(11)
        x=mx.array(rng.standard_normal((1,n,128)).astype("float16"))
        pos=rng.standard_normal((1,n,1,32)).astype("float32")
        rope=mx.array(np.cos(pos)),mx.array(np.sin(pos))
        t=mx.zeros((1,6,128))
        norm=modulate(x,t[:,:1],t[:,:1])
        q,k,v=[torch.from_numpy(np.array(b.project("attn1."+which,norm,
                 rope if which!="v" else None))).float().transpose(1,2) for which in "qkv"]
        for stride in (1,6,8):
            with self.subTest(stride=stride):
                idx=stratified_indices(n,stride,4)
                allowed=torch.zeros((n,n),dtype=torch.bool)
                allowed[:,idx]=True
                ref=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=allowed)
                actual=b.chunked(x,t,rope,None,rows,None if stride==1 else idx)
                np.testing.assert_allclose(np.array(actual),ref.transpose(1,2).numpy(),
                                           atol=.004,rtol=.002)
