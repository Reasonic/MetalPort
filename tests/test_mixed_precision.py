"""Validate mixed normalization, BF16 reductions, attention and precision guards."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
import metalport
from metalport.placement import _verified_autocast
from metalport.runtime import Unsupported
from metalport.ssm import layer_norm_fn
from validation.round27 import backend as fixture


class Precision(unittest.TestCase):
    def check(self,device):
        gen=torch.Generator().manual_seed(108)
        for placement in ('source','dynamic'):
            with tempfile.TemporaryDirectory() as d:
                from metalport.compat import transform
                path=Path(d)/'check.py'
                path.write_text(Path(fixture.__file__).read_text())
                with metalport.enable(device,root=d,placement=placement) as active:
                    env={}
                    exec(transform(path,placement=placement)[0],env)
                    for n,w in ((1,16),(17,64),(103,128)):
                        x=torch.randn(2,n,w,generator=gen).bfloat16()
                        residual=torch.randn(2,n,w,generator=gen)
                        weight=torch.randn(w,generator=gen)
                        t=[a.to(device) for a in (x,residual,weight)]
                        out,carry,reduction=env['norm'](*t)
                        self.assertEqual(out.dtype,torch.bfloat16)
                        self.assertEqual(out.device.type,device)
                        self.assertEqual(carry.dtype,torch.float32)
                        s=x.float()+residual
                        ref=(s*torch.rsqrt(s.square().mean(-1,keepdim=True)+1e-6)*weight).bfloat16()
                        q=ref.float().reshape(2,n,-1,16).transpose(1,2)
                        y=F.scaled_dot_product_attention(q,q,q,is_causal=True).transpose(1,2)
                        torch.testing.assert_close(out.cpu().float(),y,rtol=.02,atol=.025)
                        torch.testing.assert_close(carry.cpu(),s)
                        torch.testing.assert_close(reduction.cpu(),ref.float().sum(-1),rtol=.002,atol=.02)
                        z=layer_norm_fn(t[0],t[2],None,residual=t[1])
                        target=F.layer_norm(s,(w,),weight,None,1e-6)
                        torch.testing.assert_close(z.cpu().float(),target,rtol=.01,atol=.01)
                    self.assertEqual(active.counts['norm/bf16_to_fp32'],6)
                    self.assertFalse(torch.is_autocast_enabled(device))

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_mps(self):
        self.check('mps')

    def test_guard(self):
        with patch.object(torch,'get_autocast_dtype',return_value=torch.float16):
            with self.assertRaises(Unsupported):
                with _verified_autocast('cpu',torch.bfloat16,None):
                    self.fail('wrong precision reached the model')
        self.assertFalse(torch.is_autocast_enabled('cpu'))
