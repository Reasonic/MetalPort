"""Independent reference for interpolation and the reviewed loader boundaries."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from metalport import corr_sample, extension_ops, extensions
from metalport.runtime import session, Unsupported


class Sampler(unittest.TestCase):
    def check(self,device):
        gen = torch.Generator().manual_seed(108)
        with session(device) as counts:
            for dtype in (torch.float16,torch.float32):
                for radius,depth in ((0,1),(1,5),(4,9),(7,3),(2,73)):
                    v = torch.randn(2,3,11,depth,generator=gen,dtype=dtype)
                    x = torch.randn(2,2,3,11,generator=gen)*depth
                    x[0,0,0,:6]=torch.tensor([-.5,0.,.25,depth-.25,-1e20,1e20])
                    ref = torch.zeros(2,2*radius+1,3,11,dtype=torch.float64)
                    for i in range(2):
                        for j in range(3):
                            for k in range(11):
                                p = x[i,0,j,k].item()
                                left = math.floor(p)
                                for tap in range(2*radius+1):
                                    for col in (left+tap-radius,left+tap-radius+1):
                                        if 0<=col<depth:
                                            ref[i,tap,j,k]+=float(v[i,j,k,col])*(1-abs(p+tap-radius-col))
                    for c in (1,2):
                        def subview(t):
                            base = torch.empty(t.numel()+3,device=device,dtype=t.dtype)
                            return base[2:-1].view(t.shape).copy_(t)
                        y, = corr_sample.forward(subview(v),subview(x[:,:c]),radius)
                        if dtype==torch.float32 and device=='mps':
                            ordinary = corr_sample._sample(v.to(device),x[:,:c].to(device),radius)
                            self.assertTrue(torch.equal(y,ordinary))
                        self.assertEqual(y.device.type,device)
                        tol = .002 if dtype==torch.float16 else 2e-6
                        torch.testing.assert_close(y.cpu().double(),ref,atol=tol,rtol=tol)
            if device=='mps':
                self.assertEqual(counts['corr_sample1d/metal'],10)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_mps(self):
        self.check('mps')

    def test_invalid(self):
        vol = torch.randn(1,3,4,7)
        loc = torch.zeros(1,1,3,4)
        with session("cpu"):
            for args in ((vol,loc.half(),1),(vol,loc,-1),(vol,loc,129),(vol,loc,True),
                         (vol[...,::2],loc,1),(vol,loc[:,:,:2],1),(vol,loc.expand(-1,3,-1,-1),1)):
                with self.assertRaises(Unsupported):
                    corr_sample.forward(*args)
            with self.assertRaises(Unsupported):
                corr_sample.backward(vol,loc,vol,1)
            for opt in ({},{'functions':['forward']},{'extra_cuda_cflags':['-O2']}):
                with self.assertRaises(Unsupported):
                    extension_ops.load_inline('corr_sampler','wrong','wrong',**opt)

    def test_package_identity(self):
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sub = root/'vendor'
            sub.mkdir()
            p = sub/'kern.cu'
            p.write_bytes(b'body')
            spec = {'example':('metalport.corr_sample',{'kern.cu':sha256(b'body').hexdigest()})}
            with patch.dict(extensions._PACKAGES,spec):
                self.assertEqual(extensions.packaged('example',root),'metalport.corr_sample')
                p.write_bytes(b'changed')
                self.assertIsNone(extensions.packaged('example',root))
                p.unlink()
                p.symlink_to(root/'other')
                (root/'other').write_bytes(b'body')
                self.assertIsNone(extensions.packaged('example',root))
