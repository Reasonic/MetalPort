import unittest
import torch
from metalport.fp8 import scaled_mm,encode
from metalport.runtime import session,Unsupported


class ScaledMM(unittest.TestCase):
    def check(self,device):
        g=torch.Generator().manual_seed(108)
        with session(device):
            for left in (torch.float8_e4m3fn,torch.float8_e5m2):
                for right in (torch.float8_e4m3fn,torch.float8_e5m2):
                    x=torch.randn(13,65,generator=g)
                    w=torch.randn(33,65,generator=g)
                    a,b=encode(x.to(device),left),encode(w.to(device),right).T
                    for individual in (False,True):
                        s=torch.rand((13,1) if individual else (),generator=g)
                        t=torch.rand((1,33) if individual else (1,),generator=g)
                        ref=(x.to(left).float() @ w.to(right).float().T)*s*t
                        s,t=s.to(device),t.to(device)
                        for dt in (torch.float32,torch.float16,torch.bfloat16):
                            bias=torch.randn(33,generator=g).to(dt)
                            y=scaled_mm(a,b,s,t,bias.to(device),out_dtype=dt)
                            self.assertEqual(y.device.type,device)
                            torch.testing.assert_close(y.cpu(),(ref+bias).to(dt),atol=1e-5,rtol=1e-5)
            for args in ({},{'out_dtype':left},{'out_dtype':torch.float32,'scale_result':t},
                         {'out_dtype':torch.float32,'use_fast_accum':True},{'out_dtype':torch.float32,'bias':s}):
                with self.assertRaises(Unsupported):
                    scaled_mm(a,b,s,t,**args)
            for bad in (s.half(),s.T,s[:1],s.expand(13,2)):
                with self.assertRaises(Unsupported):
                    scaled_mm(a,b,bad,t,out_dtype=torch.float32)
            with self.assertRaises(Unsupported):
                scaled_mm(a,b.view(torch.uint8).contiguous().view(right),s,t,out_dtype=torch.float32)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')
