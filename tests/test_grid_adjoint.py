import unittest
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from metalport.compat import transform
from metalport import enable
from metalport.runtime import Unsupported

SCRIPT="""import torch
def backward(g,x,r,m,p,a,mask):
    return torch.ops.aten.grid_sampler_2d_backward(g,x,r,m,p,a,mask)
"""


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
class GridAdjoint(unittest.TestCase):
    def check(self,placement):
        gen=torch.Generator().manual_seed(108)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.py'
            p.write_text(SCRIPT)
            namespace={}
            exec(transform(p,placement=placement)[0],namespace)
            fn=namespace['backward']
            for h,w,oh,ow in [(1,1,3,4),(5,8,7,6),(9,3,2,10)]:
                x=torch.randn(2,4,h,w,generator=gen,requires_grad=True)
                r=(torch.rand(2,oh,ow,2,generator=gen)*6-3).requires_grad_()
                g=torch.randn(2,4,oh,ow,generator=gen)
                def view(v):
                    return torch.cat((v[:1],v)).to('mps')[1:]
                args=[view(v.detach()) for v in (g,x,r)]
                for m,mode in enumerate(('bilinear','nearest')):
                    for pad,padding in enumerate(('zeros','border','reflection')):
                        for a in (True,False):
                            y=F.grid_sample(x,r,mode,padding,a)
                            ref=torch.autograd.grad(y,(x,r),g)
                            with enable('mps',root=tmp,placement=placement) as active:
                                actual=fn(*args,m,pad,a,[True,True])
                                only=fn(*args,m,pad,a,[False,True])
                                self.assertIsNone(only[0])
                                self.assertTrue(torch.equal(only[1],actual[1]))
                                self.assertEqual(active.counts['grid_adjoint/metal'],2)
                                for value,target in zip(actual,ref):
                                    self.assertTrue(value.is_mps)
                                    torch.testing.assert_close(value.cpu(),target,atol=3e-5,rtol=1e-5)
            with enable('mps',root=tmp,placement=placement):
                for bad in [args[2]*float('nan'),args[2][:,:1]]:
                    with self.assertRaises(Unsupported):
                        fn(*args[:2],bad,0,0,False,[True,True])

    def test_source(self):
        self.check('source')

    def test_dynamic(self):
        self.check('dynamic')
