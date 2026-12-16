import unittest
import torch
from metalport.runtime import session,Unsupported
from metalport.indexed import scatter,scatter_add,scatter_mean
from metalport.splat import deposit


class Scatter(unittest.TestCase):
    def check(self,device):
        g=torch.Generator().manual_seed(108)
        old=torch.are_deterministic_algorithms_enabled()
        warn=torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            with session(device):
                for ordered in (False,True):
                    torch.use_deterministic_algorithms(ordered)
                    for n in (0,1,257,4097):
                        x=torch.randn(3,n,5,generator=g)
                        ids=torch.arange(n)%7
                        a=x.to(device)
                        idx=ids.to(device)
                        for fn in (scatter_add,scatter_mean):
                            ref=torch.ones(3,11,5,dtype=torch.float64)
                            ref.index_add_(1,ids,x.double())
                            if fn is scatter_mean:
                                ref/=torch.bincount(ids,minlength=11).clamp_min(1)[None,:,None]
                            dest=torch.ones(3,11,5,device=device)
                            self.assertIs(fn(a,idx,-2,dest),dest)
                            torch.testing.assert_close(dest.cpu().double(),ref,atol=1e-4,rtol=1e-5)
                            if ordered:
                                other=fn(a,idx,-2,torch.ones_like(dest))
                                self.assertTrue(torch.equal(dest,other))
                if device=='mps':
                    with self.assertRaises(Unsupported):
                        deposit(a.new_ones(1,2,3,4),a.new_zeros(1,2,3,4))
                for bad in (idx-1,idx+7,idx[:,None],idx.int()):
                    with self.assertRaises(Unsupported):
                        scatter(a,bad,1,dim_size=7)
                with self.assertRaises(Unsupported):
                    scatter(a,idx,1,out=a)
        finally:
            torch.use_deterministic_algorithms(old,warn_only=warn)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')
