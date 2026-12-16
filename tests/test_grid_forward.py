import unittest
import torch
import metalport
from metalport.runtime import Unsupported


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
class GridForward(unittest.TestCase):
    def test_layouts(self):
        rng=torch.Generator().manual_seed(67)
        with metalport.enable('mps') as active:
            for n,c,h,w in [(1,44,18,32),(2,3,17,31),(2,5,1,1)]:
                image=torch.randn(n+1,h,w,c,generator=rng)
                coords=torch.rand(n+1,2,13,19,generator=rng)*4-2
                x=image.to('mps')[1:].permute(0,3,1,2)
                grid=coords.to('mps')[1:].permute(0,2,3,1)
                for m in ['bilinear','nearest']:
                    for p in ['zeros','border','reflection']:
                        for a in [False,True]:
                            ref=torch.nn.functional.grid_sample(x.cpu(),grid.cpu(),m,p,a)
                            for v,g in [(x,grid),(x.contiguous(),grid.contiguous())]:
                                y=active.grid_sample(v,g,m,p,a)
                                self.assertTrue(y.is_mps)
                                torch.testing.assert_close(y.cpu(),ref,rtol=2e-5,atol=1e-5)
            self.assertEqual(active.counts['grid_forward/metal'],72)

    def test_ties_and_bounds(self):
        with metalport.enable('mps') as active:
            x=torch.arange(9,dtype=torch.float32).view(1,1,3,3)
            xy=torch.tensor([[[[-1.5,0],[-.5,0],[.5,0],[1.5,0],[0,1e10]]]])
            with self.assertWarns(UserWarning):
                y=active.grid_sample(x.to('mps'),xy.to('mps'))
            # Use analytic values. CPU grid_sample can fault on 1e10 in Torch 2.9.1.
            torch.testing.assert_close(y.cpu().flatten(),torch.tensor([0.,3.25,4.75,0.,0.]))
            for pad in ('zeros','border'):
                z=active.grid_sample(x.to('mps'),xy.to('mps'),'nearest',pad,True)
                last=0. if pad=='zeros' else 7.
                torch.testing.assert_close(z.cpu().flatten(),torch.tensor([3.,3.,5.,5.,last]))
            for bad in [xy,xy.to('mps')[:,:,:,:1],xy.to('mps').expand(2,-1,-1,-1),xy.to('mps')]:
                with self.assertRaises(Unsupported):
                    active.grid_sample(x.to('mps'),bad,'bilinear','reflection',False)
