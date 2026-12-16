import unittest
import torch
import metalport
from metalport import training
from metalport.runtime import Unsupported


class Training(unittest.TestCase):
    def test_scope(self):
        with torch.no_grad():
            with training.enable('cpu') as active:
                x=torch.ones(3,requires_grad=True)
                (x**2).sum().backward()
                torch.testing.assert_close(x.grad,x.detach()*2)
                with self.assertRaises(Unsupported):
                    active.validate([dict(kind='review',action='Unverified extension')])
            self.assertFalse(torch.is_grad_enabled())
        with metalport.enable('cpu'):
            self.assertTrue(torch.is_inference_mode_enabled())
            with self.assertRaises(Unsupported):
                training.enable('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_border(self):
        g=torch.Generator().manual_seed(212)
        image=torch.randn(1,3,13,12,generator=g)
        grid=torch.rand((1,7,9,2),generator=g)*3-1.5
        grid[:,0,0]=torch.tensor([1.,-1.])
        with training.enable() as active:
            for dx,dg in ((True,True),(True,False),(False,True)):
                a=image.detach().requires_grad_(dx)
                b=grid.detach().requires_grad_(dg)
                x=a.detach().to('mps').requires_grad_(dx)
                y=b.detach().to('mps').requires_grad_(dg)
                ref=torch.nn.functional.grid_sample(a,b,padding_mode='border',align_corners=True)
                out=active.grid_sample(x,y,padding_mode='border',align_corners=True)
                ref.square().sum().backward()
                out.square().sum().backward()
                for u,v in ((x,a),(y,b)):
                    if v.requires_grad:
                        torch.testing.assert_close(u.grad.cpu(),v.grad,atol=1e-4,rtol=1e-4)
                    else:
                        self.assertIsNone(u.grad)
            self.assertEqual(active.counts['training/grid_adjoint_metal'],3)
            for bad in (y.half(),y+200,y[:,:,:,:1]):
                with self.assertRaises(Unsupported):
                    active.grid_sample(x,bad,padding_mode='border',align_corners=True)
