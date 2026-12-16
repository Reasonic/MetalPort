import unittest
import torch

from metalport.audit import inspect_source
from metalport.runtime import session, Unsupported
from metalport.gaussian import rasterize


def fixture(n=3, degree=1):
    gen = torch.Generator().manual_seed(287)
    def random(width):
        return torch.rand(n, width, generator=gen)
    xyz = random(3)*.3 + torch.tensor([-.15,-.15,1.8])
    return (xyz, .1 + .2*random(3), random(4), .3 + random(1)*.4,
            (random(3*(1+3*degree))-.5).reshape(n,-1,3), torch.eye(3,4))


class Gaussians(unittest.TestCase):
    def test_audit(self):
        for name in ("GaussianRasterizer", "GaussianRasterizationSettings"):
            findings, out = inspect_source(f"from diff_gaussian_rasterization import {name}")
            self.assertEqual(out, f"from metalport.raster import {name}")
            self.assertEqual(findings[0]["kind"], "adapter")
        for code in ("from diff_gaussian_rasterization import rasterize_gaussians",
                     "from diff_gaussian_rasterization import GaussianRasterizer, _C", "import gsplat"):
            findings, out = inspect_source(code)
            self.assertEqual(code, out)
            self.assertIn("metalport.gaussian", findings[0]["action"])

    def test_contracts(self):
        args = fixture()
        with self.assertRaises(Unsupported):
            rasterize(*args, (2,1), (1.,0.))
        with self.assertRaises(Unsupported):
            rasterize(*args[:4], torch.zeros(3,9,3), args[5], (1,1), (2.,2.))

    def test_center_and_depth(self):
        with session("cpu"):
            xyz, scale, q, op, sh, cam = fixture(2,0)
            xyz[:] = torch.tensor([[0.,0.,3.], [0.,0.,2.]])
            op.fill_(.5)
            sh[:] = (torch.tensor([[[0.,0.,1.]],[[1.,0.,0.]]])-.5)/.28209479177387814
            rgb = rasterize(xyz,scale,q,op,sh,cam,(1,1),(2.,2.),torch.zeros(3))
            torch.testing.assert_close(rgb[0,0], torch.tensor([.5,0.,.25]))
            xyz[:,2] = -.1
            white = rasterize(xyz,scale,q,op,sh,cam,(3,4),(1.,2.))
            torch.testing.assert_close(white, torch.ones_like(white))

    def test_no_gradient_through_culled_points(self):
        args = fixture()
        args[0][0,2] = -.5
        args[3][1] = 0
        for x in args:
            x.requires_grad_()
        loss = rasterize(*args, (4,4), (6.,6.)).sum()
        for grad in torch.autograd.grad(loss, args)[:-1]:
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue(torch.equal(grad[:2], torch.zeros_like(grad[:2])))

    def test_finite_differences(self):
        values = [x.double().requires_grad_() for x in fixture(2)]
        self.assertTrue(torch.autograd.gradcheck(
            lambda *args:rasterize(*args, (3,3), (7.,8.)), values, fast_mode=True))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs MPS")
    def test_metal(self):
        with session("mps") as counts:
            for n, degree in [(1,0),(65,1),(1000,1)]:
                args = fixture(n,degree)
                args[0][0,2] = -.1
                bg = torch.tensor([.1,.2,.3])
                with session("cpu"):
                    y = rasterize(*args, (17,23), (21.,18.), bg)
                x = rasterize(*(v.to("mps") for v in args), (17,23), (21.,18.), bg.to("mps"))
                torch.testing.assert_close(x.cpu(), y, rtol=1e-4, atol=2e-5)
            self.assertEqual(counts["gaussian_rasterize/metal"],3)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs MPS")
    def test_mps_gradients(self):
        def gradients(device):
            args = [v.to(device).requires_grad_() for v in fixture(3)]
            loss = rasterize(*args, (5,7), (8.,7.)).square().mean()
            return torch.autograd.grad(loss, args)
        for a,b in zip(gradients("mps"), gradients("cpu")):
            torch.testing.assert_close(a.cpu(), b, rtol=.001, atol=2.e-5)
