import math
import unittest
import torch
from metalport.raster import GaussianRasterizationSettings,GaussianRasterizer
from metalport.runtime import Unsupported,session


class GaussianPair(unittest.TestCase):
    def check(self,device):
        with session(device):
            def tensor(data):
                return torch.tensor(data,device=device,dtype=torch.float32)
            eye=torch.eye(4,device=device)
            proj=tensor([[1,0,0,0],[0,1,0,0],[0,0,1.1,-.1],[0,0,1,0]])
            s=GaussianRasterizationSettings(33,33,1.,1.,tensor([1,1,1]),1.,eye,proj.T,0,tensor([0,0,0]),False,False)
            xyz=tensor([[0,0,1],[0,0,-1],[100,0,1]])
            args=dict(means3D=xyz,means2D=xyz*0,opacities=tensor([[.6]]*3),
                      shs=tensor([[[0,0,0]]]*3),scales=tensor([[.1]*3]*3),rotations=tensor([[1,0,0,0]]*3))
            image,r=GaussianRasterizer(s)(**args)
            # Project a centered isotropic Gaussian. Optical depth and focal length are known.
            ref=math.ceil(3*math.sqrt((16.5*.1)**2+.3+math.sqrt(.1)))
            self.assertEqual(r.tolist(),[ref,0,0])
            self.assertEqual(r.dtype,torch.int32)
            self.assertAlmostEqual(image[0,16,16].item(),.7,places=5)
            self.assertAlmostEqual(image[0,0,0].item(),1.,places=5)
            for bad in (dict(prefiltered=True),dict(debug=True),dict(campos=tensor([1,0,0])),
                        dict(projmatrix=eye),dict(viewmatrix=eye*2),dict(sh_degree=2),
                        dict(tanfovx=.25),dict(scale_modifier=0.)):
                with self.assertRaises(Unsupported):
                    GaussianRasterizer(s._replace(**bad))(**args)
            for bad in (dict(cov3D_precomp=xyz),dict(colors_precomp=xyz),dict(scales=xyz),
                        dict(means3D=xyz.half()),dict(rotations=args['rotations']*2),dict(shs=None),
                        dict(opacities=args['opacities']*2)):
                with self.assertRaises(Unsupported):
                    GaussianRasterizer(s)(**{**args,**bad})

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')
