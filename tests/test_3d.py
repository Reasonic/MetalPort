from importlib.util import find_spec
import unittest
import torch
from torch.nn import functional as F
from metalport.cubes import marching_cubes
from metalport.triplane import project_grid, grid_slabs, silu_slabs
from metalport.runtime import session, Unsupported


class Geometry(unittest.TestCase):
    def test_review(self):
        from metalport.audit import inspect_source
        src="from torchmcubes import marching_cubes"
        findings,patch=inspect_source(src)
        self.assertEqual(patch,src)
        self.assertEqual(findings[0]["kind"],"review")
        self.assertIn("metalport.cubes",findings[0]["action"])

    def test_contracts(self):
        d=torch.ones(5,5,5)
        with self.assertRaises(Unsupported):
            marching_cubes(d,0.)
        with session("cpu"):
            self.assertEqual(marching_cubes(d,0.)[0].shape,(0,3))
            with self.assertRaises(Unsupported):
                project_grid(d,torch.ones(1,15),None,4)
            with self.assertRaises(ValueError):
                marching_cubes(d*float("nan"),1)

    def check_projection(self,device):
        torch.manual_seed(47)
        for c,k,size in [(3,5,7),(8,11,13)]:
            planes=torch.randn(3,c,9,11)
            weight,bias=torch.randn(k,c*3),torch.randn(k)
            axis=torch.linspace(-1,1,size)
            xyz=torch.stack(torch.meshgrid(axis,axis,axis,indexing="ij"),-1).reshape(-1,3)
            coords=torch.stack([xyz[:,[0,1]],xyz[:,[0,2]],xyz[:,[1,2]]])[:,None]
            f=F.grid_sample(planes,coords,align_corners=False)
            ref=F.linear(f.flatten(0,2).T,weight,bias)
            with session(device):
                terms=project_grid(planes.to(device),weight.to(device),bias.to(device),size)
                out=torch.cat(list(grid_slabs(terms,3*size*size+1)))
                torch.testing.assert_close(out.cpu(),ref,atol=3e-5,rtol=2e-5)
                if device=="mps":
                    gated=torch.cat(list(silu_slabs(terms,2*size*size+1)))
                    torch.testing.assert_close(gated.cpu(),F.silu(out.cpu().half()),atol=.002,rtol=.002)

    def test_cpu_projection(self):
        self.check_projection("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(),"MPS required")
    def test_mps_projection(self):
        self.check_projection("mps")

    @unittest.skipUnless(torch.backends.mps.is_available(),"MPS required")
    @unittest.skipUnless(find_spec("trimesh"),"Install metalport[geometry] for the independent mesh reference")
    @torch.inference_mode()
    def test_cubes(self):
        from scipy.spatial import cKDTree
        import numpy as np
        import trimesh
        torch.manual_seed(14)
        axis=[torch.arange(s)-(s-1)/2 for s in (17,19,21)]
        sphere=5.25**2-sum(a*a for a in torch.meshgrid(*axis,indexing="ij"))
        for d in (sphere,torch.randn(9,7,14),torch.randn(6,13,17).transpose(0,1)):
            ref,tri=marching_cubes(d,0.)
            v,f=marching_cubes(d.to("mps"),0.)
            v,f=v.cpu().numpy(),f.cpu().numpy()
            self.assertEqual(len(v),len(ref))
            self.assertEqual(len(f),len(tri))
            self.assertTrue(f.min()>=0 and f.max()<len(v))
            error,indices=cKDTree(ref.numpy()).query(v)
            self.assertLess(error.max(),5e-5)
            def faces(x):
                return sorted(map(tuple,np.sort(x,axis=1)))
            self.assertTrue(faces(indices[f])==faces(tri.numpy()),str(d.shape))
            if d is sphere:
                for a,b in [(v,f),(ref.numpy(),tri.numpy())]:
                    mesh=trimesh.Trimesh(a,b,process=False)
                    self.assertTrue(mesh.is_volume,mesh.volume)
        level=torch.arange(3.).view(3,1,1).expand(3,4,5).contiguous()
        for dev in ("cpu","mps"):
            v,f=marching_cubes(level.to(dev),2.)
            self.assertEqual((len(v),len(f)),(20,24))
            torch.testing.assert_close(v[:,0].cpu(),torch.full((20,),2.))
        v,f=marching_cubes(torch.zeros(3,3,3,device="mps"),1.)
        self.assertEqual((len(v),len(f)),(0,0))
