import unittest
import torch
from torchvision import ops
from metalport import deform as d
from metalport.runtime import session, Unsupported


class Regions(unittest.TestCase):
    def check(self, device):
        torch.manual_seed(181)
        with session(device):
            x=torch.randn(2,4,12,13)
            rois=torch.tensor([[1,.3,.7,9.,10.],[0,1.,1.,11.,8.],[1,-.5,.25,8.,7.]])
            def view(v):
                return torch.cat((v[:1],v)).to(device)[1:]
            for aligned in (True,False):
                for sampling in (0,2):
                    fn=d.RoIAlign((3,4),.9,sampling,aligned=aligned)
                    ref=ops.roi_align(x,rois,(3,4),.9,sampling,aligned)
                    y=fn(view(x),view(rois))
                    self.assertEqual(y.device.type,device)
                    torch.testing.assert_close(y.cpu(),ref,atol=5e-6,rtol=2e-5)
                    self.assertEqual(fn(view(x),view(rois)[:0]).shape,(0,4,3,4))
            for cls in (d.DeformConv2dPack,d.ModulatedDeformConv2dPack):
                m=cls(4,6,3,2,2,2,groups=2,deform_groups=2)
                m.conv_offset.weight.normal_(0,.04)
                packed=m.conv_offset(x)
                mask=None
                if cls==d.ModulatedDeformConv2dPack:
                    a,b,c=packed.chunk(3,1)
                    packed,mask=torch.cat((a,b),1),c.sigmoid()
                ref=ops.deform_conv2d(x,packed,m.weight,m.bias,2,2,2,mask)
                torch.testing.assert_close(m.to(device)(view(x)).cpu(),ref,atol=2e-5,rtol=2e-5)
            b=torch.tensor([[0.,0.,3.,3.],[1.,0.,4.,3.],[1.,0.,4.,3.],[8.,7.,9.,8.]])
            s=torch.tensor([.8,.7,.6,.5])
            labels=torch.tensor([0,0,2,2])
            for off in (0,1):
                r=b.clone()
                r[:,2:]+=off
                ids=ops.nms(r[:3],s[:3],.55)[:2]
                y,k=d.nms(view(b),view(s),.55,off,.5,2)
                torch.testing.assert_close(k.cpu(),ids)
                torch.testing.assert_close(y.cpu(),torch.cat((b[ids],s[ids,None]),1))
            for n in (0,4):
                args=(view(b)[:n],view(s)[:n],view(labels)[:n])
                for cfg in (None,dict(type='nms',iou_threshold=.4)):
                    _,ids=d.batched_nms(*args,cfg)
                    expected=ops.batched_nms(b[:n],s[:n],labels[:n],.4) if cfg else s[:n].argsort(descending=True)
                    torch.testing.assert_close(ids.cpu(),expected)
            for bad in (-1.,.5,2.,float('nan')):
                with self.assertRaises(ValueError):
                    d.roi_align(view(x),x.new_tensor([[bad,0.,0.,2.,2.]]).to(device),2)
            with self.assertRaises(Unsupported):
                d.roi_align(view(x),view(rois),3,pool_mode='max')
            with self.assertRaises(Unsupported):
                d.batched_nms(*args,dict(type='soft_nms',iou_threshold=.4))

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_held_out(self):
        g=torch.Generator().manual_seed(120)
        with session('mps'):
            for n,c,h,w in [(3,7,9,31),(1,12,1,1),(2,9,35,29)]:
                x=torch.randn(n,c,h,w,generator=g)
                a=torch.rand(73,2,generator=g)*torch.tensor([w,h])-3
                b=a+torch.rand(73,2,generator=g)*9
                r=torch.cat((torch.randint(0,n,(73,1),generator=g),a,b),dim=1)
                for aligned in (True,False):
                    for ratio in (0,1,3):
                        ref=ops.roi_align(x,r,(5,2),.73,ratio,aligned)
                        actual=d.roi_align(x.to('mps'),r.to('mps'),(5,2),.73,ratio,aligned=aligned)
                        torch.testing.assert_close(actual.cpu(),ref,atol=1e-5,rtol=1e-5)
