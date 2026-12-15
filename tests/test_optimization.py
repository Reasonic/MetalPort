import unittest
import torch
from torch import nn
from torch.nn import functional as F
from metalport.deform import grid_reference
from metalport.precision import Region, apply_regions
from metalport.tuning import select
from metalport.runtime import session, Unsupported
from metalport.guided import guided_deform
from metalport.normalize import unit_norm
from metalport.spatial import flow_warp, shuffle_activation
from metalport.directions import pack_directions, sum_directions


class Precision(unittest.TestCase):
    def test_regions(self):
        net=nn.Sequential(nn.Linear(4,3),nn.ReLU(),nn.Linear(3,2)).eval()
        x=torch.rand(5,4)
        keys=list(net.state_dict())
        expected=net(x)
        apply_regions(net,[Region("0"),Region("2")])
        self.assertEqual(list(net.state_dict()),keys)
        with self.assertRaises(RuntimeError):
            net(x)
        with session("cpu"):
            torch.testing.assert_close(net(x),expected,atol=.001,rtol=.001)
        with self.assertRaises(ValueError):
            apply_regions(net,[Region("1")])

    def test_invalid_plans(self):
        shared=nn.Linear(3,3)
        net=nn.Sequential(shared,shared).eval()
        for paths in [["0"],["0",""],["2"],["1","1"]]:
            with self.assertRaises(ValueError):
                apply_regions(net,map(Region,paths))
            self.assertEqual(shared.weight.dtype,torch.float32)

    def test_selection(self):
        candidates=dict(base=lambda x:x,wrong=lambda x:x+1,bad=lambda x:x*float("nan"),
                        shape=lambda x:x[:1],metric=lambda x:x+.001,similar=lambda x:x.clone())
        report=select(candidates,[torch.ones(2),torch.ones(3)],"cpu",reference="base",
                      max_abs=.1,max_relative_l2=.1,min_speedup=1e6,
                      accept=lambda case,ref,y:torch.equal(ref,y))
        self.assertEqual(report["selected"],"base")
        rows=report["results"]
        for key in ("wrong","bad","shape","metric"):
            self.assertIn("rejected",rows[key])
            self.assertFalse(rows[key]["warm_ms"])
        self.assertEqual(len(rows["similar"]["warm_ms"]),2)


@unittest.skipUnless(torch.backends.mps.is_available(),"requires MPS")
class Kernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(512)
        self.enterContext(session("mps"))

    def test_norm(self):
        for width in (1,17,32,65,256,1024):
            x=torch.randn(4,3,width)
            x[1,0].zero_()
            src=x.to("mps")[1:].transpose(0,1)
            actual=unit_norm(src).cpu()
            expected=F.normalize(x[1:].transpose(0,1),dim=-1)
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        with self.assertRaises(Unsupported):
            unit_norm(src.half())

    def test_warp(self):
        for c,h,w in [(2,1,5),(3,9,1),(11,5,9),(16,12,11)]:
            src=torch.randn(3,c,h,w)
            flow=torch.randn(3,2,h,w)*2
            flow[1,:,0,0]=-.25
            y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing="ij")
            grid=torch.stack((2*(x+.5+flow[1:,0])/w-1,2*(y+.5+flow[1:,1])/h-1),-1)
            for pad in ("border","zeros"):
                for dt in (torch.float32,torch.float16):
                    a=src.to(dt)
                    ref=F.grid_sample(a[1:].float(),grid,padding_mode=pad,align_corners=False)
                    out=flow_warp(a.to("mps")[1:],flow.to("mps")[1:],pad)
                    torch.testing.assert_close(out.cpu().float(),ref,atol=.002 if dt==torch.float16 else 8e-6,rtol=1e-5)

    def test_shuffle(self):
        for r in (1,2,3,4):
            for dt in (torch.float32,torch.float16):
                x=torch.randn(2,5*r*r,7,11).to(dt).transpose(2,3)
                ref=F.leaky_relu(F.pixel_shuffle(x.float(),r),.1).to(dt)
                out=shuffle_activation(x.to("mps"),r,.1)
                torch.testing.assert_close(out.cpu(),ref,atol=.0005,rtol=.001)
        with self.assertRaises(ValueError):
            shuffle_activation(x.to("mps"),3)

    def test_directions(self):
        for h,w in [(1,7),(3,5),(32,19)]:
            x=torch.randn(3,11,h,w)
            y=torch.stack([x.flatten(2),x.transpose(2,3).flatten(2)],1)
            ref=torch.cat([y,y.flip(-1)],1)
            torch.testing.assert_close(pack_directions(x.to("mps")).cpu(),ref)
            z=torch.randn_like(ref)
            a,b,c,d=z.unbind(1)
            def transpose(v):
                return v.reshape(3,11,w,h).transpose(2,3).flatten(2)
            expected=a+c.flip(-1)+transpose(b)+transpose(d.flip(-1))
            torch.testing.assert_close(sum_directions(z.to("mps"),h,w).cpu(),expected)

    def test_guided(self):
        for count,c,g,kh,kw in [(1,5,1,1,3),(1,8,4,3,3),(2,6,4,3,5),(2,16,4,3,3)]:
            n,h,w=2,7,11
            src=[torch.randn(n,c,h,w) for _ in range(count)]
            flows=[torch.randn(n,2,h,w) for _ in range(count)]
            pred=torch.randn(n,3*g*kh*kw,h,w)
            weight=torch.randn(7,count*c,kh,kw)*.05
            bias=torch.randn(7)
            for dt in (torch.float32,torch.float16):
                xs=[x.to(dt) for x in src]
                logits=pred.to(dt)
                a,b=logits.float().split([2*g*kh*kw,g*kh*kw],1)
                f=torch.cat([v.flip(1).repeat(1,g*kh*kw//count,1,1) for v in flows],1)
                ref=grid_reference(torch.cat(xs,1).float(),f+2.5*a.tanh(),b.sigmoid(),weight.to(dt).float(),
                                   bias,(1,1),(kh//2,kw//2),(1,1),1,g)
                args=([v.to("mps") for v in xs],[v.to("mps") for v in flows],
                      logits.to("mps"),weight.to("mps",dt),bias.to("mps"))
                out=guided_deform(*args,limit=2.5,deform_groups=g)
                torch.testing.assert_close(out.cpu().float(),ref,atol=.004 if dt==torch.float16 else 1e-5,rtol=1e-5)
                with self.assertRaises(Unsupported):
                    guided_deform(*args,limit=1,deform_groups=g+1)


if __name__=="__main__":
    unittest.main()
