import unittest
import torch
from torch.nn import functional as F
from metalport.runtime import session, Unsupported
from metalport.recurrent import gated_scan, causal_depthwise
from metalport.portable import prepare, quality, fastest
from metalport.steps import StepCache


class PortTests(unittest.TestCase):
    def test_tiles(self):
        from metalport.diffusion import tile_axis
        for limit,overlap in ((56,8),(32,8),(6,0),(11,10)):
            for n in range(1,260):
                size,starts = tile_axis(n,limit,overlap)
                self.assertLessEqual(size,limit)
                self.assertEqual((starts[0],starts[-1]+size),(0,n))
                self.assertTrue(all(0<b-a<=size-overlap for a,b in zip(starts,starts[1:])))
        with self.assertRaises(ValueError):
            tile_axis(30,8,8)

    def test_scan(self):
        torch.manual_seed(81)
        for n,t,d,s in ((2,7,5,3),(1,35,160,16),(2,1,32,32)):
            x,dt,g = torch.randn(3,n,t,d)
            b,c = torch.randn(2,n,t,s)
            a,skip = -torch.rand(d,s),torch.randn(d)
            state = torch.randn(n,d,s)
            parts = (x,dt,a,b,c,skip,g,state)
            with session("cpu"):
                y,last = gated_scan(*parts)
            if torch.backends.mps.is_available():
                with session("mps"):
                    # A nonzero storage offset exercises vector slices from a projection.
                    pack = torch.randn(2,n,t,d,device="mps")
                    pack[1].copy_(dt)
                    args = [v.to("mps") for v in parts]
                    args[1] = pack[1]
                    out,fin = gated_scan(*args)
                    torch.testing.assert_close(out.cpu(),y,atol=2e-5,rtol=1e-5)
                    torch.testing.assert_close(fin.cpu(),last,atol=2e-5,rtol=1e-5)
                    torch.testing.assert_close(args[-1].cpu(),state)
        with session("cpu"),self.assertRaises(Unsupported):
            gated_scan(x,dt,a,b[:,:,:1],c,skip,g)

    def test_causal(self):
        for k in (1,4,8):
            x,w = torch.randn(2,9,5),torch.randn(5,1,k)
            ref = F.silu(F.conv1d(F.pad(x.transpose(1,2),(k-1,0)),w,groups=5)).transpose(1,2)
            past = None
            chunks = []
            for seq in x.split([2,1,6],1):
                y,past = causal_depthwise(seq,w,history=past)
                chunks.append(y)
            torch.testing.assert_close(torch.cat(chunks,1),ref)

    def test_cache(self):
        cache = StepCache(.1,7)
        values = [cache.evaluate(i,lambda a,b:0.,lambda:i) for i in range(7)]
        self.assertEqual(values,[0,1,1,3,3,5,6])
        with self.assertRaises(RuntimeError):
            cache.evaluate(7,None,None)
        with self.assertRaises(ValueError):
            StepCache(float('nan'),7)

    def test_quality(self):
        y = torch.ones(4)
        self.assertFalse(quality(y,y,.1,lambda a,b:False)["passed"])
        self.assertFalse(quality(y*float("nan"),y,.1,None)["passed"])
        self.assertFalse(quality(y.long()+1,y.long(),1,None)["passed"])
        rows = dict(cpu=dict(passed=True,median_ms=.1),mps=dict(passed=True,median_ms=10),
                    half=dict(passed=True,median_ms=9.9),bad=dict(passed=False,median_ms=1))
        self.assertEqual(fastest(rows),"mps")
        rows["half"]["median_ms"]=5
        self.assertEqual(fastest(rows),"half")
        with self.assertRaises(Unsupported):
            fastest({"cpu":rows["cpu"]})

    def test_input_types(self):
        model = torch.nn.Linear(4,3)
        m,d = prepare(model,dict(ids=torch.arange(4),x=torch.rand(4).double()),"cpu")
        self.assertEqual(d["ids"].dtype,torch.long)
        self.assertEqual(d["x"].dtype,torch.float32)
        self.assertFalse(m.training)
