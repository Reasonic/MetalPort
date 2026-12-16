"""Full code tables, boundary neighborhoods and explicit checkpoint contracts."""
import unittest
import torch
from metalport import fp8
from metalport.runtime import session, Unsupported


def cases(dtype):
    codes=torch.arange(256,dtype=torch.uint8)
    values=codes.view(dtype).float()
    pos=values[:127 if dtype==torch.float8_e4m3fn else 124]
    mid=(pos[1:]+pos[:-1])/2
    mid=torch.cat((mid,torch.tensor([464.,61440.])))
    near=torch.cat([mid,mid.nextafter(torch.zeros_like(mid)),mid.nextafter(torch.full_like(mid,float('inf')))])
    random=torch.randn(8193,generator=torch.Generator().manual_seed(108))
    return values,torch.cat((values,near,-near,random,random*50000,random*1e-5))


class Storage(unittest.TestCase):
    def check(self,device):
        with session(device):
            for dtype in (torch.float8_e4m3fn,torch.float8_e5m2):
                expected,src=cases(dtype)
                codes=torch.arange(256,dtype=torch.uint8)
                y=fp8.decode(codes.to(device).view(dtype)).cpu()
                torch.testing.assert_close(y,expected,rtol=0,atol=0,equal_nan=True)
                self.assertTrue(torch.equal(torch.signbit(y[~y.isnan()]),torch.signbit(expected[~y.isnan()])))
                for sat in (True,False):
                    high=torch.finfo(dtype).max
                    ref=(src.clamp(-high,high) if sat else src).to(dtype).view(torch.uint8)
                    sample=torch.nn.functional.pad(src.to(device),(1,2))[1:-2]
                    result=fp8.encode(sample,dtype,saturate=sat).view(torch.uint8).cpu()
                    self.assertEqual(int((result!=ref).sum()),0)
                x=torch.linspace(-4,4,129*17).reshape(129,17).to(dtype)
                for kind,shape in [('row',(129,1)),('column',(1,17)),('tensor',()),('block',(9,2))]:
                    s=torch.rand(shape)+.01
                    expanded=s if kind!='block' else s.repeat_interleave(16,0).repeat_interleave(16,1)[:129,:17]
                    state={'x':x,'scale':s}
                    for dt in (torch.float32,torch.float16,torch.bfloat16):
                        actual=fp8.load_scaled_weights(state,{'x':('scale',kind,16)},device=device,dtype=dt)['x']
                        self.assertEqual(actual.device.type,device)
                        torch.testing.assert_close(actual.cpu(),(x.float()*expanded).to(dt),rtol=0,atol=0)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_mps(self):
        self.check('mps')

    def test_reject(self):
        x=torch.ones(8,7).to(torch.float8_e5m2)
        with session('cpu'):
            for key,scale in [('row',torch.ones(8)),('column',torch.ones(8,1)),('tensor',torch.tensor(-1.)),
                              ('tensor',torch.tensor(float('nan'))),('block',torch.ones(2,3)),('other',torch.ones(8,1))]:
                with self.assertRaises(Unsupported):
                    fp8.load_scaled_weights({'w':x,'s':scale},{'w':('s',key,8)},device='cpu')
            for code in (124,125,126,127):
                x.view(torch.uint8)[0,0]=code
                with self.assertRaises(Unsupported):
                    fp8.load_scaled_weights({'w':x,'s':torch.tensor(1.)},{'w':('s','tensor',8)},device='cpu')
