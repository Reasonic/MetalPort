import unittest

import torch

from metalport.packed_linear import BlockFP8Linear
from metalport.runtime import Unsupported


class PackedWeights(unittest.TestCase):
    def test_invalid_storage(self):
        w=torch.ones((129,256)).to(torch.float8_e4m3fn)
        s=torch.ones((2,2))
        for weight,scale in ((w.float(),s),(w,s[:1]),(w[:,:129].contiguous(),s),(w,s*0),
                             (w,s*float('nan')),(w,s*float('inf')),(w,s*2e37)):
            with self.assertRaises(Unsupported):
                BlockFP8Linear(weight,scale)
        w.view(torch.uint8)[-1,-1]=127
        with self.assertRaises(Unsupported):
            BlockFP8Linear(w,s)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    @torch.inference_mode()
    def test_finite_codes(self):
        gen=torch.Generator().manual_seed(119)
        for dtype,top in ((torch.float8_e4m3fn,127),(torch.float8_e5m2,124)):
            all_codes=torch.arange(256,dtype=torch.uint8)
            data=all_codes[(all_codes&127)<top].repeat(200)[5:5+131*256].view(131,256)
            weight=data.view(dtype)
            scale=torch.tensor([[.125,.25],[.75,.03125]])
            layer=BlockFP8Linear(weight,scale)
            self.assertEqual(layer.nbytes,weight.numel()+16)
            x=torch.randn((7,257),generator=gen)
            y=layer(x.to('mps')[:,1:])
            expanded=weight.double()*scale.repeat_interleave(128,0)[:131].repeat_interleave(128,1)
            ref=x[:,1:].double()@expanded.T
            self.assertLess(float((y.cpu().double()-ref).norm()/ref.norm()),1e-6)
            with self.assertRaises(Unsupported):
                layer(x.to('mps'))

    @torch.inference_mode()
    def test_bank_contract(self):
        from metalport.experts import ExpertBank
        with torch.device('meta'):
            experts=torch.nn.ModuleList([torch.nn.ModuleList([
                torch.nn.Linear(128,128,bias=False) for _ in range(3)]) for _ in range(2)]).eval()
        names=tuple(experts[0].state_dict())
        specs={k:(k+'.scale','block',128) for k in names}
        state={k:torch.eye(128).to(torch.float8_e4m3fn) for k in names}
        state.update({k+'.scale':torch.ones(1,1) for k in names})

        def build(keys,device='mps'):
            return ExpertBank(experts,lambda _:state,capacity=1,device=device,
                              dtype=torch.float32,fp8_specs=specs,packed_swiglu=keys)

        with self.assertRaises(Unsupported):
            build(names,'cpu')
        with self.assertRaises(Unsupported):
            build(names[:2]+names[:1])
        if torch.backends.mps.is_available():
            bank=build(names)
            x=torch.randn(2,128,device='mps')
            y=torch.nn.functional.silu(x)*x
            for i in (0,0,1,0):
                torch.testing.assert_close(bank[i](x),y)
                self.assertEqual(bank.resident_bytes,3*(128**2+4))
            self.assertEqual((bank.hits,bank.evictions),(1,2))
            state[names[0]]=state[names[0]][:64]
            with self.assertRaises(Unsupported):
                bank[1](x)
            self.assertFalse(bank.resident)
