import unittest

import torch

from metalport.packed_linear import BlockFP8Linear, PackedGatedMLP, _tile
from metalport.runtime import Unsupported


class PackedWeights(unittest.TestCase):
    def test_reuse_dispatch(self):
        for n in range(1, 34):
            self.assertEqual(_tile(n, 130, False), 1)
            self.assertEqual(_tile(n, 131, True), 1)
            self.assertEqual(_tile(n, 130, True), n if n < 3 else 4)
        for bad in (0, 1, 'yes', None):
            with self.assertRaises(Unsupported):
                _tile(4, 128, bad)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS')
    @torch.inference_mode()
    def test_reuse_exact(self):
        gen = torch.Generator().manual_seed(779)
        for dtype, limit in ((torch.float8_e4m3fn, 127), (torch.float8_e5m2, 124)):
            codes = torch.arange(256, dtype=torch.uint8)
            legal = codes[(codes & 127) < limit]
            for rows in (129, 130, 256):
                w = legal.repeat(400)[3:3+rows*256].view(rows, 256).view(dtype)
                scale = torch.rand(2, 2, generator=gen) + 0.1
                layer = BlockFP8Linear(w, scale)
                for n in (1, 2, 3, 4, 5, 7, 8, 17, 32):
                    x = torch.randn(n, 257, generator=gen).to('mps')[:, 1:]
                    before = x.cpu().clone()
                    control = layer(x).cpu().view(torch.int32)
                    actual = layer(x, reuse=True).cpu().view(torch.int32)
                    self.assertTrue(torch.equal(control, actual), (dtype, n, rows))
                    self.assertTrue(torch.equal(before, x.cpu()))

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS')
    @torch.inference_mode()
    def test_gated_reuse(self):
        gen = torch.Generator().manual_seed(433)
        names = ('gate', 'up', 'down')
        state = {}
        for k in names:
            shape = (256, 128) if k == 'down' else (128, 256)
            state[k] = torch.randn(*shape, generator=gen).to(torch.float8_e4m3fn)
            state[k + '_s'] = torch.full(tuple(d//128 for d in shape), 0.03125)
        specs = {k: (k+'_s', 'block', 128) for k in names}
        expert = PackedGatedMLP._from_bank(state, names, specs, 'mps')
        x = torch.randn(13, 256, generator=gen).to('mps')
        self.assertTrue(torch.equal(expert(x).cpu().view(torch.int32),
                                    expert(x, reuse=True).cpu().view(torch.int32)))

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

        def build(keys,device='mps',reuse_fp8=False):
            return ExpertBank(experts,lambda _:state,capacity=1,device=device,
                              dtype=torch.float32,fp8_specs=specs,packed_swiglu=keys,
                              reuse_fp8=reuse_fp8)

        with self.assertRaises(Unsupported):
            build(None, reuse_fp8=True)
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
            fast = build(names, reuse_fp8=True)
            for i in (0, 0, 1, 0):
                self.assertTrue(torch.equal(fast[i](x).cpu(), bank[i](x).cpu()))
            self.assertEqual((fast.hits,fast.evictions),(1,2))
            state[names[0]]=state[names[0]][:64]
            with self.assertRaises(Unsupported):
                bank[1](x)
            self.assertFalse(bank.resident)
