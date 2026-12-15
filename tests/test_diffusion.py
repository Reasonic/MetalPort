import unittest
import torch
from torch import nn

from metalport.runtime import session, Unsupported
from metalport.diffusion import load_block, static_kv, rms_rotary


class Diffusion(unittest.TestCase):
    def test_stream(self):
        layer = nn.Sequential(nn.Linear(5,8),nn.SiLU(),nn.Linear(8,5)).eval()
        state = {"block."+k:v for k,v in layer.state_dict().items()}
        with torch.device("meta"):
            template = nn.Sequential(nn.Linear(5,8),nn.SiLU(),nn.Linear(8,5)).eval()
        with session("cpu"):
            test = load_block(template,state.__getitem__,"block.","cpu",torch.float32)
            x = torch.randn(1,3,5)
            torch.testing.assert_close(test(x), layer(x))
            self.assertTrue(all(p.is_meta for p in template.parameters()))
            with self.assertRaises(KeyError):
                load_block(template,state.__getitem__,"bad.","cpu",torch.float32)
            with self.assertRaises(Unsupported):
                load_block(layer,state.__getitem__,"block.","cpu",torch.float32)

    def test_projections(self):
        with session("cpu"):
            k, v, norm = nn.Linear(8,12), nn.Linear(8,12), nn.RMSNorm(12)
            for c in (torch.randn(2,4,8),torch.randn(2,7,8)):
                a,b = static_kv(c,k,v,3,norm)
                torch.testing.assert_close(a,norm(k(c)).view(2,-1,3,4))
                torch.testing.assert_close(b,v(c).view(2,-1,3,4))
                with self.assertRaises(Unsupported):
                    static_kv(c,k,v,5)

    def check_rotate(self,device,dtype):
        gen = torch.Generator().manual_seed(8)
        for b,t,d,h in [(2,11,1536,128),(1,3,30,6),(3,32,512,64)]:
            x = torch.randn(b+1,t,d,generator=gen,dtype=dtype).to(device)[1:]
            weight = torch.rand(d,generator=gen,dtype=dtype).to(device)
            angles = torch.randn(1,t,1,h//2,generator=gen).repeat_interleave(2,-1)
            with session(device):
                actual = rms_rotary(x,weight,angles.cos().to(device),angles.sin().to(device))
                ref = nn.functional.rms_norm(x.cpu().float(),(d,),weight.cpu().float(),1e-6).to(dtype)
                ref = ref.float().view(b,t,-1,h)
                pairs = ref.unflatten(-1,(-1,2))
                partner = torch.stack((-pairs[...,1],pairs[...,0]),dim=-1).flatten(-2)
                expected = (ref*angles.cos()+partner*angles.sin()).flatten(2).to(dtype)
                error = (actual.cpu().float()-expected.float()).norm()/expected.float().norm()
                self.assertLess(float(error),.001 if dtype==torch.bfloat16 else .0002)

    def test_reference(self):
        self.check_rotate("cpu",torch.float32)

    @unittest.skipUnless(torch.backends.mps.is_available(),"Needs MPS")
    def test_metal(self):
        for dtype in (torch.float16,torch.bfloat16):
            self.check_rotate("mps",dtype)

    def check_window(self,device):
        from metalport.diffusion import TemporalConv,video_attention
        with session(device):
            for kt in (1,3):
                conv = nn.Conv3d(4,7,(kt,3,1),bias=kt>1).eval()
                frames = torch.randn(2,4,6,11,9)
                ref = conv(nn.functional.pad(frames,(0,0,1,1,kt-1,0)))
                layer = TemporalConv(conv).to(device)
                pieces = []
                for i,j in [(0,1),(1,3),(3,6)]:
                    cache = frames[:,:,max(0,i-kt+1):i].to(device) if i and kt>1 else None
                    pieces.append(layer(frames[:,:,i:j].to(device),cache))
                torch.testing.assert_close(torch.cat(pieces,2).cpu(),ref,atol=1e-5,rtol=1e-5)
            q,k,v = [torch.randn(2,n,3,16,device=device) for n in (31,17,17)]
            a = video_attention(q,k,v,4*2*3*17*5)
            torch.testing.assert_close(a,video_attention(q,k,v),atol=1e-5,rtol=1e-5)

    def test_window(self):
        self.check_window("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(),"Needs MPS")
    def test_window_mps(self):
        self.check_window("mps")

    @unittest.skipUnless(torch.backends.mps.is_available(),"Needs MPS")
    def test_large_causal_padding(self):
        # Exercise the first two calls while the left context is only partly filled.
        from metalport.diffusion import TemporalConv
        with session("mps"):
            conv = nn.Conv3d(96,3,3).eval()
            frames = torch.randn(1,96,2,256,256)
            reference = conv(nn.functional.pad(frames,(1,1,1,1,2,0)))
            layer = TemporalConv(conv).to("mps")
            first,second = frames.to("mps").split(1,dim=2)
            y = torch.cat([layer(first),layer(second,first)],dim=2)
            torch.testing.assert_close(y.cpu(),reference,atol=3e-5,rtol=1e-4)
