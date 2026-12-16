import unittest
import torch
from torch import nn

from metalport.runtime import Unsupported
from metalport.streaming import stream_blocks


def blocks():
    return nn.Sequential(nn.Linear(3,4),nn.Linear(4,3)).to('meta').eval()


class Streaming(unittest.TestCase):
    def compare(self,device):
        with torch.inference_mode():
            model=blocks()
            orig=list(model.parameters())
            ref=nn.Sequential(nn.Linear(3,4),nn.Linear(4,3)).to(device).eval()
            calls=[]
            def load(i):
                self.assertTrue(all(p.is_meta for p in model.parameters()))
                calls.append(i)
                return ref[i].state_dict()
            with stream_blocks(model,load,device=device):
                for size in (1,17):
                    x=torch.randn((size,3),device=device)
                    self.assertTrue(torch.equal(model(x),ref(x)))
                    self.assertTrue(all(a is b for a,b in zip(orig,model.parameters())))
            self.assertEqual(calls,[0,1,0,1])
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model))

    def test_cpu(self):
        self.compare('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS needed')
    def test_mps(self):
        self.compare('mps')

    @torch.inference_mode()
    def test_release_on_error(self):
        model=blocks()
        ref=nn.Linear(3,4)
        with stream_blocks(model,lambda i:ref.state_dict(),device='cpu'):
            with self.assertRaises(RuntimeError):
                model(torch.ones(3,8))
            self.assertTrue(all(p.is_meta for p in model.parameters()))
            x=torch.ones(2,3)
            self.assertTrue(torch.equal(model[0](x),ref(x)))

    def test_rejects(self):
        m=blocks()
        with self.assertRaises(Unsupported),stream_blocks(m,lambda i:{},device='cpu'):
            pass
        with torch.inference_mode():
            for items in ([],[m[0],m[0]], [nn.Linear(3,4).eval()], [nn.Linear(3,4,device='meta')],
                          [nn.BatchNorm1d(3,device='meta').eval()]):
                with self.assertRaises(Unsupported),stream_blocks(items,lambda i:{},device='cpu'):
                    pass
            for state in ({},dict(weight=torch.ones(4,3),bias=torch.ones(3)),
                          dict(weight=torch.ones(4,3).half(),bias=torch.ones(4)),
                          dict(weight=torch.ones(4,3,device='meta'),bias=torch.ones(4))):
                with stream_blocks(m,lambda i:state,device='cpu'):
                    with self.assertRaises(Unsupported):
                        m(torch.ones(1,3))
                    self.assertTrue(all(p.is_meta for p in m.parameters()))

    @torch.inference_mode()
    def test_loading_exception_and_retry(self):
        model=blocks()
        first=nn.Linear(3,4).eval()
        attempts=[]
        def source(i):
            attempts.append(i)
            if len(attempts)==1:
                raise OSError('Simulated missing weight shard')
            return first.state_dict()
        x=torch.ones(2,3)
        with stream_blocks(model,source,device='cpu'):
            with self.assertRaisesRegex(OSError,'missing weight'):
                model[0](x)
            self.assertTrue(all(p.is_meta for p in model.parameters()))
            self.assertTrue(torch.equal(model[0](x),first(x)))
        self.assertEqual(attempts,[0,0])

    @torch.inference_mode()
    def test_tied_and_nested(self):
        a=nn.Linear(3,3,device='meta').eval()
        b=nn.Linear(3,3,device='meta').eval()
        b.weight=a.weight
        with self.assertRaises(Unsupported),stream_blocks([a,b],lambda i:{},device='cpu'):
            pass
        model=blocks()
        def source(i):
            model[1](torch.ones(2,4))
            raise AssertionError('Nested application unexpectedly succeeded')
        with stream_blocks(model,source,device='cpu'):
            with self.assertRaisesRegex(Unsupported,'serial'):
                model[0](torch.ones(2,3))
        self.assertTrue(all(p.is_meta for p in model.parameters()))
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model))
