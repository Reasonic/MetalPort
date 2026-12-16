import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from metalport.fp8 import load_scaled_weights, scaled_weight
from metalport.runtime import Unsupported,session
from metalport.sharding import _read


@unittest.skipUnless(importlib.util.find_spec('safetensors'),'optional safetensors')
class FP8Shards(unittest.TestCase):
    def check_slices(self,device):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp, session(device):
            path=Path(tmp)/'weights.safetensors'
            keys=('g','u','d')
            scales=('a','b','c')
            for dtype in (torch.float8_e4m3fn,torch.float8_e5m2):
                state={}
                expected=[]
                for j,(k,s) in enumerate(zip(keys,scales)):
                    m,n=(11,13) if j==2 else (13,11)
                    state[k]=(torch.arange(m*n).reshape(m,n)%7-3).float().to(dtype)
                    state[s]=(torch.arange(12).float().reshape((m+3)//4,(n+3)//4)+1+j)*.125
                    full=state[s].repeat_interleave(4,0).repeat_interleave(4,1)
                    expected.append(state[k].float()*full[:m,:n])
                save_file(state,str(path))
                parts=[_read(path,keys,i,5,device,scale_names=scales,block_size=4) for i in range(5)]
                self.assertEqual(len({x[0] for x in parts}),1)
                for j,ref in enumerate(expected):
                    combined=torch.cat([p[2][j] for p in parts],dim=int(j==2))
                    self.assertEqual(combined.device.type,device)
                    torch.testing.assert_close(combined.cpu(),ref,atol=0,rtol=0)

    def test_cpu(self):
        self.check_slices('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check_slices('mps')

    def test_rejections(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp, session('cpu'):
            path=Path(tmp)/'weights.safetensors'
            base={k:torch.ones(5,5).to(torch.float8_e4m3fn) for k in 'gud'}
            base.update({k:torch.ones(2,2) for k in 'abc'})
            def verify(names=('a','b','c'),block=4):
                with self.assertRaises(Unsupported):
                    _read(path,tuple('gud'),0,2,'cpu',scale_names=names,block_size=block)
            save_file(base,str(path))
            verify(('a','b','a'))
            verify(('a','b','g'))
            verify(('a','b'))
            verify(None)
            verify(block=3)
            for bad in (torch.ones(1,2),torch.ones(2,2).half(),torch.zeros(2,2),
                        torch.full((2,2),float('nan')),torch.full((2,2),-1.)):
                save_file({**base,'b':bad},str(path))
                verify()
            for offset in ((4,0),(-1,0),(True,1),(1,),[0,0]):
                with self.assertRaises(Unsupported):
                    scaled_weight(base['g'],base['a'],layout='block',block_size=4,block_offset=offset)
            with self.assertRaises(Unsupported):
                load_scaled_weights(base,{'g':('a','block',4)},device='cpu',block_offsets={'u':(1,0)})
