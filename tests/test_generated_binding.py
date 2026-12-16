from pathlib import Path
import importlib.util
import tempfile
import unittest
import torch
from metalport.extension_ops import load_inline,load
from metalport.runtime import session,Unsupported
from validation.round33.fixtures import CPP,CU,FILES


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional source parser')
class Binding(unittest.TestCase):
    def test_contract(self):
        with session('cpu'):
            for cpp,cu,options in [(CPP+'\nvoid other();',CU,{}),(CPP,CU,dict(extra_cuda_cflags=['-DCHANGE'])),
                                   (CPP,CU,dict(extra_cflags=['-ffast-math'])),(CPP,CU,dict(with_cuda=False)),
                                   (CPP.replace('Tensor b','Tensor c'),CU,{})]:
                with self.assertRaises(Unsupported):
                    load_inline('x',cpp,cu,functions='blend',**options)
            for src,dst in [('n+127','n+128'),('128,128','128,256'),('return out','return a'),
                            ('a.data_ptr','b.data_ptr'),('torch::empty_like(a)','torch::zeros_like(a)'),
                            ('a.numel()','a.size(0)'),('z[i]','z[i+1]'),('int count','long count'),
                            ('b.data_ptr<float>()','b.data_ptr<float>()+1'),('int n','a.zero_(); int n')]:
                with self.assertRaises(Unsupported):
                    load_inline('x',CPP,CU.replace(src,dst),functions=['blend'])
            with tempfile.TemporaryDirectory() as tmp:
                a,b=Path(tmp)/'binding.cpp',Path(tmp)/'kernel.cu'
                a.write_text(FILES)
                b.write_text(CU)
                self.assertTrue(callable(load('x',[a,b]).combine))
                a.write_text(FILES.replace('&blend','&alias'))
                with self.assertRaises(Unsupported):
                    load('x',[a,b])

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        with session('mps'):
            fn=load_inline('x',CPP,CU,functions='blend').blend
            x=torch.arange(19,device='mps').float()[1:]
            y=x.flip(0)
            torch.testing.assert_close(fn(x,y),y+.25*(x-y))
            for bad in (y[::2],y.view(2,9),y.half(),y.cpu()):
                with self.assertRaises(Unsupported):
                    fn(x,bad)
