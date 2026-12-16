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
                            ('a.data_ptr','b.data_ptr'),('torch::empty_like(a)','torch::zeros_like(b)'),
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


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional source parser')
class OutputAllocation(unittest.TestCase):
    allocation='auto out = torch::empty_like(a);'
    extent='int n = a.numel();'

    def source(self,kind='auto',first=True):
        count=self.extent.replace('int n',kind+' n')
        create=self.allocation.replace('empty_like','zeros_like')
        body='\n    '.join([count,create] if first else [create,count])
        return CU.replace(self.allocation+'\n    '+self.extent,body).replace(
            '#include <torch/extension.h>', '#include <torch/extension.h>\n#include <cuda_runtime.h>')

    def bind(self,src,**kw):
        return load_inline('test',CPP,src,functions=['blend'],**kw).blend

    def test_full_coverage(self):
        self.assertTrue(callable(self.bind(CU.replace('empty_like','zeros_like'))))
        for kind in ('auto','int','const auto','const int'):
            for first in (False,True):
                src=self.source(kind,first)
                self.assertIn('zeros_like',src)
                self.assertTrue(callable(self.bind(src,extra_cflags=[''],extra_ldflags=[''])))
                self.assertTrue(callable(self.bind(src.replace('zeros_like','empty_like'))))

    def test_declaration_guards(self):
        src=self.source()
        for old,new in [('a.numel','b.numel'),('auto n','float n'),('auto n','auto out'),
                        ('auto n','auto a'),('a.numel()','a.numel()-1'),('zeros_like','ones_like'),
                        ('zeros_like(a)','zeros_like(a,a.options())'),('z[i]=','z[i]+='),
                        ('i<count','i<count-1'),('a.numel();','a.numel(); a.zero_();'),
                        ('cuda_runtime.h','cuda_runtimeXh'),('torch/extension.h','torch/extensionXh'),
                        ('<cuda_runtime.h>','"cuda_runtime.h"'),('n+127','n+126')]:
            self.assertIn(old,src)
            with self.subTest(new=new),self.assertRaises(Unsupported):
                self.bind(src.replace(old,new))

    def test_flag_guards(self):
        for kw in [dict(extra_ldflags=['-lm']),dict(extra_ldflags=['','-O2']),
                   dict(extra_ldflags=''),dict(extra_cflags=[' ']),dict(extra_cuda_cflags=['-DTEST']),
                   dict(extra_cflags=['',123])]:
            with self.subTest(kw=kw),self.assertRaises(Unsupported):
                self.bind(self.source(),**kw)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_outputs_and_offsets(self):
        with session('mps'):
            x=torch.arange(262,device='mps',dtype=torch.float32)[3:-2]
            y=x.flip(0)
            for first in (False,True):
                op=self.bind(self.source(first=first))
                result=op(x,y)
                self.assertTrue(result.is_mps and torch.equal(result,y+.25*(x-y)))
                self.assertNotIn(result.data_ptr(),[x.data_ptr(),y.data_ptr()])
                for other in (y[1:],y.half(),y.cpu()):
                    with self.assertRaises(Unsupported):
                        op(x,other)
