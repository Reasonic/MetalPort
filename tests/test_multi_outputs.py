import importlib.util
import unittest

from metalport.cuda_subset import lower
from metalport.cuda_binding import resolve
from metalport.runtime import Unsupported
from validation.round119.multi import inputs


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class OutputCoverage(unittest.TestCase):
    def test_stores(self):
        code=inputs()['KERNEL']
        self.assertEqual(len(lower(code,'moments').extra_stores),2)
        for old,new in [('diff[i]=','sum[i]='),('a[i]','sum[i]'),('sum[i]=','sum[i+1]='),
                        ('diff[i]=x-y;',''),('sum[i]=','if (x>0.0f) sum[i]='),
                        ('x*y;','x*diff[i];'),('x*y;','x*y; return;'),('x*y;','x*y; diff[i]=x;'),
                        ('sum[i]=','sum[i]+='),('float y=','__syncthreads(); float y=')]:
            self.assertIn(old,code)
            self.assertIsNone(lower(code.replace(old,new),'moments'),new)

    def test_wrapper(self):
        c=inputs()
        def link(wrapper):
            return resolve(c['CPP'],c['KERNEL']+wrapper,['stats'],{})
        self.assertTrue(callable(link(c['WRAPPER']).stats))
        for old,new in [('delta, total','delta, prod'),('total, prod','a, prod'),('total.data','delta.data'),
                        ('delta.data','b.data'),('delta = torch::empty_like(a)','delta = a'),
                        ('prod};','prod}; return {};'),('std::vector<torch::Tensor>','torch::Tensor')]:
            self.assertIn(old,c['WRAPPER'])
            with self.assertRaises(Unsupported):
                link(c['WRAPPER'].replace(old,new))

    def test_output_counts_and_return_order(self):
        import itertools
        import torch
        from metalport.runtime import session
        from validation.round119.nvrtc import inputs as variants
        if not torch.backends.mps.is_available():
            self.skipTest('MPS')
        c=inputs()
        two=c['KERNEL'].replace('float *product, ','').replace('product[i]=x*y;','')
        pair=(c['WRAPPER'].replace('auto prod = torch::empty_like(a);','')
              .replace('prod.data_ptr<float>(), ','').replace('delta, total, prod','delta, total'))
        four=variants()[1][1]
        quad=(c['WRAPPER'].replace('int n =','auto norm = torch::empty_like(a); int n =')
              .replace('prod.data_ptr<float>(), n','prod.data_ptr<float>(), norm.data_ptr<float>(), n')
              .replace('delta, total, prod','delta, total, prod, norm'))
        with session('mps'),torch.inference_mode():
            x=torch.arange(1043,device='cpu',dtype=torch.float32)[16:]/8
            y=torch.arange(1030,device='cpu',dtype=torch.float32)[3:]/4
            table=dict(delta=x-y,total=x+y,prod=x*y,norm=x*x+y*y)
            a=torch.cat((torch.full((7,),-99.),x)).to('mps')[7:]
            b=torch.cat((torch.full((3,),-98.),y)).to('mps')[3:]
            for source,wrapper,n in ((two,pair,2),(four,quad,4)):
                names=list(table)[:n]
                self.assertEqual(len(lower(source,'moments').extra_stores),n-1)
                for order in itertools.permutations(names):
                    host=wrapper.replace(', '.join(names),', '.join(order))
                    fn=resolve(c['CPP'],source+host,['stats'],{}).stats
                    actual=fn(a,b)
                    self.assertEqual(len(actual),n)
                    for key,value in zip(order,actual):
                        self.assertTrue(value.is_mps and torch.equal(value.cpu(),table[key]),key)
            self.assertTrue(torch.equal(a.cpu(),x) and torch.equal(b.cpu(),y))

    def test_mixed_file_exports(self):
        import tempfile
        from pathlib import Path
        import torch
        from metalport.extension_ops import load
        from metalport.runtime import session
        from validation.round33.fixtures import ONE,UNARY
        c=inputs()
        declarations=ONE+c['CPP']+'''
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("parts", &stats);
            m.def("quadratic", &square);
        }'''
        flags=dict(extra_cflags=['-std=c++17'],extra_cuda_cflags=['--std=c++17','-O3'])
        with tempfile.TemporaryDirectory() as folder,session('mps'),torch.inference_mode():
            a,b,cpp=[Path(folder)/name for name in ('split.cu','other.cu','module.cpp')]
            a.write_text(c['KERNEL']+c['WRAPPER'])
            b.write_text(UNARY)
            cpp.write_text(declarations)
            files=[a,cpp,b]
            lib=load('combined',files,**flags)
            if torch.backends.mps.is_available():
                x=torch.arange(4097,dtype=torch.float32,device='mps')
                y=x/8
                results=lib.parts(x,y)
                for out,target in zip(results,(x-y,x+y,x*y)):
                    self.assertTrue(torch.equal(out,target))
                ref=(x.cpu().double().square()-1.5).float()
                self.assertTrue(torch.equal(lib.quadratic(x).cpu(),ref))
            with self.assertRaises(Unsupported):
                load('bad',files,extra_cuda_cflags=['--std=c++17','--use_fast_math'])
            for old,new in [('std::vector<torch::Tensor>', 'torch::Tensor'),
                            ('torch::Tensor square','std::vector<torch::Tensor> square')]:
                cpp.write_text(declarations.replace(old,new))
                with self.assertRaises(Unsupported):
                    load('bad',files,**flags)
