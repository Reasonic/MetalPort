import tempfile
from pathlib import Path
import unittest

import torch

import metalport
from metalport.aten_binding import resolve_aten,validate_companion
from metalport.compat import prepare,transform
from metalport.cupy_ops import RawKernel
from metalport.infer_attention import single_prefill_with_kv_cache
from metalport.runtime import Unsupported
from test_compatibility_paths import UNIT


ROW="""import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import tanh as nonlinear

@triton.jit
def run(x,y,s,t,n:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    x+=r*s
    y+=r*t
    j=tl.arange(0,B)
    m=j<n
    a=tl.load(x+j,mask=m,other=0).to(tl.float32)
    b=nonlinear(2*0.3*a)
    tl.store(y+j,b,mask=m)
"""
DECL='TORCH_LIBRARY(custom_ops, reg) { reg.def("square(Tensor a) -> Tensor"); }'
CUDA="""extern "C" __global__ void curve(const float *x,float *y,int n){
int i=blockIdx.x*blockDim.x+threadIdx.x;
if(i<n) y[i]=tanhf(x[i]);
}"""


class SourceMath(unittest.TestCase):
    def test_binding_rejections(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'row.py'
            p.write_text(ROW)
            self.assertEqual(prepare(p)['review_count'],0)
            for modified in (ROW+'\nother=nonlinear\n',ROW+'\nnonlinear=foo\n',
                             ROW.replace('nonlinear(2','nonlinear(a,2'),ROW.replace('tanh as','sin as'),
                             ROW.replace('2*0.3','3e38*3e38'),ROW.replace('j<n','j<=n')):
                p.write_text(modified)
                self.assertGreater(prepare(p)['review_count'],0)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_independent_origins(self):
        with tempfile.TemporaryDirectory() as folder,metalport.enable('mps') as ctx:
            p=Path(folder)/'row.py'
            p.write_text(ROW)
            env={}
            exec(transform(p)[0],env)
            x=torch.arange(51,device='mps',dtype=torch.float32).reshape(3,17)[:,3:14]
            storage=torch.full((3,21),-999.,device='mps')
            y=storage[:,7:18]
            env['run'][(3,)](x,y,17,21,11,16)
            torch.testing.assert_close(y,torch.tanh(.6*x))
            self.assertEqual(ctx.counts['triton.rows/pitched_metal'],1)
            self.assertTrue((storage[:,:7]==-999.).all() and (storage[:,18:]==-999.).all())

    def test_qualified_cuda_math(self):
        self.assertIsNotNone(RawKernel(CUDA,'curve',('--std=c++17',)).program)
        for source in (CUDA.replace('tanhf','other'),CUDA.replace('x[i]','x[i+1]'),
                       CUDA.replace('x[i]','x[i],x[i]'),CUDA.replace('int n','int tanhf'),
                       CUDA.replace('y[i]=','y[i]=0.0f; y[i]=')):
            with self.assertRaises(Unsupported):
                RawKernel(source,'curve')
        for kwargs in (dict(backend='nvcc'),dict(options=('--use_fast_math',)),dict(options=['--std=c++17'])):
            with self.assertRaises(Unsupported):
                RawKernel(CUDA,'curve',**kwargs)

    def test_companion_schema(self):
        ns,m=resolve_aten(UNIT)
        validate_companion(DECL,ns,m)
        for bad in (DECL+DECL,DECL+' other();',DECL.replace('Tensor a','Tensor(a!) a'),
                    DECL.replace('square','missing'),DECL.replace('reg.def','x.def'),
                    DECL.replace('custom_ops','other'),DECL.replace('Tensor a','float a'),
                    DECL.replace('Tensor a','Tensor a, Tensor a')):
            with self.assertRaises(Unsupported):
                validate_companion(bad,ns,m)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_loader_atomicity(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            caller,cpp,cu=[root/name for name in ('load.py','schema.cpp','kernel.cu')]
            cu.write_text(UNIT)
            cpp.write_text(DECL.replace('square','bad'))
            src="""from torch.utils.cpp_extension import load as build
import torch
build("my_module",inputs,is_python_module=False)
def run(x): return torch.ops.custom_ops.square(x)
"""
            caller.write_text(src)
            env=dict(inputs=[str(cu),str(cpp)])
            with metalport.enable('mps',root=root) as ctx:
                code=transform(caller)[0]
                with self.assertRaises(Unsupported):
                    exec(code,env)
                self.assertFalse(hasattr(torch.ops.custom_ops,'square'))
                cpp.write_text(DECL)
                caller.write_text(src.replace('build("my_module"','path=build("my_module"'))
                with self.assertRaises(Unsupported):
                    exec(transform(caller)[0],env)
                exec(code,env)
                self.assertEqual(ctx.counts['aten/module'],1)
                x=torch.arange(89,dtype=torch.float32,device='mps')
                torch.testing.assert_close(env['run'](x),x*x)
            with self.assertRaises(AttributeError):
                env['run'](x)

    @torch.inference_mode()
    def test_capped_order(self):
        q=torch.tensor([[[1.,-2.]],[[3.,.4]]])
        k=torch.tensor([[[.5,.2]],[[.9,.1]],[[.2,.4]]])
        v=torch.eye(3)[:,None]
        y,s=single_prefill_with_kv_cache(q,k,v,pos_encoding_mode='ALIBI',return_lse=True,
                                         logits_soft_cap=.9,sm_scale=.3)
        delta=torch.arange(3)-torch.arange(2)[:,None]
        logits=.9*torch.tanh((q[:,0]@k[:,0].T*.3+delta/256)*(.3/.9))
        torch.testing.assert_close(y[:,0],logits.softmax(-1))
        torch.testing.assert_close(s[:,0],logits.exp().sum(1).log2())
