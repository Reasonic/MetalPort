import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import metalport
from metalport import cupy_ops as cp
from metalport.aten_binding import resolve_aten
from metalport.compat import prepare, transform
from metalport.infer_attention import single_prefill_with_kv_cache
from metalport.runtime import Unsupported
from validation.round98.tune import TUNE

# One new unary operation in a separate namespace exercises structural matching.
UNIT="""namespace custom_ops {
__global__ void squared(const float* src, float* dst, int n) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n) dst[i]=src[i]*src[i];
}
at::Tensor eval_square(const at::Tensor& x) {
 TORCH_CHECK(x.dtype()==at::kFloat);
 TORCH_INTERNAL_ASSERT(x.device().type()==at::DeviceType::CUDA);
 at::Tensor xx=x.contiguous();
 at::Tensor yy=at::empty(xx.sizes(),xx.options());
 const float* read=xx.data_ptr<float>();
 float* write=yy.data_ptr<float>();
 int size=xx.numel();
 cudaStream_t q=at::cuda::getCurrentCUDAStream();
 squared<<<(size+63)/64,64,0,q>>>(read,write,size);
 return yy;
}
TORCH_LIBRARY_IMPL(custom_ops,CUDA,binder){
 binder.impl("square",&eval_square);
}
}"""
VECTOR="""import triton
import triton.language as tl
"""+TUNE+"""@triton.jit
def poly(x,y,n_elements,BLOCK_SIZE:tl.constexpr):
    i=tl.program_id(0)*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)
    m=i<n_elements
    v=tl.load(x+i,mask=m)
    tl.store(y+i,v*v+0.25,mask=m)
"""


class Paths(unittest.TestCase):
    def test_tuning_rejections(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'case.py'
            path.write_text(VECTOR)
            self.assertEqual(prepare(path)['review_count'],0)
            for old,new in [('num_warps=2','num_warps=1'),('num_warps=2','pre_hook=f'),
                            ("key=['n_elements']","key=['x']"),("':64","':width()"),
                            ("':64","':128"),('y+i','x+i'),('v*v','tl.sum(v,axis=0)')]:
                path.write_text(VECTOR.replace(old,new))
                self.assertGreater(prepare(path)['review_count'],0,new)

    @unittest.skipUnless(importlib.util.find_spec('pycparser'),'CUDA parser')
    def test_aten_units(self):
        ns,module=resolve_aten(UNIT)
        self.assertEqual(ns,'custom_ops')
        self.assertTrue(callable(module.square))
        for old,new in [('i<n','i<=n'),('read,write,size','write,read,size'),('dst[i]','dst[n]'),
                        ('0,q','8,q'),('return yy','return xx'),('custom_ops,CUDA','other,CUDA'),
                        ('xx.options()','xx.dtype()'),('xx=x.contiguous()','xx=x.detach()')]:
            with self.assertRaises(Unsupported):
                resolve_aten(UNIT.replace(old,new))

    @unittest.skipUnless(torch.backends.mps.is_available() and importlib.util.find_spec('pycparser'),'MPS')
    def test_local_aten_lifetime(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ops.cu'
            path.write_text(UNIT)
            caller=Path(folder)/'local.py'
            caller.write_text('import torch\ndef run(x): return torch.ops.custom_ops.square(x)\n')
            with metalport.enable('mps',root=folder) as ctx:
                ctx.load_aten(path)
                with self.assertRaises(Unsupported):
                    ctx.load_aten(path)
                env={}
                exec(transform(caller)[0],env)
                x=torch.arange(35,device='mps',dtype=torch.float32)[::2]
                torch.testing.assert_close(env['run'](x),x*x)
            with self.assertRaises(AttributeError):
                env['run'](x)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_tuning_atomic_and_cached(self):
        with tempfile.TemporaryDirectory() as folder,metalport.enable('mps') as ctx:
            path=Path(folder)/'trial.py'
            path.write_text(VECTOR)
            env={}
            exec(transform(path)[0],env)
            f=env['poly']
            x=torch.arange(257,device='mps',dtype=torch.float32)
            y=torch.full_like(x,-55.)
            with self.assertRaises(Unsupported):
                f[(5,)](x,y,257)
            self.assertTrue((y==-55).all() and not f.cache)
            def grid(p):
                return (256//p['BLOCK_SIZE']+1,)
            for _ in range(2):
                f[grid](x,y,257)
                torch.testing.assert_close(y,x*x+.25,atol=0,rtol=0)
            self.assertEqual(ctx.counts['triton/tune_hit'],1)

    @torch.inference_mode()
    def test_alibi_empty_and_slopes(self):
        q=torch.zeros(2,3,4)
        k=torch.zeros(3,1,4)
        v=torch.arange(3.).view(-1,1,1)
        mask=torch.tensor([[False,False,False],[True,False,True]])
        out,lse=single_prefill_with_kv_cache(q,k,v,pos_encoding_mode='ALIBI',return_lse=True,custom_mask=mask)
        slopes=torch.tensor([1/16,1/256,1/4])
        scores=torch.stack([-slopes,slopes])
        self.assertTrue((out[0]==0).all() and lse[0].isneginf().all())
        torch.testing.assert_close(out[1,:,0],scores.softmax(0)[1]*2)
        torch.testing.assert_close(lse[1],torch.logsumexp(scores,0)/np.log(2.))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_resident_storage(self):
        with metalport.enable('mps') as ctx:
            x=torch.ones(7,device='mps')
            wrapper=cp.asarray(x,copy=False)
            wrapper[2]=4.
            self.assertEqual(x[2].item(),4.)
            self.assertIs(cp.cuda.get_current_stream(),ctx.default_queue())
            with self.assertRaises(ValueError):
                cp.asarray(x,dtype=cp.float16,copy=False)
            with self.assertRaises(Unsupported):
                cp.asarray(x.cpu())
            with self.assertRaises(Unsupported):
                ctx.new_stream()

    def test_no_cpu_native_pool(self):
        with self.assertRaises(Unsupported):
            metalport.enable('cpu',native_streams=True)
        with metalport.enable('cpu') as ctx:
            with self.assertRaises(Unsupported):
                ctx.memory_counter(torch.cuda.memory_reserved)()
