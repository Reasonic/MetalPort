"""Coverage for warp participation, multi-precision extensions and cache reads."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest

import torch
import metalport
from metalport.compiler import compile_attention, compile_triton, cuda, use_compiler
from metalport.compiler.headers import expand
from metalport.compiler.raw import defines
from metalport.runtime import Unsupported

HERE=Path(__file__).resolve().parents[1]/'validation/round123/callers'
GPU=torch.backends.mps.is_available()
CLANG=shutil.which('clang++') and find_spec('llvmlite')


class Frontends(unittest.TestCase):
    def test_header_identity(self):
        value=expand(HERE/'project.cu',(HERE/'project.cu').read_text())
        self.assertEqual(value.count('float adjust('),1)
        self.assertIn('normalize_kernel',value)

    def test_header_boundaries(self):
        for name in ('../file.h','file.cc','/tmp/file.h','unknown.hpp'):
            with self.assertRaises(Unsupported):
                expand(HERE/'project.cu',f'#include "{name}"')
        with tempfile.TemporaryDirectory() as tmp:
            header=Path(tmp)/'a.h'
            header.write_text('#include "a.h"')
            with self.assertRaisesRegex(Unsupported,'Recursive'):
                expand(Path(tmp)/'src.cu',header.read_text())
            (Path(tmp)/'b.h').symlink_to(header)
            with self.assertRaisesRegex(Unsupported,'linked'):
                expand(Path(tmp)/'src.cu','#include "b.h"')

    def test_numeric_macros(self):
        self.assertIn('GAIN -0.25f',defines(('-DGAIN=-0.25f',)))
        for arg in ('-DGAIN=01','-DGAIN=1.0f+2','-DGAIN=1\n#error','-DGAIN=3#','-DGAIN=0x10'):
            with self.assertRaises(Unsupported):
                defines((arg,))

    def test_method_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'jit.py'
            path.write_text('class A:\n    @triton.jit\n    def kernel(x): pass\n')
            with self.assertRaisesRegex(Unsupported,'static'):
                compile_triton(path,'A.kernel',command=['unused'])
            path.write_text(path.read_text().replace('@triton.jit','@staticmethod\n    @triton.jit'))
            self.assertTrue(hasattr(compile_triton(path,'A.kernel',command=['unused']),'prepare'))

    def test_dependent_grid(self):
        path=HERE.parents[1]/'round122/callers/tune122.py'
        op=compile_triton(path,'transform',command=['unused'])
        def grid(meta):
            return (1+(meta['n']-1)//meta['BLOCK'],)
        geometries=[op.jit.geometry(grid,(None,None,513),cfg) for cfg in op.configs]
        self.assertEqual(geometries,[(9,1,1),(5,1,1),(3,1,1)])
        with self.assertRaises(Unsupported):
            op.jit.geometry(lambda meta:(0,),(None,None,513),op.configs[0])

    def test_ir_width(self):
        from metalport.compiler.tile import matrix_source
        self.assertIn('bfloat2',matrix_source('bfloat'))
        self.assertIn('simdgroup_bfloat8x8',matrix_source('bfloat',True))
        with self.assertRaises(Unsupported):
            matrix_source('double')


@unittest.skipUnless(GPU and CLANG,'MPS, Clang and llvmlite required')
class Device(unittest.TestCase):
    @torch.inference_mode()
    def test_partial_participation(self):
        src=(HERE/'split.cu').read_text()
        x=torch.arange(64,device='mps',dtype=torch.int32)
        y=torch.empty_like(x)
        cuda(src,'split').launch((1,),(64,),(x,y),full=True)
        self.assertEqual(y[32].item(),39)
        prev=y.clone()
        for bad in (src.replace('0x0000ffffu','0x00007fffu'),src.replace('7,16','16,32')):
            with self.assertRaisesRegex(Unsupported,'shuffle'):
                cuda(bad,'split').launch((1,),(64,),(x,y),full=True)
            self.assertTrue(torch.equal(prev,y))

    @torch.inference_mode()
    def test_i64_memory(self):
        src='extern "C" __global__ void f(long long *x,long long *y) {int t=threadIdx.x;y[t]=x[t]+7;}'
        f=cuda(src,'f')
        a=torch.arange(16,dtype=torch.int64,device='mps')+2**42
        b=torch.empty_like(a)
        f.launch((1,),(16,),(a,b),full=True)
        self.assertTrue(torch.equal(b.cpu(),a.cpu()+7))
        with self.assertRaises(Unsupported):
            f.launch((1,),(16,),(a.int(),b),full=True)

    @torch.inference_mode()
    def test_bitwise_atomics(self):
        src="""extern "C" __global__ void f(int *dst){
            __shared__ int x[3];
            int t=threadIdx.x;
            if(t<3)x[t]=t==0?-1:0;
            __syncthreads();
            atomicAnd(x,~(1<<t)); atomicOr(x+1,1<<t); atomicXor(x+2,t);
            __syncthreads();
            if(t<3)dst[t]=x[t];
        }"""
        y=torch.empty(3,device='mps',dtype=torch.int32)
        cuda(src,'f').launch((1,),(16,),(y,),full=True)
        self.assertEqual(y.tolist(),[-65536,65535,0])

    @torch.inference_mode()
    def test_dlpack_boundaries(self):
        from metalport import cupy_ops as cp
        with use_compiler(),metalport.enable('mps'):
            x=torch.arange(16,device='mps',dtype=torch.float32)
            a=cp.from_dlpack(x,copy=False)
            self.assertTrue(torch.equal(torch.from_dlpack(a),x))
            with self.assertRaises(Unsupported):
                a[1:].__dlpack__()
            self.assertTrue(torch.equal(torch.from_dlpack(a[1:].__dlpack__(copy=True)),x[1:]))

    @torch.inference_mode()
    def test_runtime_index(self):
        x=torch.ones((1,1,3,16),device='mps')
        bias=torch.arange(3,device='mps',dtype=torch.float32)
        idx=torch.tensor([-3,-2,-1],device='mps',dtype=torch.int32)
        op=compile_attention(lambda s,b,h,i,j:s+bias[idx[j]])
        self.assertTrue(torch.allclose(op(x,x,x),x))
        idx[1]=-4
        with self.assertRaisesRegex(Unsupported,'index'):
            op(x,x,x)

    @torch.inference_mode()
    def test_rotary_views(self):
        from metalport.cache_pages import rotate
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            q=torch.randn(3,5,4,32).to('mps',dtype)[1:]
            k=torch.randn(2,2,3,32).to('mps',dtype).transpose(1,2)
            c,s=torch.randn(2,19,8).to('mps',dtype)
            for inter in (True,False):
                for advance in (True,False):
                    args=(q,k,c,s,[1,8],inter,advance)
                    gold=rotate(*args)
                    got=rotate(*args,compiled=True)
                    for a,b in zip(gold,got):
                        self.assertTrue(torch.equal(a,b))

    @torch.inference_mode()
    def test_cache_plan_rebind(self):
        from metalport.attention import flash_attn_with_kvcache
        k,v=torch.randn(2,1,13,1,16).to('mps')
        q=torch.randn(1,2,2,16).to('mps')
        slopes=torch.zeros(2,device='mps')
        with use_compiler(),metalport.enable('mps'):
            def run():
                return flash_attn_with_kvcache(q,k,v,alibi_slopes=slopes,return_softmax_lse=True)[0]
            a=run()
            slopes[1]=1.
            b=run()
            self.assertTrue(torch.equal(a[:,:,0],b[:,:,0]))
            self.assertFalse(torch.equal(a[:,:,1],b[:,:,1]))
