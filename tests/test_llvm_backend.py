"""Compiler contracts. Hardware-free except for the explicit MPS cases."""
import importlib.util
from pathlib import Path
import shutil
import unittest

import torch
from metalport.compiler import cuda, compile_attention, from_llvm, use_compiler
from metalport.compiler.session import enabled
from metalport.runtime import Unsupported

READY=shutil.which("clang++") and importlib.util.find_spec("llvmlite")
SOURCES=Path(__file__).resolve().parents[1]/'validation/round121/callers'


class Boundaries(unittest.TestCase):
    def test_context(self):
        self.assertFalse(enabled())
        with use_compiler():
            with use_compiler():
                self.assertTrue(enabled())
            self.assertTrue(enabled())
        self.assertFalse(enabled())

    def test_source_limits(self):
        for prefix in ('#include "unknown.h"','#define f a','%:include <stdio.h>','_Pragma("x")'):
            with self.assertRaises(Unsupported):
                cuda(prefix+'\nextern "C" __global__ void k(){}','k')

    def test_fx_trace(self):
        def score(s,b,h,q,k):
            return torch.where(q>=k,s-abs(q-k)*.25,-float('inf'))
        fn=compile_attention(score,lambda b,h,q,k:k%2==0)
        self.assertIn('mp_modify',fn.args[0])
        self.assertNotIn('torch',fn.args[0])

    def test_invalid_fx(self):
        for f in (lambda s,b,h,q,k:s if h else -s,
                  lambda s,b,h,q,k:torch.floor(s),
                  lambda s,b,h,q,k:q<k):
            with self.assertRaises(Unsupported):
                compile_attention(f)

    def test_wrong_build_flags(self):
        from metalport.compiler.extension import resolve
        with self.assertRaises(Unsupported):
            resolve('','',['invalid'],dict(extra_cuda_cflags=['-include','file']))


@unittest.skipUnless(READY,'The compiler extra and Clang are required')
class Compiler(unittest.TestCase):
    def test_control_flow(self):
        plan=cuda((SOURCES/'reduce.cu').read_text(),'energy')
        self.assertGreater(plan.blocks,3)
        self.assertIn('switch(pc)',plan.source)
        self.assertNotIn('energy',plan.source)

    def test_barriers(self):
        plan=cuda((SOURCES/'prefix.cu').read_text(),'prefix')
        self.assertIn('threadgroup_barrier',plan.source)
        self.assertIn('stamp',plan.source)

    def test_reject_unverified_ir(self):
        for ir in ('bogus','define void @k() { ret void }',
                   'define ptx_kernel void @k(ptr %p){ store i32 2,ptr %p ret void }'):
            with self.assertRaises(Unsupported):
                from_llvm(ir,'k',triton_warps=4)

    def test_aliased_element_contract(self):
        f=cuda('extern "C" __global__ void k(int *x){int i=threadIdx.x;x[i]=x[i]+1;}','k')
        self.assertEqual(f.parameters,(('inout','i32'),))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    @torch.inference_mode()
    def test_inout_commit_and_rollback(self):
        kernel=cuda("""__global__ void increment(int *x,int stride){
            int i=threadIdx.x*stride;
            x[i]=x[i]+1;
        }""",'increment')
        buf=torch.arange(32,dtype=torch.int32,device='mps')
        kernel.launch((1,),(32,),(buf,1))
        self.assertTrue(torch.equal(buf.cpu(),torch.arange(1,33)))
        for stride,reason in [(0,'overlapping'),(2,'bounds')]:
            with self.assertRaisesRegex(Unsupported,reason):
                kernel.launch((1,),(32,),(buf,stride))
            self.assertTrue(torch.equal(buf.cpu(),torch.arange(1,33)))
        with self.assertRaisesRegex(Unsupported,'initialized'):
            kernel.launch((1,),(32,),(buf,1),full=True)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    @torch.inference_mode()
    def test_mixed_shared_ownership(self):
        kernel=cuda("""#define WIDTH 32
        __global__ void fold(float *dst,int delta){
            __shared__ float x[2][WIDTH];
            int i=threadIdx.x;
            x[0][i]=float(i); x[1][i]=1.f;
            __syncthreads();
            x[0][i]=x[0][(i+delta)%WIDTH]+x[1][i];
            __syncthreads();
            dst[i]=x[0][i];
        }""",'fold')
        buf=torch.zeros(32,device='mps')
        kernel.launch((1,),(32,),(buf,0),full=True)
        self.assertTrue(torch.equal(buf.cpu(),torch.arange(1,33)))
        with self.assertRaisesRegex(Unsupported,'hazard'):
            kernel.launch((1,),(32,),(buf,1),full=True)
        self.assertTrue(torch.equal(buf.cpu(),torch.arange(1,33)))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    @torch.inference_mode()
    def test_guard_exit_and_active_barriers(self):
        src="""__global__ void reverse(int *out,int begin,int end){
            __shared__ int tile[64];
            int i=threadIdx.x;
            if(i<begin || i>=end) return;
            tile[i]=i+7;
            __syncthreads();
            int v=tile[end-1-i+begin];
            __syncthreads();
            out[i]=v;
        }"""
        f=cuda(src,'reverse')
        y=torch.full((64,),-7,dtype=torch.int32,device='mps')
        for start,stop in [(0,0),(0,47),(5,49),(42,43),(0,64)]:
            y.fill_(-7)
            f.launch((1,),(64,),(y,start,stop))
            gold=torch.full((64,),-7,dtype=torch.int32)
            gold[start:stop]=torch.arange(stop-start).flip(0)+start+7
            torch.testing.assert_close(y.cpu(),gold)
        before=y.clone()
        for bad,reason in (
            (src.replace('end-1-i+begin','i+1'),'hazard'),
            (src.replace('tile[i]=i+7;', 'tile[i]=i+7; if(i==8)return;'),'divergent'),
            (src.replace('__syncthreads();','if(i!=11)__syncthreads();',1),'divergent')):
            with self.assertRaisesRegex(Unsupported,reason):
                cuda(bad,'reverse').launch((1,),(64,),(y,0,47))
            self.assertTrue(torch.equal(y,before))

    def test_ambiguous_cpp(self):
        with self.assertRaisesRegex(Unsupported,'overloaded'):
            cuda('__global__ void copy(int *p){*p=1;} __global__ void copy(float *p){*p=2.f;}','copy')

    def test_double_boundary(self):
        # A direct cast now uses checked integer rounding. A missing
        # math overload must still reject an implicit narrowing.
        for source in ('__global__ void f(double *x,float *y){*y=sin(*x);}',
                       '__global__ void f(float *x,float *y){*y=double(*x)*1.e80;}'):
            with self.assertRaises(Unsupported):
                cuda(source,'f')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    @torch.inference_mode()
    def test_widened_intermediate(self):
        kernel=cuda('__global__ void f(float *x,float *y){*y=(*x+16777216.0)-16777216.0;}','f')
        buf=torch.zeros(1,device='mps')
        kernel.launch((1,),(1,),(torch.ones_like(buf),buf),full=True)
        self.assertEqual(buf.item(),1.)
        with self.assertRaisesRegex(Unsupported,'range'):
            kernel.launch((1,),(1,),(torch.full_like(buf,1e35),buf),full=True)
        self.assertEqual(buf.item(),1.)

    def test_unregistered_call(self):
        with self.assertRaises(Unsupported):
            cuda('extern __device__ float f(float); extern "C" __global__ void k(float *x){x[0]=f(0.f);}','k')

    def test_conflicting_pointer_origins(self):
        code="""define ptx_kernel void @k(ptr %a, ptr %b, ptr %c, i32 %i) {
              %test = icmp slt i32 %i, 7
              %ptr = select i1 %test, ptr %a, ptr %b
              %v = load float, ptr %ptr
              store float %v, ptr %c
              ret void
            }"""
        program=from_llvm(code,'k')
        # A direct load can carry the selected allocation, never a store
        # or further pointer arithmetic that would lose that identity.
        for unsafe in (code.replace('store float %v, ptr %c','store float %v, ptr %ptr'),
                       code.replace('%v = load float, ptr %ptr',
                                    '%p = getelementptr float, ptr %ptr, i32 1\n  %v = load float, ptr %p')):
            with self.assertRaises(Unsupported):
                from_llvm(unsafe,'k')
        if torch.backends.mps.is_available():
            with torch.inference_mode():
                x,y,z=(torch.tensor([v],device='mps') for v in (2.,-1.,0.))
                for i,expected in ((6,2.),(7,-1.)):
                    program.launch((1,),(1,),(x,y,z,i))
                    self.assertEqual(z.item(),expected)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    @torch.inference_mode()
    def test_half_offset_and_alias(self):
        f=cuda('''#include <cuda_fp16.h>
        extern "C" __global__ void k(const half *x,half *y){
            int i=threadIdx.x;
            float a=float(x[i]);
            y[i]=half(a*a+1.0f);
        }''','k')
        t=torch.arange(64,dtype=torch.float16,device='mps')
        f.launch((1,),(32,),(t[:32],t[32:]),full=True)
        torch.testing.assert_close(t[32:].cpu(),torch.arange(32).half().square()+1)
        with self.assertRaisesRegex(Unsupported,'alias'):
            f.launch((1,),(32,),(t[:32],t[31:63]))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    @torch.inference_mode()
    def test_transaction(self):
        f=cuda((SOURCES/'lookup.cu').read_text(),'lookup')
        x=torch.arange(32,dtype=torch.float32,device='mps')
        ids=torch.arange(32,dtype=torch.int32,device='mps')
        y=torch.full_like(x,31.)
        f.launch((1,),(32,),(x,ids,y,5))
        self.assertTrue(torch.equal(y[:5],x[:5]))
        self.assertTrue((y[5:]==31).all().item())
        before=y.clone()
        ids[6]=-1
        with self.assertRaisesRegex(Unsupported,'bounds'):
            f.launch((1,),(32,),(x,ids,y,32))
        self.assertTrue(torch.equal(y,before))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    @torch.inference_mode()
    def test_atomic_return(self):
        kernel=cuda('''extern "C" __global__ void reserve(int *tail,int *result){
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            result[i]=atomicAdd(tail,1);
        }''','reserve')
        tail=torch.tensor([3],dtype=torch.int32,device='mps')
        result=torch.zeros(512,dtype=torch.int32,device='mps')
        kernel.launch((8,),(64,),(tail,result))
        self.assertEqual(tail.item(),515)
        self.assertTrue(torch.equal(result.cpu().sort().values,torch.arange(3,515)))
        with self.assertRaisesRegex(Unsupported,'initialized'):
            kernel.launch((8,),(64,),(tail,result),full=True)

    def test_shared_specialization(self):
        f=cuda((SOURCES/'dynamic.cu').read_text(),'neighbors')
        self.assertIn('#define MP_SHARED_SIZE 32u',f.specialized(128))
        with self.assertRaisesRegex(Unsupported,'size'):
            f.specialized(7)
