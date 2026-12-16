"""Regression tests for checked linking, matrix primitives, streams and mask metadata."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import unittest

import torch
import metalport
from metalport.compiler import cuda,compile_attention,use_compiler,compile_triton
from metalport.compiler.extension import resolve
from metalport.compiler.masks import blocks
from metalport.compiler.raw import preprocess,module
from metalport.compiler.tune import Autotuner
from metalport.runtime import Unsupported
from validation.round122.host import HOST,CPP,DEVICE

HERE=Path(__file__).resolve().parents[1]/'validation/round122/callers'
READY=find_spec('llvmlite') and shutil.which('clang++')
MPS=torch.backends.mps.is_available()


class Contracts(unittest.TestCase):
    def test_autotune_options(self):
        op=compile_triton(HERE/'tune122.py','transform',command=['unused'])
        self.assertIsInstance(op,Autotuner)
        self.assertEqual([cfg['num_warps'] for cfg in op.configs],[2,4,8])
        self.assertEqual(op.timings,{})

    def test_invalid_expression(self):
        for expr in ('f();','x.foo','&a','k<int>\\n'):
            with self.assertRaises(Unsupported):
                module('',(),(expr,))

    def test_compile_flags(self):
        self.assertIn('#define K 9',preprocess('int x=K;',('-DK=9',)))
        for multiple in (('-DK=1','-DK=2'),('-DVAL=x',),('--use_fast_math',),('-include',)):
            with self.assertRaises(Unsupported):
                preprocess('',multiple)

    def test_mask_counts(self):
        from torch.nn.attention.flex_attention import create_block_mask
        mask=create_block_mask(lambda b,h,i,j:i>=j,1,1,32,32,device='cpu',BLOCK_SIZE=16)
        q=torch.randn(1,1,32,8)
        data,_=blocks(mask,q,q)
        self.assertEqual(data.tolist(),[[1,0],[2,1]])
        mask.kv_num_blocks.fill_(34)
        with self.assertRaisesRegex(Unsupported,'count'):
            blocks(mask,q,q)

    def test_invalid_captured_indices(self):
        bias=torch.randn(8)
        with self.assertRaisesRegex(Unsupported,'integer capture'):
            compile_attention(lambda s,b,h,i,j:s+bias[i+1.])

    @unittest.skipUnless(MPS,'MPS required')
    def test_event_wait(self):
        from metalport import cupy_ops as cp
        with use_compiler(),metalport.enable('mps'):
            q=cp.cuda.get_current_stream()
            marker=q.record()
            q.wait_event(marker)
            marker.synchronize()
            self.assertTrue(marker.done)
            with self.assertRaises(Unsupported):
                cp.cuda.Stream(non_blocking=True)
        with self.assertRaises(Unsupported):
            q.check()

    @unittest.skipUnless(MPS,'MPS required')
    @torch.inference_mode()
    def test_capture_updates(self):
        slope=torch.zeros(2,device='mps')
        q=torch.ones(1,2,3,8,device='mps')
        v=torch.arange(24,device='mps',dtype=torch.float32).view(1,1,3,8).repeat(1,2,1,1)
        f=compile_attention(lambda s,b,h,i,j:s+slope[h]*j)
        a=f(q,q,v)
        slope[1]=1.
        b=f(q,q,v)
        self.assertTrue(torch.equal(a[:,0],b[:,0]))
        self.assertFalse(torch.equal(a[:,1],b[:,1]))


@unittest.skipUnless(READY,'Clang and llvmlite required')
class Compilation(unittest.TestCase):
    def test_duplicate_device_symbol(self):
        with self.assertRaisesRegex(Unsupported,'linking'):
            resolve(CPP,[HOST,DEVICE,DEVICE],['apply'],{})

    def test_missing_device_symbol(self):
        with self.assertRaisesRegex(Unsupported,'Unlowered'):
            resolve(CPP,HOST,['apply'],{})

    def test_shared_atomic(self):
        plan=cuda((HERE/'shared.cu').read_text(),'tally')
        self.assertIn('threadgroup atomic_uint',plan.source)
        self.assertIn('atomic_compare_exchange_weak_explicit',plan.source)

    @unittest.skipUnless(MPS,'MPS required')
    @torch.inference_mode()
    def test_subwarp_boundaries(self):
        src="""
        extern "C" __global__ void lanes(const int *x,int *y,int delta){
            int t=threadIdx.x;
            int v=x[t];
            y[t]=__shfl_xor_sync(0xffffffff,v,delta,8);
            y[t+64]=__shfl_down_sync(0xffffffff,v,delta,8);
            y[t+128]=__shfl_up_sync(0xffffffff,v,delta,8);
            y[t+192]=__shfl_sync(0xffffffff,v,delta,8);
        }"""
        op=cuda(src,'lanes')
        idx=torch.arange(64,dtype=torch.int32)
        start=idx//8*8
        x=idx*11-32
        y=torch.empty(256,dtype=torch.int32,device='mps')
        for d in (0,1,7,8,13,16,31):
            op.launch((1,),(64,),(x.to('mps'),y,d),full=True)
            indices=torch.cat([torch.where((idx^d)<start+8,idx^d,idx),
                               torch.where(idx+d<start+8,idx+d,idx),
                               torch.where(idx-d>=start,idx-d,idx),start+d%8])
            self.assertTrue(torch.equal(y.cpu(),x[indices.long()]),d)

    @unittest.skipUnless(MPS,'MPS required')
    @torch.inference_mode()
    def test_signed_atomic_extrema(self):
        src="""
        extern "C" __global__ void extrema(int *out){
            __shared__ int cells[3];
            int t=threadIdx.x;
            if(t<3) cells[t]=0;
            __syncthreads();
            atomicMin(cells,t-61);
            atomicMax(cells+1,t-61);
            atomicExch(cells+2,-17);
            __syncthreads();
            if(t<3) out[t]=cells[t];
        }"""
        y=torch.empty(3,dtype=torch.int32,device='mps')
        cuda(src,'extrema').launch((1,),(128,),(y,),full=True)
        self.assertEqual(y.tolist(),[-61,66,-17])

    def test_empty_lane_mask(self):
        src=(HERE/'shuffle.cu').read_text().replace('0xffffffff','0x00000000')
        with self.assertRaisesRegex(Unsupported,'shuffle'):
            cuda(src,'warp_sum')

    @unittest.skipUnless(MPS,'MPS required')
    @torch.inference_mode()
    def test_linked_operators(self):
        f=resolve(CPP,[HOST,DEVICE],['apply'],{}).apply
        x=torch.arange(257,dtype=torch.float32,device='mps')
        torch.testing.assert_close(f(x).cpu(),x.cpu().square()-.125)

    @unittest.skipUnless(MPS,'MPS required')
    @torch.inference_mode()
    def test_atomic_host_buffers(self):
        cpp='torch::Tensor sum(torch::Tensor);'
        cu="""
        __global__ void total(int *out, int *x) {
            atomicAdd(out,x[threadIdx.x]);
        }
        torch::Tensor sum(torch::Tensor x){
            auto out=torch::zeros_like(x);
            total<<<1,32>>>(out.data_ptr<int>(),x.data_ptr<int>());
            return out;
        }"""
        x=torch.arange(32,dtype=torch.int32,device='mps')
        out=resolve(cpp,cu,['sum'],{}).sum(x).cpu()
        self.assertEqual(out[0].item(),496)
        self.assertTrue((out[1:]==0).all())
        with self.assertRaisesRegex(Unsupported,'Uninitialized'):
            resolve(cpp,cu.replace('zeros_like','empty_like'),['sum'],{}).sum(x)


class Bundles(unittest.TestCase):
    def test_ambiguous_export(self):
        from metalport.compiler.session import _Variants
        from types import SimpleNamespace
        from inspect import signature
        def variant(w):
            return SimpleNamespace(signature=signature(lambda x,b:None),constants={'b':16},
                                   kernel=SimpleNamespace(parameters=(('read','float'),),warps=w),
                                   stages=3,fusion=True)
        bundle=_Variants(variant(1))
        with self.assertRaisesRegex(Unsupported,'Duplicate'):
            bundle.add(variant(1))
        bundle.add(variant(2))
        with self.assertRaisesRegex(Unsupported,'ambiguous'):
            bundle[(1,)](torch.ones(1),16)
        with self.assertRaisesRegex(Unsupported,'specialization'):
            bundle[(1,)](torch.ones(1),16.,num_warps=2)
