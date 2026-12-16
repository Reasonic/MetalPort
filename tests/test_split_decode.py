import math
import unittest

import torch
import metalport
from metalport.infer_paged import BatchDecodeWithPagedKVCacheWrapper, _intervals
from metalport.runtime import Unsupported


class DecodeBounds(unittest.TestCase):
    def test_window_and_budget(self):
        self.assertEqual(_intervals([(0,255)],16,128,4097),1)
        self.assertEqual(_intervals([(0,10000)],16,128,255),1)
        self.assertEqual(_intervals([(0,10000)],16,128,256),2)
        self.assertEqual(_intervals([(0,257),(1,1)],16,128,4097),3)
        self.assertEqual(_intervals([(0,4096)],16,128,4097),32)
        self.assertEqual(_intervals([(0,4096)]*32,16,256,4097),1)


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class SplitDecode(unittest.TestCase):
    def setUp(self):
        self.ctx=metalport.enable('mps')
        self.addCleanup(self.ctx.close)
        self.op=BatchDecodeWithPagedKVCacheWrapper(torch.empty(256,dtype=torch.uint8,device='mps'))

    def plan(self,n,size,dtype,w=-1):
        count=(n+size-1)//size
        meta=[torch.tensor(v,dtype=torch.int32,device='cpu') for v in ([0,count],list(range(count)),[1+(n-1)%size])]
        self.op.plan(*meta,2,1,64,size,q_data_type=dtype,sm_scale=1.,window_left=w)

    def test_different_partition_centers(self):
        # The scores' common FP32 component rounds away the only
        # difference between the two partitions. The low part is essential.
        self.plan(256,16,torch.bfloat16)
        q=torch.ones((1,2,64),device='mps',dtype=torch.bfloat16)
        k=torch.zeros((256,64),device='cpu',dtype=q.dtype)
        v=torch.zeros_like(k)
        v[128:]=1
        for sign in (-1,1):
            k[:,0]=sign*2**34
            k[:128,1]=sign*256
            k[128:,1]=sign*258
            cache=tuple(t.view(16,16,1,64).to('mps') for t in (k,v))
            y,l=self.op.run_return_lse(q,cache)
            expected=torch.full_like(y,1/(1+math.exp(-2*sign)))
            self.assertTrue(torch.equal(y,expected))
            self.assertTrue(torch.isfinite(l).all())
        self.assertEqual(self.ctx.counts['flashinfer/split_decode'],2)

    def test_window_begins_inside_page(self):
        n=4377
        w=258
        size=19
        self.plan(n,size,torch.float32,w)
        q=torch.ones((1,2,64),device='mps')
        k=torch.full(((n+size-1)//size*size,64),float('nan'),device='cpu')
        v=k.clone()
        k[n-w-1:n]=0.
        v[n-w-1:n]=torch.arange(w+1,device='cpu')[:,None]
        cache=tuple(t.view(-1,size,1,64).to('mps') for t in (k,v))
        y,l=self.op.run_return_lse(q,cache)
        torch.testing.assert_close(y,torch.full_like(y,w/2))
        torch.testing.assert_close(l,torch.full_like(l,math.log2(w+1)))
        self.assertEqual(self.ctx.counts['flashinfer/split_decode'],1)

    def test_invalid_cache_and_alias(self):
        self.plan(257,16,torch.float16)
        q=torch.ones((1,2,64),dtype=torch.float16,device='mps')
        cache=torch.zeros((17,2,16,1,64),dtype=q.dtype,device='mps')
        for x,out in ((cache[:-1],None),(cache,q),(cache,cache.flatten()[:128].view_as(q))):
            with self.assertRaises(Unsupported):
                self.op.run(q,x,out=out)
        self.assertFalse(self.ctx.counts.get('flashinfer/split_decode'))

    @torch.inference_mode()
    def test_long_ragged_pages_and_scratch_reuse(self):
        gen=torch.Generator().manual_seed(319)
        pages=[i%7 for i in range(256)]+[3]+[6,5,3,1]*9
        meta=[torch.tensor(x,device='cpu',dtype=torch.int32)
              for x in ([0,256,257,293],pages,[128,1,23])]
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            self.op.plan(*meta,48,1,128,128,q_data_type=dtype)
            q=torch.randn((3,48,128),generator=gen,device='cpu').to(dtype)
            cache=torch.randn((7,2,128,1,128),generator=gen,device='cpu').to(dtype)
            y,lse=self.op.run_return_lse(q.to('mps'),cache.to('mps'))
            for i,(start,end,n) in enumerate(((0,256,32768),(256,257,1),(257,293,4503))):
                k,v=cache[pages[start:end]].transpose(0,1).reshape(2,-1,128)[:,:n].double()
                dots=q[i].double()@k.T/math.sqrt(128)
                ref=dots.softmax(-1)@v
                torch.testing.assert_close(lse[i].cpu().double(),dots.logsumexp(-1)/math.log(2),atol=2e-5,rtol=1e-5)
                self.assertLess(float((y[i].cpu().double()-ref).norm()/ref.norm()),.004)
        self.assertEqual(self.ctx.counts['flashinfer/long_decode'],3)
        self.assertEqual(self.ctx.counts['attention/tiled_scratch'],3)
        with self.assertRaises(Unsupported):
            self.plan(32769,128,torch.float16)
