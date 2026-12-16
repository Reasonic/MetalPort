import unittest

import torch
import metalport
from metalport.infer_paged import BatchDecodeWithPagedKVCacheWrapper as Decode,_requests
from metalport.runtime import Unsupported


def meta(*vectors):
    return [torch.tensor(v,dtype=torch.int32) for v in vectors]


class Metadata(unittest.TestCase):
    def test_shared(self):
        self.assertEqual(_requests(*meta([0,2,3],[5,2,5],[1,8]),8,4097),([(0,9),(2,8)],[5,2,5]))
        large=meta([0,513],[2]*513,[2])
        with self.assertRaises(Unsupported):
            _requests(*large,8,4097)
        self.assertEqual(_requests(*large,8,7)[0],[(0,4098)])

    def test_invalid(self):
        for args in [([0,0,2],[2,3],[1,2]),([0,2],[3],[1]),([1,2],[2,1],[1]),
                     ([0,1],[-1],[1]),([0,1],[2],[0]),([0,1],[2],[9]),([0,1],[0],[1,1])]:
            with self.assertRaises(Unsupported):
                _requests(*meta(*args),8,4097)


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class Batched(unittest.TestCase):
    def setUp(self):
        self.ctx=metalport.enable('mps')
        self.addCleanup(self.ctx.close)
        self.w=torch.empty(256,dtype=torch.uint8,device='mps')
        self.q=torch.ones((2,4,8),device='mps')
        self.cache=torch.arange(8+3*2*4*2*8,device='mps',dtype=torch.float32)[8:].reshape(3,2,4,2,8)
        self.cache[:,0].zero_()
        self.inputs=meta([0,2,3],[2,0,2],[1,4])
        self.op=Decode(self.w)

    def plan(self,**kw):
        self.op.plan(*self.inputs,4,2,8,4,q_data_type=torch.float32,**kw)

    def test_offset_and_replan(self):
        self.plan()
        before=self.cache.clone()
        y,l=self.op.run_return_lse(self.q,self.cache)
        first=self.cache[2,1].sum(0)
        ref=torch.stack(((first+self.cache[0,1,0])/5,first/4)).repeat_interleave(2,1)
        torch.testing.assert_close(y,ref)
        torch.testing.assert_close(l,torch.tensor([5.,4.],device='mps').log2()[:,None].expand(2,4))
        self.plan(window_left=0)
        new=self.op.run(self.q,self.cache)
        torch.testing.assert_close(new,torch.stack((self.cache[0,1,0],self.cache[2,1,-1])).repeat_interleave(2,1))
        self.assertTrue(torch.equal(self.cache,before))

    def test_failed_replan(self):
        for kwargs in [dict(kv_data_type=torch.float16),dict(window_left=-2),dict(pos_encoding_mode='ROPE_LLAMA'),
                       dict(sm_scale=float('nan')),dict(logits_soft_cap=-1.),dict(data_type=torch.float32)]:
            self.plan()
            with self.assertRaises(Unsupported):
                self.plan(**kwargs)
            with self.assertRaises(Unsupported):
                self.op.run(self.q,self.cache)

    def test_atomicity(self):
        self.plan()
        out=torch.full_like(self.q,-13.)
        state=torch.full((2,4),-15.,device='mps')
        saved=self.cache.clone()
        for f in (lambda:self.op.run(self.q,self.cache,out=self.q),
                  lambda:self.op.run(self.q,self.cache[:2],out=out),
                  lambda:self.op.run(self.q,self.cache,lse=state),
                  lambda:self.op.run(self.q,self.cache,out=out,return_lse=True,lse=state.half()),
                  lambda:self.op.run(self.q,self.cache,out=out,k_scale=1.),
                  lambda:self.op.run(self.q,self.cache,out=out,window_left=0),
                  lambda:self.op.run(self.q,self.cache,out=out,return_lse=True,lse=out.view(-1)[:8].view(2,4))):
            with self.assertRaises(Unsupported):
                f()
        self.assertTrue((out==-13).all() and (state==-15).all() and (self.q==1).all())
        self.assertTrue(torch.equal(self.cache,saved))


class PrefillMetadata(unittest.TestCase):
    def test_query_rows(self):
        from metalport.infer_paged import _query_rows
        ptr=meta([0,2,5])[0]
        rows=[(0,5),(2,3)]
        self.assertEqual(_query_rows(ptr,rows,True),[(0,4),(0,5),(2,1),(2,2),(2,3)])
        self.assertEqual(_query_rows(ptr,rows,False),[(0,5)]*2+[(2,3)]*3)

    def test_bad_query_rows(self):
        from metalport.infer_paged import _query_rows
        for q in meta([0,2],[1,2,3],[0,0,3],[0,3,2],[0,-1,2],[0,3,7],[0,1,65537])+[
                torch.arange(3),torch.arange(6,dtype=torch.int32)[::2],None]:
            with self.assertRaises(Unsupported):
                _query_rows(q,[(0,5),(2,3)],True)


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class Prefill(unittest.TestCase):
    def setUp(self):
        from metalport.infer_paged import BatchPrefillWithPagedKVCacheWrapper
        self.ctx=metalport.enable('mps')
        self.addCleanup(self.ctx.close)
        self.op=BatchPrefillWithPagedKVCacheWrapper(torch.empty(256,dtype=torch.uint8,device='mps'))
        self.q=torch.ones((5,4,8),device='mps')
        self.cache=torch.zeros((3,2,4,2,8),device='mps')
        self.cache[:,1]=torch.arange(12,device='mps').reshape(3,4,1,1)
        self.inputs=meta([0,2,5],[0,2,3],[2,0,2],[1,3])

    def plan(self,**kw):
        self.op.plan(*self.inputs,4,2,8,4,q_data_type=torch.float32,**kw)

    def test_prefix_window_and_snapshot(self):
        self.plan(causal=True,window_left=1)
        before=self.cache.clone()
        for x in self.inputs:
            x.fill_(-1)
        y,l=self.op.run_return_lse(self.q,self.cache)
        values=torch.tensor([10.5,5.5,8.,8.5,9.5],device='mps')
        torch.testing.assert_close(y,values[:,None,None].expand_as(y))
        torch.testing.assert_close(l,torch.tensor([1.,1.,0.,1.,1.],device='mps')[:,None].expand_as(l))
        self.assertTrue(torch.equal(before,self.cache))

    def test_reject_and_clear(self):
        for opts in [dict(causal=1),dict(custom_mask=self.q),dict(packed_custom_mask=self.q),
                     dict(head_dim_vo=16),dict(window_left=0),dict(pos_encoding_mode='ALIBI'),
                     dict(use_fp16_qk_reduction=True),dict(kv_data_type='float16'),dict(unknown=True)]:
            self.plan()
            with self.assertRaises(Unsupported):
                self.plan(**opts)
            with self.assertRaises(Unsupported):
                self.op.run(self.q,self.cache)
        self.plan()
        with self.assertRaises(Unsupported):
            self.op.plan(None,*self.inputs[1:],4,2,8,4)
        with self.assertRaises(Unsupported):
            self.op.run(self.q,self.cache)

    def test_noncausal_and_guards(self):
        self.plan()
        values=torch.tensor([7.6,7.6,9.,9.,9.],device='mps')
        y=self.op.run(self.q,self.cache)
        torch.testing.assert_close(y,values[:,None,None].expand_as(y))
        for q,cache,kw in [(self.q[:2],self.cache,{}),(self.q,self.cache[:2],{}),
                           (self.q,self.cache,dict(out=self.q)),(self.q,self.cache,dict(k_scale=0.5))]:
            with self.assertRaises(Unsupported):
                self.op.run(q,cache,**kw)
        self.assertTrue((self.q==1).all())
