import unittest

import torch
import metalport
from metalport.infer_paged import BatchPrefillWithPagedKVCacheWrapper,_mask_rows
from metalport.runtime import Unsupported


class MaskMetadata(unittest.TestCase):
    def test_flat_offsets(self):
        src=torch.tensor([True,False,True,False,True,False,True,True,True])
        rows,bits,data=_mask_rows([(0,3),(0,3),(2,2)],2,src[1:],None,'cpu')
        self.assertEqual(rows,[(0,3,0),(0,3,3),(2,2,6)])
        self.assertEqual(bits,8)
        before=src[1:].byte()
        src.zero_()
        self.assertTrue(torch.equal(data,before))
        self.assertEqual(data.storage_offset(),0)

    def test_invalid_lengths_and_formats(self):
        vec=torch.ones(8,dtype=torch.bool)
        for mask,packed in [(vec[:7],None),(vec.byte(),None),(vec.reshape(2,4),None),
                            (vec.repeat(2)[::2],None),(None,vec),(None,vec.byte()[:2])]:
            with self.assertRaises(Unsupported):
                _mask_rows([(0,4),(0,4)],1,mask,packed,'cpu')
        with self.assertRaises(Unsupported):
            _mask_rows([(0,4),(2,4)],2,None,vec.byte()[:1],'cpu')


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class PagedMask(unittest.TestCase):
    def setUp(self):
        self.ctx=metalport.enable('mps')
        self.addCleanup(self.ctx.close)
        self.op=BatchPrefillWithPagedKVCacheWrapper(torch.empty(256,device='mps',dtype=torch.uint8))
        self.meta=[torch.tensor(a,dtype=torch.int32,device='cpu') for a in ([0,3],[0,2],[1,0],[1])]
        self.q=torch.ones((3,4,16),device='mps')
        self.cache=torch.zeros((2,2,2,2,16),device='mps')
        self.cache[1,1,0]=2.
        self.cache[1,:,1]=float('nan')
        self.cache[0,1,0]=10.
        self.mask=torch.tensor([0,0,1,0,0,0,1,0,1],dtype=torch.bool,device='mps')

    def plan(self,**options):
        self.op.plan(*self.meta,4,2,16,2,causal=True,q_data_type=torch.float32,**options)

    def test_hidden_nan_and_empty(self):
        self.plan(custom_mask=self.mask)
        self.mask.zero_()
        y,l=self.op.run_return_lse(self.q,self.cache)
        torch.testing.assert_close(y,torch.tensor([10.,0.,6.],device='mps')[:,None,None].expand_as(y))
        torch.testing.assert_close(l,torch.tensor([0.,-torch.inf,1.],device='mps')[:,None].expand_as(l))

    def test_packed_precedence(self):
        packed=torch.tensor([255,68,255],device='mps',dtype=torch.uint8)[1:]
        self.plan(custom_mask=~self.mask,packed_custom_mask=packed)
        packed.zero_()
        y=self.op.run(self.q,self.cache)
        torch.testing.assert_close(y,torch.tensor([10.,0.,6.],device='mps')[:,None,None].expand_as(y))

    def test_bad_replan(self):
        for kwargs in [dict(custom_mask=self.mask[:-1]),dict(custom_mask=self.mask,window_left=0),
                       dict(custom_mask=self.mask,packed_custom_mask=self.mask.byte()[:1])]:
            self.plan(custom_mask=self.mask)
            with self.assertRaises(Unsupported):
                self.plan(**kwargs)
            with self.assertRaises(Unsupported):
                self.op.run(self.q,self.cache)
