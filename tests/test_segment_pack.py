import unittest
import numpy as np
import torch
from metalport.infer_attention import segment_packbits
from metalport.infer_paged import _mask_rows, BatchPrefillWithPagedKVCacheWrapper
from metalport.runtime import Unsupported


class Segments(unittest.TestCase):
    @torch.inference_mode()
    def check_order(self,device):
        for lengths in ([],[0,0],[0,1,7,0,3,8,0,9,4097,0],list(range(257))):
            edges=np.cumsum([0]+lengths)
            bits=np.arange(2*edges[-1]+1)%5<2
            for dtype in (torch.int32,torch.int64):
                ptr=torch.tensor([-3,*edges],device=device,dtype=dtype)[1:]
                for order in ('little','big'):
                    for stride in (1,2):
                        x=torch.tensor(bits,device=device)[1:1+edges[-1]*stride:stride]
                        y,idx=segment_packbits(x,ptr,order)
                        self.assertEqual((y.device,idx.device,y.dtype,idx.dtype),
                                         (x.device,x.device,torch.uint8,torch.int32))
                        ref=x.cpu().numpy()
                        expected=[np.packbits(ref[a:b],bitorder=order) for a,b in zip(edges,edges[1:])]
                        self.assertEqual(y.tolist(),[k for v in expected for k in v.tolist()])
                        self.assertEqual(idx.tolist(),np.cumsum([0]+list(map(len,expected))).tolist())

    def test_cpu(self):
        self.check_order('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_mps(self):
        self.check_order('mps')

    @torch.inference_mode()
    def test_invalid(self):
        x=torch.ones(9,dtype=torch.bool)
        p=torch.tensor([0,1,9])
        for edges in ([],[0],[1,9],[0,-1,9],[0,2,1,9],[0,8],[0,10],[0,2**33,9]):
            with self.assertRaises(Unsupported):
                segment_packbits(x,torch.tensor(edges,dtype=torch.int64))
        for args in [(x.float(),p),(x,p.float()),(x,p[None]),(x[None],p),(x,p,'middle')]:
            with self.assertRaises(Unsupported):
                segment_packbits(*args)

    def test_request_padding(self):
        mask=torch.tensor([255,255,255],dtype=torch.uint8)
        rows=[(0,3),(0,3),(1,5),(1,5)]
        self.assertEqual(_mask_rows(rows,2,None,mask,'cpu',True)[0],
                         [(0,3,0),(0,3,3),(1,5,8),(1,5,13)])
        with self.assertRaises(Unsupported):
            _mask_rows(rows,2,None,mask[:2],'cpu',True)
        with self.assertRaises(Unsupported):
            _mask_rows(rows,2,None,mask,'cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    @torch.inference_mode()
    def test_replan_and_device(self):
        w=torch.empty(256,device='mps',dtype=torch.uint8)
        with self.assertRaises(Unsupported):
            BatchPrefillWithPagedKVCacheWrapper(w,batch_invariant=1)
        op=BatchPrefillWithPagedKVCacheWrapper(w,batch_invariant=True)
        meta=[torch.tensor(x,dtype=torch.int32) for x in ([0,1,2],[0,1,2],[0,0],[2,2])]
        x=torch.ones(4,dtype=torch.bool,device='mps')
        with self.assertRaises(Unsupported):
            segment_packbits(x,torch.tensor([0,4]))
        for bad in (dict(custom_mask=x,q_data_type=torch.float32),dict(q_data_type=torch.bfloat16),
                    dict(custom_mask=x,q_data_type=torch.bfloat16,logits_soft_cap=2.),
                    dict(packed_custom_mask=w[:1],q_data_type=torch.bfloat16)):
            op.plan(*meta,2,1,16,2,custom_mask=x,q_data_type=torch.bfloat16)
            with self.assertRaises(Unsupported):
                op.plan(*meta,2,1,16,2,**bad)
            with self.assertRaises(Unsupported):
                op.run(None,None)
