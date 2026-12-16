import math
import unittest

import torch
from metalport.infer_attention import (merge_state, merge_states, merge_state_in_place,
    single_prefill_with_kv_cache as prefill, single_decode_with_kv_cache as decode, packbits)
from metalport.runtime import Unsupported


class CascadeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_flat_log2(self):
        q=torch.zeros(2,4,8)
        k=torch.ones(8,2,8)
        out,s=prefill(q,k,k,return_lse=True)
        torch.testing.assert_close(s,torch.full((2,4),3.))
        value,state=decode(q[1],k,k,return_lse=True)
        torch.testing.assert_close(state,s[1])
        torch.testing.assert_close(value,out[1])

    @torch.inference_mode()
    def test_disjoint_masks(self):
        for device in ['cpu']+(['mps'] if torch.backends.mps.is_available() else []):
            g=torch.Generator().manual_seed(93)
            q,k,v=[torch.randn(shape,generator=g).to(device) for shape in [(5,6,12),(17,2,12),(17,2,7)]]
            mask=torch.rand(5,17,generator=g)>.6
            mask[1,:]=False
            mask[0,:8]=False
            opts=dict(return_lse=True,pos_encoding_mode='ROPE_LLAMA',logits_soft_cap=1.25)
            expected=prefill(q,k,v,custom_mask=mask.to(device),**opts)
            parts=[prefill(q,k,v,packed_custom_mask=packbits((mask & (torch.arange(17)%3==i)).flatten().to(device),'little'),**opts)
                   for i in range(3)]
            pair=merge_state(*parts[0],*parts[1])
            for merged in (merge_state(*pair,*parts[2]),merge_states(*(torch.stack(x,1) for x in zip(*parts)))):
                for a,b in zip(merged,expected):
                    torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
                self.assertTrue(merged[1][1].isneginf().all())
                self.assertEqual(merged[0][1].count_nonzero(),0)

    @torch.inference_mode()
    def test_stability_and_masked_update(self):
        x=torch.ones(2,3,5,dtype=torch.float16)
        y=x*4
        a=torch.full((2,3),10000.)
        b=a+1
        merge_state_in_place(x,a,y,b,torch.tensor([True,False]))
        torch.testing.assert_close(x[0],torch.full_like(x[0],3))
        torch.testing.assert_close(a[0],torch.full_like(a[0],10000+math.log2(3)))
        self.assertTrue((x[1]==1).all() and (a[1]==10000).all())

    @torch.inference_mode()
    def test_bad_state_does_not_write(self):
        x=torch.ones(2,3,5)
        s=torch.zeros(2,3)
        for y,t,mask in [(x,s.clone(),None),(x.clone(),s,None),(x.clone(),s.half(),None),
                         (x[:1].clone(),s[:1].clone(),None),(x.half(),s.clone(),None),
                         (x.clone(),s.clone(),torch.ones(2)),(x.clone(),s.clone(),torch.ones(3,dtype=torch.bool))]:
            with self.assertRaises(Unsupported):
                merge_state_in_place(x,s,y,t,mask)
            self.assertTrue((x==1).all() and (s==0).all())
        with self.assertRaises(Unsupported):
            merge_states(x,s)
