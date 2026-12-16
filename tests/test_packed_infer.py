import unittest
import numpy as np
import torch
from metalport.infer_attention import packbits, single_prefill_with_kv_cache as prefill
from metalport.runtime import Unsupported


class PackedMasks(unittest.TestCase):
    @torch.inference_mode()
    def test_bitorder_and_tail(self):
        for n in (0,1,7,8,9,31,259):
            x=(torch.arange(n*2)%3==0)[::2]
            for order in ('big','little'):
                y=packbits(x,order)
                np.testing.assert_array_equal(y.numpy(),np.packbits(x.numpy(),bitorder=order))
        for bad,order in [(x,'native'),(x.float(),'big'),(x[None],'little')]:
            with self.assertRaises(Unsupported):
                packbits(bad,order)

    @torch.inference_mode()
    def test_precedence_and_padding(self):
        q=torch.zeros(3,2,4)
        k=torch.ones(5,1,4)
        v=torch.arange(20.).view(5,1,4)
        mask=torch.zeros(3,5,dtype=torch.bool)
        mask[0,4]=mask[2,0]=True
        data=packbits(mask.flatten(),'little')
        data[-1] |= 128
        original=data.clone()
        actual=prefill(q,k,v,causal=True,custom_mask=~mask,packed_custom_mask=data)
        expected=torch.stack((v[4],torch.zeros_like(v[0]),v[0])).expand(-1,2,-1)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(original,data)
        for invalid in (data[None],data[:1],data.int(),torch.cat([data,data]),data.bool()):
            with self.assertRaises(Unsupported):
                prefill(q,k,v,packed_custom_mask=invalid)
