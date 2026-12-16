from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
import metalport
from metalport.sdpa_layout import checked


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class GroupedDecode(unittest.TestCase):
    @torch.inference_mode()
    def test_shared_masks(self):
        gen=torch.Generator().manual_seed(117)
        for placement in ('source','dynamic'):
            with metalport.enable('mps',root=Path(__file__).parent,placement=placement,external_sdpa=True) as ctx:
                for dtype in (torch.float16,torch.bfloat16):
                    q=torch.randn((2,6,1,64),generator=gen,device='cpu').to(dtype)
                    k,v=torch.randn((2,2,2,1027,64),generator=gen,device='cpu').to(dtype)
                    a,b=[t.double().repeat_interleave(3,1) for t in (k,v)]
                    for start,end in [(0,0),(128,256),(1024,1027),(254,910)]:
                        mask=torch.zeros(1027,dtype=torch.bool,device='cpu')
                        mask[start:end]=True
                        gold=sdpa(q.double(),a,b,mask[None],scale=.25)
                        def offset(t):
                            buf=torch.empty(t.numel()+5,device='mps',dtype=t.dtype)
                            return buf[5:].view_as(t).copy_(t)
                        y=sdpa(query=offset(q),key=offset(k),value=offset(v),
                               attn_mask=offset(mask)[None,None,None],scale=.25,enable_gqa=True)
                        self.assertTrue(y.is_mps and y.dtype==dtype)
                        if start==end:
                            self.assertEqual(y.count_nonzero().item(),0)
                        else:
                            self.assertLess(float((y.cpu().double()-gold).norm()/gold.norm()),.004)
                self.assertEqual(ctx.counts['attention/dense_gqa_metal'],8)

    @torch.inference_mode()
    def test_padding_and_positional(self):
        q=torch.ones((1,4,1,32),device='mps',dtype=torch.bfloat16)
        k=torch.zeros((1,2,1025,32),device='mps',dtype=q.dtype)
        v=torch.full_like(k,float('nan'))
        v[:,:,1024:]=2.
        mask=torch.zeros(1,1025,device='mps',dtype=torch.bool)
        mask[:,1024:]=True
        y=checked(q,k,v,mask,0.,False,enable_gqa=True)
        self.assertTrue(torch.equal(y,2*q))

    @torch.inference_mode()
    def test_exclusions(self):
        q=torch.ones((1,4,1,32),device='mps',dtype=torch.float16)
        k=torch.ones((1,2,1024,32),device='mps',dtype=q.dtype)
        with patch('metalport.sdpa_layout.SDPA',return_value=q) as original:
            for kw in ({'is_causal':True},{'dropout_p':.1},{'scale':float('inf')},
                       {'attn_mask':torch.zeros(1,1024,device='mps')},
                       {'attn_mask':torch.ones(1,4,1,1024,dtype=torch.bool,device='mps')},
                       {'extra':True},{'query':q}):
                checked(q,k,k,enable_gqa=True,**kw)
                original.assert_called_with(q,k,k,enable_gqa=True,**kw)
            for a,b in ((q,k[:,:,:100]),(q,k.expand(2,-1,-1,-1)),(q,k.repeat(1,1,5,1)),
                        (q[:,:3],k),(q,k.float()),(q.float(),k.float()),(q,k.transpose(2,3))):
                checked(a,b,b,enable_gqa=True)
                original.assert_called_with(a,b,b,enable_gqa=True)

    def test_grad_path(self):
        q=torch.ones((1,4,1,32),device='mps',dtype=torch.float16,requires_grad=True)
        k=torch.ones((1,2,1024,32),device='mps',dtype=q.dtype)
        with torch.enable_grad(),patch('metalport.sdpa_layout.SDPA',return_value=q) as original:
            checked(q,k,k,enable_gqa=True)
            original.assert_called_once()
