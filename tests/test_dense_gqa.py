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
                       {'attn_mask':torch.zeros(1,1024,device='mps',dtype=torch.int32)},
                       {'attn_mask':torch.ones(1,3,1,1024,dtype=torch.bool,device='mps')},
                       {'extra':True},{'query':q}):
                checked(q,k,k,enable_gqa=True,**kw)
                original.assert_called_with(q,k,k,enable_gqa=True,**kw)
            for a,b in ((q,k[:,:,:100]),(q,k.expand(2,-1,-1,-1)),(q,k.repeat(1,1,33,1)),
                        (q[:,:3],k),(q,k.float()),(q.float(),k.float()),(q,k.transpose(2,3))):
                checked(a,b,b,enable_gqa=True)
                original.assert_called_with(a,b,b,enable_gqa=True)

    def test_grad_path(self):
        q=torch.ones((1,4,1,32),device='mps',dtype=torch.float16,requires_grad=True)
        k=torch.ones((1,2,1024,32),device='mps',dtype=q.dtype)
        with torch.enable_grad(),patch('metalport.sdpa_layout.SDPA',return_value=q) as original:
            checked(q,k,k,enable_gqa=True)
            original.assert_called_once()


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class ShortGroupedAttention(unittest.TestCase):
    @torch.inference_mode()
    def test_mask_axes_and_layout(self):
        generator=torch.Generator().manual_seed(118)
        q=torch.randn(2,5,6,48,generator=generator).half()
        k,v=torch.randn(2,2,1029,2,48,generator=generator).half()
        # Offset packed NHD storage, per-head visibility, broadcast over batch.
        def layout(x):
            return x.transpose(1,2)
        ref=[layout(x.double()).repeat_interleave(3,1) for x in (k,v)]
        def offset(x):
            buf=torch.empty(x.numel()+9,device='mps',dtype=x.dtype)
            return layout(buf[9:].view_as(x).copy_(x))
        args=[q.to('mps').transpose(1,2),offset(k),offset(v)]
        mask=torch.rand(1,6,5,2058,generator=generator)>.5
        mask[:,:,2]=False
        for view in (mask,mask[:,:,:1],mask[:,:1],mask[:,:1,:1]):
            visible=view[...,::2].expand(2,6,5,-1)
            gold=sdpa(layout(q.double()),*ref,visible)
            actual=view.to('mps')[...,::2].expand(2,6,5,-1)
            with patch('metalport.sdpa_layout.SDPA',side_effect=AssertionError('fell through')):
                value=checked(*args,attn_mask=actual,enable_gqa=True)
            torch.testing.assert_close(value.cpu().double(),gold,atol=.0002,rtol=.002)
            if view.size(2)>1:
                self.assertEqual(value[:,:,2].count_nonzero().item(),0)


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
class LongGroupedAttention(unittest.TestCase):
    @torch.inference_mode()
    def test_wide_and_additive_masks(self):
        gen=torch.Generator().manual_seed(119)
        for dtype in (torch.float16,torch.bfloat16):
            for n in (1024,4097,8193,32768):
                q=torch.randn(1,4,3,32,generator=gen).to(dtype)
                k,v=torch.randn(2,1,2,n,32,generator=gen).to(dtype)
                mask=torch.randn(1,4,3,n,generator=gen)
                mask[:,:,0,:]=-torch.inf
                mask[:,:,1,:-1]=-torch.inf
                mask[:,:,2,1::3]=-torch.inf
                dev=[t.to('mps') for t in (q,k,v)]
                for bias in (mask.to(dtype),mask,mask.isfinite(),None):
                    args=None if bias is None else bias.to('mps')
                    cpu=None if bias is None else bias if bias.dtype==torch.bool else bias.double()
                    ref=sdpa(q.double(),k.double().repeat_interleave(2,1),v.double().repeat_interleave(2,1),cpu)
                    with patch('metalport.sdpa_layout.SDPA',side_effect=AssertionError('delegated')):
                        y=checked(*dev,attn_mask=args,enable_gqa=True).cpu().double()
                    if args is not None:
                        self.assertTrue(torch.equal(y[:,:,:2],ref[:,:,:2]))
                    self.assertLess(float((y[:,:,2]-ref[:,:,2]).norm()/ref[:,:,2].norm()),.004)

    @torch.inference_mode()
    def test_invalid_bias_propagates(self):
        q=torch.ones(1,4,3,16,device='mps',dtype=torch.bfloat16)
        k=torch.ones(1,2,4100,16,device='mps',dtype=q.dtype)
        bias=torch.zeros(3,4100,device='mps')
        bias[0,0]=torch.nan
        bias[1,-1]=torch.inf
        result=checked(q,k,k,bias,enable_gqa=True)
        self.assertTrue(result[:,:,:2].isnan().all().item())
        self.assertTrue((result[:,:,2]==1).all().item())

    @torch.inference_mode()
    def test_split_inside_head_group(self):
        q=torch.ones(1,18,8,128,device='mps',dtype=torch.float16)
        k=torch.zeros(1,2,32768,128,device='mps',dtype=q.dtype)
        v=torch.randn_like(k)
        bias=torch.full((18,8,32768),-torch.inf,device='mps')
        for h in range(18):
            bias[h,:,h*1000]=0.
        with patch('metalport.sdpa_layout.SDPA',side_effect=AssertionError('delegated')):
            y=checked(q,k,v,bias,enable_gqa=True)
        for h in range(18):
            self.assertTrue(torch.equal(y[0,h],v[0,h//9,h*1000].expand(8,128)))

    @torch.inference_mode()
    def test_mixed_layout_width_and_mask_routing(self):
        from metalport.runtime import session
        for m in (2,3,4):
            q=torch.randn(1,4,m,192,device='mps',dtype=torch.bfloat16)
            k=torch.randn(1,1031,4,192,device='mps',dtype=q.dtype).transpose(1,2)
            v=torch.randn(1,4,1031,128,device='mps',dtype=q.dtype)
            mask=torch.zeros(m,1031,dtype=torch.bool,device='mps')
            mask[1:,-1]=True
            with session('mps') as counts:
                out=checked(q,k,v,mask)
            self.assertEqual(counts['attention/query_tile'],int(m!=2))
            self.assertEqual(counts['attention/mixed_layout'],1)
            self.assertFalse(out[:,:,0].count_nonzero())
            self.assertTrue(torch.equal(out[:,:,1:],v[:,:,-1:].expand_as(out[:,:,1:])))

    @torch.inference_mode()
    def test_equal_head_mixed_bias(self):
        q=torch.zeros((1,2,3,64),device='mps',dtype=torch.bfloat16)
        k=torch.zeros((1,2,4097,64),device='mps',dtype=q.dtype)
        v=torch.ones_like(k)
        bias=torch.zeros((3,4097),device='mps')
        bias[0]=-torch.inf
        with patch('metalport.sdpa_layout.SDPA',side_effect=AssertionError('delegated')):
            y=checked(q,k,v,bias)
        self.assertFalse(y[:,:,0].count_nonzero())
        self.assertTrue((y[:,:,1:]==1).all())
