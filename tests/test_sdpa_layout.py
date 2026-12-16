import unittest
import torch
import metalport
from torch.nn.functional import scaled_dot_product_attention as sdpa


class ShortQuery(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_layout(self):
        from pathlib import Path
        g=torch.Generator().manual_seed(891)
        for placement in ('source','dynamic'):
            with metalport.enable('mps',root=Path(__file__).parent,placement=placement,external_sdpa=True) as active:
                for dtype in (torch.float32,torch.float16):
                    for n in (2,3,4,5,6,7,8,9):
                        q=torch.randn(5,n,2,64,generator=g).to(dtype).transpose(1,2)
                        cache=torch.randn(5,13,3,2,64,generator=g).to(dtype)
                        k,v=[t.transpose(1,2) for t in cache.unbind(2)[1:]]
                        a=q.to('mps')
                        b,c=[t.transpose(1,2) for t in cache.to('mps').unbind(2)[1:]]
                        ref=sdpa(q.float(),k.float(),v.float(),scale=.19)
                        y=sdpa(query=a,key=b,value=c,scale=.19)
                        tol=.005 if dtype==torch.float16 else 1e-5
                        torch.testing.assert_close(y.float().cpu(),ref,atol=tol,rtol=tol)
                        self.assertEqual(y.dtype,dtype)
                        self.assertFalse(a.is_contiguous())
                self.assertEqual(active.counts['attention/short_query_copy'],14)

    def test_cpu(self):
        from metalport.sdpa_layout import checked
        q=torch.randn(1,2,3,64).transpose(1,2)
        mask=torch.ones(2,2,dtype=torch.bool).tril()
        torch.testing.assert_close(checked(q,q,q,attn_mask=mask),sdpa(q,q,q,attn_mask=mask))


@unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
class LongDecode(unittest.TestCase):
    def test_mask_and_unbatched(self):
        from metalport.runtime import session
        from metalport.sdpa_layout import checked
        gen=torch.Generator().manual_seed(874)
        with session('mps') as calls:
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                q=torch.randn(4,1,128,generator=gen).to(dtype)
                k,v=torch.randn(2,1027,2,128,generator=gen).to(dtype)
                kv=[t.transpose(0,1).repeat_interleave(2,0) for t in (k,v)]
                ref=sdpa(q.float(),kv[0].float(),kv[1].float())
                x,a,b=[t.to('mps') for t in (q,*kv)]
                for value in [checked(x,a,b,None),checked(query=x,key=a,value=b),
                              checked(x[None],a[None],b[None])[0]]:
                    self.assertTrue(value.is_mps and value.dtype==dtype and value.shape==q.shape)
                    self.assertLess(float((value.float().cpu()-ref).norm()/ref.norm()),.012)
                mask=torch.arange(1027)<77
                y=checked(x,a,b,attn_mask=mask.to('mps')[None])
                ref=sdpa(q.float(),kv[0].float(),kv[1].float(),attn_mask=mask[None])
                self.assertLess(float((y.float().cpu()-ref).norm()/ref.norm()),.012)
            self.assertEqual(calls['attention/unbatched_short'],9)
            self.assertEqual(calls['attention/long_cache_mask'],6)

    def test_exclusions(self):
        from unittest.mock import patch
        from metalport.sdpa_layout import checked
        x=torch.ones(1,2,1,64,dtype=torch.float16,device='mps')
        kv=torch.ones(1,2,1024,64,dtype=x.dtype,device='mps')
        with torch.inference_mode(),patch('metalport.sdpa_layout.SDPA',return_value=x) as impl:
            for kw in ({'is_causal':True},{'enable_gqa':True},{'dropout_p':.1},
                       {'attn_mask':torch.zeros(1,1024,device='mps',dtype=torch.int32)}):
                checked(x,kv,kv,**kw)
                impl.assert_called_with(x,kv,kv,**kw)
