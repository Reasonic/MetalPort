"""Independent reference, device validation, isolation and mutation tests."""
from pathlib import Path
import tempfile
import unittest

import torch

from metalport import attention as fa
from metalport.compat import prepare, run_script
from metalport.runtime import session, Unsupported


def reference(q, k, v, causal=False, window=(-1,-1), cap=0., slopes=None, scale=None):
    # Explicit CPU double precision reference, evaluated one query row at a time.
    b, n, h, d = q.shape
    group = h // k.shape[2]
    ans = torch.zeros_like(q, device="cpu", dtype=torch.float64)
    query, key, value = (x.cpu().double() for x in (q,k,v))
    for row in range(n):
        center = row + k.shape[1] - n
        lo = 0 if window[0] == -1 else max(0, center-window[0])
        hi = k.shape[1] if window[1] == -1 else min(k.shape[1], center+window[1]+1)
        if causal:
            hi = min(hi, center+1)
        if hi <= lo:
            continue
        idx = torch.arange(h)//group
        score = (query[:,row:row+1] * key[:,lo:hi,idx]).sum(-1) * (d**-.5 if scale is None else scale)
        if cap:
            score = cap * torch.tanh(score / cap)
        if slopes is not None:
            score -= (torch.arange(lo,hi)-center).abs()[None,:,None] * slopes.cpu().double().reshape(-1,1,h)
        ans[:,row] = (score.softmax(1).unsqueeze(-1) * value[:,lo:hi,idx]).sum(1)
    return ans.to(q.dtype)


class FlashInference(unittest.TestCase):
    def check(self, device):
        g = torch.Generator().manual_seed(108)

        def vals(b,n,h,d=16,dtype=torch.float32):
            return torch.randn(b,n,h,d,generator=g,dtype=dtype).to(device)

        def ints(*v):
            return torch.tensor(v,device=device,dtype=torch.int32)

        def compare(y, ref):
            self.assertEqual(y.device.type,device)
            tol = {torch.float16:.003,torch.float32:2e-5,torch.bfloat16:.02}[y.dtype]
            torch.testing.assert_close(y.cpu(),ref,atol=tol,rtol=tol)

        with session(device):
            for dtype in [torch.float32,torch.float16,torch.bfloat16]:
                for n,m,h,kv in [(3,7,6,2),(7,3,4,1),(4,4,2,2),(1,13,4,2)]:
                    q,k,v = [vals(2,length,heads,dtype=dtype) for length,heads in [(n,h),(m,kv),(m,kv)]]
                    slopes = torch.rand(2,h,generator=g).to(device)
                    for causal,window,cap,bias in [(True,(-1,-1),0,None),(False,(1,2),0,None),
                                                  (True,(0,0),3.5,slopes),(False,(-1,0),2.,slopes[0])]:
                        y = fa.flash_attn_kvpacked_func(q,torch.stack((k,v),2),softmax_scale=.33,causal=causal,
                                                       window_size=window,softcap=cap,alibi_slopes=bias)
                        compare(y,reference(q,k,v,causal,window,cap,bias,.33))
            q,k,v = vals(1,519,2),vals(1,527,1),vals(1,527,1)
            compare(fa.flash_attn_func(q,k,v,window_size=(4,3)),reference(q,k,v,window=(4,3)))
            q,k,v = vals(1,9,4)[0],vals(1,8,2)[0],vals(1,8,2)[0]
            qs,ks = ints(0,4,4,6,9),ints(0,2,5,5,8)
            y = fa.flash_attn_varlen_kvpacked_func(q,torch.stack((k,v),1),qs,ks,4,3,causal=True)
            parts = [reference(q[None,a:b],k[None,c:d],v[None,c:d],True)[0]
                     for a,b,c,d in [(0,4,0,2),(4,4,2,5),(4,6,5,5),(6,9,5,8)]]
            compare(y,torch.cat(parts))
            z = torch.stack((q,q,q),1)
            compare(fa.flash_attn_varlen_qkvpacked_func(z,qs,4),
                    torch.cat([reference(*([r[None]]*3))[0] for r in q.split((4,2,3))]))
            # Reordered cache, nonuniform offsets, append and read-only access.
            kc,vc = vals(3,10,2),vals(3,10,2)
            q,k,v = vals(2,2,4),vals(2,2,2),vals(2,2,2)
            rk,rv = kc.clone(),vc.clone()
            for i,(row,n) in enumerate([(2,4),(0,1)]):
                rk[row,n:n+2],rv[row,n:n+2] = k[i],v[i]
            out = fa.flash_attn_with_kvcache(q,kc,vc,k,v,cache_seqlens=ints(4,1),cache_batch_idx=ints(2,0),causal=True)
            expected = torch.cat([reference(q[i:i+1],rk[r:r+1,:n],rv[r:r+1,:n],True)
                                  for i,(r,n) in enumerate([(2,6),(0,3)])])
            compare(out,expected)
            self.assertTrue(torch.equal(kc,rk) and torch.equal(vc,rv))
            compare(fa.flash_attn_with_kvcache(q,kc,vc,cache_seqlens=ints(6,3),
                                               cache_batch_idx=ints(2,0),causal=True),expected)
            for opts in [dict(cache_seqlens=ints(2,9)),dict(cache_seqlens=1,cache_batch_idx=ints(0,0)),
                         dict(cache_seqlens=1,return_softmax_lse=True)]:
                with self.assertRaises(Unsupported):
                    fa.flash_attn_with_kvcache(q,kc,vc,k,v,**opts)
                self.assertTrue(torch.equal(kc,rk) and torch.equal(vc,rv))

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(),"requires MPS")
    def test_mps(self):
        self.check("mps")

    def test_unsupported(self):
        x = torch.zeros(6,2,4)
        with session("cpu"):
            for offsets in [[1,6],[0,3,2,6],[0,5],[0,6]]:
                lengths = torch.tensor(offsets,dtype=torch.int32)
                with self.assertRaises(Unsupported):
                    fa.flash_attn_varlen_func(x,x,x,lengths,lengths,4,4)
            for opts in [dict(alibi_slopes=torch.ones(3)),dict(softcap=-1),dict(softmax_scale=float('nan'))]:
                with self.assertRaises(Unsupported):
                    fa.flash_attn_func(x[None],x[None],x[None],**opts)

    def test_original_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            entry = Path(folder)/"probe.py"
            entry.write_text("""import torch
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func
x = torch.ones(6,3,2,8).cuda()
seq = torch.tensor([0,2,6],dtype=torch.int32,device="cuda")
y = flash_attn_varlen_qkvpacked_func(x,seq,4,causal=True)
torch.testing.assert_close(y,x[:,0])
""")
            self.assertEqual(prepare(entry)['review_count'],0)
            for mode in ("source","dynamic"):
                self.assertEqual(run_script(entry,[],"cpu",placement=mode)['calls']['flash_attn_varlen/segments'],1)
