"""CPU double controls for rotary positions, page ownership, ragged and sparse attention."""
import unittest
import torch
from metalport import attention as attn
from metalport.runtime import session,Unsupported
from test_flash_inference import reference


def rotary(x,angle,interleaved):
    head=x[...,:16].double()
    if interleaved:
        pair=head.unflatten(-1,(8,2))
    else:
        pair=head.unflatten(-1,(2,8)).transpose(-2,-1)
    z=torch.view_as_complex(pair.contiguous())
    result=torch.view_as_real(z*torch.polar(torch.ones_like(angle),angle)[:,None])
    if not interleaved:
        result=result.transpose(-2,-1)
    return torch.cat((result.flatten(-2).float(),x[...,16:]),-1)


class Pages(unittest.TestCase):
    def check(self,device):
        gen=torch.Generator().manual_seed(108)
        def rand(*s):
            return torch.randn(*s,generator=gen)
        def ints(a):
            return torch.tensor(a,device=device,dtype=torch.int32)
        with session(device):
            q=rand(2,3,4,32)
            keys,values=rand(2,2,3,2,32)
            angle=rand(520,8).double()
            cos,sin=angle.cos().float().to(device),angle.sin().float().to(device)
            k,v=rand(2,6,256,2,32)
            table=ints([[4,1],[2,0]])
            lens=[255,257]
            for interleaved in (False,True):
                for causal,win in ((False,(-1,-1)),(False,(4,2)),(True,(-1,-1))):
                    kc,vc=k.to(device,copy=True),v.to(device,copy=True)
                    out=attn.flash_attn_with_kvcache(q.to(device),kc,vc,keys.to(device),values.to(device),
                        cos,sin,ints(lens),block_table=table,causal=causal,window_size=win,
                        rotary_interleaved=interleaved)
                    expect_k,expect_v=k.clone(),v.clone()
                    for i,n in enumerate(lens):
                        r=table[i].tolist()
                        pos=angle[n:n+3]
                        qr=rotary(q[i],pos if causal or win[0]>=0 else pos[:1],interleaved)
                        kr=rotary(keys[i],pos,interleaved)
                        for j in range(3):
                            page,slot=divmod(n+j,256)
                            expect_k[r[page],slot]=kr[j]
                            expect_v[r[page],slot]=values[i,j]
                        ref=reference(qr[None],expect_k[r].flatten(0,1)[None,:n+3],
                                      expect_v[r].flatten(0,1)[None,:n+3],causal,win)
                        torch.testing.assert_close(out[i].cpu(),ref[0],atol=2e-5,rtol=2e-5)
                    torch.testing.assert_close(kc.cpu(),expect_k,atol=1e-6,rtol=1e-6)
                    self.assertTrue(torch.equal(vc.cpu(),expect_v))
            # Shared prefix is read-only, including when there is no private suffix.
            t=ints([[3,4],[3,1],[-1,-1]])
            var=attn.flash_attn_varlen_func(q.reshape(6,4,32).to(device),k.to(device),v.to(device),
                ints([0,3,5,6]),ints([0,263,527,527]),3,264,block_table=t,causal=True)
            for j,(start,stop,n) in enumerate(((0,3,263),(3,5,264))):
                pages=t[j].tolist()
                ref=reference(q.reshape(6,4,32)[None,start:stop],k[pages].flatten(0,1)[None,:n],
                              v[pages].flatten(0,1)[None,:n],True)
                torch.testing.assert_close(var[start:stop].cpu(),ref[0],atol=2e-5,rtol=2e-5)
            self.assertFalse(var[-1].any())
            kc,vc=k.to(device,copy=True),v.to(device,copy=True)
            for rows in ([[0,1],[1,3]],[[0,1],[2,8]],[[0,1],[2,-1]],[[0,0],[2,3]],[[4,1]]):
                with self.assertRaises(Unsupported):
                    attn.flash_attn_with_kvcache(q.to(device),kc,vc,keys.to(device),values.to(device),
                        cache_seqlens=ints(lens),block_table=ints(rows))
                self.assertTrue(torch.equal(kc.cpu(),k) and torch.equal(vc.cpu(),v))

    def sparse(self,device):
        g=torch.Generator().manual_seed(17)
        q=torch.randn(2,11,4,8,generator=g)
        k,v=torch.randn(2,2,9,2,8,generator=g)
        rows=[[0,2],[],[1],[2],[1,0],[2,0]]
        ptr=[0]
        for row in rows:
            ptr.append(ptr[-1]+len(row))
        def ids(data):
            return torch.tensor(data,device=device,dtype=torch.int32)
        args=[t.to(device) for t in (q,k,v)]
        with session(device):
            for causal in (True,False):
                y=attn.block_sparse_attention(*args,ids(ptr),ids(sum(rows,[])),4,causal=causal)
                ref=torch.zeros_like(q)
                for b in range(2):
                    for i in range(11):
                        valid=[j for j in range(9) if j//4 in rows[b*3+i//4] and (not causal or j<=i-2)]
                        if valid:
                            ref[b,i]=reference(q[b:b+1,i:i+1],k[b:b+1,valid],v[b:b+1,valid])[0,0]
                torch.testing.assert_close(y.cpu(),ref,atol=2e-5,rtol=2e-5)
            for bad in ([-1,2],[0,0],[3,1]):
                with self.assertRaises(Unsupported):
                    attn.block_sparse_attention(*args,ids(ptr),ids(bad+sum(rows[1:],[])),4)

    def test_cpu(self):
        self.check('cpu')
        self.sparse('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')
        self.sparse('mps')
