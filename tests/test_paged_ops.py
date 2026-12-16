import unittest
import torch
from metalport import paged_ops as ops
from metalport.runtime import session, Unsupported
from metalport.placement import paged_operator


class PagedOps(unittest.TestCase):
    def run_case(self,dev):
        with session(dev):
            for dtype in (torch.float16,torch.bfloat16,torch.float32):
                p=16//dtype.itemsize
                x=torch.arange(6*2*32).view(6,2,32).float().div(128).to(dtype)
                v=x.neg()
                kc=torch.full((3,2,32//p,8,p),-9.,dtype=dtype,device=dev)
                vc=torch.full((3,2,32,8),-9.,dtype=dtype,device=dev)
                flash=torch.full((2,3,8,2,32),-9.,dtype=dtype,device=dev)
                slots=torch.tensor([17,0,-1,16,1],device=dev)
                one=torch.tensor(1.,device=dev)
                src,val=x.to(dev),v.to(dev)
                ops.reshape_and_cache(src,val,kc,vc,slots,'auto',one,one)
                ops.reshape_and_cache_flash(src,val,flash[0],flash[1],slots,'auto',one,one)
                gold=torch.full((2,24,2,32),-9.,dtype=dtype)
                for i,slot in enumerate(slots.tolist()):
                    if slot>=0:
                        gold[0,slot]=x[i]
                        gold[1,slot]=v[i]
                self.assertTrue(torch.equal(gold,flash.cpu().view_as(gold)))
                self.assertTrue(torch.equal(kc.cpu().permute(0,3,1,2,4).reshape(24,2,32),gold[0]))
                self.assertTrue(torch.equal(vc.cpu().permute(0,3,1,2).reshape(24,2,32),gold[1]))
                query=torch.ones(2,4,32,device=dev,dtype=dtype)
                out=torch.empty_like(query)
                table=torch.tensor([[2,-1],[0,-1]],device=dev,dtype=torch.int32)
                sizes=torch.tensor([2,2],device=dev,dtype=torch.int32)
                ops.paged_attention_v1(out,query,kc,vc,2,.125,table,sizes,8,2,None,'auto',one,one)
                keys=torch.stack([gold[0,16:18],gold[0,:2]]).transpose(1,2).repeat_interleave(2,1).double()
                ref=(keys.sum(-1)*.125).softmax(-1).unsqueeze(-1).mul(-keys).sum(-2)
                torch.testing.assert_close(out.cpu().double(),ref,rtol=.008,atol=1e-5)

    def test_cpu(self):
        self.run_case('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.run_case('mps')

    def test_reject_before_mutation(self):
        with session('cpu'):
            k=torch.zeros(2,1,8,8,4)
            v=torch.zeros(2,1,32,8)
            q=torch.ones(2,1,32)
            unit=torch.tensor(1.)
            args=[q,q.clone(),k,v,torch.tensor([0,1]),'auto',unit,unit]
            for pos,val in [(1,q.half()),(3,k.view_as(v)),(4,torch.tensor([0,0])),
                            (4,torch.tensor([0,16])),(4,torch.tensor([-2,0])),
                            (4,torch.tensor([0,1,2])),(4,torch.tensor([1],dtype=torch.int32)),
                            (5,'fp8'),(6,torch.ones(2))]:
                bad=args.copy()
                bad[pos]=val
                with self.assertRaises(Unsupported):
                    ops.reshape_and_cache(*bad)
                self.assertEqual(k.count_nonzero()+v.count_nonzero(),0)
            dst=torch.full_like(q,42)
            table=torch.tensor([[0,1],[1,0]],dtype=torch.int32)
            sizes=torch.tensor([8,9],dtype=torch.int32)
            args=[dst,q,k,v,1,.125,table,sizes,8,9,None,'auto',unit,unit,0,0,0,64,0]
            for pos,val in [(0,q),(4,2),(5,float('nan')),(6,table.long()),(6,table[:,:1].contiguous()),
                            (6,table*0),(6,table+1),(7,sizes-8),(8,16),(9,8),(10,torch.ones(2)),
                            (11,'fp8'),(14,1),(15,1),(16,2),(18,1)]:
                bad=args.copy()
                bad[pos]=val
                with self.assertRaises(Unsupported):
                    ops.paged_attention_v1(*bad)
                self.assertTrue((dst==42).all())
                self.assertTrue((q==1).all())

    def test_namespace_scope(self):
        from types import SimpleNamespace
        shadow=SimpleNamespace(reshape_and_cache=object())
        with session('cpu'):
            self.assertIs(paged_operator(shadow,'_C_cache_ops','reshape_and_cache'),shadow.reshape_and_cache)
            self.assertIs(paged_operator(torch.ops._C_cache_ops,'_C_cache_ops','reshape_and_cache'),
                          ops.reshape_and_cache)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_cache_threshold_offsets_and_padding(self):
        with session('mps') as counts:
            for n in (2048,2049):
                length=(n+15)//16
                d=64
                h=torch.Generator().manual_seed(n)
                q=torch.randn((1,2,d),generator=h)
                k,v=torch.randn((2,n,1,d),generator=h)
                total=length*d*16
                backing=torch.full((total*2+2,),-99.,device='mps')
                kc=backing[1:total+1].view(length,1,16,16,4)
                vc=backing[total+1:-1].view(length,1,d,16)
                slots=torch.arange(n,device='mps')
                unit=torch.tensor(1.,device='mps')
                ops.reshape_and_cache(k.to('mps'),v.to('mps'),kc,vc,slots,'auto',unit,unit)
                self.assertEqual(backing[0].item(),-99)
                self.assertEqual(backing[-1].item(),-99)
                table=torch.arange(length,dtype=torch.int32,device='mps')[None]
                sizes=torch.tensor([n],dtype=torch.int32,device='mps')
                out=torch.empty_like(q,device='mps')
                ops.paged_attention_v1(out,q.to('mps'),kc,vc,1,.125,table,sizes,16,n,None,'auto',unit,unit)
                gold=((q.double()@k[:,0].double().T)*.125).softmax(-1)@v[:,0].double()
                torch.testing.assert_close(out.cpu().double(),gold,atol=1.e-5,rtol=1.e-5)
            self.assertEqual(counts['paged_cache/decode_metal'],1)
            self.assertEqual(counts['paged_cache/attention_v1'],2)
