"""Check shared scan semantics independently of the optimized implementation."""
import unittest
import torch
from torch.nn import functional as F
from metalport.runtime import session, Unsupported
from metalport.scan import selective_scan_fn
from metalport.ssd import mamba_chunk_scan_combined as ssd, mamba_split_conv1d_scan_combined as split
from metalport.ssm import selective_state_update as step


class Grouped(unittest.TestCase):
    def check(self,device):
        gen=torch.Generator().manual_seed(108)
        def rand(*shape):
            return torch.randn(shape,generator=gen)*.3
        with session(device):
            for states in (1,31,33,64,128,256):
                n,t,h,p,g=2,9,6,3,2
                x=rand(n,t,h,p)
                dt=rand(n,t,h)
                a=-rand(h).abs()
                b,c=rand(n,t,g,states),rand(n,t,g,states)
                d,bias,z=rand(h,p),rand(h),rand(n,t,h,p)
                init=rand(n,h,p,states)
                seq=torch.tensor([[0,0,0,1,1,1,2,2,2],[0,1,1,1,1,0,0,0,0]],dtype=torch.int32)
                state=init.double()
                outs=[]
                for i in range(t):
                    if i:
                        state[seq[:,i]!=seq[:,i-1]]=0
                    inputs=x[:,i].double()
                    delta=F.softplus(dt[:,i].double()+bias.double())
                    bc=b[:,i].double().repeat_interleave(3,1)
                    cc=c[:,i].double().repeat_interleave(3,1)
                    state=(delta*a.double()).exp()[:,:,None,None]*state+torch.einsum('bh,bhp,bhs->bhps',delta,inputs,bc)
                    output=torch.einsum('bhps,bhs->bhp',state,cc)+d.double()*inputs
                    outs.append(output*F.silu(z[:,i].double()))
                target=torch.stack(outs,1).float()
                xx,tt,aa,bb,cc,dd,zz,db,initial,ids=[v.to(device) for v in (x,dt,a,b,c,d,z,bias,init,seq)]
                y,last=ssd(xx,tt,aa,bb,cc,4,dd,zz,db,initial,ids,dt_softplus=True,return_final_states=True)
                self.assertEqual(y.device.type,device)
                torch.testing.assert_close(y.cpu(),target,atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(last.cpu(),state.float(),atol=2e-6,rtol=2e-5)
                live=initial.clone()
                for i in range(t):
                    if i:
                        live.masked_fill_((ids[:,i]!=ids[:,i-1])[:,None,None,None],0.)
                    val=step(live,xx[:,i],tt[:,i,:,None].expand(-1,-1,p),aa[:,None,None].expand(-1,p,states),
                             bb[:,i],cc[:,i],dd,zz[:,i],db[:,None].expand(-1,p),True)
                    torch.testing.assert_close(val.cpu(),target[:,i],atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(live.cpu(),state.float(),atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(initial.cpu(),init)
            x,dt,a,b,c=rand(2,6,11),rand(2,6,11),-rand(6,65).abs(),rand(2,2,65,11),rand(2,2,65,11)
            y,last=selective_scan_fn(*(v.to(device) for v in (x,dt,a,b,c)),delta_softplus=True,return_last_state=True)
            state=torch.zeros(2,6,65)
            for i in range(11):
                delta=F.softplus(dt[:,:,i]).unsqueeze(-1)
                state=state*(a*delta).exp()+x[:,:,i,None]*b[:,:,:,i].repeat_interleave(3,1)*delta
                want=(state*c[:,:,:,i].repeat_interleave(3,1)).sum(-1)
                torch.testing.assert_close(y[:,:,i].cpu(),want,rtol=1e-5,atol=3e-6)
            torch.testing.assert_close(last.cpu(),state,rtol=1e-5,atol=3e-6)
            for groups in (1,2):
                dim,heads=16,4
                channels=dim+2*groups*17
                packed=rand(1,11,dim+channels+heads).to(device)
                args=[v.to(device) for v in (rand(channels,4),rand(channels),rand(4),-rand(4).abs(),rand(4))]
                ids=torch.tensor([[1,1,2,1,1,1,1,1,3,3,3]],dtype=torch.int32,device=device)
                opts=dict(chunk_size=4,ngroups=groups,headdim=4,rmsnorm_weight=rand(dim).to(device))
                together=split(packed,*args,seq_idx=ids,**opts)
                separate=torch.cat([split(part,*args,**opts) for part in packed.split([2,1,5,3],1)],1)
                torch.testing.assert_close(together.cpu(),separate.cpu(),rtol=1e-4,atol=2e-6)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_mps(self):
        self.check('mps')

    def test_reject(self):
        with session('cpu'):
            x=torch.randn(1,7,4,2)
            a=torch.ones(4)
            b=torch.ones(1,7,2,257)
            for coeff,kw in [(b,{}),(b[...,:15],dict(return_varlen_states=True)),
                             (b[...,:15],dict(seq_idx=torch.zeros(1,7))),
                             (b[...,:15],dict(dt_limit=(1.,0.)))]:
                with self.assertRaises(Unsupported):
                    ssd(x,x[...,0],a,coeff,coeff,4,**kw)
