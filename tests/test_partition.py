import unittest
import torch

from metalport import paged_ops
from metalport.runtime import Unsupported, session


def inputs(device,offset=False):
    def filled(shape):
        base=torch.full((2,*shape),-39.,device=device)
        return base[int(offset)]
    out=filled((2,2,32))
    sums,peaks=filled((2,2,3)),filled((2,2,3))
    tmp=filled((2,2,3,32))
    q=torch.ones_like(out)
    k=torch.zeros(65,1,8,8,4,device=device)
    v=torch.ones(65,1,32,8,device=device)
    k[0]=.5
    v[0]=3.
    pages=torch.arange(64,-1,-1,dtype=torch.int32,device=device).repeat(2,1)
    pages[0,1:]=-1
    sizes=torch.tensor([1,513],device=device,dtype=torch.int32)
    unit=torch.tensor(1.,device=device)
    return [out,sums,peaks,tmp,q,k,v,1,.125,pages,sizes,8,1025,None,'auto',unit,unit]


class Partitions(unittest.TestCase):
    def check(self,device):
        with session(device):
            for offset in (False,True):
                args=inputs(device,offset)
                paged_ops.paged_attention_v2(*args)
                out,sums,peaks,tmp=[t.cpu() for t in args[:4]]
                for i,count in enumerate((1,2)):
                    for tensor in (sums,peaks,tmp):
                        self.assertTrue((tensor[i,:,count:]==-39.).all())
                torch.testing.assert_close(out[0],torch.ones_like(out[0]))
                self.assertTrue((sums[1,:,0]==512).all() and (sums[1,:,1]==1).all())
                self.assertTrue((peaks[1,:,0]==0).all() and (peaks[1,:,1]==2).all())
                self.assertTrue((tmp[1,:,1]-3.).abs().max()<5e-6)
                ref=(512+3*torch.exp(torch.tensor(2.)))/(512+torch.exp(torch.tensor(2.)))
                torch.testing.assert_close(out[1],ref.expand_as(out[1]))

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_metal(self):
        self.check('mps')

    def test_reject_before_write(self):
        with session('cpu'):
            args=inputs('cpu')
            shared=args[3].view(-1)[:12].view_as(args[1])
            for i,val in [(1,args[2]),(2,shared),(3,None),(1,args[1].half()),(3,args[3].transpose(0,1)),
                          (4,args[0]),(12,1024),(11,7),(10,torch.tensor([1,521],dtype=torch.int32)),
                          (9,args[9].clone().fill_(0)),(13,args[1].view(-1)[:2]),(14,'fp8')]:
                bad=args.copy()
                bad[i]=val
                with self.assertRaises(Unsupported):
                    paged_ops.paged_attention_v2(*bad)
                self.assertTrue(all((t==-39.).all() for t in args[:4]))
