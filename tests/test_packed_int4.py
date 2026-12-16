import unittest
import torch
from metalport.packed import unpack_state_dict
from metalport.runtime import Unsupported,session


def pack(x):
    return (x.long().reshape(*x.shape[:-1],-1,8)<<(4*torch.arange(8))).sum(-1).int()


def fixture():
    g=torch.Generator().manual_seed(108)
    w=torch.randint(0,16,(32,48),generator=g)
    z=torch.randint(1,16,(4,48),generator=g)
    scale=torch.rand(4,48,generator=g)
    groups=torch.randperm(32,generator=g).int()//8
    bank={'a.qweight':pack(w.T).T.contiguous(),'a.qzeros':pack(z-1),
          'a.scales':scale,'a.g_idx':groups,'a.bias':torch.ones(48)}
    return bank,((w-z[groups])*scale[groups]).T


class Packed(unittest.TestCase):
    def test_invalid(self):
        bank,_=fixture()
        for key,x in [('a.g_idx',torch.full((32,),4,dtype=torch.int32)),
                      ('a.qzeros',bank['a.qzeros'][:3]),('a.qweight',bank['a.qweight'].float()),
                      ('a.scales',torch.full((4,48),float('inf'))),('a.weight',torch.zeros(1))]:
            with self.assertRaises(Unsupported):
                unpack_state_dict({**bank,key:x},layout='gptq-v1',device='mps',group_size=8)
        for fmt in ('gptq','awq','awq-gemm','marlin'):
            with self.assertRaises(Unsupported):
                unpack_state_dict(bank,layout=fmt,device='mps',group_size=8)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_reordered_groups(self):
        bank,ref=fixture()
        with session('mps'):
            restored=unpack_state_dict(bank,layout='gptq-v1',device='mps',group_size=8)
            self.assertIs(bank['a.bias'],restored['a.bias'])
            self.assertTrue(restored['a.weight'].is_mps)
            self.assertTrue(torch.equal(restored['a.weight'].cpu(),ref))
            self.assertEqual(set(restored),{'a.bias','a.weight'})
