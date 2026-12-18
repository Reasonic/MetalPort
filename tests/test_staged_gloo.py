import unittest
from unittest.mock import patch
import torch
import torch.distributed as dist

from metalport.collectives import rank_reader, staged_gloo
from metalport.runtime import Unsupported


class RankState(unittest.TestCase):
    def test_slices(self):
        net=torch.nn.Linear(3,2,device='meta')
        for shape,axis in (((4,3),0),((2,6),1)):
            source={'weight':torch.arange(12).reshape(shape),'bias':torch.ones(2)}
            for rank in (0,1):
                reader=rank_reader(net,source.__getitem__,rank,2)
                self.assertTrue(torch.equal(reader('weight'),source['weight'].chunk(2,axis)[rank]))
                self.assertIs(reader('bias'),source['bias'])
                self.assertTrue(reader('weight').is_contiguous())
                with self.assertRaises(Unsupported):
                    reader('other')

    def test_bad_state(self):
        net=torch.nn.Linear(3,2,device='meta')
        for shape in ((3,3),(4,6),(2,9),(0,3),(3,)):
            with self.assertRaises(Unsupported):
                rank_reader(net,lambda k:torch.ones(shape),0,2)('weight')
        with self.assertRaises(Unsupported):
            rank_reader(net,lambda k:None,2,2)

    def test_restoration(self):
        names=('all_reduce','all_gather','all_gather_into_tensor','reduce_scatter_tensor','reduce_scatter',
               'all_to_all','all_to_all_single','broadcast')
        original={n:getattr(dist,n) for n in names}
        with patch('metalport.collectives._group',return_value=(0,2,lambda:None)):
            with self.assertRaisesRegex(RuntimeError,'sentinel'),staged_gloo():
                with self.assertRaises(Unsupported),staged_gloo():
                    self.fail()
                for name,fn in original.items():
                    self.assertIsNot(getattr(dist,name),fn)
                raise RuntimeError('sentinel')
        self.assertEqual(original,{n:getattr(dist,n) for n in names})

    def test_token_exchange(self):
        from metalport.collectives import _exchange_lists, _splits
        self.assertEqual(_splits(0,None,4),[0]*4)
        self.assertEqual(_splits(8,[],4),[2]*4)
        self.assertEqual(_splits(5,(3,0,2),3),[3,0,2])
        for counts in (None,[],[3,2],[1,1,1],[True,2,2],[3,3,-1],[3,1.,1]):
            self.assertIsNone(_splits(5,counts,3))
        a=torch.arange(6,dtype=torch.int64).view(3,2)
        b=a.clone()
        self.assertTrue(_exchange_lists([a,a[:0]],[b,b[:0]],2))
        self.assertTrue(_exchange_lists([a,a],[b,b.clone()],2))
        for targets in ([b,b],[b,a],[b,a.view(2,3)],[b,a.int()],[a,a[:0]],[]):
            self.assertFalse(_exchange_lists([a,a],targets,2))


class LocalExpertSlots(unittest.TestCase):
    @torch.inference_mode()
    def test_sparse_global_ids(self):
        from metalport.experts import ExpertBank
        with torch.device('meta'):
            template=torch.nn.ModuleList([None,torch.nn.Linear(3,3,bias=False),
                                          None,torch.nn.Linear(3,3,bias=False)]).eval()
        reads=[]
        def reader(i):
            reads.append(i)
            return {'weight':torch.eye(3)*i}
        def build(index,capacity=1):
            return ExpertBank(template,reader,capacity=capacity,dtype=torch.float32,
                              device='cpu',local_indices=index)
        for bad in (None,(1,),(0,3),(1,3,3),(3,1),(True,3)):
            with self.assertRaises(Unsupported):
                build(bad)
        with self.assertRaises(Unsupported):
            build((1,3),3)
        bank=build((1,3))
        x=torch.ones(1,3)
        one=bank[1]
        torch.testing.assert_close(one(x),x)
        for fn in (lambda:bank[0],lambda:bank(2,x)):
            with self.assertRaises(Unsupported):
                fn()
        self.assertEqual(bank.resident,(1,))
        torch.testing.assert_close(bank[3](x),3*x)
        torch.testing.assert_close(one(x),x)
        self.assertEqual(reads,[1,3,1])
