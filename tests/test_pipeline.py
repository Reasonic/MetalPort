import importlib.util
import tempfile
from pathlib import Path
import unittest
import weakref

import torch
from metalport.runtime import Unsupported
from metalport.sharding import (_partition,_read_stage,_route_table,
                                GatedMLPShard,PipelineStage,RoutedMLPGroup)


class Pipeline(unittest.TestCase):
    def test_assignment(self):
        self.assertEqual(_partition(('x','y','w'),[('y','w'),('x',)],2),(('w','y'),('x',)))
        for bad in ([['x'],['y','x']],[['x','y'],[]],[['x'],['z']],[['x'],['x','x']],
                    [['x']],[['x'],['y\0']],['x',['y']],[['x'],[False]]):
            with self.assertRaises(Unsupported):
                _partition(('x','y'),bad,2)

    @unittest.skipUnless(importlib.util.find_spec('safetensors'),'optional safetensors')
    def test_exclusive_state(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'layers.safetensors'
            keys=[['x'],['y']]
            data=dict(x=torch.randn(3,7).half(),y=torch.randn(7,2).bfloat16())
            save_file(data,str(path))
            left,l=_read_stage(path,keys,0,2,'cpu')
            right,r=_read_stage(path,keys,1,2,'cpu')
            self.assertEqual(left,right)
            self.assertEqual(set(l),{'x'})
            self.assertEqual(set(r),{'y'})
            self.assertTrue(torch.equal(l['x'],data['x'].float()) and torch.equal(r['y'],data['y'].float()))
            self.assertNotEqual(left,_read_stage(path,keys[::-1],0,2,'cpu')[0])
            save_file(dict(x=torch.ones(1),y=torch.arange(3)),str(path))
            with self.assertRaises(Unsupported):
                _read_stage(path,keys,1,2,'cpu')

    def test_routing_signature(self):
        def part(value):
            item=GatedMLPShard.__new__(GatedMLPShard)
            item.group=weakref.ref(self)
            item.rank=0
            item.signature=bytes([value])*32
            item.device=torch.device('cpu')
            return item
        a,b=part(1),part(2)
        _,sig=_route_table({7:a,3:b},0,self)
        self.assertEqual(sig,_route_table({3:b,7:a},0,self)[1])
        self.assertNotEqual(sig,_route_table({7:b,3:a},0,self)[1])
        for bad in ({True:a},{-1:a},{2**31:a},{7:None},{}):
            with self.assertRaises(Unsupported):
                _route_table(bad,0,self)
        for rank,g in [(1,self),(0,object())]:
            with self.assertRaises(Unsupported):
                _route_table({1:a},rank,g)

    def test_missing_group(self):
        if not torch.distributed.is_initialized():
            with self.assertRaises(Unsupported):
                PipelineStage('missing',[], 'cpu')
            with self.assertRaises(Unsupported):
                RoutedMLPGroup({})
