import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import torch
from metalport.cuda_binding import resolve, resolve_files
from metalport.runtime import Unsupported, session
from validation.round92.fixtures import DECL, EXPORTS, SOURCES, units, wrapper


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class ScalarBinding(unittest.TestCase):
    def test_inline_and_multi(self):
        linked=resolve_files(EXPORTS,units()[::-1],{})
        for key in SOURCES:
            self.assertTrue(callable(getattr(linked,'run_'+key)))
            self.assertTrue(callable(resolve(DECL,wrapper(key),'blend',{}).blend))

    def test_bad_declarations(self):
        for new in ('double gain','torch::Tensor gain','float limit','const float gain','int gain','float x'):
            with self.subTest(new=new),self.assertRaises(Unsupported):
                resolve(DECL.replace('float gain',new),wrapper('plane'),'blend',{})
            with self.assertRaises(Unsupported):
                resolve_files(EXPORTS.replace('float gain',new,1),units(),{})

    def test_bad_launch_permutation(self):
        for key in SOURCES:
            for old,new in [(',limit,',',x,'),(',gain,',',limit,'),(',gain,',',0.5f,'),
                            (',gain,',','),('z.data_ptr','x.data_ptr'),('out.data_ptr','z.data_ptr'),
                            ('x.data_ptr','gain.data_ptr'),(',limit,',',limit.data_ptr<float>(),')]:
                with self.subTest(key=key,new=new),self.assertRaises(Unsupported):
                    resolve(DECL,wrapper(key).replace(old,new),'blend',{})

    def test_invalid_values(self):
        fn=resolve(DECL,wrapper('shrink'),'blend',{}).blend
        x=torch.ones(3)
        with patch('metalport.cuda_launch.launch') as launch:
            for value in [True,1,'1',float('inf'),float('nan'),1e39,x,np.float64(1.),np.float32(-np.inf)]:
                with self.assertRaises(Unsupported):
                    fn(value,x,.5,x)
            with self.assertRaises(Unsupported):
                fn(.5,x,.25,x)
            launch.assert_not_called()

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_scalars_rebound_on_mps(self):
        x=torch.arange(-5,6,device='mps',dtype=torch.float32).view(1,-1)
        with session('mps'):
            fn=resolve_files(EXPORTS,units(),{}).run_plane
            for factor in (.1,np.float32(.5),-2.):
                torch.testing.assert_close(fn(factor,x,2.,x+1),torch.where(x<2,x*float(factor),x),rtol=0,atol=0)
            with patch('metalport.cuda_launch.launch') as launch:
                for bad in (float('nan'),1e40,True,x,1,np.float16(1.)):
                    with self.assertRaises(Unsupported):
                        fn(.5,x,bad,x)
                launch.assert_not_called()
