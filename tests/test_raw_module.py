import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from metalport import cupy_ops as cp
from metalport.compat import prepare
from metalport.cuda_binding import resolve
from metalport.runtime import Unsupported, session
from validation.round97.fixtures import CODE, DECL, SOURCES, caller, wrapper


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class Modules(unittest.TestCase):
    def test_all_exports_verified(self):
        module=cp.RawModule(code=CODE,options=('--std=c++17',))
        for key in SOURCES:
            self.assertTrue(callable(module.get_function(key)))
            self.assertTrue(callable(resolve(DECL,wrapper(key),'blend',{}).blend))
        for key in ('',None,'unknown',b'plane'):
            with self.assertRaises(Unsupported):
                module.get_function(key)
        for src in [CODE+CODE,';'+CODE,CODE+' int bad;',CODE.replace('a[i]','a[i+1]'),
                    CODE.replace('const int n','volatile int n'),CODE.replace('i>=n','i>=cutoff'),
                    CODE.replace('const float cutoff','int cutoff'),CODE+'/*tail*/',CODE+'#']:
            with self.assertRaises(Unsupported):
                cp.RawModule(code=src)
        for opts in [('--use_fast_math',),['--std=c++17'],('unknown',)]:
            with self.assertRaises(Unsupported):
                cp.RawModule(code=CODE,options=opts)

    def test_review(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'mod.py'
            path.write_text(caller())
            self.assertEqual(prepare(path)['review_count'],0)
            for source in (caller().replace('code=','path='),caller().replace(repr(CODE),'get_source()'),
                           caller().replace('--std=c++17','--use_fast_math'),caller().replace('a[i]','a[i-1]')):
                path.write_text(source)
                self.assertGreater(prepare(path)['review_count'],0)

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_bad_count_before_store(self):
        with session('mps'):
            x=cp.ones(129,dtype=cp.float32)
            dst=cp.zeros_like(x)
            fn=cp.RawModule(code=CODE).get_function('residual')
            for bad in (129,np.int32(128),np.int32(130),np.float32(129)):
                with self.assertRaises(Unsupported):
                    fn((2,),(128,),(bad,x,np.float32(.5),dst,x,np.float32(.25)))
            np.testing.assert_array_equal(dst.get(),np.zeros(129))
            fn((2,),(128,),(np.int32(129),x,np.float32(.5),dst,x,np.float32(.25)))
            np.testing.assert_array_equal(dst.get(),np.full(129,.25))
