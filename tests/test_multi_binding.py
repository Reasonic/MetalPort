import importlib.util
from pathlib import Path
import tempfile
import unittest

from metalport.extension_ops import load
from metalport.runtime import Unsupported, session
from validation.round53.fixtures import FILES, write


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional source parser')
class MultiBinding(unittest.TestCase):
    def test_complete_module(self):
        with tempfile.TemporaryDirectory() as d, session('cpu'):
            paths=write(Path(d))
            for order in (paths, paths[::-1]):
                mod=load('many',order,extra_cflags=['-O2'],extra_cuda_cflags=['-O3'])
                self.assertEqual(set(vars(mod)),{'combine','transform','reduce_blocks'})
                for f in vars(mod).values():
                    self.assertTrue(callable(f))
                    with self.assertRaises(Unsupported):
                        f()

    def test_reject_partial_or_ambiguous(self):
        with tempfile.TemporaryDirectory() as d, session('cpu'):
            root=Path(d)
            paths=write(root)
            for invalid in [paths[:-1],paths+[paths[0]],paths+[str(root/'extra.h')],paths[:2]+paths[3:]]:
                with self.assertRaises(Unsupported):
                    load('bad',invalid)
            with self.assertRaises(Unsupported):
                load('bad',paths,extra_cuda_cflags=['-DNEW'])
            for name,src,dst in [('extension.cpp','&square','&partial'),
                                 ('extension.cpp','"transform"','"combine"'),
                                 ('extension.cpp','Tensor src','Tensor other'),
                                 ('extension.cpp','&blend','&missing'),
                                 ('extension.cpp','&partial','&square'),
                                 ('a.cu','interpolate','poly'),
                                 ('a.cu','interpolate','square'),
                                 ('b.cu','count+63','count+64'),
                                 ('c.cu','return y','return x')]:
                data=dict(FILES)
                data[name]=data[name].replace(src,dst)
                self.assertNotEqual(data[name],FILES[name])
                with self.assertRaises(Unsupported):
                    load('bad',write(root,data))
            for altered in [FILES['a.cu'],FILES['b.cu']+'\nint sideeffect();',
                            '/*ø*/'+FILES['b.cu'],' '*17000+FILES['b.cu']]:
                with self.assertRaises(Unsupported):
                    load('bad',write(root,{**FILES,'b.cu':altered}))
