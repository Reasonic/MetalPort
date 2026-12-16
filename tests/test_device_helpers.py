import importlib.util
import unittest

from metalport.cuda_binding import resolve_files
from metalport.cuda_subset import lower
from metalport.cupy_plan import module_sources
from metalport.runtime import Unsupported
from validation.round120.helpers import inputs
from validation.round33.fixtures import ONE,UNARY


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class DeviceFunctions(unittest.TestCase):
    def test_helper_rejections(self):
        code=inputs()['KERNEL']
        self.assertIsNotNone(lower(code,'normalized'))
        for old,new in [('float limit(float x)','float limit(float *x)'),
                        ('return limit','return normalize'),('fmaf(y, y, 0.25f)','fmaf(y, y)'),
                        ('float normalize','float fmaf'),('return limit(x','return limit(z'),
                        ('return fmaxf','x=1.0f; return fmaxf'),('return fmaxf','return unknown'),
                        ('fminf(x','fminf(x++'),('return limit','return x[0]+limit'),
                        ('fminf(x','fminf(threadIdx.x'),('float gain','float normalize'),
                        ('float z','float x'),('a[i]','a[i+1]'),('float limit','float combine')]:
            self.assertIn(old,code)
            self.assertIsNone(lower(code.replace(old,new),'normalized'),new)
        self.assertIsNone(lower('__device__ float dead(float x){return unknown(x); }'+code,'normalized'))

    def test_shared_helper_module(self):
        src=inputs()['KERNEL']
        body=src[src.index('extern'):]
        self.assertEqual(set(module_sources(src+body.replace('normalized','second'))),{'normalized','second'})
        self.assertIsNone(module_sources(src+body.replace('normalized','limit')))
        self.assertIsNone(module_sources(src+body))

    def test_multi_file(self):
        src=inputs()
        host=ONE+src['CPP']+'''
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("project", &project);
            m.def("curve", &square);
        }'''
        unit=src['KERNEL']+src['WRAPPER']
        self.assertTrue(callable(resolve_files(host,[UNARY,unit],{}).project))
        with self.assertRaises(Unsupported):
            resolve_files(host,[UNARY,unit.replace('limit','poly')],{})
