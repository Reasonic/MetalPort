import unittest
from metalport.compiler.raw import preprocess
from metalport.runtime import Unsupported


class SdkOptions(unittest.TestCase):
    def test_self_contained(self):
        source = 'extern "C" __global__ void test(float *p){p[0]=1;}'
        options = ("-I /usr/local/cuda/", "-I /usr/local/cuda//include")
        self.assertEqual(preprocess(source, options), preprocess(source, ()))
        for flag in (
            "-I /tmp",
            "-I /usr/local/cuda/../include",
            "-include x",
            "-I /usr/local/cuda -O3",
        ):
            with self.assertRaises(Unsupported):
                preprocess(source, (flag,))
        for prefix in ("#", "%:", "??="):
            with self.assertRaises(Unsupported):
                preprocess(prefix + 'include "external.h"\n' + source, options)
