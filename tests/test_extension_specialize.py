import ast
import unittest
from metalport.compiler.jit import _inplace_tile
from metalport.compiler.extension import build_flags
from metalport.runtime import Unsupported


class Specialization(unittest.TestCase):
    def test_inplace(self):
        sample = "i = tl.program_id(0).to(tl.int64) + tl.arange(0, W)\nx = tl.load(a + i)\ntl.store(a + i, x)"
        self.assertEqual(_inplace_tile(ast.parse(sample)), "W")
        for other in (
            sample.replace("store(a", "store(b"),
            sample + "\ny = tl.sum(x, 0)",
            sample + "\ny=tl.arange(0, M)",
        ):
            self.assertIsNone(_inplace_tile(ast.parse(other)))

    def test_abi(self):
        flag = "__CUDA_NO_HALF_OPERATORS__"
        self.assertEqual(
            build_flags(
                {"extra_cuda_cflags": ["-U" + flag, "-std=c++14", "-use_fast_math"]}
            ),
            build_flags({}),
        )
        for flags in (
            ["-U" + flag, "-D" + flag],
            ["-std=c++17", "-std=c++14"],
            ["-U__ANY_MACRO"],
        ):
            with self.assertRaises(Unsupported):
                build_flags({"extra_cuda_cflags": flags})
