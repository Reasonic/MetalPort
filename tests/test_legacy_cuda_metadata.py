"""Check kernel identity before raw CUDA and optional argument specialization."""
import importlib.util
import unittest

from metalport.compiler.frontend import _canonical_cuda_ir
from metalport.compiler.specialize import nullable
from metalport.runtime import Unsupported

LEGACY = """target triple = "nvptx64-nvidia-cuda"
define void @helper(ptr %0) {
  ret void
}
define void @entry(ptr %0, ptr %1) local_unnamed_addr {
  %3 = icmp eq ptr %0, null
  br i1 %3, label %4, label %5
4:
  ret void
5:
  %6 = load float, ptr %0
  store float %6, ptr %1
  ret void
}
!nvvm.annotations = !{!0}
!0 = !{ptr @entry, !"kernel", i32 1}
"""


@unittest.skipUnless(importlib.util.find_spec("llvmlite"), "LLVM")
class LegacyCUDA(unittest.TestCase):
    def test_only_annotated_kernel_gets_the_cuda_calling_convention(self):
        actual = _canonical_cuda_ir(LEGACY)
        self.assertIn("ptx_kernel void @entry", actual)
        self.assertNotIn("ptx_kernel void @helper", actual)
        self.assertTrue(nullable(actual, "entry"))

    def test_no_annotations_leave_the_ir_unchanged(self):
        plain = LEGACY.split("!nvvm.annotations")[0]
        self.assertIs(_canonical_cuda_ir(plain), plain)

    def test_reject_unresolved_metadata(self):
        with self.assertRaises(Unsupported):
            _canonical_cuda_ir(LEGACY.replace("!{!0}", "!{!9}"))
