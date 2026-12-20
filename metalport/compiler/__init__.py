"""Opt-in compiler for trusted, source-available inference kernels."""

from .frontend import cuda, from_llvm
from .ir import Kernel
from .tables import OffsetTable

from .session import use_compiler, TritonKernel
from .jit import compile_triton
__all__ = ['cuda', 'from_llvm', 'Kernel', 'OffsetTable', 'use_compiler', 'TritonKernel', 'compile_triton']


def compile_attention(score_mod=None, mask_mod=None, *, erf_mode="precise"):
    """Use erf_mode="torch_arm" for ARM FP32 erf tail compatibility."""
    from .attention import compile_attention as compile_modifiers
    return compile_modifiers(score_mod, mask_mod, erf_mode=erf_mode)


__all__.append('compile_attention')
