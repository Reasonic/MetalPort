"""Compile device C++ using Clang's CUDA frontend. No host linking or JIT."""
from functools import lru_cache
import os
import re
import shutil
import subprocess

from ..runtime import Unsupported
from .ir import lower, require

_PRELUDE = r"""
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline
struct mp_dim {unsigned x,y,z;};
#define _MPD(p) mp_dim{unsigned(__nvvm_read_ptx_sreg_##p##_x()),unsigned(__nvvm_read_ptx_sreg_##p##_y()),unsigned(__nvvm_read_ptx_sreg_##p##_z())}
#define blockIdx _MPD(ctaid)
#define blockDim _MPD(ntid)
#define gridDim _MPD(nctaid)
#define threadIdx _MPD(tid)
#define __host__ __attribute__((host))
typedef unsigned long long size_t;
typedef unsigned int uint;
typedef _Float16 half;
typedef _Float16 __half;
typedef unsigned char uchar;
typedef long long int64_t;
typedef int int32_t;
__device__ __forceinline__ int atomicAdd(int *p,int v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ float atomicAdd(float *p,float v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicExch(int *p,int v){return __atomic_exchange_n(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicMax(int *p,int v){return __atomic_fetch_max(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicMin(int *p,int v){return __atomic_fetch_min(p,v,__ATOMIC_RELAXED);}
typedef unsigned int uint32_t;
__device__ __forceinline__ float fabsf(float x){return __builtin_fabsf(x);}
__device__ __forceinline__ float sqrtf(float x){return __builtin_sqrtf(x);}
__device__ __forceinline__ float fmaf(float x,float y,float z){return __builtin_fmaf(x,y,z);}
__device__ __forceinline__ float fminf(float x,float y){return __builtin_fminf(x,y);}
__device__ __forceinline__ float fmaxf(float x,float y){return __builtin_fmaxf(x,y);}
__device__ __forceinline__ float expf(float x){return __builtin_expf(x);}
__device__ __forceinline__ float logf(float x){return __builtin_logf(x);}
__device__ __forceinline__ float sinf(float x){return __builtin_sinf(x);}
__device__ __forceinline__ float cosf(float x){return __builtin_cosf(x);}
"""


def _source(source):
    require(type(source) is str and source.isascii() and len(source)<=131072 and '\0' not in source,
            'Expected a bounded ASCII translation unit')
    # Only known declaration headers, supplied by the compiler ABI. No
    # include paths, user-controlled flags, plugins or build commands.
    source=re.sub(r'^[ \t]*#[ \t]*include[ \t]*<(?:cuda_runtime\.h|cuda_fp16\.h|cuda\.h|math\.h|stdint\.h|torch/extension\.h|vector)>[ \t]*$',
                  '',source,flags=re.M)
    require(not any(s in source for s in ('#','%:','??','_Pragma','\\\n','\\\r','__has_include')),
            'Preprocessor directives require a reviewed translation unit')
    return source


def clang(source, *, ast=False):
    compiler=shutil.which('clang++')
    require(compiler is not None,'Install Clang with a CUDA frontend')
    flags=['--cuda-device-only' if ast=='device' else '--cuda-host-only','-Xclang','-ast-dump=json','-fsyntax-only'] if ast else [
        '--cuda-device-only','-O1','-fno-unroll-loops','-fno-vectorize','-fno-slp-vectorize',
        '-ffp-contract=off','-S','-emit-llvm','-o','-']
    cmd=[compiler,'-x','cuda','-std=c++17','-nocudainc','-nocudalib','-nostdinc','-fno-modules',
         '-ferror-limit=3','-ftemplate-depth=64',*flags,'-']
    try:
        result=subprocess.run(cmd,input=_PRELUDE+source,capture_output=True,text=True,timeout=15,
                              env={'PATH':os.defpath,'LC_ALL':'C'})
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise Unsupported('CUDA frontend did not complete') from exc
    require(result.returncode==0,'Clang CUDA frontend: '+result.stderr[:650])
    return result.stdout


@lru_cache(maxsize=16)
def _device(source):
    return clang(_source(source))


def cuda(source, name):
    """Compile one entry point in a trusted CUDA C++17 translation unit."""
    return from_llvm(_device(source), name)


@lru_cache(maxsize=48)
def from_llvm(text, name, *, triton_warps=None):
    """Verify LLVM IR and emit a checked Metal launch plan, without running it."""
    require(type(text) is str and len(text)<=2**20 and type(name) is str,'Invalid LLVM module')
    require(triton_warps is None or type(triton_warps) is int and triton_warps in (1,2,4,8,16,32),
            'Invalid Triton warp count')
    try:
        from llvmlite import binding as llvm
    except ImportError as exc:
        raise Unsupported('Install metalport[compiler] to enable the LLVM backend') from exc
    try:
        with llvm.create_context() as context, llvm.parse_assembly(text,context=context) as module:
            module.verify()
            return lower(module.get_function(name),triton_warps)
    except Unsupported:
        raise
    except (RuntimeError,NameError,KeyError,ValueError,IndexError,TypeError,OverflowError) as exc:
        raise Unsupported('Unsupported or invalid LLVM program: '+str(exc)[:320]) from exc
