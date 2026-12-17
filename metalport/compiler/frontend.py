"""Compile device C++ using Clang's CUDA frontend. No host linking or JIT."""
from functools import lru_cache
import os
import json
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
// CUDA built-ins are objects. Host code can legally shadow their names.
#define MP_AXIS(reg,axis) \
    __declspec(property(get=read_##axis)) unsigned axis; \
    __device__ static unsigned read_##axis(){return __nvvm_read_ptx_sreg_##reg##_##axis();}
#define MP_DIM(reg,name) \
    struct mp_##reg {MP_AXIS(reg,x) MP_AXIS(reg,y) MP_AXIS(reg,z)}; \
    extern __device__ const mp_##reg name;
MP_DIM(ctaid,blockIdx)
MP_DIM(ntid,blockDim)
MP_DIM(nctaid,gridDim)
MP_DIM(tid,threadIdx)
#undef MP_AXIS
#undef MP_DIM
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
__device__ __forceinline__ int atomicCAS(int *p,int a,int b){
    __atomic_compare_exchange_n(p,&a,b,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED);
    return a;
}
__device__ __forceinline__ int atomicExch(int *p,int v){return __atomic_exchange_n(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicMax(int *p,int v){return __atomic_fetch_max(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicMin(int *p,int v){return __atomic_fetch_min(p,v,__ATOMIC_RELAXED);}
typedef unsigned int uint32_t;
__device__ __forceinline__ int atomicAnd(int *p,int v){return __atomic_fetch_and(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicOr(int *p,int v){return __atomic_fetch_or(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicXor(int *p,int v){return __atomic_fetch_xor(p,v,__ATOMIC_RELAXED);}
extern "C" __device__ unsigned __activemask();
extern "C" __device__ unsigned __ballot_sync(unsigned,int);
extern "C" __device__ int __all_sync(unsigned,int);
extern "C" __device__ int __any_sync(unsigned,int);
__device__ __forceinline__ int __popc(unsigned v){return __builtin_popcount(v);}
__device__ __forceinline__ int __ffs(int v){return __builtin_ffs(v);}
__device__ __forceinline__ int __clz(int v){return v?__builtin_clz(v):32;}
__device__ __forceinline__ unsigned __brev(unsigned v){return __builtin_bitreverse32(v);}
#define warpSize 32
#define M_PI 3.14159265358979323846
#define MP_SHFL(mode, type, suffix) \
extern "C" __device__ type mp_shuffle_##mode##_##suffix(unsigned,type,int,int); \
__device__ __forceinline__ type __shfl_##mode##_sync(unsigned mask,type v,int d,int w=32){ \
    return mp_shuffle_##mode##_##suffix(mask,v,d,w); }
MP_SHFL(down,float,f)
MP_SHFL(down,int,i)
MP_SHFL(up,float,f)
MP_SHFL(up,int,i)
MP_SHFL(xor,float,f)
MP_SHFL(xor,int,i)
MP_SHFL(idx,int,i)
MP_SHFL(idx,float,f)
#define __shfl_sync __shfl_idx_sync
__device__ __forceinline__ float fabsf(float x){return __builtin_fabsf(x);}
__device__ __forceinline__ float sqrtf(float x){return __builtin_sqrtf(x);}
__device__ __forceinline__ float fmaf(float x,float y,float z){return __builtin_fmaf(x,y,z);}
__device__ __forceinline__ float fminf(float x,float y){return __builtin_fminf(x,y);}
__device__ __forceinline__ float fmaxf(float x,float y){return __builtin_fmaxf(x,y);}
__device__ __forceinline__ float expf(float x){return __builtin_expf(x);}
__device__ __forceinline__ float logf(float x){return __builtin_logf(x);}
__device__ __forceinline__ float tanhf(float x){return __builtin_tanhf(x);}
__device__ __forceinline__ float sinf(float x){return __builtin_sinf(x);}
__device__ __forceinline__ float cosf(float x){return __builtin_cosf(x);}
__device__ __forceinline__ float __expf(float x){return __builtin_expf(x);}
__device__ __forceinline__ float log10f(float x){return __builtin_log10f(x);}
__device__ __forceinline__ float powf(float a,float b){return __builtin_powf(a,b);}
__device__ __forceinline__ float ceilf(float x){return __builtin_ceilf(x);}
__device__ __forceinline__ float ceil(float x){return ceilf(x);}
__device__ __forceinline__ float roundf(float x){return __builtin_roundf(x);}
__device__ __forceinline__ float round(float x){return roundf(x);}
__device__ __forceinline__ float truncf(float x){return __builtin_truncf(x);}
__device__ __forceinline__ float trunc(float x){return truncf(x);}
__device__ __forceinline__ float exp2f(float x){return __builtin_exp2f(x);}
__device__ __forceinline__ float exp2(float x){return exp2f(x);}
__device__ __forceinline__ float log2f(float x){return __builtin_log2f(x);}
__device__ __forceinline__ float log2(float x){return log2f(x);}
__device__ __forceinline__ float ceilf(float x){return __builtin_ceilf(x);}
__device__ __forceinline__ float ceil(float x){return ceilf(x);}
__device__ __forceinline__ float roundf(float x){return __builtin_roundf(x);}
__device__ __forceinline__ float round(float x){return roundf(x);}
__device__ __forceinline__ float truncf(float x){return __builtin_truncf(x);}
__device__ __forceinline__ float trunc(float x){return truncf(x);}
__device__ __forceinline__ float exp2f(float x){return __builtin_exp2f(x);}
__device__ __forceinline__ float exp2(float x){return exp2f(x);}
__device__ __forceinline__ float log2f(float x){return __builtin_log2f(x);}
__device__ __forceinline__ float log2(float x){return log2f(x);}
__device__ __forceinline__ float ceilf(float x){return __builtin_ceilf(x);}
__device__ __forceinline__ float ceil(float x){return ceilf(x);}
__device__ __forceinline__ float roundf(float x){return __builtin_roundf(x);}
__device__ __forceinline__ float round(float x){return roundf(x);}
__device__ __forceinline__ float truncf(float x){return __builtin_truncf(x);}
__device__ __forceinline__ float trunc(float x){return truncf(x);}
__device__ __forceinline__ float exp2f(float x){return __builtin_exp2f(x);}
__device__ __forceinline__ float exp2(float x){return exp2f(x);}
__device__ __forceinline__ float log2f(float x){return __builtin_log2f(x);}
__device__ __forceinline__ float log2(float x){return log2f(x);}
__device__ __forceinline__ float floorf(float x){return __builtin_floorf(x);}
__device__ __forceinline__ float rsqrtf(float x){return 1.f/sqrtf(x);}
extern "C" __device__ float erff(float);
extern "C" __device__ float log1pf(float);
__device__ __forceinline__ float min(float a,float b){return fminf(a,b);}
__device__ __forceinline__ float max(float a,float b){return fmaxf(a,b);}
__host__ __device__ __forceinline__ int min(int a,int b){return a<b?a:b;}
__host__ __device__ __forceinline__ int max(int a,int b){return a>b?a:b;}
__device__ __forceinline__ float abs(float x){return fabsf(x);}
__device__ __forceinline__ float fabs(float x){return fabsf(x);}
__device__ __forceinline__ float sqrt(float x){return sqrtf(x);}
__device__ __forceinline__ float exp(float x){return expf(x);}
__device__ __forceinline__ float log(float x){return logf(x);}
__device__ __forceinline__ float tanh(float x){return tanhf(x);}
__device__ __forceinline__ float sin(float x){return sinf(x);}
__device__ __forceinline__ float cos(float x){return cosf(x);}
__device__ __forceinline__ float log1p(float x){return log1pf(x);}
__device__ __forceinline__ float erf(float x){return erff(x);}
__device__ __forceinline__ float floor(float x){return floorf(x);}
__device__ __forceinline__ float pow(float a,float b){return powf(a,b);}
"""


def _source(source):
    if type(source) is str and len(source)<=131072 and not source.isascii():
        source=re.sub(r'//[^\\\r\n]*$',lambda m:m[0].encode('ascii','ignore').decode(),source,flags=re.M)
    require(type(source) is str and source.isascii() and len(source)<=131072 and '\0' not in source,
            'Expected a bounded ASCII translation unit')
    # Only known declaration headers, supplied by the compiler ABI. No
    # include paths, user-controlled flags, plugins or build commands.
    source=re.sub(r'^[ \t]*#[ \t]*include[ \t]*<(?:cmath|cstdio|stdio\.h|cuda_runtime\.h|cuda_fp16\.h|cuda\.h|math\.h|stdint\.h|torch/extension\.h|vector|cupy/(?:carray|atomics)\.cuh)>[ \t]*$',
                  '',source,flags=re.M)
    source=re.sub(r'^[ \t]*#[ \t]*pragma[ \t]+unroll(?:[ \t]+[0-9]{1,4})?[ \t]*$','',source,flags=re.M)
    # A single physical line cannot introduce a second directive.
    rest=re.sub(r'^[ \t]*#define [A-Za-z_]\w*\([A-Za-z_, ]*\) +[^#\\\r\n]+$',lambda m:m[0].replace('#','',1),source,flags=re.M)
    # Numeric object macros and unroll hints cannot introduce file access.
    rest=re.sub(r'^[ \t]*#[ \t]*define[ \t]+[A-Za-z_]\w*[ \t]+[0-9]{1,10}[uU]?[ \t]*$','',rest,flags=re.M)
    rest=re.sub(r'^[ \t]*#define[ \t]+\w+[ \t]+\([-+]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?[fF]?\)[ \t]*$','',rest,flags=re.M)
    # Leave branch evaluation to Clang, using the same numeric options
    # for the checked syntax tree and the generated device unit. Even
    # inactive branches still go through all the source restrictions.
    symbol=r'[A-Za-z][A-Za-z_0-9]{0,62}'
    condition=rf'(?:if|elif)[ \t]+(?:!?{symbol}|{symbol}[ \t]*(?:==|!=|>=|<=|<|>)[ \t]*-?[0-9]{{1,9}})'
    branch=rf'(?:ifn?def[ \t]+{symbol}|{condition}|else|endif)'
    rest=re.sub(rf'^[ \t]*#[ \t]*{branch}[ \t]*$', '', rest, flags=re.M)
    # Leave branch evaluation to Clang, using the same numeric options
    # for the checked syntax tree and the generated device unit. Even
    # inactive branches still go through all the source restrictions.
    symbol=r'[A-Za-z][A-Za-z_0-9]{0,62}'
    condition=rf'(?:if|elif)[ \t]+(?:!?{symbol}|{symbol}[ \t]*(?:==|!=|>=|<=|<|>)[ \t]*-?[0-9]{{1,9}})'
    branch=rf'(?:ifn?def[ \t]+{symbol}|{condition}|else|endif)'
    rest=re.sub(rf'^[ \t]*#[ \t]*{branch}[ \t]*$', '', rest, flags=re.M)
    # Leave branch evaluation to Clang, using the same numeric options
    # for the checked syntax tree and the generated device unit. Even
    # inactive branches still go through all the source restrictions.
    symbol=r'[A-Za-z][A-Za-z_0-9]{0,62}'
    condition=rf'(?:if|elif)[ \t]+(?:!?{symbol}|{symbol}[ \t]*(?:==|!=|>=|<=|<|>)[ \t]*-?[0-9]{{1,9}})'
    branch=rf'(?:ifn?def[ \t]+{symbol}|{condition}|else|endif)'
    rest=re.sub(rf'^[ \t]*#[ \t]*{branch}[ \t]*$', '', rest, flags=re.M)
    require(not any(s in rest for s in ('#','%:','??','_Pragma','\\\n','\\\r','__has_include')),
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
    ir=_device(source)
    # Use Clang's declaration identities, never guess overloads from substrings.
    if type(name) is str and name.isascii() and name.isidentifier() and '@'+name+'(' not in ir:
        from .extension import functions,children
        tree=json.loads(clang(_source(source),ast='device'))
        candidates={fn['mangledName'] for fn in functions(tree)
                    if fn.get('name')==name and 'mangledName' in fn and
                    any(n['kind']=='CUDAGlobalAttr' for n in children(fn)) and
                    any(n['kind']=='CompoundStmt' for n in children(fn))}
        require(len(candidates)==1,'Unknown or overloaded CUDA kernel')
        name,=candidates
    return from_llvm(ir,name)


@lru_cache(maxsize=48)
def from_llvm(text, name, *, triton_warps=None, shared_bytes=0):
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
            return lower(module.get_function(name),triton_warps,shared_bytes)
    except Unsupported:
        raise
    except (RuntimeError,NameError,KeyError,ValueError,IndexError,TypeError,OverflowError) as exc:
        raise Unsupported('Unsupported or invalid LLVM program: '+str(exc)[:320]) from exc


@lru_cache(maxsize=8)
def link_device(units):
    """Resolve device symbols across separately compiled CUDA units, then inline."""
    if len(units)==1:
        return units[0]
    try:
        from llvmlite import binding as llvm
        with llvm.create_context() as context, llvm.parse_assembly(units[0],context=context) as module:
            for unit in units[1:]:
                with llvm.parse_assembly(unit,context=context) as other:
                    other.verify()
                    module.link_in(other)
            module.verify()
            with llvm.create_pipeline_tuning_options(speed_level=1) as tuning:
                with llvm.create_pass_builder(None,tuning) as passes:
                    with passes.getModulePassManager() as manager:
                        manager.run(module,passes)
            module.verify()
            return str(module)
    except (ImportError,RuntimeError) as exc:
        raise Unsupported('LLVM device linking failed: '+str(exc)[:300]) from exc
