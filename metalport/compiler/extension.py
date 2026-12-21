"""Compile C++ tensor wrappers to a restricted host instruction stream.

Clang resolves the overloaded functions, implicit conversions and CUDA
launch syntax. No native extension, arbitrary host call or build step runs.
"""
import json
import operator
import math
import re
from types import SimpleNamespace

from ..runtime import Unsupported
from . import blas
from .frontend import clang, _source, from_llvm, link_device
from .ir import MAX_DYNAMIC_BYTES, require

_TENSOR_UNARY = ('sqrt','relu','sigmoid','tanh','exp','log','abs','rsqrt','clone')
_ABI = blas.ABI + """
// Four signed metadata lanes backed by a checked, immutable Metal buffer.
struct MPVector4 {
    long lanes[4];
    __declspec(property(get=get_x)) long x;
    __device__ __forceinline__ long get_x() const {return ((const long*)this)[0];}
    __declspec(property(get=get_y)) long y;
    __device__ __forceinline__ long get_y() const {return ((const long*)this)[1];}
    __declspec(property(get=get_z)) long z;
    __device__ __forceinline__ long get_z() const {return ((const long*)this)[2];}
    __declspec(property(get=get_w)) long w;
    __device__ __forceinline__ long get_w() const {return ((const long*)this)[3];}
};
using long4=const MPVector4&;
long4 make_long4(int,int,int,int);
namespace std {
using ::floor; using ::ceil; using ::abs; using ::exp; float sqrt(float); double sqrt(double); double pow(int,int); double cbrt(double); double log(double); double log2(double); int max(int,int); int min(int,int);
template<class T> struct initializer_list {const T* ptr; const T* end;};
template<class T> struct vector {vector(); vector(initializer_list<T>); T& operator[](int); T* begin(); void erase(T*); void push_back(T); int size() const;};
struct runtime_error { runtime_error(const char*); };
template<class... Args> struct tuple;
template<> struct tuple<int,int> {int first,second;};
template<int I,class... Args> int get(const tuple<Args...>&);
}
// Contiguous accessors cross the device boundary as one buffer plus
// checked shape/stride metadata. No CUDA object layout crosses into Metal.
extern "C" __device__ __attribute__((const)) int mp_dimension(const void*,int,int,int);
namespace c10 {enum DeviceType{kCUDA=1};}
namespace torch {
using c10::kCUDA;
template<class T> struct RestrictPtrTraits {};
template<class T> struct DefaultPtrTraits {};
template<class T,int N,int I> struct MPRow {
    T* base; int offset;
    __device__ __forceinline__ decltype(auto) operator[](int i) const {
        int next=offset+i*mp_dimension(base,N,I,1);
        if constexpr (I+1==N) return (base[next]);
        else return MPRow<T,N,I+1>{base,next};
    }
};
template<class T,int N> struct MPView {
    __device__ __forceinline__ int size(int i) const {return mp_dimension(this,N,i,0);}
    __device__ __forceinline__ int stride(int i) const {return mp_dimension(this,N,i,1);}
    __device__ __forceinline__ decltype(auto) operator[](int i) const {
        return MPRow<T,N,0>{(T*)this,0}[i];
    }
};
template<class T,int N,template<class> class Traits=DefaultPtrTraits>
using PackedTensorAccessor32=MPView<T,N>&;
enum ScalarType {Float,Int,Double,Half,kBool,kByte,kChar,kInt8,kUInt8,kInt,kInt32,kInt64,kLong,kFloat,kFloat32,kHalf,kFloat16};
struct Device {Device(c10::DeviceType); int type() const; bool is_cuda() const; operator int() const;};
struct TensorOptions {
    TensorOptions dtype(int) const; TensorOptions dtype(ScalarType) const;
    TensorOptions device(Device) const;
    TensorOptions device(c10::DeviceType) const;
    TensorOptions requires_grad(bool) const;
};
TensorOptions device(Device); TensorOptions device(c10::DeviceType);
TensorOptions dtype(ScalarType); TensorOptions dtype(int);
struct Scalar {long toLong() const;};
struct MPShape {
    int operator[](int) const; int size() const; std::vector<int64_t> vec() const;
    bool operator==(MPShape) const; bool operator!=(MPShape) const;
};
struct Tensor {
    bool defined() const; Tensor mean() const;
    Tensor mean(std::initializer_list<long long>,bool) const;
    Tensor var(std::initializer_list<long long>,bool,bool) const;
    """ + " ".join(f"Tensor {fn}() const;" for fn in _TENSOR_UNARY) + """ Tensor& fill_(float); Tensor flatten(int,int) const;
    Tensor view(MPShape) const; Tensor reshape(std::vector<int64_t>) const;
    Tensor transpose(int,int) const; Tensor t() const;
    Tensor permute(std::initializer_list<long long>) const;
    Tensor narrow(int,int,int) const; Tensor unsqueeze(int) const;
    Tensor squeeze(int) const; Tensor squeeze() const;
    Tensor cuda() const; Tensor to(Device) const; TensorOptions dtype(ScalarType) const;
    Tensor operator[](int) const; Tensor& operator[](Tensor); Tensor& operator=(int);
    Tensor cumsum(int) const; Tensor& cumsum_(int); Tensor sum() const;
    template<class T> T item() const;
    template<class T,int N,template<class> class Traits=DefaultPtrTraits>
    PackedTensorAccessor32<T,N,Traits> packed_accessor32() const;
    Tensor max() const; Scalar item() const;
    int dtype() const; Device type() const;
    Tensor select(int,int) const; Tensor to(ScalarType) const;
    Tensor view(std::initializer_list<long long>) const;
    Tensor contiguous() const; Tensor options() const;
    int numel() const; int dim() const; int stride(int) const; int size(int) const; MPShape sizes() const; MPShape strides() const;
    bool is_contiguous() const; bool is_cuda() const;
    int scalar_type() const; Device device() const;
    template<class T> T* data_ptr() const; template<class T> T* data() const;
};
template<class T> T wrap_pybind_function(T f){return f;}
Tensor operator/(Tensor,Tensor); Tensor operator/(Tensor,int); Tensor operator-(int,Tensor);
Tensor zeros(int,Device);
Tensor zeros(std::initializer_list<long long>);
Tensor full(std::initializer_list<long long>,double);
Tensor zeros(std::vector<int64_t>,Tensor); Tensor empty(std::vector<int64_t>,Tensor);
Tensor empty(std::vector<int64_t>,TensorOptions);
Tensor zeros(std::initializer_list<long long>,ScalarType);
Tensor empty(std::initializer_list<long long>,ScalarType);
Tensor zeros(std::initializer_list<long long>,Tensor);
Tensor zeros(int,Tensor); Tensor zeros(int,TensorOptions);
Tensor mean(Tensor); Tensor sum(Tensor);
Tensor empty(std::initializer_list<long long>,Tensor);
Tensor empty(std::initializer_list<long long>,TensorOptions);
Tensor zeros(std::initializer_list<long long>,TensorOptions);
Tensor full(std::initializer_list<long long>,double,TensorOptions);
Tensor empty_like(Tensor);
Tensor ones_like(Tensor); Tensor ones(std::initializer_list<long long>,Tensor);
Tensor zeros_like(Tensor); Tensor zeros_like(Tensor,int);
TensorOptions CUDA(ScalarType);
Tensor zeros_like(Tensor,TensorOptions);
}
namespace c10 {using Half=half;}
__device__ __forceinline__ half __shfl_down_sync(unsigned mask,half x,int d,int w=32){return half(__shfl_down_sync(mask,float(x),d,w));}
namespace at {using torch::empty_like;}
__device__ __forceinline__ half hexp(half x){return half(expf(float(x)));}
__device__ __forceinline__ half hlog(half x){return half(logf(float(x)));}
__device__ __forceinline__ half __double2half(double x){return half(x);}
__device__ __forceinline__ float rsqrt(float x){return rsqrtf(x);}
using cudaStream_t=void*;
namespace at {template<class T> struct optional {bool has_value() const; T& value(); T* operator->(); explicit operator bool() const;}; using Tensor=torch::Tensor; using Half=half;
using torch::device; using torch::ScalarType;
using torch::zeros; using torch::empty; using torch::zeros_like; using torch::kHalf; using torch::kFloat;
template<class T> struct Opmath;
template<> struct Opmath<float>{using type=float;};
template<> struct Opmath<half>{using type=float;};
template<class T> using opmath_type=typename Opmath<T>::type;
struct DeviceGuard {DeviceGuard(torch::Device);};
namespace cuda {
using CUDAGuard=at::DeviceGuard;
struct OptionalCUDAGuard {OptionalCUDAGuard(torch::Device);};
struct CUDAStream {cudaStream_t stream() const; operator cudaStream_t() const;};
CUDAStream getCurrentCUDAStream();
}}
namespace torch {using at::optional; using at::DeviceGuard;}
namespace c10 {using at::optional; using IntArrayRef=std::vector<int64_t>;}
torch::Device device_of(torch::Tensor);
double ceil(double);
__host__ float pow(float,float); __host__ float sqrt(float);
#define NULL nullptr
int cudaMalloc(int**,size_t);
int cudaMallocManaged(float**,size_t); int cudaFree(float*);
enum cudaMemcpyKind {cudaMemcpyDeviceToHost};
int cudaMemcpy(float*,const float*,size_t,cudaMemcpyKind);
int cudaFree(int*);
int cudaMemset(int*,int,size_t);
int cudaDeviceSynchronize();
enum cudaDeviceAttr {cudaDevAttrMaxSharedMemoryPerBlock};
int cudaDeviceGetAttribute(int*,cudaDeviceAttr,int);
extern int stderr;
int fprintf(int, const char*, ...);
void exit(int);
#define AT_CUDA_CHECK(test) mp_check((test)==cudaSuccess)
#define AT_ERROR(...) mp_check(false)
#define AT_ASSERTM(test,...) mp_check(bool(test))
#define AT_ASSERT(test,...) mp_check(bool(test))
using cudaError_t=int;
#define cudaSuccess 0
cudaError_t cudaGetLastError();
const char *cudaGetErrorString(cudaError_t);
int printf(const char *, ...);
void mp_check(bool);
bool mp_fp32(int);
bool mp_fp16(int);
#define MP_DISPATCH(T,...) {using scalar_t=T; __VA_ARGS__();}
#define AT_DISPATCH_FLOATING_TYPES_AND_HALF(type,label,...) if(mp_fp32(type)) MP_DISPATCH(float,__VA_ARGS__) else if(mp_fp16(type)) MP_DISPATCH(half,__VA_ARGS__) else mp_check(false)
#define AT_DISPATCH_FLOATING_TYPES(type,label,...) if(mp_fp32(type)) MP_DISPATCH(float,__VA_ARGS__) else mp_check(false)
#undef assert
#define assert(test) mp_check(bool(test))
#define TORCH_LIBRARY(name,m) void mp_registry(mp_module m)
#define TORCH_CHECK(test,...) mp_check(bool(test))
#define C10_CUDA_KERNEL_LAUNCH_CHECK() mp_check(true)
struct dim3 { unsigned x,y,z; constexpr dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
extern "C" int cudaConfigureCall(dim3,dim3,size_t=0,void* =nullptr);
struct mp_module {template<class F> void def(const char*, F, const char* = nullptr);};
namespace pybind11 {
template<class... T> struct init {};
template<class T> struct class_ {
    class_(mp_module,const char*);
    template<class... Args> class_& def(init<Args...>);
    template<class F> class_& def(const char*,F);
};}
namespace py = pybind11;
#define PYBIND11_MODULE(name,m) void mp_bind(mp_module m)
"""
_OPS={'&':operator.and_,'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.floordiv,
      '%':operator.mod,'>':operator.gt,'<':operator.lt,'==':operator.eq,'!=':operator.ne,
      '<=':operator.le,'>=':operator.ge}


def children(node):
    return node.get('inner',[])


def typ(node):
    t=node['type']
    s=re.sub(r'\bat::Tensor\b','torch::Tensor',t.get('desugaredQualType',t['qualType']))
    s=re.sub(r'at::opmath_type<(?:float|_Float16)>','float',s)
    s=s.replace('torch::optional<','at::optional<').replace('c10::optional<','at::optional<')
    return re.sub(r'\bint64_t\b','long long',s)


def reference(n):
    while n['kind'] in ('ImplicitCastExpr','UnaryOperator','ParenExpr'):
        require(n.get('opcode','&')=='&')
        n,=children(n)
    require(n['kind']=='DeclRefExpr','Expected a direct call')
    return n['referencedDecl']


def functions(tree):
    for n in children(tree):
        if n['kind']=='FunctionDecl':
            yield n
        # torch::sum and other ABI helpers are not global exports.
        if n['kind']=='NamespaceDecl' and n.get('name')=='torch':
            continue
        if n['kind'] in ('LinkageSpecDecl','NamespaceDecl','FunctionTemplateDecl'):
            yield from functions(n)


def unit(src):
    if type(src) in (tuple,list):
        src,=src
    # Splice function macros, parameter lists and simple expressions. Every
    # resulting line still passes the directive checks below.
    require(type(src) is str and len(src)<=131072)
    lines=[]
    for line in src.split('\n'):
        if lines and lines[-1].endswith('\\'):
            previous=lines[-1][:-1]
            require((re.match(r'[ \t]*#define [A-Za-z_]\w*\(',previous)
                     or re.fullmatch(r'[ \t\w,*()]+,[ \t]*',previous)
                     or ((previous.rstrip().endswith(('+','|')) or line.lstrip().startswith(('*','+'))) and
                         re.fullmatch(r'[\w. \t+*()/\[\]<>|=-]+;?[ \t]*',previous+line.rstrip('\\'))))
                    and len(previous)+len(line)<=8192 and all(token not in previous+line for token in ('//','/*','*/'))
                    and (not line.lstrip().startswith('#') or previous.lstrip().startswith('#define ')),
                    'Invalid continuation')
            lines[-1]=previous+line
        else:
            lines.append(line)
    src='\n'.join(lines)
    require(type(src) is str and len(src)<=131072 and '\0' not in src and '\\\n' not in src and '\\\r' not in src)
    # Erase standalone documentation blocks while preserving token
    # boundaries and line numbering. Never alter strings or line splices.
    src=re.sub(r'^[ \t]*/\*(?:[^*]|\*(?!/))*\*/[ \t]*$',lambda m:'\n'*m[0].count('\n'),src,flags=re.M)
    # Permit single-line function-like macros. Keep all includes in the
    # fixed declaration ABI and reject unrestricted token pasting.
    src=re.sub(r'//[^\\\n]*$','',src,flags=re.M)
    src=re.sub(r'^[ \t]*#include <(?:stdlib|cuda_runtime_api|torch/types|torch/torch|c10/util/Half|THC/THCDeviceUtils|ATen/(?:ATen|Context|OpMathType)|torch/serialize/tensor|THC/THC|assert|ATen/core/TensorAccessor|ATen/cuda/CUDAContext|stdio|c10/cuda/(?:CUDAException|CUDAGuard|CUDAStream)|ATen/Dispatch)\.h>[ \t]*$','',src,flags=re.M)
    src=re.sub(r'^[ \t]*#include <(?:pybind11/pybind11\.h|thrust/device_vector\.h|bits/stdc\+\+\.h|cstdlib|stdexcept|algorithm|cfloat|iostream|cstring|THC/THCDeviceUtils\.cuh|THC/THCAtomics\.cuh)>[ \t]*$','',src,flags=re.M)
    src=re.sub(r'^[ \t]*#include<vector>[ \t]*$','',src,flags=re.M)
    lines=[]
    for line in src.split('\n'):
        if re.fullmatch(r'[ \t]*#define [A-Za-z_]\w{0,62} +[0-9]{1,10}[eE][+-]?[0-9]{1,3}[fF]?[ \t]*',line):
            lines.append(line)
            continue
        if re.fullmatch(r'[ \t]*#define [A-Za-z_]\w{0,62} +[0-9]{1,10}\.[0-9]{0,10}[fF]?[ \t]*',line):
            lines.append(line)
            continue
        if re.fullmatch(r'[ \t]*#define [A-Za-z_]\w{0,62} +at::opmath_type<[A-Za-z_]\w{0,62}>[ \t]*',line):
            lines.append(line)
            continue
        if re.fullmatch(r'[ \t]*#define [A-Za-z_]\w{0,62} +\((?:[A-Za-z_]\w{0,62}|[0-9]{1,10})(?:[ \t]*[+*/-][ \t]*(?:[A-Za-z_]\w{0,62}|[0-9]{1,10})){1,8}\)[ \t]*',line):
            lines.append(line)
            continue
        # Arithmetic object macros may reference other numeric constants.
        # Preserve C++ operator precedence and reject directives and calls.
        if re.fullmatch(r'[ \t]*#define [A-Za-z_]\w{0,62} +(?:[A-Za-z_]\w{0,62}|[0-9]{1,10})(?:[ \t]*[+*/-][ \t]*(?:[A-Za-z_]\w{0,62}|[0-9]{1,10})){1,8}[ \t]*',line):
            lines.append(line)
        elif re.fullmatch(r'[ \t]*#(?:ifn?def|define) [A-Za-z_][A-Za-z0-9_]{0,126}[ \t]*',line):
            lines.append(line)
        elif re.fullmatch(r'[ \t]*#define [A-Za-z_]\w*\([A-Za-z_, ]*\) +(?:[^\\]|\\n)+',line):
            # Restrict identifier pasting to the stride field of a macro parameter.
            head,body=line.split(')',1)
            params=head.split('(',1)[1].replace(' ','').split(',')
            require(len(params)<=64,'Excessive macro parameters')
            for param in params:
                if param.isidentifier():
                    body=re.sub(r'\b'+re.escape(param)+r'##_stride(?=\.[xyzw]\b)','stride',body)
            require('##' not in body and '_Pragma' not in line and '%:' not in line
                    and '??' not in line and line.isascii() and '__has_include' not in line)
            lines.append(line)
        else:
            lines.append(_source(line))
    return _ABI+'\n'.join(lines)


def bindings(nodes, requested):
    if requested is not None:
        if type(requested) is str:
            requested=[requested]
        require(type(requested) in (list,tuple,dict))
        return {k:k for k in requested}
    bind,=[n for n in nodes if n.get('name')=='mp_bind']
    names={}
    for call in children(children(bind)[-1]):
        member,label,func,*doc=children(call)
        require(call['kind']=='CXXMemberCallExpr' and member['name']=='def')
        while label['kind']=='ImplicitCastExpr':
            label,=children(label)
        require(label['kind']=='StringLiteral' and len(doc)<=1)
        if doc:
            d=doc[0]
            while d['kind']=='ImplicitCastExpr':
                d,=children(d)
            require(d['kind'] in ('StringLiteral','CXXDefaultArgExpr'))
        name=json.loads(label['value'])
        require(name not in names)
        if func['kind']=='CallExpr':
            wrapper,func=children(func)
            require(reference(wrapper)['name']=='wrap_pybind_function','Unknown binding adapter')
        names[name]=reference(func)['name']
    return names


def expr(n):
    k=n['kind']
    xs=children(n)
    if k=='DeclRefExpr':
        ref=reference(n)
        if ref['kind']=='EnumConstantDecl' and typ(n)=='CBLAS_TRANSPOSE':
            require(ref['name'] in ('CblasNoTrans','CblasTrans'))
            return ('int',111 if ref['name']=='CblasNoTrans' else 112)
        if ref['kind']=='EnumConstantDecl' and typ(n)=='cublasOperation_t':
            require(ref['name'] in ('CUBLAS_OP_N','CUBLAS_OP_T'))
            return ('int',int(ref['name']=='CUBLAS_OP_T'))
        if ref['kind']=='EnumConstantDecl' and typ(n)=='c10::DeviceType' and ref['name']=='kCUDA':
            return ('int',1)
        if 'integer_literal' in n:
            return ('int',n['integer_literal'])
        if ref['kind']=='EnumConstantDecl' and typ(n)=='torch::ScalarType':
            return ('dtype_constant',ref['name'])
        return ('get',ref['id'])
    if k=='CXXStdInitializerListExpr':
        arr,=xs
        require(arr['kind']=='MaterializeTemporaryExpr' and typ(n) in ('std::initializer_list<torch::Tensor>','std::initializer_list<int>','std::initializer_list<long long>'))
        values,=children(arr)
        require(values['kind']=='InitListExpr' and 1<=len(children(values))<=32)
        return ('vector' if typ(n)=='std::initializer_list<torch::Tensor>' else 'shape',*map(expr,children(values)))
    if k=='CXXConstructExpr' and typ(n)=='torch::Device' and len(xs)==1 and typ(xs[0])=='c10::DeviceType':
        require(reference(xs[0])['name']=='kCUDA')
        return ('mps_device',)
    if k=='FloatingLiteral' and typ(n) in ('float','double'):
        return ('number',float(n['value']))
    if k=='MemberExpr' and n['name'] in ('x','y','z') and typ(xs[0]) in ('dim3','const dim3'):
        return ('axis','xyz'.index(n['name']),expr(xs[0]))
    if k in ('InitListExpr','CXXConstructExpr') and typ(n)=='std::initializer_list<long long>' and not xs:
        return ('shape',)
    if k=='CXXOperatorCallExpr':
        op=reference(xs[0])['name']
        if op in ('operator/','operator-') and typ(n)=='torch::Tensor':
            return ('tensor_binary',op[-1],expr(xs[1]),expr(xs[2]))
        if op=='operator[]' and typ(xs[1])=='std::vector<long long>':
            return ('meta_shape',op,expr(xs[1]),expr(xs[2]))
        if op=='operator[]' and typ(xs[1]).removeprefix('const ')=='torch::Tensor' and typ(n)=='torch::Tensor':
            return ('select',expr(xs[1]),('int',0),expr(xs[2]))
        if op=='operator->' and typ(xs[1])=='at::optional<torch::Tensor>':
            return ('optional_value',expr(xs[1]))
        if op=='operator=' and typ(n)=='std::vector<long long>':
            require(xs[1]['kind']=='DeclRefExpr' and reference(xs[1])['kind']=='VarDecl')
            return ('allocation',reference(xs[1])['id'],expr(xs[2]))
    if k=='CXXOperatorCallExpr' and typ(xs[1]).removeprefix('const ')=='torch::MPShape':
        op=reference(xs[0])['name']
        require(op in ('operator[]','operator==','operator!='))
        return ('meta_shape',op,expr(xs[1]),expr(xs[2]))
    if k=='CXXOperatorCallExpr' and reference(xs[0])['name']=='operator=' and typ(n)=='torch::Tensor':
        require(xs[1]['kind']=='DeclRefExpr' and typ(xs[1])=='torch::Tensor')
        rhs=expr(xs[2])
        if rhs[0] in ('empty','zeros','empty_like','zeros_like','on_device') and reference(xs[1])['kind']=='VarDecl':
            return ('allocation',reference(xs[1])['id'],rhs)
        require(rhs[0] in ('view','contiguous') and rhs[1]==expr(xs[1]),'Only self view or contiguous assignments')
        return rhs
    if k=='CXXTemporaryObjectExpr' and typ(n)=='torch::TensorOptions' and not xs:
        return ('settings',)
    if k=='UnaryExprOrTypeTraitExpr' and n.get('name')=='sizeof' and 'argType' in n:
        arg=n['argType']
        dtype=arg.get('desugaredQualType',arg['qualType'])
        require(dtype in ('float','int','_Float16'),'Unsupported sizeof '+dtype)
        return ('int',2 if dtype=='_Float16' else 4)
    if k=='UnaryOperator' and n['opcode']=='!' and typ(xs[0])=='bool':
        return ('not',expr(xs[0]))
    if k=='UnaryOperator' and n['opcode']=='-' and xs[0]['kind']=='IntegerLiteral':
        return ('int',-int(xs[0]['value']))
    if k=='CXXBoolLiteralExpr':
        return ('int',n['value'])
    if k=='IntegerLiteral':
        return ('int',int(n['value']))
    if k in ('CXXConstructExpr','CXXTemporaryObjectExpr') and typ(n) in ('dim3','const dim3') and len(xs)==3:
        return ('dim3',*map(expr,xs))
    if k=='ImplicitCastExpr' and n.get('castKind')=='NullToPointer' and typ(n) in ('int *','float *','half *','_Float16 *'):
        require(xs[0]['kind']=='CXXNullPtrLiteralExpr')
        return ('null',)
    if k=='CStyleCastExpr' and n.get('castKind')=='NoOp' and typ(n) in ('half *','_Float16 *') and typ(xs[0]) in ('half *','_Float16 *'):
        return expr(xs[0])
    if (k in ('CStyleCastExpr','CXXReinterpretCastExpr') and n.get('castKind')=='BitCast'
            and len(xs)==1 and (typ(xs[0]),typ(n)) in (
                ('int *','unsigned int *'),('long long *','unsigned long long *'))):
        # Unsigned reductions often use signed tensor storage. Only change
        # signedness. Keep the checked pointer's width, dtype and owner.
        source=expr(xs[0])
        require(source[:2]==('ptr',typ(xs[0])),'Expected matching signed tensor storage')
        return source
    if k in ('CStyleCastExpr','CXXStaticCastExpr') and n.get('castKind')=='NoOp' and typ(n) in ('int','long long','float','double'):
        return expr(xs[0])
    if k in ('CXXStaticCastExpr','ImplicitCastExpr') and n.get('castKind')=='IntegralToFloating' and typ(n)=='float' and typ(xs[0]) in ('int','long long','long'):
        return ('f32',expr(xs[0]))
    if k in ('CStyleCastExpr','ImplicitCastExpr') and n.get('castKind')=='IntegralToFloating' and typ(n)=='double' and typ(xs[0])=='int':
        return ('double',expr(xs[0]))
    if k in ('CStyleCastExpr','ImplicitCastExpr') and n.get('castKind')=='FloatingToIntegral' and typ(n).removeprefix('const ')=='int' and typ(xs[0]) in ('float','double'):
        return ('truncate',expr(xs[0]))
    if k=='ImplicitCastExpr' and n.get('castKind')=='FloatingToIntegral' and typ(n)=='unsigned int' and typ(xs[0])=='double':
        return ('uint',('truncate',expr(xs[0])))
    if k in ('ImplicitCastExpr','CXXStaticCastExpr') and n.get('castKind')=='FloatingCast' and typ(n).removeprefix('const ')=='float' and typ(xs[0])=='double':
        return ('f32',expr(xs[0]))
    if k=='ImplicitCastExpr' and n.get('castKind')=='FloatingCast' and typ(n)=='double' and typ(xs[0])=='float':
        return ('f32',expr(xs[0]))
    if k in ('ParenExpr','CXXFunctionalCastExpr','MaterializeTemporaryExpr','ExprWithCleanups','CXXConstructExpr','CXXDefaultArgExpr','ImplicitCastExpr'):
        require(n.get('castKind') in (None,'NoOp','LValueToRValue','ConstructorConversion','IntegralCast','UserDefinedConversion'),
                'Unsupported host conversion')
        if n.get('castKind')=='IntegralCast':
            if typ(n)=='int' and typ(xs[0]) in ('torch::ScalarType','c10::DeviceType','CBLAS_TRANSPOSE'):
                return expr(xs[0])
            if typ(n)=='int' and typ(xs[0])=='bool':
                return ('promote_bool',expr(xs[0]))
            if typ(n).removeprefix('const ') in ('int','long','long long') and typ(xs[0]) in ('int','long long','unsigned int','long','unsigned long','unsigned long long'):
                return ('checked',expr(xs[0]))
            require(typ(n).removeprefix('const ') in ('unsigned int','unsigned long','unsigned long long') and typ(xs[0]) in ('int','long long','unsigned long','unsigned int'))
            return ('uint',expr(xs[0]))
        arg,=xs
        return expr(arg)
    if k=='ConditionalOperator' and typ(n).removeprefix('const ') in ('CBLAS_TRANSPOSE','cublasOperation_t','int','double','float','float *','half *','_Float16 *','int *'):
        return ('choose',*map(expr,xs))
    if k=='BinaryOperator' and n['opcode']=='&' and all(typ(x)=='int' for x in xs):
        return ('binary','&','int',*map(expr,xs))
    if k=='BinaryOperator' and n['opcode'] in ('&&','||'):
        return (n['opcode'],*map(expr,xs))
    if k=='BinaryOperator' and n['opcode']=='<<' and typ(n)=='int' and all(typ(x)=='int' for x in xs):
        return ('shift',*map(expr,xs))
    if k=='BinaryOperator' and n['opcode'] in ('*','+','-','/') and typ(n)=='float' and all(typ(x)=='float' for x in xs):
        return ('fp_binary',n['opcode'],*map(expr,xs))
    if k=='BinaryOperator' and n['opcode']=='*' and all(typ(x)=='double' for x in xs):
        return ('product',*map(expr,xs))
    if k=='BinaryOperator' and n['opcode']=='/' and all(typ(x)=='double' for x in xs):
        return ('ratio',*map(expr,xs))
    if k=='BinaryOperator' and n['opcode']=='+' and typ(n).endswith(' *') and typ(xs[1])=='int':
        return ('offset',*map(expr,xs))
    if k=='BinaryOperator' and n['opcode'] in ('<','>','<=','>=') and all(typ(x)=='double' for x in xs):
        return ('fp_compare',n['opcode'],*map(expr,xs))
    if k=='BinaryOperator' and n['opcode'] in _OPS:
        require(all(typ(x) in ('int','unsigned int','long','long long','unsigned long','unsigned long long') for x in xs) or n['opcode'] in ('==','!='),'Expected integer host arithmetic')
        return ('binary',n['opcode'],typ(n),*map(expr,xs))
    if k=='CXXMemberCallExpr':
        member,*args=xs
        name=member['name']
        if name in ('erase','push_back') and len(args)==1 and typ(children(member)[0])=='std::vector<long long>':
            target=expr(children(member)[0])
            require(target[0]=='get')
            arg=args[0]
            if name=='erase':
                require(arg['kind']=='BinaryOperator' and arg['opcode']=='+')
                start,arg=children(arg)
                require(start['kind']=='CXXMemberCallExpr' and len(children(start))==1)
                begin,=children(start)
                require(begin.get('name')=='begin' and expr(children(begin)[0])==target)
            return ('edit_shape',target[1],name,expr(arg))
        if name=='operator bool' and typ(children(member)[0]).removeprefix('const ')=='at::optional<torch::Tensor>':
            return ('optional_has_value',expr(children(member)[0]))
        if name=='vec' and typ(n)=='std::vector<long long>':
            return expr(children(member)[0])
        if name=='permute' and len(args)==1:
            axes=expr(args[0])
            require(axes[0]=='shape','Expected an explicit axis list')
            return ('permute',expr(children(member)[0]),*axes[1:])
        if name in ('transpose','t','narrow','unsqueeze','squeeze','reshape'):
            require(member['kind']=='MemberExpr' and typ(n)=='torch::Tensor')
            return (name,expr(children(member)[0]),*map(expr,args))
        if name=='item' and not args and typ(n)=='float':
            return ('item_float',expr(children(member)[0]))
        if name=='cuda' and not args and typ(n)=='torch::Tensor':
            return ('on_device',expr(children(member)[0]),('mps_device',))
        if name=='to' and len(args)==1 and typ(args[0])=='torch::Device':
            return ('on_device',expr(children(member)[0]),expr(args[0]))
        if name in ('value','has_value') and not args and typ(children(member)[0]).removeprefix('const ')=='at::optional<torch::Tensor>':
            return ('optional_'+name,expr(children(member)[0]))
        if name=='packed_accessor32' and not args:
            spec=re.fullmatch(r'torch::MPView<(float|int|long long), ([1-8])>',typ(n))
            require(spec,'Expected an FP32, int32 or int64 accessor of rank 1 to 8: '+typ(n))
            return ('accessor',int(spec[2]),('ptr',spec[1]+' *',expr(children(member)[0])))
        if name in ('stream','operator void *','operator cudaStream_t') and not args and typ(n)=='void *':
            return ('stream_handle',expr(children(member)[0]))
        if name=='toLong' and not args:
            item=children(member)[0]
            for step in ('item','max'):
                while item['kind'] in ('MaterializeTemporaryExpr','ImplicitCastExpr'):
                    item,=children(item)
                require(item['kind']=='CXXMemberCallExpr' and len(children(item))==1)
                fn,=children(item)
                require(fn.get('name')==step)
                item,=children(fn)
            return ('max_long',expr(item))
        if typ(n)=='torch::TensorOptions' and name=='requires_grad' and len(args)==1:
            return ('inference_options',expr(children(member)[0]),expr(args[0]))
        if typ(n)=='torch::TensorOptions' and name=='device' and len(args)==1 and typ(args[0])=='c10::DeviceType':
            require(reference(args[0])['name']=='kCUDA')
            return ('configure','device',expr(children(member)[0]),('mps_device',))
        if typ(n)=='torch::TensorOptions' and name in ('dtype','device') and len(args)==1:
            return ('configure',name,expr(children(member)[0]),expr(args[0]))
        require(member['kind']=='MemberExpr' and name in _TENSOR_UNARY + ('type','dtype','view','select','to','options','contiguous','numel','dim','stride','size','data','data_ptr','sizes','strides','defined','mean','sum','var','flatten','fill_','is_contiguous','is_cuda','device','scalar_type','operator int'))
        if name in _TENSOR_UNARY:
            require(not args and typ(n)=='torch::Tensor')
            return ('tensor_unary',expr(children(member)[0]),name)
        if name in ('data_ptr','data'):
            require(typ(n) in ('bool *','uint8_t *','int8_t *','unsigned char *','signed char *','float *','int *','long *','long long *','half *','__half *','_Float16 *'))
            return ('ptr',typ(n),expr(children(member)[0]))
        return (name,expr(children(member)[0]),*map(expr,args))
    if k=='CallExpr':
        name=reference(xs[0])['name']
        if name=='getCurrentCUDABlasHandle' and len(xs)==1 and typ(n)=='mp_blas_handle *':
            return ('blas_handle',)
        if name=='cublasSgemm':
            return blas.translate(xs[1:],expr,reference,children,typ)
        if name in ('sum','mean') and len(xs)==2 and typ(n)=='torch::Tensor':
            return (name,expr(xs[1]))
        if name=='make_long4'  and len(xs)==5:
            return ('long4',*map(expr,xs[1:]))
        if name=='get' and 'mp_index' in n:
            return ('meta_shape','operator[]',expr(xs[1]),('int',n['mp_index']))
        if name in ('cudaMallocManaged','cudaMemcpy'):
            addr=xs[1]
            require(addr['kind']=='UnaryOperator' and addr.get('opcode')=='&' and reference(addr)['kind']=='VarDecl')
            key=reference(addr)['id']
            if name=='cudaMemcpy':
                require(reference(xs[4])['name']=='cudaMemcpyDeviceToHost')
                return ('download_float',key,expr(xs[2]),expr(xs[3]))
            return ('managed',key,expr(xs[2]))
        if name=='cudaMalloc':
            _,addr,size=xs
            require(addr['kind']=='UnaryOperator' and addr.get('opcode')=='&')
            target=reference(addr)
            require(target['kind']=='VarDecl' and typ(target)=='int *')
            return ('allocate',target['id'],expr(size))
        if name in ('cudaMemset','cudaFree','cudaDeviceSynchronize'):
            return (name,*map(expr,xs[1:]))
        if name=='floor' and len(xs)==2 and typ(n)=='float':
            return ('floor',expr(xs[1]))
        if name=='ceil' and len(xs)==2 and typ(n)=='double':
            return ('ceil',expr(xs[1]))
        if name=='device_of' and len(xs)==2 and typ(n)=='torch::Device':
            return ('device',expr(xs[1]))
        if name=='cudaGetLastError' and len(xs)==1:
            return ('launch_status',)
        if name=='getCurrentCUDAStream' and len(xs)==1 and typ(n)=='at::cuda::CUDAStream':
            return ('current_stream',)
        if name=='printf' and len(xs)>2 and all(typ(x)=='int' for x in xs[2:]):
            literal=xs[1]
            while literal['kind']=='ImplicitCastExpr':
                literal,=children(literal)
            if literal['kind']=='StringLiteral':
                fmt=json.loads(literal['value'])
                if fmt.count('%d')==len(xs)-2 and '%' not in fmt.replace('%d',''):
                    return ('print_ints',fmt,*map(expr,xs[2:]))
        if name in ('printf','exit','fprintf'):
            return ('diagnostic',)
        if name in ('pow','sqrt') and typ(n)=='float' and len(xs)==(3 if name=='pow' else 2):
            return ('scalar_math',name,*map(expr,xs[1:]))
        if name=='pow' and len(xs)==3 and typ(n)=='double' and all(typ(x)=='int' for x in xs[1:]):
            return ('int_power',*map(expr,xs[1:]))
        if name in ('log','log2','cbrt') and typ(n)=='double' and len(xs)==2 and typ(xs[1])=='double':
            return (name,expr(xs[1]))
        if name in ('min','max') and typ(n) in ('int','long long') and len(xs)==3:
            return (name,expr(xs[1]),expr(xs[2]))
        if name=='CUDA' and typ(n)=='torch::TensorOptions' and len(xs)==2:
            return ('legacy_options',expr(xs[1]))
        if name=='dtype' and typ(n)=='torch::TensorOptions' and len(xs)==2:
            return ('configure','dtype',('settings',),expr(xs[1]))
        if name=='device' and typ(n)=='torch::TensorOptions' and len(xs)==2 and typ(xs[1])=='c10::DeviceType':
            require(reference(xs[1])['name']=='kCUDA')
            return ('configure','device',('settings',),('mps_device',))
        if name=='device' and typ(n)=='torch::TensorOptions' and len(xs)==2:
            return ('configure','device',('settings',),expr(xs[1]))
        if name in ('zeros','full') and len(xs)==(2 if name=='zeros' else 3) and typ(n)=='torch::Tensor':
            require(typ(xs[1])=='std::initializer_list<long long>')
            spec=(name,expr(xs[1]),('mps_device',))
            if name=='zeros':
                return spec
            # Preserve the infinite sentinel for floating tensor initializers only.
            fill=xs[2]
            while fill['kind'] in ('ImplicitCastExpr','ParenExpr'):
                fill,=children(fill)
            if fill['kind']=='UnaryOperator' and fill['opcode']=='-':
                child,=children(fill)
                while child['kind']=='ParenExpr':
                    child,=children(child)
                if child['kind']=='CallExpr' and reference(children(child)[0])['name']=='__builtin_inff':
                    return (*spec,('number',-math.inf))
            require(typ(fill) in ('float','double'),'Expected floating full initializer')
            return (*spec,expr(xs[2]))
        if name=='full' and len(xs)==4 and typ(n)=='torch::Tensor':
            return ('full',expr(xs[1]),expr(xs[3]),expr(xs[2]))
        if name in ('empty','zeros') and typ(n)=='torch::Tensor':
            if len(xs)==3 and typ(xs[2])=='torch::ScalarType':
                return (name,expr(xs[1]),('legacy_options',expr(xs[2])))
            if len(xs)==3 and typ(xs[1])=='int':
                return (name,('shape',expr(xs[1])),expr(xs[2]))
            require(len(xs)==3 and typ(xs[1]) in ('std::initializer_list<int>','std::initializer_list<long long>','std::vector<long long>'))
            return (name,expr(xs[1]),expr(xs[2]))
        if name in ('mp_fp32','mp_fp16') and len(xs)==2:
            selector=expr(xs[1])
            if selector[0]=='operator int' and selector[1][0]=='type':
                selector=('dtype',selector[1][1])
            return (name,selector)
        if name=='zeros_like' and len(xs)==3:
            return ('zero_as',expr(xs[1]),expr(xs[2]))
        if name in ('empty_like','zeros_like','mp_check'):
            require(len(xs)==2)
            return (name,expr(xs[1]))
        return ('invoke',reference(xs[0])['id'],*map(expr,xs[1:]))
    raise Unsupported('Unsupported Clang expression '+k)


def statements(nodes, devices, ir, *, void_body=False):
    actions=[]
    for n in nodes:
        k=n['kind']
        xs=children(n)
        if k=='ExprWithCleanups' and len(xs)==1 and xs[0]['kind']=='CXXOperatorCallExpr' and typ(xs[0])=='void':
            # Accept only an immediately invoked, void lambda capturing by
            # reference. Clang has already resolved the template arguments.
            method,lam=children(xs[0])
            require(reference(method)['name']=='operator()' and typ(xs[0])=='void')
            while lam['kind'] in ('MaterializeTemporaryExpr','ImplicitCastExpr','ParenExpr'):
                lam,=children(lam)
            require(lam['kind']=='LambdaExpr')
            record,*captures,body=children(lam)
            require(record['kind']=='CXXRecordDecl' and body['kind']=='CompoundStmt')
            require(all(x['kind']=='DeclRefExpr' for x in captures) and
                    all(typ(x).endswith('&') for x in children(record) if x['kind']=='FieldDecl'),
                    'Only reference captures are supported')
            inline=statements(children(body),devices,ir)
            actions.append(('scope',inline))
        elif k=='ExprWithCleanups' and len(xs)==1 and xs[0]['kind']=='CUDAKernelCallExpr':
            actions.extend(statements(xs,devices,ir))
        elif k=='NullStmt':
            continue
        elif k=='CompoundStmt':
            # Variables are already scoped by Clang declaration identity.
            actions.extend(statements(xs,devices,ir))
        elif k=='DeclStmt':
            for v in xs:
                if v['kind']=='TypeAliasDecl':
                    continue
                if v['kind']=='DecompositionDecl':
                    init,*bindings=children(v)
                    require(typ(v)=='const std::tuple<int, int>' and len(bindings)==2
                            and all(t['kind']=='BindingDecl' for t in bindings))
                    actions.append(('set',v['id'],expr(init)))
                    for j,t in enumerate(bindings):
                        actions.append(('set',t['id'],('meta_shape','operator[]',('get',v['id']),('int',j))))
                    continue
                require(v['kind']=='VarDecl')
                if v.get('storageClass'):
                    require(v['storageClass']=='static' and v.get('constexpr') and typ(v)=='const unsigned int'
                            and len(children(v))==1,'Expected a local unsigned compile-time constant')
                if not children(v) and typ(v) in ('int *','float *'):
                    actions.append(('set',v['id'],('null',)))
                    continue
                if not children(v) and typ(v) in ('int','long long','float'):
                    actions.append(('unset',v['id']))
                    continue
                arg,=children(v)
                if typ(v)=='std::vector<long long>' and arg['kind']=='CXXConstructExpr' and not children(arg):
                    actions.append(('set',v['id'],('shape',)))
                    continue
                if typ(v)=='torch::Tensor' and arg['kind']=='CXXConstructExpr' and not children(arg):
                    actions.append(('unset',v['id']))
                    continue
                actions.append(('set',v['id'],expr(arg)))
        elif k=='CompoundAssignOperator' and typ(n) in ('int','long long','long') and n['opcode'] in ('*=','+=','-='):
            ref=reference(xs[0])
            require(ref['kind']=='VarDecl')
            actions.append(('set',ref['id'],('binary',n['opcode'][0],typ(n),expr(xs[0]),expr(xs[1]))))
        elif k=='CompoundAssignOperator' and typ(n)=='float' and n['opcode'] in ('/=','*=','+=','-='):
            ref=reference(xs[0])
            require(ref['kind'] in ('ParmVarDecl','VarDecl') and typ(xs[0])=='float')
            actions.append(('set',ref['id'],('fp_binary',n['opcode'][0],expr(xs[0]),expr(xs[1]))))
        elif k=='ForStmt':
            require(len(xs)==5 and all(xs[i] for i in (0,2,3,4)),'Incomplete counted loop')
            init,placeholder,test,inc,body=xs
            require(init['kind']=='DeclStmt' and not placeholder and body['kind']=='CompoundStmt')
            require(len(children(init))==1 and len(children(children(init)[0]))==1,'Expected one initialized loop counter')
            counter,=children(init)
            require(counter['kind']=='VarDecl' and typ(counter)=='int' and not counter.get('storageClass')
                    and test['kind']=='BinaryOperator'
                    and test['opcode']=='<' and inc['kind']=='UnaryOperator' and inc['opcode']=='++')
            first,bound=children(test)
            index=counter['id']
            require(expr(first)==('get',index) and expr(children(inc)[0])==('get',index)
                    and typ(bound)=='int','Expected a counted loop')
            def inspect_loop(node):
                if node.get('kind')=='BinaryOperator' and node.get('opcode')=='=':
                    require(expr(children(node)[0])!=('get',index),'Modified loop counter')
                for child in children(node):
                    inspect_loop(child)
            inspect_loop(body)
            actions.append(('for',index,expr(children(counter)[0]),expr(bound),statements(children(body),devices,ir)))
        elif k=='DoStmt':
            body,cond=xs
            require(body['kind']=='CompoundStmt' and cond.get('castKind')=='IntegralToBoolean'
                    and children(cond)[0].get('value')=='0','Expected single-pass do block')
            actions.extend(statements(children(body),devices,ir))
        elif k=='UnaryOperator' and n['opcode'] in ('++','--') and typ(n) in ('int','long long'):
            ref=reference(xs[0])
            require(ref['kind']=='VarDecl')
            actions.append(('set',ref['id'],('binary',n['opcode'][0],typ(n),expr(xs[0]),('int',1))))
        elif k=='BinaryOperator' and n['opcode']=='=' and xs[0]['kind']=='CXXOperatorCallExpr':
            lhs=expr(xs[0])
            require(lhs[:2]==('meta_shape','operator[]') and lhs[2][0]=='get')
            actions.append(('eval',('edit_shape',lhs[2][1],'set',lhs[3],expr(xs[1]))))
        elif k=='BinaryOperator' and n['opcode']=='=' and xs[0]['kind']=='UnaryOperator' and xs[0]['opcode']=='*':
            actions.append(('eval',('managed_store',expr(children(xs[0])[0]),expr(xs[1]))))
        elif k=='BinaryOperator' and n['opcode']=='=' and typ(n) in ('int','long long','float'):
            lhs,rhs=xs
            require(lhs['kind']=='DeclRefExpr' and reference(lhs)['kind'] in ('VarDecl','ParmVarDecl'))
            actions.append(('set',reference(lhs)['id'],expr(rhs)))
        elif k=='CXXThrowExpr':
            actions.append(('unavailable','Host precondition failed'))
        elif k in ('CallExpr','ExprWithCleanups','CXXOperatorCallExpr','CXXMemberCallExpr'):
            if k=='CallExpr' and reference(xs[0])['name']=='cudaDeviceGetAttribute':
                _,addr,attr,index=xs
                require(addr['kind']=='UnaryOperator' and addr['opcode']=='&'
                        and reference(addr)['kind']=='VarDecl'
                        and reference(attr)['name']=='cudaDevAttrMaxSharedMemoryPerBlock'
                        and expr(index)==('int',0),'Unsupported device attribute query')
                actions.append(('set',reference(addr)['id'],('int',MAX_DYNAMIC_BYTES)))
                continue
            op=expr(n)
            target=xs[0] if k=='ExprWithCleanups' and len(xs)==1 else n
            if op[0]=='allocation':
                actions.append(('set',op[1],op[2]))
            elif target['kind']=='CXXOperatorCallExpr' and op[0] in ('contiguous','view') and op[1][0]=='get':
                actions.append(('set',op[1][1],op))
            else:
                actions.append(('eval',op))
        elif k=='CUDAKernelCallExpr':
            fn,config,*args=xs
            kernel=devices[reference(fn)['id']]
            cfg,grid,block,shared,stream=children(config)
            require(reference(cfg)['name']=='cudaConfigureCall','Unsupported launch config')
            if stream['kind']!='CXXDefaultArgExpr':
                actions.append(('stream',expr(stream)))
            config_size=('int',0) if shared['kind']=='CXXDefaultArgExpr' else expr(shared)
            from .specialize import nullable
            arg_ops=tuple(map(expr,args))
            if nullable(ir,kernel) or any(op[0]=='choose' and ('null',) in op for op in arg_ops):
                program=('specialize',ir,kernel)
            else:
                program=from_llvm(ir,kernel)
            actions.append(('launch',program,expr(grid),expr(block),config_size,*arg_ops))
        elif k=='SwitchStmt':
            cond,body=xs
            require(typ(cond) in ('int','unsigned int') and body['kind']=='CompoundStmt')
            cases=list(children(body))
            arms=[]
            while cases:
                label=cases.pop(0)
                default=label['kind']=='DefaultStmt'
                require(label['kind']=='CaseStmt' or (default and not cases))
                if default:
                    branch,=children(label)
                    key=None
                else:
                    lit,branch=children(label)
                    require(lit['kind']=='ConstantExpr' and lit.get('value','').isdigit())
                    key=int(lit['value'])
                require(branch['kind'] in ('CUDAKernelCallExpr','CallExpr','IfStmt'),'Unsupported switch body')
                arms.append((key,statements([branch],devices,ir)))
                if cases:
                    require(cases.pop(0)['kind']=='BreakStmt','Switch fallthrough is unsupported')
            actions.append(('switch',expr(cond),tuple(arms)))
        elif k=='IfStmt':
            cond,yes,*no=xs
            def branch(x):
                return statements(children(x) if x['kind']=='CompoundStmt' else [x],devices,ir)
            condition=expr(cond)
            try:
                body=branch(yes)
            except Unsupported as exc:
                # A kernel unavailable for half must not disable its float
                # specialization or silently change the requested precision.
                if condition[0]!='mp_fp16':
                    raise
                body=(('unavailable',str(exc)),)
            actions.append(('if',condition,body,branch(no[0]) if no else ()))
        elif k=='ReturnStmt':
            if not xs:
                require(void_body and n is nodes[-1],'Expected terminal void return')
            else:
                actions.append(('return',expr(xs[0])))
        else:
            raise Unsupported('Unsupported Clang statement '+k)
    return tuple(actions)


def make_host(fn, devices, ir, nodes):
    # Link the reachable host call graph by Clang declaration identity.
    definitions={n['id']:n for n in nodes if any(c['kind']=='CompoundStmt' for c in children(n))}
    def linkage(n):
        # Resolve inline and internal-linkage declarations inside their own
        # translation unit. Qualified AST IDs use the unit number as prefix.
        local=n.get('inline') or n.get('storageClass')=='static'
        return (n['id'].partition(':')[0] if local and ':' in n['id'] else None,
                n.get('mangledName'),re.sub(r'([(,] *)const (int|float|bool)(?=[,)])',r'\1\2',typ(n)))
    by_symbol={linkage(n):n for n in definitions.values() if 'mangledName' in n}
    definitions.update({n['id']:by_symbol[linkage(n)] for n in nodes
                        if n['id'] not in definitions and linkage(n) in by_symbol})
    plans={}
    def link(key):
        require(key in definitions and len(plans)<64,'Unknown host function or excessive call graph')
        if key in plans:
            require(plans[key] is not None,'Recursive host wrapper')
            return
        plans[key]=None
        f=definitions[key]
        *params,body=[item for item in children(f) if item['kind'] not in
                      ('CUDAHostAttr','CUDADeviceAttr','AlwaysInlineAttr','FullComment')]
        while params and params[0]['kind']=='TemplateArgument':
            params.pop(0)
        require(body['kind']=='CompoundStmt' and all(p['kind']=='ParmVarDecl' and not children(p)
                and typ(p) in ('mp_blas_handle *','const CBLAS_TRANSPOSE','CBLAS_TRANSPOSE','std::tuple<int, int>','at::optional<torch::Tensor>','torch::Tensor','const torch::Tensor','torch::Tensor &','const torch::Tensor &',
                               'bool','const bool','int','const int','long long','unsigned int','const unsigned int','float','const float','double','float *','const float *','int *','const int *','long *','const long *','long long *','const long long *','_Float16 *','const _Float16 *','half *','const half *','void *') for p in params))
        indices={n['id']:int(children(n)[0]['value']) for n in nodes if n.get('name')=='get'
                 and children(n) and children(n)[0].get('kind')=='TemplateArgument' and 'value' in children(n)[0]}
        def mark_get(node):
            if node.get('kind')=='CallExpr' and children(node):
                callee=children(node)[0]
                while callee.get('kind')=='ImplicitCastExpr':
                    callee,=children(callee)
                key=callee.get('referencedDecl',{}).get('id')
                if key in indices:
                    node['mp_index']=indices[key]
            for child in children(node):
                mark_get(child)
        if indices:
            mark_get(body)
        program=statements(children(body),devices,ir,void_body=typ(f).startswith('void ('))
        def visit(op):
            if type(op) is tuple:
                if op and op[0]=='invoke':
                    link(op[1])
                for item in op:
                    visit(item)
        visit(program)
        plans[key]=params,program
    link(fn['id'])
    params,program=plans[fn['id']]
    vector=typ(fn).startswith(('std::vector<torch::Tensor> (','std::vector<at::Tensor> ('))
    void=typ(fn).startswith('void (')
    status=typ(fn).startswith('int (')
    require(void or status or vector or typ(fn).startswith(('torch::Tensor (','at::Tensor (')))
    returned=program[-1][1] if program and program[-1][0]=='return' else None

    def call(*values):
        import torch
        require(len(values)==len(params) and not torch.is_grad_enabled(),'Inference arguments required')
        env={}
        ready=set()
        owned=set()
        # Count allocations separately from views into an existing buffer.
        metadata=set()
        aliases=set()
        # A whole contiguous reshape has the same byte extent and can
        # inherit a coverage proof. Never do this for an offset or slice.
        full_views={}
        def room():
            return len(owned)-len(aliases)<32
        mutable=set()
        staged={}
        launches=0
        original=None
        external=None
        for p,v in zip(params,values):
            if typ(p)=='std::tuple<int, int>':
                require(type(v) is tuple and len(v)==2 and all(type(k) is int and -2**31<=k<2**31 for k in v))
                env[p['id']]=v
                continue
            if typ(p)=='at::optional<torch::Tensor>' and v is None:
                env[p['id']]=None
                continue
            if typ(p) in ('at::optional<torch::Tensor>','torch::Tensor','const torch::Tensor','torch::Tensor &','const torch::Tensor &'):
                parameter=type(v) is torch.nn.Parameter
                if parameter and torch.is_inference_mode_enabled():
                    v=v.detach()
                require(type(v) is torch.Tensor and v.is_mps and v.layout==torch.strided
                        and not v.is_neg() and not v.is_conj()
                        and v.dtype in (torch.float32,torch.float16,torch.int32,torch.int64,torch.bool,torch.uint8,torch.int8) and not v.requires_grad
                        and 0<v.numel()<=2**26,'Expected strided MPS input')
                if (void or status) and not parameter and typ(p) in ('torch::Tensor &','torch::Tensor','at::optional<torch::Tensor>'):
                    mutable.add(v)
                if returned==('get',p['id']) and typ(p)=='torch::Tensor':
                    pitched=(v.ndim==2 and v.stride(1)==1 and v.stride(0)>=v.size(1)
                             and v.stride(0)*v.size(0)<=2**26)
                    require(not parameter and (v.is_contiguous() or pitched),'Expected dense or pitched writable output')
                    require(not any(isinstance(t,torch.Tensor) and t.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()
                                    for i,t in enumerate(values) if params[i] is not p),'Aliased output tensor')
                    original=v
                    external=v=(v.clone() if v.is_contiguous() else
                                torch.empty_strided(v.shape,v.stride(),device=v.device,dtype=v.dtype).copy_(v))
                    owned.add(v)
                ready.add(v)
            else:
                require("*" not in typ(p),"No raw Python pointers")
                if (type(v) is torch.Tensor and v.ndim==0 and v.dtype in (torch.int32,torch.int64)
                        and typ(p) in ('int','unsigned int','long long')):
                    v=v.item()
                require(type(v) is (bool if typ(p) in ('bool','const bool') else float if typ(p) in ('float','const float','double') else int),'Wrong host scalar')
                if type(v) is int:
                    require(0<=v<2**32 if typ(p) in ('unsigned int','const unsigned int') else -2**31<=v<2**31)
            env[p['id']]=v

        current_stream=object()
        scratch=set()
        temporary={}
        allocated=0
        iterations=0
        def value(op):
            nonlocal allocated
            tag,*xs=op
            if tag=='null':
                return None
            if tag=='edit_shape':
                dims=env.get(xs[0])
                require(type(dims) is tuple and len(dims)<=32)
                items=list(dims)
                arg=value(xs[2])
                require(type(arg) is int)
                if xs[1]=='push_back':
                    require(len(items)<32)
                    items.append(arg)
                else:
                    require(0<=arg<len(items),'Invalid shape edit')
                    if xs[1]=='erase':
                        del items[arg]
                    else:
                        items[arg]=value(xs[3])
                env[xs[0]]=tuple(items)
                return
            if tag=='download_float':
                buf=value(xs[1])
                require(value(xs[2])==4 and buf in ready and buf.numel()>=1 and buf.dtype==torch.float32)
                env[xs[0]]=buf.reshape(-1)[0].item()
                return 0
            if tag=='managed_store':
                buf,number=map(value,xs)
                require(buf in scratch and buf.dtype==torch.float32 and buf.numel()==1 and type(number) in (int,float))
                ready.add(buf.fill_(number))
                return
            if tag=='managed':
                require(value(xs[1])==4 and env.get(xs[0]) is None and room(),'Only scalar managed FP32 is supported')
                buf=torch.empty(1,dtype=torch.float32,device='mps')
                env[xs[0]]=buf
                scratch.add(buf)
                owned.add(buf)
                return 0
            if tag=='allocate':
                size=value(xs[1])
                require(xs[0] in env and env[xs[0]] is None and type(size) is int and size>0 and size%4==0
                        and allocated+size<=2**28 and room(),'Invalid temporary allocation')
                buf=torch.zeros(size//4,dtype=torch.int32,device='mps')
                allocated+=size
                env[xs[0]]=buf
                temporary[buf]=torch.zeros_like(buf)
                scratch.add(buf)
                owned.add(buf)
                return 0
            if tag in ('cudaFree','cudaMemset'):
                buf=value(xs[0])
                require(buf in scratch,'Invalid temporary buffer')
                temporary.pop(buf,None)
                if tag=='cudaFree':
                    scratch.remove(buf)
                    ready.discard(buf)
                    owned.remove(buf)
                else:
                    byte,size=map(value,xs[1:])
                    require(size==buf.numel()*4 and byte in (0,-1),'Unsupported temporary initialization')
                    ready.add(buf.fill_(byte))
                return 0
            if tag=='cudaDeviceSynchronize':
                torch.mps.synchronize()
                return 0
            if tag=='max_long':
                buf=value(xs[0])
                require(buf in ready and buf.dtype==torch.int64 and buf not in staged)
                return buf.max().item()
            if tag=='stream_handle':
                require(value(xs[0]) is current_stream,'Expected current stream')
                return current_stream
            if tag=='current_stream':
                return current_stream
            if tag=='not':
                return not value(xs[0])
            if tag=='launch_status':
                # A failed launch raises before the next statement and before
                # committing outputs. A completed synchronous launch succeeded.
                require(launches>0,'Missing preceding kernel launch')
                return 0
            if tag=='print_ints':
                args=tuple(map(value,xs[1:]))
                require(all(type(v) is int for v in args))
                text=xs[0]%args
                print(text,end='')
                return len(text)
            if tag=='diagnostic':
                raise Unsupported('Host diagnostic reached')
            if tag=='get':
                require(xs[0] in env,'Unbound host declaration')
                return env[xs[0]]
            if tag=='promote_bool':
                return int(value(xs[0]))
            if tag=='checked':
                val=value(xs[0])
                require(type(val) is int and -2**31<=val<2**31,'Host narrowing overflow')
                return val
            if tag=='meta_shape':
                data,other=map(value,xs[1:])
                require(type(data) is tuple)
                if xs[0]=='operator[]':
                    require(type(other) is int and 0<=other<len(data),'Invalid shape index')
                    return data[other]
                require(type(other) is tuple)
                return (data==other)==(xs[0]=='operator==')
            if tag=='shape':
                dims=tuple(map(value,xs))
                require(all(type(d) is int and (0<d<=2**26 or d==-1) for d in dims) and
                        dims.count(-1)<=1 and abs(math.prod(dims))<=2**26,'Invalid dimensions')
                return dims
            if tag=='dtype_constant':
                return {'Double':torch.float64,'Half':torch.float16,'Int':torch.int32,'Float':torch.float32,'kBool':torch.bool,'kByte':torch.uint8,'kUInt8':torch.uint8,
                        'kChar':torch.int8,'kInt8':torch.int8,'kInt':torch.int32,'kInt32':torch.int32,'kInt64':torch.int64,'kLong':torch.int64,
                        'kFloat':torch.float32,'kFloat32':torch.float32,
                        'kHalf':torch.float16,'kFloat16':torch.float16}[xs[0]]
            if tag=='legacy_options':
                return dict(device=torch.device('mps'),dtype=value(xs[0]))
            if tag=='mps_device':
                return torch.device('mps')
            if tag=='inference_options':
                require(not value(xs[1]) or torch.is_inference_mode_enabled(),'Gradient allocation requires inference mode')
                return value(xs[0])
            if tag=='settings':
                return {}
            if tag=='configure':
                base=value(xs[1])
                if type(base) is torch.Tensor:
                    base=dict(device=base.device,dtype=base.dtype)
                require(type(base) is dict)
                return {**base,xs[0]:value(xs[2])}
            if tag=='axis':
                return value(xs[1])[xs[0]]
            if tag in ('int','number'):
                return xs[0]
            if tag=='long4':
                items=tuple(map(value,xs))
                require(all(type(v) is int and -2**31<=v<2**31 for v in items) and len(metadata)<32)
                vec=torch.tensor(items,dtype=torch.int64,device='mps')
                metadata.add(vec)
                ready.add(vec)
                return vec
            if tag=='dim3':
                return tuple(map(value,xs))
            if tag in ('min','max'):
                return (min if tag=='min' else max)(map(value,xs))
            if tag=='double':
                return float(value(xs[0]))
            if tag=='floor':
                x=value(xs[0])
                require(type(x) is float and math.isfinite(x))
                return float(math.floor(x))
            if tag=='scalar_math':
                import ctypes
                values=[ctypes.c_float(value(k)).value for k in xs[1:]]
                try:
                    result=ctypes.c_float(getattr(math,xs[0])(*values)).value
                except (ValueError,OverflowError) as exc:
                    raise Unsupported('Invalid scalar math') from exc
                require(math.isfinite(result))
                return result
            if tag=='int_power':
                base,power=map(value,xs)
                require(0<=power<=31 and abs(base)<=2**31,'Invalid dimension power')
                result=base**power
                require(abs(result)<2**31,'Dimension power overflow')
                return float(result)
            if tag=='cbrt':
                val=value(xs[0])
                require(val>0 and math.isfinite(val))
                return math.cbrt(val)
            if tag in ('log','log2'):
                val=value(xs[0])
                require(val>0 and math.isfinite(val),'Invalid log operand')
                return math.log2(val) if tag=='log2' else math.log(val)
            if tag=='ceil':
                arg=value(xs[0])
                require(math.isfinite(arg))
                return float(math.ceil(arg))
            if tag in ('f32','fp_binary'):
                import ctypes
                if tag=='fp_binary':
                    op,a,b=xs
                    a,b=(ctypes.c_float(value(k)).value for k in (a,b))
                    require(op!='/' or b!=0,'Zero FP32 divisor')
                    result={'*':operator.mul,'+':operator.add,'-':operator.sub,'/':operator.truediv}[op](a,b)
                else:
                    result=value(xs[0])
                result=ctypes.c_float(result).value
                require(math.isfinite(result),'Host FP32 overflow')
                return result
            if tag=='product':
                a,b=map(value,xs)
                require(math.isfinite(a*b))
                return a*b
            if tag=='ratio':
                a,b=map(value,xs)
                require(b!=0 and math.isfinite(a/b),'Invalid floating division')
                return a/b
            if tag=='truncate':
                val=value(xs[0])
                require(-2**31<=val<2**31,'Host conversion overflow')
                return int(val)
            if tag=='shift':
                a,b=map(value,xs)
                require(0<=b<31 and 0<=a and (a<<b)<2**31,'Invalid host shift')
                return a<<b
            if tag=='fp_compare':
                op,a,b=xs
                l,r=value(a),value(b)
                require(all(type(t) in (int,float) and math.isfinite(t) for t in (l,r)))
                return _OPS[op](float(l),float(r))
            if tag=='binary':
                operator_id,kind,a,b=xs
                l,r=value(a),value(b)
                if operator_id in ('/','%'):
                    require(l>=0 and r>0,'Invalid host division')
                result=_OPS[operator_id](l,r)
                if kind=='unsigned int':
                    return result & 0xffffffff
                require(-2**31<=result<2**31,'Host arithmetic overflow')
                return result
            if tag=='uint':
                val=value(xs[0])
                require(type(val) is int and val>=0,'Invalid unsigned size')
                return val
            if tag=='optional_has_value':
                return value(xs[0]) is not None
            if tag=='optional_value':
                tensor=value(xs[0])
                require(tensor is not None,'Missing optional tensor')
                return tensor
            if tag=='choose':
                return value(xs[1] if value(xs[0]) else xs[2])
            if tag=='&&':
                return bool(value(xs[0]) and value(xs[1]))
            if tag=='||':
                return bool(value(xs[0]) or value(xs[1]))
            if tag=='vector':
                items=list(map(value,xs))
                require(all(type(v) is torch.Tensor and v in ready for v in items),'Uninitialized vector result')
                return items
            if tag in ('mp_fp32','mp_fp16'):
                return value(xs[0])==(torch.float32 if tag=='mp_fp32' else torch.float16)
            if tag=='mp_check':
                require(value(xs[0]),'Tensor precondition failed')
                return
            if tag=='blas_handle':
                return blas.HANDLE
            if tag=='sgemm':
                return blas.sgemm(ready,owned,*map(value,xs))
            if tag=='invoke':
                formal,body=plans[xs[0]]
                args=list(map(value,xs[1:]))
                require(len(args)==len(formal))
                env.update({p['id']:arg for p,arg in zip(formal,args)})
                return execute(body)
            if tag=='accessor':
                t=value(xs[1])
                require(t.ndim==xs[0] and all(0<=s<2**31 for s in t.stride()),'Wrong accessor layout')
                return t
            if tag=='tensor_binary':
                a,b=map(value,xs[1:])
                tensors=[v for v in (a,b) if type(v) is torch.Tensor]
                require(tensors and room() and all(v in ready and v.dtype==torch.float32 for v in tensors))
                require(all(type(v) in (int,float,torch.Tensor) for v in (a,b)))
                if len(tensors)==2:
                    require(a.shape==b.shape or a.numel()==1 or b.numel()==1,'Unbounded broadcast')
                result=a/b if xs[0]=='/' else a-b
                ready.add(result)
                owned.add(result)
                return result
            if tag=='ptr':
                t=value(xs[1])
                require(t.is_contiguous(),'Raw pointer requires a contiguous tensor')
                require(t.dtype=={'float *':torch.float32,'int *':torch.int32,'long *':torch.int64,'long long *':torch.int64,'bool *':torch.bool,
                        'unsigned char *':torch.uint8,'signed char *':torch.int8,
                        'uint8_t *':torch.uint8,'int8_t *':torch.int8}.get(xs[0],torch.float16))
                return t
            t=value(xs[0])
            if tag=='defined':
                require(t is None or type(t) is torch.Tensor)
                return t is not None
            if tag=='size' and type(t) is tuple and len(xs)==1:
                return len(t)
            if tag=='on_device':
                require(type(t) is torch.Tensor and t.is_mps and value(xs[1]).type=='mps')
                return t
            if tag=='item_float':
                require(t in ready and t.numel()==1 and t.dtype==torch.float32)
                return t.item()
            if tag=='fill_':
                require(t in owned and t not in aliases,'Only fill owned allocations')
                ready.add(t.fill_(value(xs[1])))
                return t
            if tag=='flatten':
                start,end=map(value,xs[1:])
                require(t in ready and t.is_contiguous() and 0<=start<=end<t.ndim)
                alias=t.flatten(start,end)
                ready.add(alias)
                return alias
            if tag in ('tensor_unary','mean','sum','var'):
                if tag=='tensor_unary':
                    require(len(xs)==2 and xs[1] in _TENSOR_UNARY)
                    tag,xs=xs[1],xs[:1]
                require(type(t) is torch.Tensor and t in ready and t.dtype==torch.float32 and room(),
                        'Expected a ready FP32 tensor for host operation')
                if len(xs)==1:
                    result=getattr(t,tag)()
                else:
                    dims,*rest,keep=map(value,xs[1:])
                    require((tag=='var' and len(rest)==1 and type(rest[0]) is bool) or (tag=='mean' and not rest))
                    require(type(dims) is tuple and len(set(dims))==len(dims)
                            and all(0<=d<t.ndim for d in dims) and type(keep) is bool)
                    result=getattr(t,tag)(dim=dims,keepdim=keep,**({'unbiased':rest[0]} if rest else {}))
                ready.add(result)
                owned.add(result)
                return result
            if tag in ('to','zero_as'):
                dtype=value(xs[1])
                if tag=='zero_as' and type(dtype) is dict:
                    require(set(dtype)=={'device','dtype'} and dtype['device'].type=='mps')
                    dtype=dtype['dtype']
                require(t in ready and dtype in (torch.float32,torch.float16) and room())
                dest=t.to(dtype) if tag=='to' else torch.zeros_like(t,dtype=dtype)
                if dest is not t:
                    owned.add(dest)
                    ready.add(dest)
                return dest
            if tag in ('transpose','t','permute','unsqueeze','squeeze','narrow'):
                require(type(t) is torch.Tensor and t in ready,'Views require initialized storage')
                args=tuple(map(value,xs[1:]))
                rank=t.ndim + (tag=='unsqueeze')
                require(all(type(i) is int for i in args) and rank<=32,'Invalid view arguments')
                axes=args[:1] if tag=='narrow' else args
                require(all(-rank<=d<rank for d in axes),'Axis outside tensor rank')
                if tag=='permute':
                    require(len(args)==rank and len({d%rank for d in args})==rank,
                            'Expected a permutation of all axes')
                if tag=='t':
                    require(rank<=2,'Expected a matrix')
                if tag=='narrow':
                    dim,start,length=args
                    size=t.size(dim)
                    require(-size<=start<size and 0<length<=size-(start%size),
                            'Invalid narrow range')
                alias=getattr(t,tag)(*args)
                ready.add(alias)
                if t in owned and alias is not t:
                    owned.add(alias)
                    aliases.add(alias)
                return alias
            if tag in ('select','offset'):
                require(t in ready and t.is_contiguous(),'Expected initialized contiguous slice')
                if tag=='select':
                    axis,index=map(value,xs[1:])
                    require(type(index) is int and type(axis) is int and -t.ndim<=axis<t.ndim
                            and -t.size(axis)<=index<t.size(axis),'Invalid tensor selection')
                    alias=t.select(axis,index)
                else:
                    index=value(xs[1])
                    require(type(index) is int and 0<=index<t.numel(),'Invalid pointer displacement')
                    alias=t.view(-1)[index:]
                ready.add(alias)
                if t in owned:
                    owned.add(alias)
                    aliases.add(alias)
                return alias
            if tag in ('view','reshape'):
                shape=value(xs[1])
                require(type(t) is torch.Tensor and type(shape) is tuple and len(shape)<=32
                        and all(type(d) is int and (0<d<=2**26 or d==-1) for d in shape)
                        and shape.count(-1)<=1,'Invalid view dimensions')
                extent=abs(math.prod(shape))
                require(t.numel()%extent==0 if -1 in shape else t.numel()==extent)
                if not t.is_contiguous():
                    require(tag=='reshape' and t in ready and room(),'Cannot view strided storage')
                    alias=t.reshape(shape)
                    if alias.untyped_storage().data_ptr()!=t.untyped_storage().data_ptr():
                        owned.add(alias)
                        ready.add(alias)
                        return alias
                else:
                    require(t in ready or t in owned and t not in temporary)
                    alias=t.view(shape)
                if t in ready:
                    ready.add(alias)
                else:
                    full_views[alias]=full_views.get(t,t)
                if t in owned:
                    owned.add(alias)
                    aliases.add(alias)
                return alias
            if tag=='contiguous' and not t.is_contiguous():
                require(t in ready and room(),'Expected initialized tensor')
                copy=t.contiguous()
                ready.add(copy)
                owned.add(copy)
                return copy
            if tag in ('options','contiguous'):
                require(type(t) is torch.Tensor and t.is_contiguous())
                return t
            if tag in ('zeros','empty','full'):
                base=value(xs[1])
                require(type(t) is tuple and -1 not in t and room())
                require(len(t)<=32 and all(type(d) is int and 0<d<=2**26 for d in t) and math.prod(t)<=2**26,'Invalid output shape')
                if type(base) is torch.device:
                    base=dict(device=base,dtype=torch.get_default_dtype())
                if type(base) is dict:
                    if set(base)=={'device'}:
                        base=dict(base,dtype=torch.get_default_dtype())
                    require(set(base)=={'device','dtype'} and base['device'].type=='mps'
                            and base['dtype'] in (torch.float32,torch.float16,torch.int32,torch.int64,torch.bool,torch.uint8,torch.int8))
                    buf=torch.empty(t,**base)
                else:
                    require(type(base) is torch.Tensor)
                    buf=base.new_empty(t)
                owned.add(buf)
                if tag=='zeros':
                    ready.add(buf.zero_())
                if tag=='full':
                    ready.add(buf.fill_(value(xs[2])))
                return buf
            if tag=='type' and type(t) is torch.device:
                return int(t.type=='mps')
            if tag in ('device','type'):
                return t.device
            if tag=='operator int':
                return t
            if tag=='is_cuda':
                return (t if type(t) is torch.device else t.device).type=='mps'
            if tag=='is_contiguous':
                return t.is_contiguous()
            if tag=='strides':
                return tuple(t.stride())
            if tag=='sizes':
                return tuple(t.shape)
            if tag in ('scalar_type','dtype'):
                return t.dtype
            if tag=='numel':
                return t.numel()
            if tag=='dim':
                return t.dim()
            if tag in ('size','stride'):
                axis=value(xs[1])
                require(type(axis) is int and -t.dim()<=axis<t.dim(),'Invalid tensor dimension')
                result=t.size(axis) if tag=='size' else t.stride(axis)
                require(0<=result<2**31,'Tensor metadata exceeds integer range')
                return result
            require(tag in ('empty_like','zeros_like') and room())
            out=torch.empty_like(t)
            owned.add(out)
            if tag=='zeros_like':
                ready.add(out.zero_())
            return out

        def execute(ops):
            nonlocal launches,iterations
            for tag,*xs in ops:
                if tag=='scope':
                    require(execute(xs[0]) is None,'Unexpected lambda result')
                elif tag=='unavailable':
                    raise Unsupported(xs[0])
                elif tag=='eval':
                    value(xs[0])
                elif tag=='unset':
                    env.pop(xs[0],None)
                elif tag=='set':
                    env[xs[0]]=value(xs[1])
                elif tag=='for':
                    index,start,bound,body=xs
                    require(index not in env,'Recursive loop')
                    begin=value(start)
                    require(type(begin) is int and 0<=begin<=1024,'Invalid loop start')
                    env[index]=begin
                    while True:
                        stop=value(bound)
                        require(type(stop) is int and 0<=stop<=1024,'Invalid loop limit')
                        if env[index]>=stop:
                            break
                        iterations+=1
                        require(iterations<=1024,'Host loop budget exceeded')
                        result=execute(body)
                        if result is not None:
                            return result
                        env[index]+=1
                    del env[index]
                elif tag=='switch':
                    val=value(xs[0])
                    for key,arm in xs[1]:
                        if key is None or key==val:
                            result=execute(arm)
                            if result is not None:
                                return result
                            break
                elif tag=='if':
                    result=execute(xs[1] if value(xs[0]) else xs[2])
                    if result is not None:
                        return result
                elif tag=='stream':
                    require(value(xs[0]) is current_stream,'Expected current stream')
                elif tag=='launch':
                    kernel,grid,block,shared,*args=xs
                    vs=list(map(value,args))
                    if type(kernel) is tuple and kernel[0]=='specialize':
                        from .specialize import specialize
                        kernel=specialize(kernel[1],kernel[2],vs)
                    for (role,_),v in zip(kernel.parameters,vs,strict=True):
                        if role in ('write','atomic','inout') and v in mutable and v not in staged:
                            require(sum(isinstance(t,torch.Tensor) and t.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()
                                        for t in values)==1,'Aliased output tensor')
                            staged[v]=v.clone()
                            ready.add(staged[v])
                            owned.add(staged[v])
                    vs=[staged.get(v,v) for v in vs]
                    writes=[]
                    fresh=set()
                    for (role,_),v in zip(kernel.parameters,vs,strict=True):
                        if role in ('write','atomic','inout'):
                            require(v in owned,'Cannot overwrite extension input')
                            if v not in temporary:
                                writes.append(v)
                                if v not in ready:
                                    require(role!='atomic','Uninitialized atomic output')
                                    fresh.add(v)
                        if v in temporary:
                            require(role!='atomic','Uninitialized atomic buffer')
                        elif role=='read':
                            require(v in ready,'Uninitialized host buffer')
                    # Track initialization per allocation. A zeroed reduction
                    # counter can share a launch with an empty output.
                    from .launch import run
                    run(kernel,value(grid),value(block),vs,full=False,
                        shared_mem=value(shared),temporary=temporary,fresh_outputs=fresh)
                    launches+=1
                    ready.update(writes)
                    if full_views:
                        ready.update(full_views.get(v,v) for v in writes)
                        ready.update(view for view,base in full_views.items() if base in ready)
                else:
                    out=value(xs[0])
                    require(type(out) in (float,int,bool,list) or (type(out) is tuple and len(out)==3 and all(type(d) is int for d in out)) or out in ready,'Uninitialized result')
                    return out
        result=execute(program)
        require(not scratch,"Unreleased temporary allocation")
        if void or status:
            require((type(result) is int if status else result is None) and staged,'Expected caller-provided output')
            for dest,src in staged.items():
                dest.copy_(src)
            return result
        if vector:
            require(type(result) is list,'Missing vector return')
            return result
        require(type(result) is torch.Tensor,'Missing tensor return')
        if original is not None and result is external:
            original.copy_(result)
            return original
        return result
    return call


def build_flags(options):
    options=dict(options)
    includes=options.pop('extra_include_paths',())
    require(type(includes) in (list,tuple) and not includes,'External include paths require project resolution')
    require(not options.keys()-{'verbose','extra_cuda_cflags','extra_cflags','with_cuda','extra_ldflags'}
            and options.get('with_cuda',True) is True,'Unsupported build options')
    link=options.get('extra_ldflags',())
    require(type(link) in (tuple,list) and all(f in ('','-lcudart','-lcublas') for f in link),'No native linking options')
    from .raw import defines
    flags_by_unit={}
    for key in ('extra_cuda_cflags','extra_cflags'):
        flags=options.get(key,())
        require(type(flags) in (list,tuple) and all(type(f) is str for f in flags),'Invalid build flags')
        if '-std=c++14' in flags:
            require(sum('std=' in f for f in flags)==1)
            flags=[f for f in flags if f!='-std=c++14']
        if key=='extra_cuda_cflags':
            # The declaration ABI starts with these legacy exclusions unset.
            for macro in ('__CUDA_NO_HALF_OPERATORS__','__CUDA_NO_HALF_CONVERSIONS__','__CUDA_NO_HALF2_OPERATORS__'):
                if '-U'+macro in flags:
                    require(flags.count('-U'+macro)==1 and '-D'+macro not in flags)
                    flags=[f for f in flags if f!='-U'+macro]
            parts=iter(flags)
            flags=[('-gencode='+next(parts,'')) if f=='-gencode' else f for f in parts]
            if flags and tuple(flags[-2:])==('-Xfatbin','-compress-all'):
                flags=flags[:-2]  # Packaging only, no fat binary on Metal.
            # Resource reporting / PTX scheduling hints have no Metal equivalent.
            # Keep the stricter math mode for fast-math requests.
            flags=[f for f in flags if not re.fullmatch(
                r'-gencode=arch=compute_([0-9]{2,3}),code=(?:sm|compute)_\1|-res-usage|--?use_fast_math|-Xptxas -O[123]|--maxrregcount[ =][1-9]\d{0,2}',f)]
        elif '-std=c++11' in flags:
            # Clang parses our restricted host subset in C++17 mode. Never
            # forward user switches or allow conflicting dialect requests.
            require(sum('std=' in f for f in flags)==1)
            flags=[f for f in flags if f!='-std=c++11']
        flags_by_unit[key]=defines(tuple(f for f in flags if f and f not in ('-O1','-O2','-O3','-g')))
    return flags_by_unit


def resolve(cpp, cu, requested, options):
    flags_by_unit=build_flags(options)
    try:
        declarations=list(functions(json.loads(clang(flags_by_unit['extra_cflags']+unit(cpp),ast=True))))
        inline=not cpp or (isinstance(cpp,str) and not cpp.strip())
        # A PyBind function may live in the C++ unit and forward pointers
        # into a separate CUDA launch wrapper. Resolve both in one Clang AST.
        targets={} if inline else bindings(declarations,requested)
        joint=any(n.get('name') in targets.values()
                  and any(c['kind']=='CompoundStmt' for c in children(n)) for n in declarations)
        if joint:
            require(not flags_by_unit['extra_cflags'],'Separate host defines are unsupported')
        sources=cu if type(cu) in (tuple,list) else [cu]
        require(1<=len(sources)<=8,'Expected one to eight CUDA units')
        modules=[]
        for src in sources:
            code=flags_by_unit['extra_cuda_cflags']+unit(src)
            if joint:
                require(len(sources)==1)
                code+='\n'+unit(cpp)[len(_ABI):]
            nodes=list(functions(json.loads(clang(code,ast='device'))))
            devices={n['id']:n['mangledName'] for n in nodes
                     if 'mangledName' in n and any(x['kind']=='CUDAGlobalAttr' for x in children(n))}
            modules.append((nodes,devices,clang(code)))
        linked=link_device(tuple(mod[2] for mod in modules))
        if inline or joint:
            require(len(sources)==1)
            declarations=modules[0][0]
        names=bindings(declarations,requested) if inline else targets
        require(names and all(type(n) is str and n.isidentifier() and not n.startswith('__') for n in names))
        exports={}
        failures={}
        for public,target in names.items():
            decl,=[n for n in declarations if n.get('name')==target]
            require(inline or joint or all(p['kind']=='ParmVarDecl' for p in children(decl)))
            (fn,devices,ir,local),=[(n,kernels,text,nodes) for nodes,kernels,text in modules for n in nodes
                              if n.get('name')==target and typ(n)==typ(decl)
                              and any(x['kind']=='CompoundStmt' for x in children(n))]
            try:
                exports[public]=make_host(fn,devices,linked,local)
            except Unsupported as exc:
                failures[public]=str(exc)
        if not exports:
            raise Unsupported(next(iter(failures.values())))
        # An unsupported sibling (often a gradient) must still fail on use.
        def unavailable(reason):
            def reject(*args,**kwargs):
                raise Unsupported(reason)
            return reject
        exports.update({k:unavailable(v) for k,v in failures.items()})
        return SimpleNamespace(**exports)
    except (IndexError,KeyError,TypeError,ValueError) as exc:
        raise Unsupported('Unsupported or ambiguous Clang binding') from exc
