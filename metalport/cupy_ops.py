"""Dense arrays for selected CuPy inference calls. No CUDA driver or fake pointers."""
from contextvars import ContextVar
from functools import lru_cache, wraps
import operator

import numpy as np
import torch

from .cupy_plan import parse
from . import cupy_arrays as arrays
from .cupy_arrays import (
    argmax, argmin, broadcast_to, cumsum, matmul, moveaxis, ravel,
    repeat, squeeze, stack, swapaxes, tile,
    logical_and, logical_or, logical_not, isfinite, isinf, isnan,
)

from ._compiler_state import enabled
from .runtime import Unsupported, _active, record

clip, expand_dims, full, full_like, pad, where = (
    arrays.clip, arrays.expand_dims, arrays.full, arrays.full_like, arrays.pad, arrays.where
)
uint32, uint64 = np.uint32, np.uint64
uint8, int8, bool_ = np.uint8, np.int8, np.bool_
float32, float16, int32, int64 = np.float32, np.float16, np.int32, np.int64
_TYPES = {np.dtype(k):v for k,v in ((uint32,torch.uint32),(uint64,torch.uint64),(uint8,torch.uint8),(int8,torch.int8),(bool_,torch.bool),
                                   (float32,torch.float32),(float16,torch.float16),
                                   (int32,torch.int32),(int64,torch.int64))}
_NUMPY = {v:k for k,v in _TYPES.items()}


def _dtype(dtype):
    if np.dtype(dtype) not in _TYPES:
        raise Unsupported("Expected an explicit supported dtype. No implicit FP64 downcast")
    return _TYPES[np.dtype(dtype)]


def _device():
    state = _active.get()
    if not state or state[0].type not in ('cpu','mps') or torch.is_grad_enabled():
        raise Unsupported("Use a CPU or MPS inference session")
    return state[0]


def _tensor(a):
    if not isinstance(a,ndarray) or a._value.device.type!=_device().type:
        raise Unsupported("Expected an array on the selected device")
    return a._value


def _index(key):
    for i in key if isinstance(key,tuple) else (key,):
        if i is Ellipsis or i is None or type(i) is int:
            continue
        if isinstance(i,slice) and (i.step is None or type(i.step) is int and i.step>0):
            continue
        raise Unsupported("Only basic indexing and positive slice strides are supported")
    return key


def linear_texture(array,*,normalized,address="clamp"):
    """Bind an explicit 1D or 3D resident texture with FP32 interpolation."""
    from .compiler.textures import LinearTexture
    return LinearTexture(_tensor(array),normalized,address)


class ndarray:
    def __init__(self, value):
        if not isinstance(value,torch.Tensor) or value.device.type!=_device().type or value.dtype not in _NUMPY:
            raise Unsupported("Use array factories to create a resident array")
        self._value=value

    @property
    def flags(self):
        return {"C_CONTIGUOUS":_tensor(self).is_contiguous()}

    @property
    def data(self):
        from .placement import resident_owner
        return resident_owner(_tensor(self))

    @property
    def shape(self):
        return tuple(_tensor(self).shape)

    @property
    def ndim(self):
        return _tensor(self).ndim

    @property
    def size(self):
        return _tensor(self).numel()

    @property
    def dtype(self):
        return _NUMPY[_tensor(self).dtype]

    @property
    def strides(self):
        return tuple(s*self.dtype.itemsize for s in _tensor(self).stride())

    @property
    def T(self):
        return ndarray(_tensor(self).permute(tuple(reversed(range(self.ndim)))))

    @property
    def device(self):
        return _tensor(self).device

    def __len__(self):
        return len(_tensor(self))

    def __dlpack_device__(self):
        if not enabled() or _device().type!='mps':
            raise Unsupported('DLPack requires a Metal compiler session')
        return _tensor(self).__dlpack_device__()

    def __dlpack__(self,stream=None,*,max_version=None,dl_device=None,copy=None):
        device=self.__dlpack_device__()
        if (stream is not None or dl_device is not None and dl_device!=device
                or copy is not None and type(copy) is not bool):
            raise Unsupported('Cannot transfer external streams or change devices')
        value=_tensor(self)
        if copy:
            value=value.clone(memory_format=torch.contiguous_format)
        # PyTorch 2.9 MPS storage with a nonzero offset is unsafe to export.
        if (value.storage_offset() or not value.is_contiguous() or value.numel()==0
                or value.is_neg() or value.is_conj() or value.requires_grad):
            raise Unsupported('Export a dense base array or make an explicit copy')
        from .compiler.queues import session
        session().current_queue().synchronize()
        record('cupy/dlpack_export')
        return value.__dlpack__()

    def toDlpack(self):
        return self.__dlpack__()

    def __array__(self,*args,**kwargs):
        raise Unsupported("Use asnumpy for an explicit device-to-host copy")

    def __bool__(self):
        raise Unsupported("Implicit host scalar reads are unavailable")

    def __getitem__(self,key):
        if enabled():
            if type(key) is slice and key==slice(None,None,-1):
                # MPS has no negative strides. A reversed read is a copy.
                return ndarray(_tensor(self).flip(0))
            keys=key if type(key) is tuple else (key,)
            if keys and isinstance(keys[0],(ndarray,np.ndarray)):
                return arrays.gather(self,keys)
        return ndarray(_tensor(self)[_index(key)])

    def __setitem__(self,key,value):
        dst=_tensor(self)
        if isinstance(value,ndarray):
            value=_tensor(value)
            if value.dtype!=dst.dtype:
                raise Unsupported("Assignment requires matching dtypes")
            if dst.untyped_storage().data_ptr()==value.untyped_storage().data_ptr():
                value=value.clone()
        elif type(value) not in (int,float):
            raise Unsupported("Assign a matching array or a scalar")
        dst[_index(key)]=value

    def reshape(self,*shape):
        return ndarray(_tensor(self).reshape(*shape))

    def copy(self):
        return ndarray(_tensor(self).clone(memory_format=torch.contiguous_format))

    def get(self):
        return asnumpy(self)

    def _binary(self,other,op):
        if enabled():
            return arrays.binary(self,other,op)
        a,b=_tensor(self),_tensor(other)
        if a.dtype!=b.dtype:
            raise Unsupported("Mixed dtype promotion is unavailable")
        return ndarray(op(a,b))

    def __lt__(self,other):
        return arrays.compare(self,other,operator.lt)

    def __le__(self,other):
        return arrays.compare(self,other,operator.le)

    def __gt__(self,other):
        return arrays.compare(self,other,operator.gt)

    def __ge__(self,other):
        return arrays.compare(self,other,operator.ge)

    def __eq__(self,other):
        return arrays.compare(self,other,operator.eq)

    def __ne__(self,other):
        return arrays.compare(self,other,operator.ne)

    def __add__(self,other):
        return self._binary(other,operator.add)

    def __sub__(self,other):
        return self._binary(other,operator.sub)

    def __mul__(self,other):
        return self._binary(other,operator.mul)


    __radd__=__add__
    __rmul__=__mul__

    def __neg__(self):
        return ndarray(-_tensor(self))

    def __rsub__(self,other):
        return arrays.binary(other,self,operator.sub)

    def __truediv__(self,other):
        return arrays.binary(self,other,operator.truediv)

    def __rtruediv__(self,other):
        return arrays.binary(other,self,operator.truediv)

    def astype(self,dtype,order='K',casting='unsafe',subok=None,copy=True):
        if order not in ('K','C') or subok not in (None,False) or type(copy) is not bool:
            raise Unsupported('Expected C or preserved layout and a boolean copy flag')
        target=_dtype(dtype)
        if not np.can_cast(self.dtype,dtype,casting=casting):
            raise Unsupported('Unsafe array conversion')
        x=_tensor(self)
        if not copy and x.dtype==target and (order=='K' or x.is_contiguous()):
            return self
        if target in arrays.WORDS and x.dtype in (torch.int32,torch.int64):
            signed=arrays.WORDS[target]
            return ndarray(x.to(dtype=signed,copy=True,memory_format=torch.contiguous_format).view(target))
        if target!=x.dtype and (target in arrays.WORDS or x.dtype in arrays.WORDS):
            raise Unsupported('Wide unsigned arrays require identical types')
        fmt=torch.preserve_format if order=='K' else torch.contiguous_format
        return ndarray(x.to(dtype=target,copy=True,memory_format=fmt))

    def squeeze(self,axis=None):
        return squeeze(self,axis)

    def swapaxes(self,axis1,axis2):
        return swapaxes(self,axis1,axis2)

    def ravel(self,order="C"):
        return ravel(self,order)

    def repeat(self,repeats,axis=None):
        return repeat(self,repeats,axis)

    def argmax(self,axis=None,out=None,*,keepdims=False):
        return argmax(self,axis,out,keepdims=keepdims)

    def argmin(self,axis=None,out=None,*,keepdims=False):
        return argmin(self,axis,out,keepdims=keepdims)

    def cumsum(self,axis=None,dtype=None,out=None):
        return cumsum(self,axis,dtype,out)

    def __matmul__(self,other):
        return matmul(self,other)

    def argsort(self,axis=-1,kind=None):
        return argsort(self,axis,kind)

    def transpose(self,*axes):
        if len(axes)==1 and type(axes[0]) in (list,tuple):
            axes=tuple(axes[0])
        return arrays.transpose(self,axes or None)

    def sum(self,axis=None,dtype=None,out=None,keepdims=False):
        return arrays.reduction('sum',self,axis,dtype,out,keepdims)

    def mean(self,axis=None,dtype=None,out=None,keepdims=False):
        return arrays.reduction('mean',self,axis,dtype,out,keepdims)

    def max(self,axis=None,out=None,keepdims=False):
        return arrays.reduction('max',self,axis,None,out,keepdims)

    def min(self,axis=None,out=None,keepdims=False):
        return arrays.reduction('min',self,axis,None,out,keepdims)

    def clip(self,a_min,a_max,out=None):
        return clip(self,a_min,a_max,out)


def argsort(a,axis=-1,kind=None):
    x=_tensor(a)
    if kind not in (None,'stable') or x.dtype not in (torch.float32,torch.float16,torch.int32,torch.int64):
        raise Unsupported('Expected stable sorting of floats or signed integers')
    if axis is None:
        x=x.reshape(-1)
        axis=0
    if type(axis) is not int:
        raise Unsupported('Expected one sort axis')
    return ndarray(torch.argsort(x,dim=axis,stable=True))


def transpose(a,axes=None):
    return arrays.transpose(a,axes)


def sum(a,axis=None,dtype=None,out=None,keepdims=False):
    return arrays.reduction('sum',a,axis,dtype,out,keepdims)


def mean(a,axis=None,dtype=None,out=None,keepdims=False):
    return arrays.reduction('mean',a,axis,dtype,out,keepdims)


def max(a,axis=None,out=None,keepdims=False):
    return arrays.reduction('max',a,axis,None,out,keepdims)


def min(a,axis=None,out=None,keepdims=False):
    return arrays.reduction('min',a,axis,None,out,keepdims)


def exp(x):
    return ndarray(torch.exp(arrays.numeric(x)))


def ceil(x):
    return ndarray(torch.ceil(arrays.numeric(x)))


def sqrt(x):
    return ndarray(torch.sqrt(arrays.numeric(x)))


def abs(x):
    value=_tensor(x)
    return x.copy() if value.dtype in arrays.WORDS else ndarray(torch.abs(value))


class _StreamFactory:
    @property
    def null(self):
        from .compiler.queues import session,external
        return external(session().default_queue())

    def __call__(self,*args,**kwargs):
        from .compiler.queues import Stream
        return Stream(*args,**kwargs)


class _LocalDevice:
    id=0

    def __init__(self,index=None):
        from .compiler.queues import session
        self.owner=session()
        if index is not None and (type(index) is not int or index!=0):
            raise Unsupported('Expected the current MPS device')

    def use(self):
        from .compiler.queues import session
        if session() is not self.owner:
            raise Unsupported('Device belongs to another session')
        self.owner.current_queue().check()
        return self

    def __enter__(self):
        return self.use()

    def __exit__(self,*args):
        pass


class _PointerAttributes:
    """A borrowed Metal owner. Native address and CUDA memory type are unknown."""
    def __init__(self,owner):
        self._owner=owner

    @property
    def devicePointer(self):
        return self._owner.ptr

    @property
    def device(self):
        self._owner.ptr  # recheck the session on every access
        return 0

    @property
    def hostPointer(self):
        raise Unsupported("Metal storage does not expose a CUDA host pointer")

    @property
    def type(self):
        raise Unsupported("Metal storage has no CUDA memory type")


class _Runtime:
    @staticmethod
    def pointerGetAttributes(ptr):
        from .placement import resident_owner
        if type(ptr) is not resident_owner or not ptr.ptr.tensor.numel():
            raise Unsupported("Expected a live nonempty MetalPort allocation")
        record("cupy/pointer_attributes")
        return _PointerAttributes(ptr)


class _Cuda:
    runtime = _Runtime()

    @staticmethod
    def compile_with_cache(source,options=()):
        if not enabled():
            raise Unsupported('Source compilation requires compiler mode')
        return RawModule(code=source,options=options)

    @staticmethod
    def get_cuda_path():
        return None

    Device=_LocalDevice

    @staticmethod
    def ExternalStream(ptr,device_id=-1):
        from .compiler.queues import external
        return external(ptr,device_id)

    Stream=_StreamFactory()

    @staticmethod
    def Event(*args,**kwargs):
        from .compiler.queues import Event
        return Event(*args,**kwargs)

    @staticmethod
    def get_current_stream():
        from .placement import _active as current
        active=current.get()
        if _device().type!='mps' or active is None:
            raise Unsupported("Expected the active MPS queue")
        if enabled():
            from .compiler.queues import current as stream
            return stream()
        return active.current_queue()


cuda=_Cuda()


def asarray(a,dtype=None,order=None,*,copy=None):
    if order not in (None,'C') or copy is not None and type(copy) is not bool:
        raise Unsupported("Expected C order and a boolean copy flag")
    if isinstance(a,torch.Tensor):
        if (a.layout!=torch.strided or a.requires_grad or a.is_neg() or a.is_conj()
                or a.device.type!=_device().type or not a.is_mps):
            raise Unsupported("Expected resident MPS inference storage")
        a=ndarray(a)
        record('cupy/resident_tensor')
    if isinstance(a,ndarray):
        value=_tensor(a)
        target=_dtype(dtype) if dtype is not None else value.dtype
        if target==value.dtype and (order is None or value.is_contiguous()):
            return a.copy() if copy else a
        if copy is False:
            raise ValueError("A conversion requires a copy")
        if target!=value.dtype and (target in arrays.WORDS or value.dtype in arrays.WORDS):
            raise Unsupported('Wide unsigned arrays require identical types')
        return ndarray(value.to(target).contiguous())
    if copy is False:
        raise ValueError("A host input requires a device copy")
    if enabled() and (type(a) in (int,float) or isinstance(a,np.generic)):
        a=np.asarray(a,dtype=dtype)
    if not isinstance(a,(np.ndarray,list,tuple)):
        raise Unsupported("Expected host array data")
    if dtype is not None:
        _dtype(dtype)
    host=np.asarray(a,dtype=dtype)
    target=_dtype(host.dtype)
    result=torch.from_numpy(host.copy(order='C')).to(device=_device(),dtype=target)
    record("cupy/from_host")
    return ndarray(result)


def from_dlpack(array, *, device=None, copy=None):
    """Keep the producer storage and its offset alive on the same MPS device."""
    if (not enabled() or _device().type!='mps' or (copy is not None and type(copy) is not bool)
            or device is not None and (type(device) is not int or device!=0)):
        raise Unsupported('Expected a resident tensor or local array on Metal device 0')
    if type(array) not in (torch.Tensor,ndarray):
        # Accept the protocol only. The producer must honor the DLPack
        # synchronization contract on export and provide dense base storage.
        dev=getattr(array,'__dlpack_device__',None)
        if not callable(dev) or not callable(getattr(array,'__dlpack__',None)) or dev()!=(torch.utils.dlpack.DLDeviceType.kDLMetal,0):
            raise Unsupported('Expected a Metal DLPack producer on device zero')
        try:
            array=torch.from_dlpack(array.__dlpack__())
        except (ValueError,TypeError,RuntimeError) as exc:
            raise Unsupported('Invalid Metal DLPack buffer') from exc
        if (not array.is_mps or array.storage_offset() or not array.numel()
                or not array.is_contiguous() or array.requires_grad):
            raise Unsupported('Expected dense MPS base storage')
        record('cupy/protocol_import')
    result=asarray(array,copy=copy)
    record('cupy/dlpack_import')
    return result


def array(a,dtype=None,copy=True,order='C'):
    return asarray(a,dtype,order,copy=copy)


def asnumpy(a):
    host=_tensor(a).cpu().numpy().copy(order='C')
    record("cupy/to_host")
    return host


def _create(fn,shape,dtype):
    return ndarray(fn(shape,dtype=_dtype(dtype),device=_device()))


def zeros(shape,dtype=float):
    return _create(torch.zeros,shape,dtype)


def ones(shape,dtype=float):
    return full(shape,1,dtype)


def empty(shape,dtype=float):
    return _create(torch.empty,shape,dtype)


def empty_like(a,dtype=None):
    return ndarray(torch.empty_like(_tensor(a),dtype=_dtype(dtype) if dtype is not None else None))


def zeros_like(a,dtype=None):
    return full_like(a,0,dtype)


def ones_like(a,dtype=None):
    return full_like(a,1,dtype)


def arange(start,stop=None,step=1,dtype=None):
    if stop is None:
        start,stop=0,start
    if any(type(x) is not int for x in (start,stop,step)) or not step:
        raise Unsupported("Expected integer arange bounds and a nonzero integer step")
    dtype = _dtype(int64 if dtype is None else dtype)
    if (stop-start)*step<=0:
        return ndarray(torch.empty(0,device=_device(),dtype=dtype))
    return ndarray(torch.arange(start,stop,step,device=_device(),dtype=dtype))


_factory=ContextVar("metalport_cupy_factory",default=False)


class _util:
    @staticmethod
    def memoize(*,for_each_device=False):
        if not enabled() or type(for_each_device) is not bool:
            raise Unsupported("Expected a single-device kernel factory")
        def decorate(fn):
            @lru_cache(maxsize=128,typed=True)
            @wraps(fn)
            def cached(*args,**kwargs):
                token=_factory.set(True)
                try:
                    result=fn(*args,**kwargs)
                    if not isinstance(result,RawKernel):
                        raise Unsupported("Only kernel factories may be cached")
                    return result
                finally:
                    _factory.reset(token)
            return cached
        return decorate


util=_util
memoize=_util.memoize


def ascontiguousarray(a,dtype=None):
    return asarray(a,dtype,order='C')


def reshape(a,newshape,order='C'):
    if order!='C':
        raise Unsupported("Only C-order reshape is supported")
    return ndarray(_tensor(a).reshape(newshape if type(newshape) is not int else (newshape,)))


def concatenate(arrays,axis=0):
    if type(arrays) not in (tuple,list) or not arrays or type(axis) is not int:
        raise Unsupported("Expected an array sequence and integer axis")
    items=[_tensor(a) for a in arrays]
    if any(t.dtype!=items[0].dtype or not t.ndim or t.ndim!=items[0].ndim for t in items):
        raise Unsupported("Expected equal ranks and dtypes")
    return ndarray(torch.cat(items,dim=axis))


class RawKernel:
    """A checked pointwise operation or restricted numeric CUDA program."""
    def __init__(self,code,name,options=(),backend='nvrtc'):
        from .cupy_plan import kernel_options
        self._pending=None
        if _factory.get() and enabled() and backend=='nvrtc' and options==():
            self._pending=(code,name)
            return
        self.compiled=None
        if not kernel_options(options,backend):
            if enabled() and backend=='nvrtc':
                from .compiler.raw import raw_kernel
                self.compiled=raw_kernel(code,name,options)
                return
            raise Unsupported("Unverified source dialect or compiler options")
        spec=parse(code,name)
        if enabled():
            from .compiler import cuda as compile_cuda
            try:
                self.compiled=compile_cuda(code,name,_runtime=True)
                return
            except Unsupported:
                if spec is None:
                    raise
        if spec is None:
            raise Unsupported("Unverified CUDA source")
        self.program=None if isinstance(spec,tuple) else spec
        if self.program is None:
            self.op,self.bounded=spec

    def _prepare(self):
        if getattr(self,'_pending',None) is not None:
            from .compiler import cuda
            self.compiled=cuda(*self._pending,_runtime=True)
            self._pending=None

    def compile(self,log_stream=None):
        self._prepare()
        program=self.compiled
        if isinstance(program,tuple):
            from .compiler.specialize import precompile
            programs=precompile(*program)
        else:
            programs=(program,)
        if program is not None and log_stream is None and _device().type=='mps':
            # Warm a minimal specialization. The launch still checks and
            # compiles the actual caller-supplied dynamic memory size.
            for variant in programs:
                variant.compile(shared_mem=4 if variant.dynamic_limit else 0)
            record('cupy/compile_llvm_metal')
            return
        if self.compiled is not None:
            raise Unsupported('Expected MPS without a compiler log')
        from .cuda_launch import _kernel
        if (log_stream is not None or self.program is None or self.program.dynamic_shared
                or _device().type!='mps'):
            raise Unsupported("Expected a static Metal program without a compiler log")
        _kernel(self.program)
        record('cupy/compile_metal')

    def _argument(self,index,array):
        t=_tensor(array)
        if getattr(self, "_ptx", False) and index < len(self.compiled.parameters):
            # PTX addresses are byte offsets. NVRTC can legally pack bytes
            # or read a single word from a wider integer allocation.
            role,kind=self.compiled.parameters[index]
            if getattr(self, "_sass", False) and role=='scalar' and kind=='i64' and t.dtype==torch.int32:
                # The binary ABI does not distinguish an int2 record
                # passed by value from one 64-bit scalar.
                if t.shape!=(2,) or not t.is_contiguous() or t.storage_offset()%2 or t.is_neg():
                    raise Unsupported("Expected a complete aligned two-word record")
                return t.view(torch.int64).item()
            if role=='read' and kind=='i8' and t.dtype in (
                    torch.int16,torch.uint16,torch.int32,torch.uint32,torch.int64,torch.uint64):
                if t.requires_grad or not t.is_contiguous() or t.numel()*t.element_size()>2**26:
                    raise Unsupported("Expected contiguous packed PTX bytes")
                return t.view(-1).view(torch.uint8)
            if role in ('read','write','inout','atomic') and kind=='i32' and t.dtype in (
                    torch.int8,torch.uint8,torch.int16,torch.int64,torch.uint64,torch.uint16,torch.float32):
                if t.requires_grad or not t.is_contiguous() or t.numel()*t.element_size()%4 or t.storage_offset()*t.element_size()%4:
                    raise Unsupported("Expected complete aligned PTX words")
                return t.view(-1).view(torch.int32)
        if t.dtype in arrays.WORDS:
            return t.view(arrays.WORDS[t.dtype])
        # Clang may fold a complex<float> load to an aligned 64-bit word.
        # Only accept an interleaved pair proven by its LLVM struct stride.
        if t.dtype==torch.float32 and index in self.compiled.packed_float_inputs:
            if not t.is_contiguous() or t.ndim<1 or t.shape[-1]!=2 or t.storage_offset()%2:
                raise Unsupported("Expected aligned, interleaved float pairs")
            return t.view(torch.int64)
        # Some kernels accept a Python count uploaded as a 0-d array
        # through a CUDA const int&. Never reinterpret ordinary pointers.
        if (t.ndim==0 and t.dtype==torch.int64 and index in self.compiled.scalar_refs
                and self.compiled.parameters[index]==('read','i32')):
            if not -(1<<31)<=t.item()<1<<31:
                raise Unsupported("Scalar reference exceeds int32")
            return t.to(torch.int32)
        return t

    def _check_records(self, values):
        for index,size in getattr(self, "_ptx_records", ()):
            if (index>=len(values) or type(values[index]) is not torch.Tensor
                    or values[index].dtype!=torch.int32 or values[index].numel()*4!=size):
                raise Unsupported("Expected a complete PTX parameter record")

    def __call__(self,grid,block,args,*,shared_mem=0,stream=None):
        self._prepare()
        if enabled() and isinstance(self.compiled,tuple):
            from .compiler.specialize import specialize
            from .placement import resident_owner
            from copy import copy
            if type(args) not in (tuple,list):
                raise Unsupported("Expected kernel argument sequence")
            values=[_tensor(v) if isinstance(v,ndarray) else v.tensor if type(v) is resident_owner else v for v in args]
            # Never mutate a cached RawModule when the next launch switches
            # the presence of an optional buffer.
            bound=copy(self)
            from .compiler.specialize import nullable, typed_variants
            if nullable(*self.compiled):
                bound.compiled=specialize(*self.compiled,values)
            else:
                index,zero,nonzero=typed_variants(*self.compiled)
                if index>=len(values) or type(values[index]) not in (int,np.int32):
                    raise Unsupported("Expected an int32 buffer selector")
                bound.compiled=nonzero if values[index] else zero
            return bound(grid,block,args,shared_mem=shared_mem,stream=stream)
        if enabled() and type(args) is list:
            args=tuple(args)
        if enabled() and type(args) is tuple:
            from .placement import resident_owner
            if any(type(v) is resident_owner for v in args):
                from .compiler.queues import session
                state=session()
                if (self.compiled is None or not torch.is_inference_mode_enabled()
                        or len(args)!=len(self.compiled.parameters)):
                    raise Unsupported('Expected a typed inference kernel')
                from .compiler.queues import Stream
                if isinstance(stream,Stream):
                    stream.check()
                    if stream.queue is not state.current_queue():
                        with state.stream(stream.queue):
                            return self(grid,block,args,shared_mem=shared_mem)
                    stream=None
                wrapper=type(stream) is type and vars(stream).get('ptr') is state.current_queue()
                if stream is not None and not wrapper and not (isinstance(stream,tuple)
                        and getattr(type(stream),'_fields',())==('ptr',)
                        and len(stream)==1 and stream[0] is state.current_queue()):
                    raise Unsupported('Expected the originating current stream')
                values=[]
                for index,(v,(role,kind)) in enumerate(zip(args,self.compiled.parameters)):
                    if wrapper and role=='scalar' and kind=='i32' and type(v) is int and -(1<<31)<=v<1<<31:
                        values.append(int32(v))
                    elif role=='scalar' and type(v) in (int32,int64,float32,int8,uint8):
                        values.append(v)
                    elif role=='unused' and v is None:
                        # Proven unreachable by the LLVM operand scan.
                        values.append(None)
                    elif role!='scalar' and type(v) is ndarray:
                        values.append(self._argument(index,v))
                    elif role!='scalar' and type(v) is resident_owner and v.state is state:
                        values.append(v.tensor)
                    else:
                        raise Unsupported('Invalid typed argument or stale tensor owner')
                self._check_records(values)
                record('cupy/resident_mixed')
                return self.compiled.launch(grid,block,values,shared_mem=shared_mem)
        if stream is not None:
            if enabled() and stream is not cuda.get_current_stream():
                from .compiler.queues import session,unwrap
                with session().stream(unwrap(stream)):
                    record('cupy/stream_explicit')
                    return self(grid,block,args,shared_mem=shared_mem)
            if stream is not cuda.get_current_stream():
                raise Unsupported("Expected the originating default MPS queue")
            stream.check()
            stream=None
            record('cupy/current_stream')
        if self.compiled is not None:
            if type(args) is not tuple or type(shared_mem) is not int or _device().type!='mps':
                raise Unsupported('Expected MPS arguments and a shared memory size')
            values=[self._argument(i,v) if isinstance(v,ndarray) else v for i,v in enumerate(args)]
            if getattr(self, "_ptx", False):
                for index,(param,v) in enumerate(zip(self.compiled.parameters,values)):
                    # SASS carries the word width but no source-level float type.
                    if (getattr(self, "_sass", False) and param == ("scalar", "i32")
                            and type(v) in (float, float32)):
                        values[index] = np.float32(v).view(np.int32)
                    if param==('scalar','i8') and type(v) is bool:
                        values[index]=np.uint8(v)
                    if param[0]=='unused' and type(v) is int and -(1<<63)<=v<1<<64:
                        # Unreferenced 64-bit arguments have no observable ABI use.
                        values[index]=None
            self._check_records(values)
            # Bind Python integers in CuPy argument tuples using Clang's
            # declaration. Direct launches still require typed scalars.
            for index,(lo,hi) in self.compiled.scalar_bounds:
                if index<len(values) and type(values[index]) is int:
                    if not lo<=values[index]<=hi:
                        raise Unsupported('CuPy scalar outside parameter range')
                    small=self.compiled.parameters[index][1]=='i8'
                    signed,unsigned=(np.int8,np.uint8) if small else (np.int16,np.uint16)
                    values[index]=(signed if lo<0 else unsigned)(values[index])
            for index,v in enumerate(values):
                if type(v) in (uint32,uint64):
                    values[index]=v.view(np.int32 if type(v) is uint32 else np.int64)
            for index in self.compiled.tables:
                if index>=len(values) or type(values[index]) not in (tuple,list):
                    raise Unsupported("Supply the array members of a pointer table")
                values[index]=tuple(v if v is None or type(v) is int else _tensor(v) for v in values[index])
            plan=self.compiled
            if getattr(self, "_ptx", False) and plan.nullable_ir is not None:
                plan=plan.for_arguments(values)
            if plan is not self.compiled:
                # Folding the missing pointer can turn a word load + bitcast
                # into a typed float load. Rebind the original allocation
                # only if the specialized plan proves it has that type.
                for j,((role,kind),(_,old),raw) in enumerate(
                        zip(plan.parameters,self.compiled.parameters,args)):
                    if (role in ('read','write','inout') and old=='i32' and kind=='float'
                            and isinstance(raw,ndarray) and _tensor(raw).dtype==torch.float32):
                        values[j]=_tensor(raw)
            return plan.launch(grid,block,values,shared_mem=shared_mem)
        if self.program is not None:
            from .cuda_launch import launch
            return launch(self.program,grid,block,args,shared_mem,stream)
        if (stream is not None or shared_mem!=0 or not isinstance(args,tuple)
                or len(args)!=3+int(self.bounded)
                or any(not isinstance(t,tuple) or len(t)!=1 or type(t[0]) is not int
                       or t[0]<=0 for t in (grid,block)) or block[0]>1024):
            raise Unsupported("Expected a plain 1D launch with no stream or shared memory")
        x,y,out=map(_tensor,args[:3])
        n=out.numel()
        if (any(t.dtype!=torch.float32 or not t.is_contiguous() or t.numel()!=n for t in (x,y,out))
                or not 0<n<2**31 or grid[0]*block[0]>=2**31
                or any(t.untyped_storage().data_ptr()==out.untyped_storage().data_ptr() for t in (x,y))):
            raise Unsupported("Expected contiguous FP32 arrays with equal sizes and separate output storage")
        if self.bounded:
            if type(args[3]) is not np.int32 or int(args[3])!=n or grid[0]!=(n+block[0]-1)//block[0]:
                raise Unsupported("Expected int32 length and an exact covering grid")
        elif grid[0]*block[0]!=n:
            raise Unsupported("The unguarded kernel must launch exactly one thread per element")
        fn={'+':torch.add,'-':torch.sub,'*':torch.mul}[self.op]
        fn(x.view(-1),y.view(-1),out=out.view(-1))
        record('cupy.pointwise/torch')


class RawModule:
    """CUDA source or a checked kernel module, without driver handles."""
    def __init__(self, *, code=None, path=None, options=(), name_expressions=None):
        from .cupy_plan import module_sources
        if path is not None:
            if (not enabled() or code is not None or name_expressions is not None
                    or type(options) is not tuple or options):
                raise Unsupported("Module loading requires the compiler and a path alone")
            from .compiler.ptx import load_image
            self.module = None
            self._kernels = {}
            kind, entries = load_image(path)
            for name, kernel, records in entries:
                op = RawKernel.__new__(RawKernel)
                op._ptx = True
                op._sass = kind == "sass"
                op._ptx_records = records
                op.compiled = kernel
                self._kernels[name] = op
            record("cupy/" + kind)
            return
        if code is None:
            raise Unsupported("Expected CUDA source or a module path")
        if name_expressions is not None and (not enabled() or type(name_expressions) not in (tuple,list)
                or not 1<=len(name_expressions)<=16 or any(type(n) is not str for n in name_expressions)
                or len(set(name_expressions))!=len(name_expressions)):
            raise Unsupported('Invalid or repeated name expressions')
        functions=None if name_expressions else module_sources(code,options)
        self.module=None
        if functions is None and enabled():
            from .compiler.raw import module
            self.module=module(code,options,tuple(name_expressions or ()))
            self._kernels={}
            return
        if functions is None:
            raise Unsupported("Expected a complete module of independent checked kernels")
        self._kernels={name:RawKernel(source,name) for name,source in functions.items()}

    def compile(self,log_stream=None):
        """Warm every checked entry point on this device without launching it."""
        if not enabled() or log_stream is not None or _device().type!='mps':
            raise Unsupported('RawModule.compile requires the MPS compiler without a log stream')
        from .compiler.raw import entries
        names=entries(self.module) if self.module is not None else tuple(self._kernels)
        if not names:
            raise Unsupported('No checked kernels in module')
        for name in names:
            self.get_function(name).compile()
        record('cupy/compile_module')

    def get_function(self,name):
        if self.module is not None and type(name) is str and name not in self._kernels:
            from .compiler.raw import raw_entry
            llvm,symbols=self.module
            op=RawKernel.__new__(RawKernel)
            op.compiled=raw_entry(llvm,symbols.get(name,name))
            self._kernels[name]=op
        if type(name) is not str or name not in self._kernels:
            raise Unsupported("No checked entry point with that name")
        return self._kernels[name]
