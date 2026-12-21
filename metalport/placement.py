"""Single-device PyTorch inference. No process-wide changes to Torch functions."""
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
import re
from types import BuiltinMethodType, FunctionType, MethodType

import torch
from torch.overrides import TorchFunctionMode

from .runtime import Unsupported, session
from . import sdpa_layout


def extension_dispatch(table,device):
    """Route an MPS device key only to a translated extension in this session."""
    if type(table) is dict and isinstance(device,_DEVICE) and device.type=="mps" and "mps" not in table:
        target=table.get("cuda")
        if type(target) is FunctionType and target in getattr(_active.get(),"_extension_functions",()):
            return target
    return table[device.type]


def extension_device(device, name, export):
    import sys
    from .compiler.project import _Loader
    module = sys.modules.get(name)
    loader = getattr(module,"__loader__",None)
    if (isinstance(device,_DEVICE) and device.type=="mps" and isinstance(loader,_Loader)
            and loader.session is _active.get() and export in vars(module)):
        return "cuda"
    return device.type


def aten_operator(owner,namespace,name):
    from .compat import _aten_exports
    exports=_aten_exports.get()
    path=f'torch.ops.{namespace}.{name}'
    if exports and path in exports and owner is getattr(torch.ops,namespace):
        return exports[path]
    return getattr(owner,name)


def paged_operator(owner,namespace,name):
    """Resolve a scoped custom-op call without registering global Torch operators."""
    from .runtime import _active
    state=_active.get()
    if (state and state[0].type in ('cpu','mps') and owner is getattr(torch.ops,namespace)
            and (namespace,name) in {('_C','paged_attention_v1'),('_C','paged_attention_v2'),
                                     ('_C_cache_ops','reshape_and_cache'),
                                     ('_C_cache_ops','reshape_and_cache_flash')}):
        from . import paged_ops
        return getattr(paged_ops,name)
    return getattr(owner,name)


@contextmanager
def _verified_autocast(device, dtype, cache_enabled):
    """Refuse to run an explicitly requested precision if the backend ignored it."""
    with torch.autocast(device, dtype=dtype, cache_enabled=cache_enabled):
        if not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device)!=dtype:
            raise Unsupported(f"Requested {dtype} autocast is unavailable on {device}")
        yield


_active = ContextVar("metalport_placement", default=None)
_LINEAR = torch.nn.functional.linear
_TENSOR_CUDA = torch.Tensor.cuda
_PIN = torch.Tensor.pin_memory
_PINNED = torch.Tensor.is_pinned
_PIN_FACTORIES = (torch.empty,torch.empty_like,torch.empty_strided,torch.zeros,torch.ones,torch.full,
                  torch.randn,torch.rand,torch.randint,torch.tensor,torch.arange,torch.zeros_like,
                  torch.ones_like,torch.full_like,torch.rand_like,torch.randn_like)
_TENSOR_TO = torch.Tensor.to
_TENSOR_TYPE = torch.Tensor.type
_LEGACY_TYPES = {
    "FloatTensor": torch.float32, "HalfTensor": torch.float16, "BFloat16Tensor": torch.bfloat16,
    "LongTensor": torch.int64, "IntTensor": torch.int32, "ShortTensor": torch.int16,
    "ByteTensor": torch.uint8, "CharTensor": torch.int8, "BoolTensor": torch.bool,
}
_PARSE_TO = torch._C._nn._parse_to
_DEVICE = torch.device
_CUDA_INDEX = re.compile(r"cuda:[0-9]+").fullmatch


def _cuda(value):
    if isinstance(value, str):
        return value == "cuda" or _CUDA_INDEX(value) is not None
    return type(value) is int or (isinstance(value, _DEVICE) and value.type == "cuda")


def _check(value):
    if value is None:
        return
    if not _cuda(value) or str(value) not in {"cuda", "cuda:0", "0"}:
        raise Unsupported(f"Only CUDA device 0 can be redirected, got {value!r}")


def _exact_float_input(value):
    """Only narrow native NumPy doubles when every value survives the conversion."""
    import numpy as np
    if type(value) is not np.ndarray or value.dtype != np.float64 or any(s < 0 for s in value.strides):
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        narrowed = value.astype(np.float32)
        if not np.isfinite(narrowed).all() or not np.array_equal(value, narrowed.astype(np.float64)):
            raise Unsupported("MPS input contains values that do not round-trip exactly through FP32")
    return narrowed


def placed_call(fn, *args):
    """Let our mode dispatch one already placed adapter as a single operation."""
    active = _active.get()
    current = getattr(torch.overrides, "_get_current_function_mode", None)
    if active is not None and current is not None and current() is active.mode:
        # PyTorch suspends only the top mode for its own handler, restoring
        # it even on exceptions. Preserve enclosing user modes and subclasses.
        return torch.overrides.handle_torch_function(fn, (), *args)
    return fn(*args)


class Placement(TorchFunctionMode):
    def __init__(self, device, counts, *, exact_fp32_inputs=False):
        self.target = torch.device(device)
        self.linear_cache = None
        self._mps = self.target.type=="mps"
        self.counts = counts
        self.exact_fp32_inputs = exact_fp32_inputs and device == "mps"

    def move(self, tensor, device=None, non_blocking=False, *, memory_format=torch.preserve_format):
        # torch.device("cuda") may already have been redirected by this mode.
        if not (isinstance(device, torch.device) and device == self.target):
            _check(device)
        self.counts["tensor.cuda"] += 1
        return tensor.to(self.target, non_blocking=non_blocking, memory_format=memory_format)

    def _pin(self,func,args,kwargs):
        if func is _PIN or func is _PINNED:
            if (not 1<=len(args)<=2 or kwargs.keys()-{'device'} or len(args)==2 and kwargs):
                raise TypeError("Expected one tensor and an optional allocator device")
            dev=args[1] if len(args)==2 else kwargs.get("device")
            if dev is not None and str(dev) not in ('mps','mps:0'):
                _check(dev)
            if func is _PINNED:
                self.counts["memory/is_pinned"]+=1
                return args[0].is_pinned()
            if args[0].device.type!='cpu' or args[0].layout!=torch.strided:
                raise Unsupported("Pinning requires strided CPU storage")
            args,kwargs=args[:1],{}
        else:
            device=kwargs.get('device')
            if device is not None and str(device) not in ('cpu','cpu:0'):
                raise Unsupported("Pinned factories require CPU placement")
        if not getattr(self,'_pin_verified',False):
            try:
                probe=torch.empty(1,device='cpu',pin_memory=True)
            except (RuntimeError,NotImplementedError) as error:
                raise Unsupported("A pinned host allocator is unavailable") from error
            if probe.device.type!='cpu' or not probe.is_pinned():
                raise Unsupported("This PyTorch build lacks a verified MPS pinned host allocator")
            self._pin_verified=True
        t=func(*args,**kwargs)
        if t.device.type!='cpu' or not t.is_pinned():
            raise Unsupported("Requested host allocation did not yield pinned CPU storage")
        self.counts["memory/pinned"]+=1
        return t

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if self._mps and isinstance(func,torch._ops.OpOverloadPacket):
            from .registered_geometry import dispatch
            result = dispatch(func,args,kwargs)
            if result is not NotImplemented:
                return result
        if self._mps and (func is _PIN or func is _PINNED or (
                kwargs and kwargs.get("pin_memory") is True and func in _PIN_FACTORIES)):
            return self._pin(func,args,kwargs or {})
        if func is _LINEAR and self.linear_cache is not None and not kwargs and len(args) in (2, 3):
            result = self.linear_cache.linear(*args)
            if result is not None:
                return result
        if func is sdpa_layout.SDPA:
            return sdpa_layout.checked(*args,**(kwargs or {}))
        # Tensor.type() on MPS returns names which type(name) cannot parse.
        if func is _TENSOR_TYPE:
            opts = kwargs or {}
            name = args[1] if len(args) > 1 else opts.get("dtype")
            if (type(name) is str and len(args) in (1, 2, 3)
                    and opts.keys() <= {"dtype", "non_blocking"}
                    and not (len(args) > 1 and "dtype" in opts)
                    and not (len(args) > 2 and "non_blocking" in opts)):
                prefix, _, kind = name.rpartition(".")
                if kind in _LEGACY_TYPES and (prefix == "torch.cuda" or
                        (prefix == "torch.mps" and self.target.type == "mps")):
                    non_blocking = args[2] if len(args) == 3 else opts.get("non_blocking", False)
                    self.counts["tensor.type/device"] += 1
                    return args[0].to(self.target, _LEGACY_TYPES[kind], non_blocking=non_blocking)
            return func(*args, **opts)
        # Most operators have neither a device argument nor keyword arguments.
        # Skip all device parsing and avoid building an empty keyword dictionary.
        if func is not _TENSOR_TO and func is not _TENSOR_CUDA and func is not _DEVICE and func is not _PARSE_TO:
            if not kwargs:
                return func(*args)
            if "device" not in kwargs:
                return func(*args, **kwargs)
        kwargs = kwargs or {}
        if func is _TENSOR_CUDA:
            return self.move(*args, **kwargs)
        if func is _DEVICE:
            value = args[0] if args else kwargs.get("type")
            if _cuda(value):
                _check(value)
                index = args[1] if len(args) > 1 else kwargs.get("index")
                if index not in (None, 0):
                    raise Unsupported(f"Only CUDA device 0 can be redirected, got index {index}")
                self.counts["torch.device"] += 1
                return self.target
        if "device" in kwargs and _cuda(kwargs["device"]):
            _check(kwargs["device"])
            kwargs = {**kwargs, "device": self.target}
            self.counts["device_kwarg"] += 1
        if (self.exact_fp32_inputs and func in (torch.as_tensor, torch.tensor)
                and kwargs.get("dtype") is None and len(args) <= 1
                and str(kwargs.get("device")) in ("mps", "mps:0")):
            data = args[0] if args else kwargs.get("data")
            narrowed = _exact_float_input(data)
            if narrowed is not None:
                self.counts["input/exact_fp32"] += 1
                if args:
                    args = (narrowed,)
                else:
                    kwargs = {**kwargs, "data": narrowed}
        if func is _TENSOR_TO or func is _PARSE_TO:
            i = 1 if func is _TENSOR_TO else 0
            if len(args) > i and _cuda(args[i]):
                _check(args[i])
                args = (*args[:i], self.target, *args[i+1:])
                self.counts["to"] += 1
        return func(*args, **kwargs)


class Compatibility:
    """A handle that is active immediately and can also be used with 'with'."""
    training = False

    def __init__(self, device, root, placement="dynamic", *, tune_metal=False, exact_fp32_inputs=False,
                 external_sdpa=False, native_streams=False, pack_linear=False):
        if device not in ("cpu", "mps"):
            raise ValueError("Choose mps or cpu")
        if placement not in ("dynamic", "source"):
            raise ValueError("Choose dynamic or source placement")
        if placement == "source" and root is None:
            raise ValueError("Source placement requires a project root")
        if _active.get() is not None:
            raise RuntimeError("MetalPort is already enabled in this context")
        self.device = device
        self.placement = placement
        self.files = {}
        self.choices = None
        if tune_metal:
            if device != "mps":
                raise ValueError("Metal tuning requires the mps device")
            from .metal_candidates import MetalChoices
            self.choices = MetalChoices()
        with ExitStack() as stack:
            self.counts = stack.enter_context(session(device, choices=self.choices, _training=self.training))
            self.mode = Placement(device, self.counts, exact_fp32_inputs=exact_fp32_inputs)
            if pack_linear is not False:
                from .linear_cache import LinearCache
                if self.training or device != "mps" or placement != "dynamic":
                    raise Unsupported("Packed linear requires dynamic MPS inference")
                if pack_linear is True:
                    pack_linear = LinearCache()
                    stack.callback(pack_linear.clear)
                if not isinstance(pack_linear, LinearCache):
                    raise TypeError("Expected a Boolean or a LinearCache")
                if pack_linear.enabled:
                    self.mode.linear_cache = pack_linear
                    stack.callback(pack_linear.finish_checks)
                    # Parameters created here need version counters for cache invalidation.
                    stack.enter_context(torch.inference_mode(False))
                    stack.enter_context(torch.no_grad())
                else:
                    self.counts["linear/unsupported_backend"] += 1
            if placement == "dynamic":
                stack.enter_context(self.mode)
            elif external_sdpa and device=="mps":
                stack.enter_context(sdpa_layout.ExternalGuard())
            token = _active.set(self)
            stack.callback(_active.reset, token)
            self._pool=None
            if native_streams:
                if device!='mps' or self.training or native_streams is not True:
                    raise Unsupported("Native streams require MPS inference")
                from .streams import NativePool
                self._pool=NativePool(self)
                stack.callback(self._pool.drain)
            if root is not None:
                from .compat import local_sources
                stack.enter_context(local_sources(root, self))
            self._stack = stack.pop_all()

    def __enter__(self):
        return self

    def close(self):
        self._stack.close()

    def __exit__(self, *exc):
        self.close()

    def load_aten(self,path,*,companion=None):
        """Validate a CUDA implementation file before importing its local callers."""
        from pathlib import Path
        from .aten_binding import resolve_aten
        from .compat import _aten_exports
        if self.device!='mps' or _active.get() is not self or self.training:
            raise Unsupported("Expected the active MPS inference context")
        def read(p):
            p=Path(p)
            if not p.is_file():
                raise Unsupported("Expected a regular source file")
            with p.open('rb') as f:
                data=f.read(65537)
            if not data.isascii() or len(data)>65536:
                raise Unsupported("Expected a bounded ASCII source unit")
            return data.decode('ascii')
        ns,module=resolve_aten(read(path))
        if companion is not None:
            from .aten_binding import validate_companion
            validate_companion(read(companion),ns,module)
        exports=dict(_aten_exports.get() or {})
        if ns in ('aten','prim','prims','quantized','torchvision','mps','cuda'):
            raise Unsupported("Cannot replace a reserved namespace")
        for key,fn in vars(module).items():
            name=f'torch.ops.{ns}.{key}'
            if name in exports or hasattr(getattr(torch.ops,ns),key):
                raise Unsupported("Cannot replace an existing implementation")
            exports[name]=fn
        token=_aten_exports.set(exports)
        self._stack.callback(_aten_exports.reset,token)
        self.counts['aten/module']+=1

    def load(self, f, map_location=None, *args, **kwargs):
        self.counts["load"] += 1
        return torch.load(f, self.locations(map_location), *args, **kwargs)

    def hub_load(self, url, model_dir=None, map_location=None, *args, **kwargs):
        self.counts["hub_load"] += 1
        return torch.hub.load_state_dict_from_url(
            url, model_dir, self.locations(map_location), *args, **kwargs)

    def locations(self, map_location):
        # Keep CPU tags, custom callables and the caller's weights_only policy.
        if map_location is None:
            map_location = {"cuda": self.device, "cuda:0": self.device}
        elif isinstance(map_location, dict):
            map_location = {k: self.remap(v) for k, v in map_location.items()}
        else:
            map_location = self.remap(map_location)
        return map_location

    def remap(self, location):
        if _cuda(location):
            _check(location)
            return self.device
        return location

    def grid_sample(self, input, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
        if (self.device=="mps" and input.is_mps and input.ndim==4 and input.numel() and grid.numel()
                and input.dtype==grid.dtype==torch.float32 and (align_corners is None or type(align_corners) is bool)
                and mode in ("bilinear","nearest") and padding_mode in ("zeros","border","reflection")):
            from .grid_adjoint import forward
            if align_corners is None:
                import warnings
                warnings.warn("grid_sample defaults to align_corners=False",stacklevel=2)
                align_corners=False
            if padding_mode=="border":
                self.counts["grid_sample/border"] += 1
            return forward(input,grid,int(mode=="nearest"),("zeros","border","reflection").index(padding_mode),
                           align_corners)
        if (self.device == "mps" and input.device.type == "mps" and input.ndim == 4
                and mode == "bilinear" and padding_mode == "border" and align_corners is True):
            from .warp import sample_flow
            self.counts["grid_sample/border"] += 1
            return sample_flow(input, grid, padding_mode)
        return torch.nn.functional.grid_sample(input, grid, mode, padding_mode, align_corners)

    def synchronize(self, device=None):
        if str(device) != self.device:
            _check(device)
        self.counts["synchronize"] += 1
        if self.device == "mps":
            if self._pool:
                self._pool.drain()
            elif hasattr(self,"_queue"):
                self._queue.synchronize()
            else:
                torch.mps.synchronize()

    def default_queue(self, device=None):
        if self.device != "mps":
            raise Unsupported("MPS events require a Metal session")
        if str(device) not in ("mps", "mps:0"):
            _check(device)
        if self._pool:
            self._pool.check()
            return self._pool.default
        if not hasattr(self, "_queue"):
            from .events import DefaultQueue
            self._queue = DefaultQueue(self)
            self._stack.callback(self._queue.drain)
        return self._queue

    def current_queue(self,device=None):
        default=self.default_queue(device)
        return self._pool.current if self._pool else default

    def new_stream(self,device=None,priority=0):
        if not self._pool or type(priority) is not int or priority!=0:
            raise Unsupported("Enable native streams and use normal priority")
        self.default_queue(device)
        return self._pool.create()

    def stream(self,stream):
        if stream is None:
            return nullcontext()
        if self._pool:
            return self._pool.validate(stream).select()
        if stream is not self.default_queue():
            raise Unsupported("Only the originating MPS default queue can be selected")
        return stream.select()

    def event(self, *args, **kwargs):
        if self._pool:
            from .streams import NativeEvent
            return NativeEvent(self._pool,*args,**kwargs)
        from .events import Event
        return Event(self.default_queue(), *args, **kwargs)

    def _collect(self,device=None):
        queue=self.default_queue(device)
        for stream in self._pool.streams if self._pool else (queue,):
            stream.collect()

    def memory_counter(self,fn):
        def read(device=None):
            from .queue_bridge import _REVISION
            if (self.device!='mps' or _active.get() is not self or torch.version.git_version!=_REVISION
                    or torch.accelerator.current_accelerator().type!='mps'):
                return self.unavailable_counter()
            self._collect(device)
            key=fn.__name__
            self.counts['memory/'+key]+=1
            if key=='reset_peak_memory_stats':
                return torch.accelerator.reset_peak_memory_stats()
            stats=torch.accelerator.memory_stats()
            # MPS populates these two groups. Other backends' counters can be
            # present as zero-valued placeholders in the generic stats object.
            values={k:v for k,v in stats.items()
                    if k.startswith(('allocated_bytes.all.','reserved_bytes.all.'))}
            if not all(group+'.'+field in values for group in ('allocated_bytes.all','reserved_bytes.all')
                       for field in ('current','peak','allocated','freed')):
                return self.unavailable_counter()
            if key=='memory_stats':
                return values
            return values[{'memory_reserved':'reserved_bytes.all.current',
                           'max_memory_allocated':'allocated_bytes.all.peak',
                           'max_memory_reserved':'reserved_bytes.all.peak'}[key]]
        return read

    def allocated(self, device=None):
        self._collect(device)
        self.counts["memory/live_mps"] += 1
        return torch.mps.current_allocated_memory()

    def unavailable_counter(self, *args, **kwargs):
        raise Unsupported("MPS does not provide the requested CUDA peak or reserved memory counter")

    def empty_cache(self):
        self.counts["empty_cache"] += 1
        if self.device == "mps":
            if self._pool or hasattr(self,"_queue"):
                self._collect()
            torch.mps.empty_cache()

    def move_storage(self, storage, device=None, non_blocking=False):
        if not (isinstance(device, _DEVICE) and device.type == self.device and device.index in (None, 0)):
            _check(device)
        if not isinstance(non_blocking, bool):
            raise TypeError("Expected a boolean non_blocking flag")
        # As in torch.serialization, restore bytes with the target's storage
        # copy. MPS has no torch.mps.device context for Storage.to to enter.
        self.counts["storage.cuda"] += 1
        return storage.mps() if self.device == "mps" else storage.cpu()

    def current_device(self):
        # CUDA placement APIs accept an ordinal. The runner maps only ordinal
        # zero, including in torch.load storage callbacks defined by the user.
        if torch.cuda.is_available() or torch.cuda.is_initialized():
            raise Unsupported("Cannot virtualize a live CUDA device selection")
        self.counts["current_device/single"] += 1
        return 0

    def ipc_collect(self):
        # Only the housekeeping call is redundant in a process without CUDA.
        # Never swallow cleanup requests for a real CUDA runtime.
        if torch.cuda.is_available() or torch.cuda.is_initialized():
            raise Unsupported("CUDA IPC cleanup is unsupported with a CUDA runtime")
        self.counts["ipc_collect/no_cuda"] += 1

    def data_parallel(self, module, device_ids=None, output_device=None, dim=0):
        # Native DataParallel is a single-module wrapper on CPU and MPS. It
        # ignores device_ids there, so reject multi-device intent explicitly.
        def check_id(value):
            if isinstance(value, _DEVICE) and value.type == self.device and value.index in (0, None):
                return
            if value is None:
                raise Unsupported("Expected one device at index 0")
            _check(value)
        if device_ids is not None:
            if not isinstance(device_ids, (list, tuple, range)) or len(device_ids) > 1:
                raise Unsupported("DataParallel supports only a single device at index 0")
            for value in device_ids:
                check_id(value)
        if output_device is not None:
            check_id(output_device)
        if torch.cuda.is_available():
            raise Unsupported("Cannot use the CPU/MPS DataParallel wrapper on a CUDA host")
        wrapped = torch.nn.DataParallel(module, device_ids=device_ids, output_device=output_device, dim=dim)
        if wrapped.device_ids:
            raise Unsupported("Native DataParallel selected a different accelerator")
        self.counts["data_parallel/single"] += 1
        return wrapped

    def cuda_seed(self, seed):
        self.counts["cuda_seed"] += 1
        if self.device == "mps":
            torch.mps.manual_seed(seed)
        else:
            torch.default_generator.manual_seed(int(seed))

    def autocast(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        if device_type == "cuda":
            device_type = self.device
            if dtype is None:
                dtype = torch.float16
            if enabled and dtype not in (torch.float16, torch.bfloat16):
                raise Unsupported("CUDA autocast requires float16 or bfloat16")
            self.counts[f"autocast/{device_type}"] += 1
            if enabled:
                return _verified_autocast(device_type,dtype,cache_enabled)
        return torch.autocast(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    def cuda_autocast(self, enabled=True, dtype=torch.float16, cache_enabled=True):
        return self.autocast("cuda", dtype, enabled, cache_enabled)


def _cpu_copy_target(method):
    """Require ordinary CPU parameters, copy semantics and no user load hooks."""
    nn=torch.nn
    if (not isinstance(method,MethodType) or method.__func__ is not nn.Module.load_state_dict
            or not isinstance(method.__self__,nn.Module)
            or torch.__future__.get_swap_module_params_on_conversion()):
        return False
    allowed=(nn.Module._load_from_state_dict,nn.InstanceNorm2d._load_from_state_dict,
             nn.BatchNorm2d._load_from_state_dict)
    pending=[method.__self__]
    seen=set()
    while pending:
        module=pending.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        if (type(module)._load_from_state_dict not in allowed or '_load_from_state_dict' in vars(module)
                or type(module).set_extra_state is not nn.Module.set_extra_state
                or module._load_state_dict_pre_hooks or module._load_state_dict_post_hooks):
            return False
        for tensor in (*module._parameters.values(),*module._buffers.values()):
            if tensor is not None and (type(tensor) not in (torch.Tensor,nn.Parameter)
                                       or tensor.device.type!='cpu' or tensor.layout!=torch.strided):
                return False
        pending.extend(m for m in module._modules.values() if m is not None)
    return True


def load_into(method,loader,path,key):
    active=_active.get()
    if (active is not None and active.device=='mps' and not active.training
            and loader is torch.load and _cpu_copy_target(method)):
        active.counts['load/cpu_copy']+=1
        weights=active.load(path,map_location={'cuda':'cpu','cuda:0':'cpu'})
    else:
        weights=route(loader)(path)
    return method(weights if key is None else weights[key])


def disable():
    active = _active.get()
    if active is not None:
        active.close()


def record_stream(fn, /, *args, **kwargs):
    active=_active.get()
    if (active is not None and isinstance(fn,BuiltinMethodType)
            and isinstance(fn.__self__,torch.Tensor)
            and getattr(type(fn.__self__),'record_stream',None) is torch.Tensor.record_stream
            and fn==fn.__self__.record_stream):
        if len(args)!=1 or kwargs or args[0] is None:
            raise Unsupported("Expected one MPS queue")
        if active._pool:
            active._pool.validate(args[0])
        elif args[0] is not active.default_queue():
            raise Unsupported("Expected the default MPS queue")
        return args[0].retain(fn.__self__)
    return fn(*args,**kwargs)


def place(fn, /, *args, **kwargs):
    """Activate the PyTorch mode only for a candidate call in transformed code."""
    active = _active.get()
    if active is not None and isinstance(fn, MethodType) and fn.__func__ is torch.UntypedStorage.cuda:
        storage = fn.__self__
        if isinstance(storage, torch.UntypedStorage):
            return active.move_storage(storage, *args, **kwargs)
    if active is None or active.placement != "source":
        return fn(*args, **kwargs)
    # Only TorchFunctionMode decides which operations to redirect. In particular
    # passing device="cuda" to an unrelated library must not change its arguments.
    with active.mode:
        return fn(*args, **kwargs)


def place_keyword(fn, /, *args, **kwargs):
    # In particular, do not activate a mode across model(**batch) when the
    # unpacked arguments don't request a device.
    if kwargs.get("pin_memory") is True and fn in _PIN_FACTORIES:
        return place(fn,*args,**kwargs)
    if "device" in kwargs and (fn is torch.as_tensor or fn is torch.tensor):
        active = _active.get()
        if active is not None and active.mode.exact_fp32_inputs:
            return place(fn, *args, **kwargs)
    if "device" not in kwargs or not _cuda(kwargs["device"]):
        return fn(*args, **kwargs)
    return place(fn, *args, **kwargs)


def grid_backward(fn, grad, image, grid, mode, padding, align, mask):
    if (_active.get() is not None and fn is torch.ops.aten.grid_sampler_2d_backward
            and not torch.is_grad_enabled() and isinstance(image, torch.Tensor)
            and image.is_mps and image.dtype == torch.float32 and mode in (0, 1)
            and padding in (0, 1, 2)):
        from .grid_adjoint import apply
        return apply(grad, image, grid, mode, padding, align, mask)
    return fn(grad, image, grid, mode, padding, align, mask)


def grid_input(fn, grad, image, grid, mode, padding, align, mask):
    """An input-only bilinear grid adjoint is a forward splat."""
    if (_active.get() is not None and fn is torch.ops.aten.grid_sampler_2d_backward
            and not torch.is_grad_enabled() and mode == padding == 0 and align is False
            and isinstance(mask, (list, tuple)) and tuple(mask) == (True, False)
            and all(isinstance(x, torch.Tensor) and x.is_mps and x.dtype == torch.float32
                    and x.ndim == 4 for x in (grad, image, grid))
            and grad.shape == image.shape and grad.device == image.device == grid.device
            and grid.shape == (grad.size(0), grad.size(2), grad.size(3), 2)):
        from .splat import deposit
        return deposit(grad, grid, normalized=True)
    return grid_backward(fn, grad, image, grid, mode, padding, align, mask)[0]


def registration_loader(fn):
    """Only called for a standalone load statement with no consumed library path."""
    ext=getattr(torch.utils,"cpp_extension",None)
    active=_active.get()
    if active is None or ext is None or fn is not ext.load:
        return fn

    def register(name,sources,*,is_python_module,verbose=False,with_cuda=True):
        from pathlib import Path
        if (type(name) is not str or not re.fullmatch(r'[A-Za-z_]\w*',name)
                or type(sources) not in (list,tuple) or len(sources)!=2
                or not all(isinstance(p,(str,Path)) for p in sources)
                or type(verbose) is not bool or with_cuda is not True or is_python_module is not False):
            raise Unsupported("Expected a CUDA registration pair with default flags")
        files={Path(p).suffix:p for p in sources}
        if set(files)!={'.cu','.cpp'}:
            raise Unsupported("Expected one ATen schema file and one CUDA file")
        active.load_aten(files['.cu'],companion=files['.cpp'])
    return register


def load_extension(fn):
    ext = getattr(torch.utils, "cpp_extension", None)
    if _active.get() is not None and ext is not None:
        if fn is ext.load:
            from .extension_ops import load
            return load
        if fn is ext.load_inline:
            from .extension_ops import load_inline
            return load_inline
    return fn


def image_range(fn):
    from torchvision import utils
    if fn is not utils.save_image and fn is not utils.make_grid:
        return fn

    def call(*args, **kwargs):
        if "range" in kwargs and "value_range" not in kwargs:
            kwargs["value_range"] = kwargs.pop("range")
        return fn(*args, **kwargs)
    return call


def route(fn):
    """Only redirect actual Torch callables, even if a project name was rebound."""
    active = _active.get()
    if active is not None:
        if fn is getattr(torch, "_scaled_mm", None) and fn is not None:
            from .fp8 import scaled_mm
            return scaled_mm
        if not active.training and getattr(fn,"__module__",None)=="diffusers.quantizers.gguf.utils":
            from .gguf_blocks import adapter
            return adapter(fn)
        if fn is torch.load:
            return active.load
        if fn is torch.constant_pad_nd and not active.training:
            from .padding import constant_pad_nd
            return constant_pad_nd
        if fn is torch.nn.functional.pad and not active.training:
            from .padding import pad
            return pad
        if fn is sdpa_layout.SDPA:
            return sdpa_layout.checked
        if fn is torch.nn.functional.grid_sample:
            return active.grid_sample
        if fn is torch.hub.load_state_dict_from_url:
            return active.hub_load
        if fn is torch.cuda.Event:
            return active.event
        if fn is torch.cuda.stream:
            return active.stream
        if fn is torch.cuda.Stream:
            return active.new_stream
        if fn is torch.cuda.current_stream:
            return active.current_queue
        if fn is torch.cuda.default_stream:
            return active.default_queue
        if fn is torch.cuda.memory_allocated:
            return active.allocated
        if any(fn is f for f in (torch.cuda.memory_reserved, torch.cuda.max_memory_allocated,
                                 torch.cuda.max_memory_reserved,torch.cuda.memory_stats,
                                 torch.cuda.reset_peak_memory_stats)):
            return active.memory_counter(fn)
        if fn is torch.cuda.synchronize:
            return active.synchronize
        if fn is torch.cuda.empty_cache:
            return active.empty_cache
        if fn is torch.cuda.current_device:
            return active.current_device
        if fn is torch.cuda.ipc_collect:
            return active.ipc_collect
        if fn is torch.nn.DataParallel:
            return active.data_parallel
        if fn is torch.cuda.manual_seed or fn is torch.cuda.manual_seed_all:
            return active.cuda_seed
        if fn is torch.autocast or fn is torch.amp.autocast:
            return active.autocast
        if fn is torch.cuda.amp.autocast:
            return active.cuda_autocast
    return fn


def stable_topk(fn):
    """Opt-in stable ordering for direct torch.topk calls under the source root."""
    active = _active.get()
    if active is None or fn is not torch.topk:
        return fn

    def select(input, k, dim=-1, largest=True, sorted=True, *, out=None):
        if (not isinstance(input, torch.Tensor) or input.layout != torch.strided or out is not None
                or input.dtype not in (torch.float16, torch.float32, torch.bfloat16)
                or type(k) is not int or type(dim) is not int or type(largest) is not bool
                or type(sorted) is not bool or not -input.ndim <= dim < input.ndim
                or not 0 <= k <= input.size(dim) or input.device.type != active.device):
            raise Unsupported("Stable top-k expects a floating tensor on the selected device and no out buffer")
        idx = torch.argsort(input, dim=dim, descending=largest, stable=True).narrow(dim, 0, k).contiguous()
        active.counts["topk/stable"] += 1
        return torch.return_types.topk((input.gather(dim, idx), idx))
    return select


def graph_constructor(original, kind):
    active = _active.get()
    if active is None or active.device == "cuda" or original is not getattr(torch.cuda, kind):
        return original
    if active.device != "mps":
        raise Unsupported("Native graph replay requires MPS")
    from . import graph
    active.counts["cuda_graph/" + kind] += 1
    if kind == "CUDAGraph":
        from os import getenv
        from functools import partial
        backend = getenv("METALPORT_GRAPH_BACKEND", "mpsgraph")
        if backend != "mpsgraph":
            return partial(graph.CUDAGraph, backend=backend)
    if kind == "graph":
        from functools import partial
        return partial(graph.graph, extended=True)
    return getattr(graph, kind)


def single_replay_option(requested):
    active = _active.get()
    if active is None or active.device == "cuda":
        return requested
    if type(requested) is not bool:
        raise Unsupported("Expected a boolean CUDA graph option")
    return eager_graph_option(requested, False)


def eager_graph_option(requested, timing):
    if timing:
        raise Unsupported("CUDA event timing is unavailable for eager decoding")
    active = _active.get()
    if requested and active is not None:
        active.counts["cuda_graph/eager"] += 1
    return False


def use_accelerator(probe):
    active = _active.get()
    if active is not None and probe is torch.cuda.is_available:
        active.counts["device_choice"] += 1
        return active.device == "mps"
    return probe()


def select_device(probe, accelerator, fallback):
    active = _active.get()
    if active is not None and probe is torch.cuda.is_available:
        active.counts["device_choice"] += 1
        return active.device
    return accelerator if probe() else fallback


def compiler_adapter(fn):
    from .compiler.adapters import select
    return select(fn, _active.get())


def flash_device(value, *bindings):
    from . import attention
    if all(fn is getattr(attention, symbol) for fn, symbol in bindings):
        return kernel_device(value)
    return value.is_cuda


def kernel_device(value):
    state = _active.get()
    if state and state.device == 'mps' and isinstance(value, torch.Tensor) and value.is_mps:
        return True
    return value.is_cuda


def local_dlpack(fn, array):
    from . import cupy_ops
    if fn is torch.from_dlpack and type(array) is cupy_ops.ndarray:
        cupy_ops.record('cupy/local_dlpack')
        return cupy_ops._tensor(array)
    return fn(array.toDlpack())


def kernel_isinstance(fn,value,kind):
    state=_active.get()
    if fn is isinstance and state and state.device=='mps' and isinstance(value,torch.Tensor) and value.is_mps:
        for name,dtype in _LEGACY_TYPES.items():
            if kind is getattr(torch.cuda,name,None):
                return value.dtype==dtype
    return fn(value,kind)


def kernel_device_name():
    from .compiler.queues import session
    session()
    return torch.mps.get_name() if hasattr(torch.mps,'get_name') else 'Apple MPS'


class resident_owner:
    @property
    def ptr(self):
        from .compiler.queues import session
        if session() is not self.state:
            raise Unsupported("Stale tensor owner")
        return self

    def __init__(self,tensor):
        from .compiler.queues import session
        if type(tensor) is not torch.Tensor or not tensor.is_mps:
            raise Unsupported('Expected a resident MPS tensor')
        self.state=session()
        self.tensor=tensor


def checked_raw_kernel(fn):
    from .cupy_ops import RawKernel
    if type(fn) is not RawKernel:
        raise Unsupported("Expected a checked RawKernel launch")
    return fn


def resident_kernel(fn):
    """Preserve the queue and buffer ownership of a direct CuPy pointer call."""
    from .compiler.queues import session
    state=session()
    checked_raw_kernel(fn)

    def launch(*,grid,block,args,stream=None,shared_mem=0):
        if state is not session() or not torch.is_inference_mode_enabled():
            raise Unsupported('Expected the originating MPS inference session')
        if stream is not None:
            if (not isinstance(stream,tuple) or getattr(type(stream),'_fields',())!=('ptr',)
                    or len(stream)!=1 or stream[0] is not state.current_queue()):
                raise Unsupported('Expected the originating current stream')
        fn._prepare()
        if isinstance(fn.compiled,tuple):
            return fn(grid,block,tuple(resident_owner(v) for v in args),shared_mem=shared_mem)
        if fn.compiled is None or len(args)!=len(fn.compiled.parameters):
            raise Unsupported('Expected a typed source kernel')
        owners=[]
        for value,(role,_) in zip(args,fn.compiled.parameters):
            if role=='read' and type(value) is torch.nn.Parameter:
                value=value.detach()
            if type(value) is not torch.Tensor or not value.is_mps:
                raise Unsupported('Expected resident MPS tensor owners')
            owners.append(value)
        state.counts['cupy/resident_launch']+=1
        return fn(grid,block,tuple(owners),shared_mem=shared_mem)
    return launch


def project_extension(directory,name):
    from .runtime import record
    from .compiler.queues import session
    from .compiler.project import load_declared
    state=session()
    if not hasattr(state,'_declared_extensions'):
        state._declared_extensions={}
    key=(directory,name)
    if key not in state._declared_extensions:
        state._declared_extensions[key]=load_declared(state.root,directory,name)
        record("compiler/project_extension")
    return state._declared_extensions[key]


def typed_constructor(fn,kind):
    state=_active.get()
    if not state or state.device!='mps' or kind not in _LEGACY_TYPES or fn is not getattr(torch.cuda,kind,None):
        return fn

    def create(*args,**kwargs):
        if kwargs:
            raise Unsupported("Unexpected typed tensor constructor options")
        dtype=_LEGACY_TYPES[kind]
        if len(args)==1 and type(args[0]) is torch.Size:
            return torch.empty(args[0],dtype=dtype,device="mps")
        if len(args)==1 and type(args[0]) in (tuple,list):
            return torch.tensor(args[0],dtype=dtype,device="mps")
        if not all(type(v) is int and v>=0 for v in args):
            raise Unsupported("Expected dimensions or a sequence")
        return torch.empty(args or (0,),dtype=dtype,device="mps")
    return create



def distribution_version(get_distribution, name):
    """Fall back to literal setup metadata only for a loaded local extension."""
    import pkg_resources
    try:
        return get_distribution(name).version
    except pkg_resources.DistributionNotFound:
        state=_active.get()
        if state is None or get_distribution is not pkg_resources.get_distribution or type(name) is not str:
            raise
        from .compiler.project import declared_version
        versions=[declared_version(folder,name) for folder,key in getattr(state,"_declared_extensions",{})
                  if key==name or key.startswith(name+".")]
        if len(versions)==1 and versions[0]:
            return versions[0]
        raise


def vision_before(version,minor):
    from packaging.version import Version
    parsed=Version(version)
    return (parsed.major,parsed.minor)<(0,minor)


def kernel_device_index(array):
    from .cupy_ops import _tensor
    from .compiler.queues import session
    session()
    return _tensor(array).get_device()
