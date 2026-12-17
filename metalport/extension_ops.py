"""Inference replacements for reviewed C++/CUDA source pairs loaded by PyTorch."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .extensions import SAMPLER_PAIR
from .runtime import Adapter, Unsupported, dispatch, record


def _activate(x, bias, act, alpha, scale):
    if bias.numel():
        x = x + bias.reshape(1, -1, *([1] * (x.ndim - 2)))
    if act == 3:
        x = F.leaky_relu(x, alpha)
    return x * scale


def fused_bias_act(x, bias, ref, act, grad, alpha, scale):
    if (grad != 0 or act not in (1, 3) or ref.numel() or x.ndim < 2 or
            x.dtype not in (torch.float16, torch.float32) or
            bias.device != x.device or bias.dtype != x.dtype or
            (bias.numel() and bias.shape != (x.shape[1],))):
        raise Unsupported("Expected forward linear or leaky ReLU with optional channel bias")
    return dispatch("fused_bias_act", Adapter("torch", _activate), x, bias, act, alpha, scale)


def _filter(x, kernel, ux, uy, dx, dy, left, right, top, bottom):
    # The extension receives NHWC. Filter each plane independently.
    b, h, w, c = x.shape
    src = x.permute(0, 3, 1, 2).reshape(b*c, 1, h, w)
    if (ux, uy) != (1, 1):
        expanded = src.new_zeros(b*c, 1, h*uy, w*ux)
        expanded[:, :, ::uy, ::ux] = src
        src = expanded
    src = F.pad(src, (left, right, top, bottom))
    y = F.conv2d(src, kernel.flip((0, 1))[None, None], stride=(dy, dx))
    return y.reshape(b, c, *y.shape[-2:]).permute(0, 2, 3, 1).contiguous()


def upfirdn2d(x, kernel, ux, uy, dx, dy, left, right, top, bottom):
    if (x.ndim != 4 or kernel.ndim != 2 or min(x.shape + kernel.shape) < 1 or
            kernel.device != x.device or x.dtype != kernel.dtype or
            x.dtype not in (torch.float16, torch.float32) or
            any(type(v) is not int for v in (ux, uy, dx, dy, left, right, top, bottom)) or
            min(ux, uy, dx, dy) < 1):
        raise Unsupported("Expected NHWC values, a 2D FIR kernel and positive integer rates")
    b, h, w, c = x.shape
    oh = (h*uy + top + bottom - kernel.shape[0]) // dy + 1
    ow = (w*ux + left + right - kernel.shape[1]) // dx + 1
    if min(oh, ow) < 1:
        raise Unsupported("Empty filtered image")
    return dispatch("upfirdn2d", Adapter("torch", _filter), x, kernel, ux, uy, dx, dy,
                    left, right, top, bottom, output_shape=(b, oh, ow, c))


_PAIRS = {
    ("e1053d9fb0bfe557fc22c21c4c2d978dc2e273eb597b746474f482d55c41eee8",
     "64b950b47fb8742698371c831187159d1d1113d116ec57340d1265f594f3c6a2"): fused_bias_act,
    ("b6b3da2c18fc4c6f46a6847d386718358609f991347cdcf2989e8b81ed38642e",
     "4c43deaf12375ff43b7ecce3eff5b1bc00a7742857f3f75b497693644e0964e5"): upfirdn2d,
}


def _resolve(key):
    if key == SAMPLER_PAIR:
        from . import corr_sample
        record("cpp_extension/corr_sample1d")
        return SimpleNamespace(forward=corr_sample.forward,backward=corr_sample.backward)
    op = _PAIRS.get(key)
    if op is not None:
        record("cpp_extension/" + op.__name__)
        return SimpleNamespace(**{op.__name__: op})
    raise Unsupported("Unrecognized CUDA extension sources")


def load_inline(name, cpp_sources, cuda_sources=None, *args, **kwargs):
    if cuda_sources is None:
        from torch.utils.cpp_extension import load_inline as original
        return original(name,cpp_sources,cuda_sources,*args,**kwargs)
    from ._compiler_state import enabled
    if not args and kwargs.get("functions") is not None:
        return _binding(cpp_sources,cuda_sources,kwargs.pop("functions"),kwargs)
    if not args and enabled() and type(cpp_sources) is str and type(cuda_sources) is str:
        key=(sha256(cpp_sources.encode()).hexdigest(),sha256(cuda_sources.encode()).hexdigest())
        if key not in _PAIRS and key!=SAMPLER_PAIR:
            from .compiler.extension import resolve
            return resolve(cpp_sources,cuda_sources,None,kwargs)
    if args or kwargs.keys()-{"verbose","functions"}:
        raise Unsupported("An inline extension requires a reviewed binding and default compile options")
    def digest(source):
        if isinstance(source,(tuple,list)) and len(source)==1:
            source = source[0]
        if not isinstance(source,str):
            raise Unsupported("Expected one inline translation unit per language")
        return sha256(source.encode()).hexdigest()
    return _resolve((digest(cpp_sources),digest(cuda_sources)))


def load(name, sources, *args, **kwargs):
    from torch.utils.cpp_extension import load as original
    paths = [sources] if isinstance(sources, (str, Path)) else sources
    if not any(str(p).endswith(".cu") for p in paths):
        return original(name, sources, *args, **kwargs)
    from ._compiler_state import enabled
    def local_source(path,text):
        if enabled() and '#' in text:
            from .compiler.headers import expand
            return expand(path,text)
        return text
    safe_options = not args and not kwargs.keys()-{"verbose","extra_cflags","extra_cuda_cflags"}
    if not args and enabled() and (sum(Path(p).suffix==".cpp" for p in paths)>1
                                    or "extra_include_paths" in kwargs):
        from .compiler.project import resolve_project
        return resolve_project(paths,kwargs)
    if safe_options and 3 <= len(paths) <= 9:
        from .cuda_binding import require
        paths = [Path(p) for p in paths]
        cpp = [p for p in paths if p.suffix == ".cpp"]
        cuda = [p for p in paths if p.suffix == ".cu"]
        require(len(cpp) == 1 and len(cuda) == len(paths)-1)
        require(len({p.resolve() for p in paths}) == len(paths))
        require(len({p.stem for p in cuda}) == len(cuda))
        def read_unit(path):
            require(path.is_file() and path.stat().st_size <= 16384)
            data = path.read_bytes()
            require(len(data) <= 16384 and data.isascii())
            return local_source(path,data.decode("ascii"))
        return _binding(read_unit(cpp[0]), [read_unit(p) for p in cuda],None,kwargs,multi=True)
    if safe_options and enabled() and len(paths)==2 and any(Path(p).stat().st_size>16384 for p in paths):
        from .compiler.project import resolve_project
        return resolve_project(paths,kwargs)
    if safe_options and len(paths)==2:
        if [Path(p).suffix for p in paths]==[".cu",".cpp"]:
            paths=paths[::-1]
        units=[Path(p).read_bytes() for p in paths]
        if enabled() and any(b"::class_" in data for data in units):
            from .compiler.project import resolve_project
            return resolve_project(paths,kwargs)
        key=tuple(sha256(data).hexdigest() for data in units)
        if key in _PAIRS or key==SAMPLER_PAIR:
            if kwargs.keys()-{"verbose"}:
                raise Unsupported("Unexpected options for a reviewed CUDA extension")
            return _resolve(key)
        if (Path(paths[0]).suffix==".cpp" and Path(paths[1]).suffix==".cu"
                and all(len(data)<=16384 and (data.isascii() or enabled()) for data in units)):
            return _binding(local_source(paths[0],units[0].decode()),local_source(paths[1],units[1].decode()),None,kwargs)
    raise Unsupported("Unrecognized CUDA extension sources or build options")


def _binding(cpp,cu,functions,options,*,multi=False):
    from ._compiler_state import enabled
    from .cuda_binding import resolve,resolve_files
    if enabled():
        from .compiler.extension import resolve as compile_wrapper
        try:
            return compile_wrapper(cpp,cu,functions,options)
        except Unsupported as exc:
            # Keep older reviewed adapters usable for programs outside the compiler ABI.
            try:
                return resolve_files(cpp,cu,options) if multi else resolve(cpp,cu,functions,options)
            except Unsupported:
                raise exc from None
    return resolve_files(cpp,cu,options) if multi else resolve(cpp,cu,functions,options)
