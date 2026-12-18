"""E4M3FN and E5M2 storage for inference. FP8 storage with FP32 products on Metal."""
from functools import lru_cache
from pathlib import Path

import torch

from .runtime import Unsupported, record, _active
from .spatial import _base

_FP8 = torch.float8_e4m3fn
_FORMATS = {_FP8:"e4m3", torch.float8_e5m2:"e5m2"}
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


@lru_cache(maxsize=1)
def _library():
    # Match the installed Torch cast at overflow. E4M3FN changed from
    # NaN to finite saturation on newer builds, including for infinity.
    overflow = torch.tensor([465.0], device="cpu").to(_FP8).view(torch.uint8).item()
    if overflow not in (126, 127):
        raise Unsupported("Unknown E4M3FN overflow behavior")
    source = Path(__file__).with_suffix(".metal").read_text()
    return torch.mps.compile_shader(f"#define MP_E4_OVERFLOW {overflow}u\n" + source)


def _check(*args):
    device = args[0].device
    state = _active.get()
    if torch.is_grad_enabled() or device.type not in ("mps", "cpu"):
        raise Unsupported("Block FP8 requires inference mode on MPS or CPU")
    if state and device.type != state[0].type:
        raise Unsupported("FP8 inputs must be on the selected device")
    for x in args:
        if (x.device != device or not x.is_contiguous() or x.is_neg() or
                not 0 < x.numel() < 2**31):
            raise Unsupported("Expected contiguous nonempty FP8 operands on one device")


def encode(x, dtype=_FP8, *, saturate=False):
    """Cast FP32 using Torch rounding, or explicitly saturate to finite bounds."""
    _check(x)
    if x.dtype != torch.float32 or dtype not in _FORMATS or type(saturate) is not bool:
        raise Unsupported("Expected FP32 input, E4M3FN or E5M2 output and a boolean saturation policy")
    if saturate:
        high = torch.finfo(dtype).max
        x = torch.where(x.isnan(), x, x.clamp(-high,high))
    if x.is_cpu:
        return x.to(dtype)
    out = torch.empty_like(x, dtype=torch.uint8)
    fmt = _FORMATS[dtype]
    getattr(_library(), "pack_"+fmt)(out, _base(x), threads=x.numel())
    record(fmt+".pack/metal")
    return out.view(dtype)


def decode(x):
    _check(x)
    if x.dtype not in _FORMATS:
        raise Unsupported("Expected E4M3FN or E5M2 storage")
    if x.is_cpu:
        return x.float()
    out = torch.empty_like(x, dtype=torch.float32)
    fmt = _FORMATS[x.dtype]
    getattr(_library(), "unpack_"+fmt)(out, _base(x.view(torch.uint8)), threads=x.numel())
    record(fmt+".unpack/metal")
    return out


def scaled_weight(x, scale, *, layout, dtype=torch.float32, block_size=128, block_offset=(0,0)):
    """Decode a matrix using explicit multiplicative FP32 scales on the same device."""
    _check(x,scale)
    if x.ndim!=2 or x.dtype not in _FORMATS or scale.dtype!=torch.float32 or dtype not in _FLOATS:
        raise Unsupported("Expected an FP8 matrix, FP32 scales and supported floating output")
    m,n = x.shape
    _block(block_size)
    # Position of the first element within the first local scale tile.
    if (not isinstance(block_offset,tuple) or len(block_offset)!=2
            or any(type(i) is not int or not 0<=i<block_size for i in block_offset)
            or (layout!="block" and block_offset!=(0,0))):
        raise Unsupported("Expected in-block row and column offsets for block scaling")
    ro,co=block_offset
    shapes = {"tensor":(), "row":(m,1), "column":(1,n),
              "block":((ro+m+block_size-1)//block_size,(co+n+block_size-1)//block_size)}
    if layout not in shapes or scale.shape!=shapes[layout]:
        raise Unsupported("Scale shape does not match the declared layout")
    values = decode(x)
    if layout=="block":
        if ro==co==0 and m%block_size==n%block_size==0:
            values.view(scale.size(0),block_size,scale.size(1),block_size).mul_(scale[:,None,:,None])
        else:
            cols=torch.arange(co,co+n,device=x.device)//block_size
            for start in range(0,m,max(1,(1<<20)//n)):
                section = values[start:start+max(1,(1<<20)//n)]
                rows = torch.arange(ro+start,ro+start+len(section),device=x.device)//block_size
                section.mul_(scale[rows[:,None],cols[None,:]])
    else:
        values.mul_(scale)
    record("fp8.scaled_weight/"+layout)
    return values.to(dtype)


def load_scaled_weights(state, specs, *, device, dtype=torch.float32, block_offsets=None):
    """Decode explicitly paired CPU checkpoint tensors. Never infer scaling conventions."""
    device = torch.device(device)
    if device.type not in ("mps","cpu") or device.index not in (None,0) or dtype not in _FLOATS:
        raise Unsupported("Expected CPU or MPS and a supported output type")
    if not specs or not isinstance(specs,dict):
        raise Unsupported("Provide a map from weight names to (scale name, layout, block size)")
    if block_offsets is None:
        block_offsets={}
    if not isinstance(block_offsets,dict) or block_offsets.keys()-specs.keys():
        raise Unsupported("Offsets must refer to declared weights")
    result = {}
    for key,spec in specs.items():
        if (not isinstance(spec,tuple) or len(spec)!=3 or key not in state or spec[0] not in state):
            raise Unsupported("Missing checkpoint weight, paired scale or layout declaration")
        scale_key,layout,block_size = spec
        x,s = state[key],state[scale_key]
        if (not all(isinstance(t,torch.Tensor) and t.device.type=="cpu" and t.layout==torch.strided
                    and t.is_contiguous() for t in (x,s)) or x.dtype not in _FORMATS or
                s.dtype!=torch.float32 or not (s.isfinite() & (s>0)).all()):
            raise Unsupported("Use contiguous CPU FP8 weights with finite positive FP32 scales")
        # Check payloads on the host before upload. E5M2 also reserves infinities.
        codes = x.view(torch.uint8) & 127
        if (codes >= (127 if x.dtype==_FP8 else 124)).any():
            raise Unsupported("Nonfinite FP8 checkpoint weights")
        data = x.view(torch.uint8).to(device).view(x.dtype)
        decoded = scaled_weight(data,s.to(device),layout=layout,dtype=dtype,block_size=block_size,
                                block_offset=block_offsets.get(key,(0,0)))
        if not decoded.isfinite().all():
            raise Unsupported("Decoded weights exceed the output dtype range")
        result[key] = decoded
    return result


def _block(size):
    if type(size) is not int or not 1 <= size <= 65536 or size & (size - 1):
        raise Unsupported("Expected power-of-two block size up to 65536")


def act_quant(x, block_size=128, scale_fmt=None):
    _check(x)
    _block(block_size)
    if (x.ndim < 1 or x.dtype not in _FLOATS or x.size(-1) % block_size or
            scale_fmt not in (None, "ue8m0")):
        raise Unsupported("Expected complete floating-point blocks and FP32 or ue8m0 scales")
    rows = x.float().view(-1, block_size)
    scales = rows.abs().amax(-1).clamp_min(1e-4) / 448.0
    if scale_fmt == "ue8m0":
        scales = scales.log2().ceil().exp2()
    result = encode((rows / scales[:, None]).view_as(x))
    return result, scales.view(*x.shape[:-1], x.shape[-1] // block_size)


def _weight(x, s, block_size):
    _block(block_size)
    _check(x, s)
    if (x.ndim != 2 or x.dtype != _FP8 or s.dtype != torch.float32 or
            s.shape != tuple((n + block_size - 1) // block_size for n in x.shape)):
        raise Unsupported("Expected E4M3FN matrix with one FP32 scale per square tile")
    if torch.get_default_dtype() not in _FLOATS:
        raise Unsupported("Unsupported default output dtype")


def weight_dequant(x, s, block_size=128):
    _weight(x, s, block_size)
    m, n = x.shape
    values = decode(x)
    if m % block_size == n % block_size == 0:
        values.view(s.shape[0], block_size, s.shape[1], block_size).mul_(s[:, None, :, None])
    else:
        # Use bounded indices even when a matrix is much smaller than one tile.
        i = torch.arange(m, device=s.device) // block_size
        j = torch.arange(n, device=s.device) // block_size
        values.mul_(s[i[:, None], j[None, :]])
    record("fp8.weight_dequant/torch")
    return values.to(torch.get_default_dtype())


def fp8_gemm(a, a_s, b, b_s):
    _weight(b, b_s, 128)
    _check(a, a_s, b, b_s)
    n, k = b.shape
    blocks = (k + 127) // 128
    if (not a.ndim or a.size(-1) != k or a.dtype != _FP8 or a_s.dtype != torch.float32
            or a_s.shape != (*a.shape[:-1], blocks)):
        raise Unsupported("Expected matching E4M3FN activations and per-row K-block scales")
    x = decode(a).view(-1, k)
    left = a_s.view(-1, blocks)
    right = b_s.repeat_interleave(128, 0)[:n]
    out = x.new_zeros(x.shape[0], n)
    # Preserve the per-tile scale order. Never allocate a blocks x M x N product.
    # Keep a decoded weight chunk to about 32 MiB or one output row.
    chunk = max(1, (8 * 1024**2) // k)
    for start in range(0, n, chunk):
        rows = slice(start, min(n, start + chunk))
        w = decode(b[rows])
        for i in range(blocks):
            part = slice(128*i, 128*(i+1))
            dot = x[:, part] @ w[:, part].T
            out[:, rows].add_(dot * left[:, i, None] * right[None, rows, i])
        del w
    record("fp8.gemm/block_fp32")
    return out.reshape(*a.shape[:-1], n).to(torch.get_default_dtype())


def scaled_mm(self, mat2, scale_a, scale_b, bias=None, scale_result=None,
              out_dtype=None, use_fast_accum=False):
    """Explicit FP8 arithmetic emulation with FP32 dot products and post-scaling."""
    a=self
    if (not all(isinstance(t,torch.Tensor) and t.layout==torch.strided
                for t in (a,mat2,scale_a,scale_b)) or a.ndim!=2 or mat2.ndim!=2
            or a.shape[1]!=mat2.shape[0] or a.dtype not in _FORMATS or mat2.dtype not in _FORMATS
            or scale_result is not None or out_dtype not in _FLOATS or use_fast_accum is not False):
        raise Unsupported("Expected FP8 matrix operands, explicit floating output and FP32 accumulation")
    weight=mat2.T
    _check(a,weight,scale_a,scale_b)
    m,n=a.size(0),mat2.size(1)
    if (scale_a.dtype!=torch.float32 or scale_b.dtype!=torch.float32 or
            not ((scale_a.numel()==scale_b.numel()==1 and max(scale_a.ndim,scale_b.ndim)<=2)
                 or (scale_a.shape==(m,1) and scale_b.shape==(1,n)))):
        raise Unsupported("Expected scalar FP32 scales or one scale per input row and output column")
    if bias is not None:
        if (not isinstance(bias,torch.Tensor) or bias.shape!=(n,) or bias.dtype!=out_dtype
                or bias.layout!=torch.strided):
            raise Unsupported("Expected one bias per output column at the declared output precision")
        _check(a,bias)
    if torch.is_autocast_enabled(a.device.type):
        raise Unsupported("FP8 arithmetic requires autocast disabled for the FP32 dot product")
    out=decode(a) @ decode(weight).T
    out.mul_(scale_a).mul_(scale_b)
    if bias is not None:
        out.add_(bias)
    record("fp8.scaled_mm/emulated")
    return out.to(out_dtype)
