"""Inference helpers for repeated denoising with a fixed conditioning sequence."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from .runtime import Adapter, Unsupported, dispatch
from .spatial import _base


def load_block(template, get_tensor, prefix, device, dtype, *, fp8_specs=None, zero_buffers=()):
    """Materialize an independent, strict copy of a meta block from a lazy tensor reader.

    Declare FP8 weights by local name with (scale name, layout, block size).
    Both names are relative to prefix. Only explicitly named nonpersistent
    meta buffers can be initialized to zero. The template is never mutated.
    """
    if template.training or torch.is_grad_enabled():
        raise Unsupported("Expected an eval module and inference mode")
    if not dtype.is_floating_point:
        raise Unsupported("Use a floating point dtype")
    from .fp8 import load_scaled_weights
    if fp8_specs is None:
        fp8_specs = {}
    fields = template.state_dict()
    if not isinstance(fp8_specs, dict) or fp8_specs.keys() - fields.keys():
        raise Unsupported("FP8 declarations must name fields in the template")
    if (not isinstance(zero_buffers, (list, tuple))
            or any(not isinstance(k, str) for k in zero_buffers)
            or len(set(zero_buffers)) != len(zero_buffers)):
        raise Unsupported("Specify distinct nonpersistent buffer names")
    buffers = dict(template.named_buffers())
    if set(zero_buffers) != {k for k, v in buffers.items() if v.is_meta and k not in fields}:
        raise Unsupported("Explicitly declare every nonpersistent meta buffer for zero initialization")
    block = deepcopy(template)
    state = {}
    for key, param in block.state_dict().items():
        if not param.is_meta:
            raise Unsupported("Use meta tensors for the template")
        value = get_tensor(prefix + key)
        if value.shape != param.shape or value.is_floating_point() != param.is_floating_point():
            raise ValueError(f"Incompatible weight {prefix}{key}")
        if key in fp8_specs:
            spec = fp8_specs[key]
            if (not isinstance(spec, tuple) or len(spec) != 3 or not isinstance(spec[0], str)
                    or not spec[0] or spec[0] in fields):
                raise Unsupported("Expected a separate FP8 scale name, layout and tile size")
            scale = get_tensor(prefix + spec[0])
            state[key] = load_scaled_weights(
                {key: value, spec[0]: scale}, {key: spec}, device=device, dtype=dtype)[key]
        elif value.is_floating_point() and value.element_size() == 1:
            raise Unsupported("FP8 weights require explicit scaling metadata")
        else:
            state[key] = value.to(device=device, dtype=dtype if param.is_floating_point() else param.dtype)
    block.load_state_dict(state, strict=True, assign=True)
    for key in zero_buffers:
        path, _, name = key.rpartition(".")
        parent = block.get_submodule(path)
        buf = buffers[key]
        setattr(parent, name, torch.zeros_like(buf, device=device,
                                              dtype=dtype if buf.is_floating_point() else buf.dtype))
    if any(t.is_meta for t in block.buffers()):
        raise Unsupported("Non-persistent buffers must be initialized separately")
    return block


def static_kv(context, key, value, heads, norm_key=None):
    """Project one fixed context to BTHD once, for reuse across diffusion steps."""
    if torch.is_grad_enabled() or context.ndim != 3 or heads < 1:
        raise Unsupported("Expected a BTD context and positive head count in inference mode")
    k, v = key(context), value(context)
    if norm_key is not None:
        k = norm_key(k)
    if (k.shape != v.shape or k.ndim != 3 or k.shape[:2] != context.shape[:2]
            or k.shape[-1] % heads or k.dtype != v.dtype or k.device != v.device):
        raise Unsupported("Expected compatible key and value projections")
    return k.unflatten(-1, (heads, -1)), v.unflatten(-1, (heads, -1))


@lru_cache(maxsize=2)
def _shader(dtype):
    name = "half" if dtype == torch.float16 else "bfloat"
    return torch.mps.compile_shader(f"#define T {name}\n" + Path(__file__).with_suffix(".metal").read_text())


def _rotate(x, weight, cos, sin, eps):
    y = F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype)
    a, b = y.view(*x.shape[:2], -1, cos.shape[-1]).float().unflatten(-1, (-1,2)).unbind(-1)
    c, s = cos[..., ::2], sin[..., 1::2]
    return torch.stack((a*c-b*s, a*s+b*c), -1).reshape_as(x).to(x.dtype)


def _metal_rotate(x, weight, cos, sin, eps):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _shader(x.dtype).norm_rope(out, _base(x), _base(weight), _base(cos), _base(sin),
                               x.shape[1], x.shape[2], cos.shape[-1], eps,
                               threads=x.shape[0]*x.shape[1]*256, group_size=256)
    return out


def rms_rotary(x, weight, cos, sin, eps=1e-6):
    """Full-channel RMS normalization, then interleaved rotary pairs per head.
    Input [batch,tokens,channels], frequencies [1,tokens,1,head_width] FP32.
    """
    if (x.ndim != 3 or min(x.shape) < 1 or weight.shape != (x.shape[2],)
            or cos.ndim != 4 or cos.shape != sin.shape or cos.shape[:3] != (1,x.shape[1],1)
            or cos.shape[-1] <= 0 or cos.shape[-1]%2 or x.shape[-1]%cos.shape[-1]
            or any(v.device != x.device for v in (weight,cos,sin))
            or weight.dtype != x.dtype or cos.dtype != torch.float32 or sin.dtype != torch.float32
            or x.dtype not in (torch.float32,torch.bfloat16,torch.float16)
            or not 0 < eps < float("inf") or x.numel() >= 2**31 or x.shape[0]*x.shape[1]>=2**24):
        raise Unsupported("Invalid RMS normalization or rotary embedding contract")
    fast = x.device.type=="mps" and x.dtype != torch.float32
    adapter = Adapter("metal",_metal_rotate) if fast else Adapter("torch",_rotate)
    return dispatch("rms_rotary",adapter,x,weight,cos,sin,float(eps))


def tile_axis(length, limit, overlap):
    """Cover an axis with equal-width tiles, minimizing excess overlap and count."""
    if any(type(v) is not int for v in (length,limit,overlap)) or length<1 or not 0<=overlap<limit:
        raise ValueError("Expected a positive length and tile limit greater than overlap")
    if length<=limit:
        return length,[0]
    stride = limit-overlap
    gaps = (length-limit+stride-1)//stride
    width = (length+gaps*overlap+gaps)//(gaps+1)
    return width,[i*(length-width)//gaps for i in range(gaps+1)]


def video_attention(q, k, v, score_budget=512 << 20):
    """Dense, noncausal BTHD attention. Bound each call's logical FP32 score volume.

    All queries see every key. This bounds the size of a potential score matrix,
    not total device memory. Fused backends may use less workspace.
    """
    from .attention import flash_attn_func
    if (q.ndim != 4 or k.ndim != 4 or type(score_budget) is not int or score_budget <= 0
            or min(*q.shape,*k.shape)<1):
        raise Unsupported("Expected BTHD query and key tensors and a positive score budget")
    rows = score_budget // (4*q.shape[0]*q.shape[2]*k.shape[1])
    if not rows:
        raise Unsupported("Budget smaller than one attention row")
    if rows >= q.shape[1]:
        return flash_attn_func(q,k,v)
    result = torch.empty_like(q,memory_format=torch.contiguous_format)
    for start in range(0,q.shape[1],rows):
        part = q[:,start:start+rows]
        result[:,start:start+rows].copy_(flash_attn_func(part,k,v))
    return result


class TemporalConv(torch.nn.Module):
    """Inference-only, ungrouped causal 3D convolution using channels-last 2D windows.

    Input [B,C,T,H,W]. Cache contains the most recent raw input frames and
    replaces left zero padding. Stride in time is one. Dilation is unsupported.
    """
    def __init__(self, conv):
        super().__init__()
        if (not isinstance(conv,torch.nn.Conv3d) or conv.groups!=1 or conv.training
                or conv.stride != (1,1,1) or conv.dilation != (1,1,1)
                or conv.padding_mode != "zeros" or conv.padding != (0,0,0)
                or any(k%2==0 for k in conv.kernel_size[1:])):
            raise Unsupported("Expected an eval, unit-stride, zero external padding Conv3d")
        self.kt, kh, kw = conv.kernel_size
        self.pad = (kh//2,kw//2)
        self.channels = conv.in_channels
        self.register_buffer("kernel",conv.weight.detach().flatten(1,2).contiguous(
            memory_format=torch.channels_last))
        self.register_buffer("bias",None if conv.bias is None else conv.bias.detach())

    def forward(self, x, cache_x=None):
        if (x.ndim!=5 or min(x.shape)<1 or x.shape[1]!=self.channels
                or x.device!=self.kernel.device or x.dtype!=self.kernel.dtype):
            raise Unsupported("Incompatible BCTHW input")
        if cache_x is not None and (cache_x.ndim!=5 or cache_x.shape[2]>=self.kt
                or cache_x.shape[:2]+cache_x.shape[3:]!=x.shape[:2]+x.shape[3:]
                or cache_x.device!=x.device or cache_x.dtype!=x.dtype):
            raise Unsupported("Incompatible frame cache")
        return dispatch("temporal_conv3d",Adapter("conv2d",self._apply_windows),x,cache_x,
                        output_shape=(x.shape[0],len(self.kernel),*x.shape[2:]))

    def _apply_windows(self, x, cache):
        b,c,t,h,w = x.shape
        if cache is not None:
            x = torch.cat((cache,x),dim=2)
        left = self.kt-1-(x.shape[2]-t)
        if left:
            x = torch.cat((x.new_zeros((b,c,left,h,w)),x), dim=2)
        windows = x.unfold(2,self.kt,1).permute(0,2,3,4,1,5)
        nhwc = windows.contiguous().view(b*t,h,w,c*self.kt)
        y = F.conv2d(nhwc.permute(0,3,1,2),self.kernel,self.bias,padding=self.pad)
        return y.reshape(b,t,-1,h,w).transpose(1,2)
