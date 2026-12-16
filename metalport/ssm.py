"""Inference equivalents for fused add/normalization and single-head state updates."""
import torch
from torch import nn
from torch.nn import functional as F

from .runtime import Unsupported, record
from .recurrent import gated_scan


def _check(x, *others, norm=False):
    allowed = (torch.float16,torch.float32,torch.bfloat16) if norm else (torch.float16,torch.float32)
    if (torch.is_grad_enabled() or x.device.type not in ("mps", "cpu")
            or any(t.device != x.device or t.dtype not in allowed
                   for t in (x, *others) if t is not None)):
        raise Unsupported("Requires supported floating tensors on one inference device")


def layer_norm_fn(x, weight, bias, residual=None, eps=1e-6, prenorm=False,
                  residual_in_fp32=False, is_rms_norm=False):
    _check(x, weight, bias, residual, norm=True)
    if any(t is not None and t.dtype==torch.bfloat16 for t in (x,weight,bias,residual)):
        record("norm/bf16_to_fp32")
    if (not x.ndim or weight.shape != (x.shape[-1],) or (bias is not None and bias.shape != weight.shape)
            or (residual is not None and residual.shape != x.shape)):
        raise Unsupported("Expected a last-axis affine vector and matching residual")
    summed = x.float() if residual is None else x.float() + residual.float()
    if is_rms_norm:
        out = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + eps)
        out = out * weight.float()
        if bias is not None:
            out = out + bias.float()
    else:
        out = F.layer_norm(summed, weight.shape, weight.float(), None if bias is None else bias.float(), eps)
    record("rms_norm/torch" if is_rms_norm else "layer_norm/torch")
    out = out.to(x.dtype)
    if not prenorm:
        return out
    dtype = residual.dtype if residual is not None else (torch.float32 if residual_in_fp32 else x.dtype)
    return out, summed.to(dtype)


def rms_norm_fn(x, weight, bias, residual=None, prenorm=False, residual_in_fp32=False, eps=1e-6):
    return layer_norm_fn(x, weight, bias, residual, eps, prenorm, residual_in_fp32, True)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.register_parameter("bias", None)

    def forward(self, x, residual=None, prenorm=False, residual_in_fp32=False):
        return rms_norm_fn(x, self.weight, self.bias, residual, prenorm, residual_in_fp32, self.eps)


def scan_gated(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state):
    _check(u, delta, A, B, C, D, z, delta_bias)
    if (u.ndim != 3 or delta.shape != u.shape or z.shape != u.shape or B.ndim != 3 or C.shape != B.shape
            or D is None or delta_bias is None or delta_bias.shape != (u.shape[1],) or not delta_softplus):
        raise Unsupported("Gated scan needs BDL inputs, BSL coefficients, D, delta bias and softplus")
    steps = delta.float().transpose(1, 2) + delta_bias.float()
    y, last = gated_scan(u.float().transpose(1, 2), steps, A.float(), B.float().transpose(1, 2),
                         C.float().transpose(1, 2), D.float(), z.float().transpose(1, 2))
    record("gated_scan/metal" if u.is_mps else "gated_scan/torch")
    y = y.to(u.dtype).transpose(1, 2).contiguous()
    return (y, last) if return_last_state else y


def selective_state_update(state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False):
    if (x.ndim==3 or (state.ndim>0 and state.shape[-1]>32) or z is None or D is None
            or dt_bias is None or not dt_softplus or x.dtype==torch.bfloat16):
        from .state_scan import update
        return update(state,x,dt,A,B,C,D,z,dt_bias,dt_softplus)
    _check(x, state, dt, A, B, C, D, z, dt_bias)
    if (x.ndim != 2 or state.ndim != 3 or state.shape[:2] != x.shape or dt.shape != x.shape
            or B.shape != (x.shape[0], state.shape[-1]) or C.shape != B.shape or A.shape != state.shape[1:]
            or z is None or z.shape != x.shape or D is None or D.shape != (x.shape[1],)
            or dt_bias is None or dt_bias.shape != D.shape or not dt_softplus):
        raise Unsupported("Expected a single-head gated softplus update with skip and bias")
    steps = dt.float() + dt_bias.float()
    out, next_state = gated_scan(x.float()[:, None], steps[:, None], A.float(), B.float()[:, None],
                                 C.float()[:, None], D.float(), z.float()[:, None], state.float())
    state.copy_(next_state)
    record("state_update/metal" if x.is_mps else "state_update/torch")
    return out[:, 0].to(x.dtype)
