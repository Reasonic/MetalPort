"""Grouped Mamba selective scan with cached shape-specialized Metal variants."""
from functools import lru_cache
from pathlib import Path
import torch
from .runtime import Adapter, Unsupported, dispatch


@lru_cache(maxsize=32)
def shader(channels, groups, states):
    header = (f"#define CHANNELS {channels}u\n#define PER_GROUP {channels//groups}u\n"
              f"#define STATES {states}u\n")
    return torch.mps.compile_shader(header + Path(__file__).with_suffix(".metal").read_text())


def reference(u, delta, A, B, C, D, bias):
    n, groups, states, length = B.shape
    per_group = u.shape[1] // groups
    dt = torch.nn.functional.softplus(delta + bias[:, None])
    h = u.new_zeros(n, groups, per_group, states)
    y = torch.empty_like(u)
    for i in range(length):
        step = dt[..., i].reshape(n, groups, per_group, 1)
        x = u[..., i].reshape(n, groups, per_group, 1)
        h = torch.exp(step * A.reshape(groups, per_group, states)) * h + step * B[:, :, None, :, i] * x
        y[..., i] = (h * C[:, :, None, :, i]).sum(-1).flatten(1) + D * u[..., i]
    return y


def _metal(u, delta, A, B, C, D, bias):
    n, d, length = u.shape
    inputs = (u, delta, A, B, C, D, bias)
    out = torch.empty_like(u, memory_format=torch.contiguous_format)
    shader(d, B.shape[1], A.shape[1]).scan4(
        out, *(x.contiguous() for x in inputs), length,
        threads=n*d*32, group_size=128 if n*d % 4 == 0 else 32)
    return out


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                      delta_softplus=False, return_last_state=False):
    if (A.ndim==2 and (A.shape[1]>32 or D is None or delta_bias is None or not delta_softplus
            or (z is None and return_last_state) or (z is not None and B.ndim==4)
            or u.dtype==torch.bfloat16)):
        from .state_scan import scan1
        return scan1(u,delta,A,B,C,D,z,delta_bias,delta_softplus,return_last_state)
    if z is not None:
        from .ssm import scan_gated
        return scan_gated(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)
    if not delta_softplus or return_last_state or D is None or delta_bias is None:
        raise Unsupported("Requires D, bias, softplus. No gate or last state")
    # One input-dependent state vector shared by all channels is one
    # group. A singleton view preserves the layout and avoids expansion.
    if B.ndim == C.ndim == 3:
        B, C = B.unsqueeze(1), C.unsqueeze(1)
    if u.ndim != 3 or B.ndim != 4 or A.ndim != 2:
        raise Unsupported("Expected u[N,D,L], A[D,S], B/C[N,G,S,L]")
    n, d, length = u.shape
    groups, states = B.shape[1:3]
    inputs = (u, delta, A, B, C, D, delta_bias)
    if (min(n,d,length,groups,states) < 1 or states > 32 or d % groups
            or n*d*32 >= 2**32 or any(x.numel() >= 2**31 for x in inputs)
            or delta.shape != u.shape or A.shape != (d, states)
            or B.shape != (n, groups, states, length) or C.shape != B.shape
            or D.shape != (d,) or delta_bias.shape != D.shape
            or u.device.type not in {"cpu", "mps"}
            or any(x.dtype != torch.float32 or x.device != u.device for x in inputs)):
        raise Unsupported("Expected grouped FP32 scan, 1–32 states, same device, groups divide D")
    adapter = Adapter("serial", reference) if u.device.type == "cpu" else Adapter("metal", _metal)
    return dispatch("selective_scan_fn", adapter, *inputs)


def selective_scan_ref(u, *args, **kwargs):
    """Explicit serial reference. Keep transfers under caller control."""
    if u.device.type != "cpu":
        raise Unsupported("Reference scan requires CPU tensors")
    return selective_scan_fn(u, *args, **kwargs)


def mamba_inner_fn(xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
                   out_proj_weight, out_proj_bias, A, B=None, C=None, D=None,
                   delta_bias=None, B_proj_bias=None, C_proj_bias=None, delta_softplus=True):
    """Real-valued, input-dependent B/C, causal depthwise convolution and gated scan."""
    from torch.nn import functional as F
    from .ssm import _check
    _check(xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight, out_proj_weight,
           out_proj_bias, A, D, delta_bias)
    if (xz.ndim != 3 or xz.shape[1] % 2 or conv1d_weight.shape[:2] != (xz.shape[1]//2, 1)
            or any(t is not None for t in (B, C, B_proj_bias, C_proj_bias))):
        raise Unsupported("Requires packed X/Z and input-dependent B/C without projection bias")
    x, z = xz.chunk(2, 1)
    x = F.silu(F.conv1d(x, conv1d_weight, conv1d_bias, padding=conv1d_weight.size(-1)-1,
                        groups=x.size(1))[..., :x.size(-1)])
    packed = F.linear(x.transpose(1, 2), x_proj_weight)
    dt, b, c = packed.split([delta_proj_weight.size(1), A.size(1), A.size(1)], -1)
    dt = F.linear(dt, delta_proj_weight)
    y = selective_scan_fn(x, dt.transpose(1, 2), A, b.transpose(1, 2), c.transpose(1, 2),
                          D, z, delta_bias, delta_softplus)
    return F.linear(y.transpose(1, 2), out_proj_weight, out_proj_bias)
