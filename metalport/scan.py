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
    if z is not None or not delta_softplus or return_last_state or D is None or delta_bias is None:
        raise Unsupported("Requires D, bias, softplus. No gate or last state")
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
