"""Depthwise causal convolution for direct causal_conv1d imports."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .runtime import Unsupported, record

_FLOAT = (torch.float32, torch.float16, torch.bfloat16)


def _packed_offsets(cu_seqlens, tokens, device):
    """Validate once and use a private copy for indexing and Metal launches."""
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.device != device
        or cu_seqlens.dtype != torch.int32
        or cu_seqlens.ndim != 1
        or cu_seqlens.layout != torch.strided
        or not 2 <= cu_seqlens.numel() <= tokens + 1
        or tokens >= 2**31
    ):
        raise Unsupported(
            "Expected packed int32 sequence boundaries on the input device"
        )
    bounds = cu_seqlens.tolist()
    if (
        bounds[0] != 0
        or bounds[-1] != tokens
        or any(i >= j for i, j in zip(bounds, bounds[1:]))
    ):
        raise Unsupported(
            "Packed sequences must be nonempty and exactly cover the tokens"
        )
    return bounds


def causal_conv1d_varlen_states(x, cu_seqlens, state_len):
    """Extract left-padded histories without reading across packed boundaries."""
    if (
        x.ndim != 2
        or not x.numel()
        or x.device.type not in ("mps", "cpu")
        or x.dtype not in _FLOAT
        or type(state_len) is not int
        or state_len <= 0
    ):
        raise Unsupported("Expected token-major features and a positive history length")
    bounds = _packed_offsets(cu_seqlens, x.shape[0], x.device)
    if (len(bounds) - 1) * state_len * x.shape[1] >= 2**31:
        raise Unsupported("Packed convolution history exceeds indexing limit")
    offsets = torch.tensor(bounds, dtype=torch.long, device=x.device)
    positions = offsets[1:, None] + torch.arange(
        -state_len, 0, dtype=torch.long, device=x.device
    )
    valid = positions >= offsets[:-1, None]
    values = x.index_select(0, positions.clamp_min(0).flatten()).view(
        len(bounds) - 1, state_len, -1
    )
    record("causal_conv1d/varlen")
    return values.masked_fill(~valid[..., None], 0).transpose(1, 2).contiguous()


def _validate(x, weight, bias, activation):
    if (
        x.ndim != 3
        or 0 in x.shape
        or weight.ndim != 2
        or weight.shape[0] != x.shape[1]
        or weight.shape[1] < 2
        or x.dtype not in _FLOAT
        or weight.dtype not in _FLOAT
        or x.device != weight.device
        or x.device.type not in ("cpu", "mps")
        or (
            bias is not None
            and (
                bias.shape != weight.shape[:1]
                or bias.device != x.device
                or bias.dtype != weight.dtype
            )
        )
        or activation not in (None, "silu", "swish")
    ):
        raise Unsupported(
            "Expected BDL inputs, DW filters, optional D bias and SiLU on one device"
        )


def _buffer(state, x, shape, *reads):
    if (
        not isinstance(state, torch.Tensor)
        or state.layout != torch.strided
        or state.shape != shape
        or state.dtype != x.dtype
        or state.device != x.device
        or state.requires_grad
    ):
        raise Unsupported("State must match inputs and be writable without gradients")
    span = 1
    for stride, length in sorted(zip(state.stride(), state.shape)):
        if length > 1:
            if stride < span:
                raise Unsupported("Overlapping convolution state")
            span += (length - 1) * stride
    if any(torch._C._overlaps(state, t) for t in (x, *reads) if t is not None):
        raise Unsupported("Writable state cannot alias other inputs")


def _finish(y, x, activation):
    return (F.silu(y) if activation else y).to(x.dtype)


def causal_conv1d_fn(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    final_states_out=None,
    activation=None,
):
    """Causal depthwise prefill. Packed ids mask out other sequences and padding."""
    _validate(x, weight, bias, activation)
    b, d, n = x.shape
    history = weight.shape[1] - 1
    shape = (b, d, history)
    if initial_states is not None and (
        initial_states.shape != shape
        or initial_states.dtype != x.dtype
        or initial_states.device != x.device
    ):
        raise Unsupported(
            "Expected initial states of shape (batch, channels, width - 1)"
        )
    if final_states_out is not None:
        if not return_final_states or (torch.is_grad_enabled() and x.requires_grad):
            raise Unsupported("A destination requires an inference state return")
        _buffer(final_states_out, x, shape, weight, bias, initial_states, seq_idx)
    if seq_idx is not None and (
        return_final_states
        or seq_idx.shape != (b, n)
        or seq_idx.device != x.device
        or seq_idx.dtype not in (torch.int32, torch.long)
    ):
        raise Unsupported(
            "Packed convolution requires one sequence id per token and no final state"
        )
    data = x if initial_states is None else torch.cat((initial_states, x), -1)
    if seq_idx is None:
        y = F.conv1d(
            data.to(weight.dtype),
            weight[:, None],
            bias,
            padding=history if initial_states is None else 0,
            groups=d,
        )[..., :n]
    else:
        if initial_states is None:
            data = F.pad(data, (history, 0))
        labels = torch.cat((seq_idx[:, :1].expand(-1, history), seq_idx), -1)
        # Accumulate one tap at a time, avoiding a B x D x L x W temporary.
        y = torch.zeros_like(x, dtype=torch.float32)
        for i in range(history + 1):
            same = (labels[:, i : i + n] == seq_idx)[:, None]
            samples = data[..., i : i + n].masked_fill(~same, 0)
            y = y + samples.float() * weight[:, i, None].float()
        if bias is not None:
            y = y + bias[:, None].float()
        y = y.masked_fill((seq_idx < 0)[:, None], 0).to(weight.dtype)
    result = _finish(y, x, activation)
    record("causal_conv1d/packed" if seq_idx is not None else "causal_conv1d/prefill")
    if not return_final_states:
        return result
    tail = data[..., -history:]
    if tail.shape[-1] < history:
        tail = F.pad(tail, (history - tail.shape[-1], 0))
    if final_states_out is None:
        final_states_out = (
            tail.transpose(1, 2)
            .clone(memory_format=torch.contiguous_format)
            .transpose(1, 2)
        )
    else:
        final_states_out.copy_(tail)
    return result, final_states_out


def _indices(t, b, x):
    if (
        t.shape != (b,)
        or t.device != x.device
        or t.dtype not in (torch.int32, torch.long)
        or bool((t < 0).any())
    ):
        raise Unsupported(
            "Expected nonnegative integer coordinates on the input device"
        )
    return t.long()


def causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    cache_seqlens=None,
    conv_state_indices=None,
):
    """Update a linear or circular inference cache, optionally selecting distinct rows."""
    single = x.ndim == 2
    if single:
        x = x.unsqueeze(-1)
    _validate(x, weight, bias, activation)
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (x, weight, bias) if t is not None
    ):
        raise Unsupported("In-place convolution updates require inference")
    b, d, n = x.shape
    h = weight.shape[1] - 1
    if conv_state.ndim != 3 or conv_state.shape[2] < h:
        raise Unsupported("Convolution history is too short")
    slots, _, size = conv_state.shape
    _buffer(
        conv_state, x, (slots, d, size), weight, bias, cache_seqlens, conv_state_indices
    )
    if conv_state_indices is None:
        if slots != b:
            raise Unsupported("State batch mismatch")
        state = conv_state
    else:
        indices = _indices(conv_state_indices, b, x)
        # Resolve duplicates before any writes. index_copy_ has no conflict policy.
        host = indices.tolist()
        if max(host) >= slots or len(set(host)) != b:
            raise Unsupported("Expected distinct valid convolution cache rows")
        state = conv_state.index_select(0, indices)
    if cache_seqlens is None:
        joined = torch.cat((state, x), -1)
        new = joined[..., -size:]
    else:
        pos = (_indices(cache_seqlens, b, x) % size)[:, None, None]

        def locations(start, stop):
            steps = torch.arange(start, stop, dtype=torch.long, device=x.device)
            return ((pos + steps) % size).expand(-1, d, -1)

        joined = torch.cat((state.gather(2, locations(-h, 0)), x), -1)
        # Write just the last turn when the chunk wraps more than once.
        first = max(n - size, 0)
        new = state.scatter(2, locations(first, n), x[..., first:])
    y = F.conv1d(joined.to(weight.dtype), weight[:, None], bias, groups=d)
    result = _finish(y[..., -n:], x, activation)
    if conv_state_indices is None:
        conv_state.copy_(new)
    else:
        conv_state.index_copy_(0, indices, new)
    record("causal_conv1d/update")
    return result.squeeze(-1) if single else result


@contextmanager
def raw_prefill_history(projections):
    """Opt into raw-input depthwise history for a single dense prefill.

    Each (projection, width, get_state) describes a BTD projection consumed
    directly by a causal convolution. Resolve the BDW cache after prefill,
    since the caller may allocate it on the first forward. Do not wrap decode.
    """
    projections = tuple(projections)
    if torch.is_grad_enabled() or not projections:
        raise Unsupported("Use nonempty raw history bindings during inference")
    pending = {}
    handles = []

    def capture(width, getter):
        def save(mod, args, out):
            if (
                mod in pending
                or not isinstance(out, torch.Tensor)
                or out.ndim != 3
                or not out.numel()
            ):
                raise Unsupported("Expected one dense BTD projection per prefill")
            tail = out[:, -width:].transpose(1, 2)
            # Keep only the last window, even when the prefix spans many tokens.
            tail = (
                F.pad(tail, (width - tail.size(-1), 0))
                if tail.size(-1) < width
                else tail.clone()
            )
            pending[mod] = (getter, tail)

        return save

    try:
        for module, width, getter in projections:
            if (
                not isinstance(module, torch.nn.Module)
                or module.training
                or type(width) is not int
                or not 0 < width <= 4096
                or not callable(getter)
            ):
                raise Unsupported("Invalid prefill binding")
            handles.append(module.register_forward_hook(capture(width, getter)))
        yield
        if len(pending) != len(handles):
            raise Unsupported("A prefill projection did not execute exactly once")
        writes = []
        for getter, tail in pending.values():
            dest = getter()
            _buffer(dest, tail, tail.shape, *(d for d, _ in writes))
            writes.append((dest, tail))
        for dest, tail in writes:
            dest.copy_(tail)
            record("causal_conv1d/raw_history")
    finally:
        for handle in handles:
            handle.remove()
