"""Compile Transformers mask factories in logical cache coordinates."""

import inspect
import math

import torch

from .ir import require
from ..runtime import record


class Pattern:
    """One per forward mask. Never retain positions across requests."""

    def __init__(self, factory, positions, offset, length, padding):
        params = tuple(inspect.signature(factory).parameters.values())
        require(
            len(params) == 4
            and all(
                p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params
            ),
            "Expected a four-argument mask function",
        )
        require(
            type(positions) is torch.Tensor
            and positions.is_mps
            and positions.ndim == 1
            and positions.dtype in (torch.int32, torch.int64)
            and 0 < positions.numel() <= 32768,
            "Invalid cache positions",
        )
        if type(offset) is torch.Tensor and offset.ndim == 0:
            offset = offset.item()
        require(
            type(offset) is int
            and type(length) is int
            and 0 <= offset < 2**30
            and 0 < length <= 32768,
            "Invalid cache offset",
        )
        require(
            ((positions >= 0) & (positions < 2**30)).all().item(),
            "Cache position exceeds index range",
        )
        self.q = positions.to(torch.int32)
        self.k = (
            torch.arange(length, dtype=torch.int32, device=positions.device) + offset
        )
        self.padding = padding
        self.factory = factory
        self.ops = {}

    def compile(self, start, end, cap):
        from .attention import compile_attention

        key = start, end, cap
        if key not in self.ops:
            q, k = self.q[start:end], self.k

            def visible(b, h, i, j):
                return self.factory(b, h, q[i], k[j])

            self.ops[key] = compile_attention(softcap(cap), visible)
        return self.ops[key]


def softcap(cap):
    if not cap:
        return None

    def score(s, b, h, i, j):
        return torch.tanh(s / cap) * cap

    return score


def modifiers(module, kwargs, query):
    window = kwargs.get("sliding_window", getattr(module, "sliding_window", None))
    cap = kwargs.get("softcap", getattr(module, "softcap", None))
    sink = kwargs.get("s_aux")
    require(
        window is None or type(window) is int and 0 < window <= 2**24,
        "Invalid sliding window",
    )
    require(
        cap is None
        or type(cap) in (int, float)
        and math.isfinite(cap)
        and 0 < cap <= 3.4e38,
        "Invalid soft cap",
    )
    if sink is not None:
        require(
            type(sink) in (torch.Tensor, torch.nn.Parameter)
            and sink.device == query.device
            and sink.shape == (query.size(1),)
            and sink.dtype in (query.dtype, torch.float32),
            "Expected one sink logit per query head",
        )
    return window, cap, sink


def run(query, key, value, padding, scale, causal, pattern, window, cap, sink):
    from .attention import compile_attention

    m, n = query.size(2), key.size(2)
    if pattern is not None:
        require(
            (m, n) == (len(pattern.q), len(pattern.k)), "Mask and KV lengths disagree"
        )
    chunks = []
    for start in range(0, m, 4096):
        end = min(m, start + 4096)
        if pattern is not None:
            op = pattern.compile(start, end, cap)
        else:
            shift = n - m + start

            def visible(b, h, i, j):
                diff = i + shift - j
                if window is None:
                    return diff >= 0
                if causal:
                    return (diff >= 0) & (diff < window)
                return abs(diff) < window

            op = compile_attention(softcap(cap), visible if causal or window else None)
        out = op(
            query[:, :, start:end],
            key,
            value,
            scale=scale,
            mask=padding,
            aux=sink is not None,
        )
        if sink is not None:
            # A zero-valued sink contributes only to the denominator.
            out, stats = out
            factor = torch.sigmoid(stats[..., 0] - sink.float()[None, :, None])
            out = (out.float() * factor[..., None]).to(query.dtype)
            record("compiler/hf_sinks")
        chunks.append(out)
    result = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
    if padding is not None:
        result = result.masked_fill(~padding[..., -m:].transpose(-1, -2), 0)
    if pattern is not None:
        record("compiler/hf_mask_program")
    if cap:
        record("compiler/hf_softcap")
    return result
