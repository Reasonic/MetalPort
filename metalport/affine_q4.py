"""Opt-in MPS inference with packed, group-64 affine Q4 checkpoint tensors."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .runtime import Unsupported, check_inference, record
from .spatial import _base


def _storage(weight, scales, biases):
    """Validate on CPU. Signed views avoid unsigned MPS arithmetic or casts."""
    if not all(
        isinstance(t, torch.Tensor)
        and t.is_cpu
        and t.layout == torch.strided
        and t.ndim == 2
        and t.is_contiguous()
        and not t.is_neg()
        and not t.requires_grad
        and 0 < t.numel() < 2**31
        for t in (weight, scales, biases)
    ):
        raise Unsupported("Expected contiguous, nonempty CPU inference matrices")
    rows, words = weight.shape
    if (
        weight.dtype != torch.uint32
        or scales.dtype != torch.bfloat16
        or biases.dtype != torch.bfloat16
        or words % 8
        or scales.shape != (rows, words // 8)
        or biases.shape != scales.shape
    ):
        raise Unsupported("Expected uint32 Q4 weights and two group-64 BF16 grids")
    if not torch.isfinite(scales.float().abs() * 15 + biases.float().abs()).all():
        raise Unsupported("Expected finite affine coefficients in FP32 range")
    return weight.view(torch.int32), scales.view(torch.int16), biases.view(torch.int16)


def _grid(tokens, rows, reuse, compact=False):
    if type(reuse) is not bool or type(compact) is not bool:
        raise Unsupported("Expected a Boolean Q4 reuse option")
    nr, nt = (2, 4) if reuse and tokens > 1 and rows > 1 else (1, 1)
    if compact and reuse and tokens > 0 and rows > 1:
        # Keep two output rows per SIMD group. Avoid padding tiny batches
        # when a narrower tile serves them in the same number of groups.
        nr = 2
        tiles = (tokens + 3) // 4
        nt = (tokens + tiles - 1) // tiles
    groups = ((tokens + nt - 1) // nt) * ((rows + nr - 1) // nr)
    if min(tokens, rows) < 1 or groups >= 2**26:
        raise Unsupported("Invalid Q4 thread grid")
    return nr, nt, groups * 32


@lru_cache(maxsize=9)
def _kernel(nr, nt, full=False):
    source = Path(__file__).with_suffix(".metal").read_text()
    macros = f"#define Q4_NR {nr}u\n#define Q4_NT {nt}u\n#define Q4_FULL {int(full)}\n"
    return torch.mps.compile_shader(macros + source).affine_q4


class AffineQ4Linear:
    """Resident [out, K/8] uint32 weights, lowest nibble first.

    Each row's [K/64] BF16 coefficients decode as code * scale + bias.
    Call under torch.inference_mode() with a [tokens, K] FP32 MPS matrix.
    compact=True enables narrow tiles for small batches with reuse=True.
    """

    compact = False

    def __init__(self, weight, scales, biases, device="mps", *, compact=False):
        if type(compact) is not bool:
            raise Unsupported("Expected a Boolean compact option")
        self.compact = compact
        target = torch.device(device)
        if target.type != "mps" or target.index not in (None, 0):
            raise Unsupported("Affine Q4 requires MPS")
        packed = _storage(weight, scales, biases)
        self.out_features, self.words = weight.shape
        self.in_features = self.words * 8
        self._buffers = tuple(_base(t.to(target, copy=True)) for t in packed)
        self.device = self._buffers[0].device
        record("q4/affine_load")

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self._buffers)

    def __call__(self, x, *, reuse=False):
        if (
            not isinstance(x, torch.Tensor)
            or x.device != self.device
            or x.dtype != torch.float32
            or x.layout != torch.strided
            or x.ndim != 2
            or x.size(1) != self.in_features
            or not 0 < x.numel() < 2**31
            or x.is_neg()
            or x.requires_grad
            or torch.is_autocast_enabled("mps")
        ):
            raise Unsupported("Expected matching FP32 activations on MPS")
        check_inference("q4/affine_linear", x)
        tokens = x.size(0)
        nr, nt, threads = _grid(tokens, self.out_features, reuse, self.compact)
        result = x.new_empty((tokens, self.out_features))
        full = (
            self.compact and nr > 1 and self.out_features % nr == 0 and tokens % nt == 0
        )
        _kernel(nr, nt, full)(
            _base(x),
            *self._buffers,
            result,
            self.out_features,
            self.words,
            tokens,
            threads=threads,
            group_size=32,
        )
        record("q4/affine_reuse" if nr > 1 else "q4/affine_single")
        return result


class AffineQ4Expert:
    """One SwiGLU expert. The caller passes the token rows routed to it."""

    def __init__(self, gate, up, down):
        if (
            not all(isinstance(p, AffineQ4Linear) for p in (gate, up, down))
            or not gate.device == up.device == down.device
            or gate.in_features != up.in_features
            or gate.out_features != up.out_features
            or down.in_features != gate.out_features
        ):
            raise Unsupported("Expected compatible gate, up and down projections")
        self.gate, self.up, self.down = gate, up, down

    @property
    def nbytes(self):
        return self.gate.nbytes + self.up.nbytes + self.down.nbytes

    def __call__(self, x, *, reuse=False):
        if type(reuse) is not bool:
            raise Unsupported("Expected a Boolean Q4 reuse option")
        # Small routed batches cannot amortize three padded tiles.
        if (
            isinstance(x, torch.Tensor)
            and x.ndim == 2
            and x.size(0) < 3
            and not (self.gate.compact and self.up.compact and self.down.compact)
        ):
            reuse = False
        hidden = F.silu(self.gate(x, reuse=reuse)) * self.up(x, reuse=reuse)
        return self.down(hidden, reuse=reuse)
