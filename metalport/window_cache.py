"""Single-layer sliding-window KV storage for incremental MPS attention."""

import torch
from .graph_ops import require


def rotary(x, cos, sin, interleaved=False):
    """Rotate a prefix. Tables contain one coefficient per pair and position."""
    require(
        x.ndim == 3
        and cos.ndim == 2
        and sin.shape == cos.shape
        and cos.shape[0] == x.size(0)
        and 0 < 2 * cos.size(-1) <= x.size(-1)
        and type(interleaved) is bool
    )
    require(all(t.dtype == x.dtype and t.device == x.device for t in (cos, sin)))
    n = cos.size(-1) * 2
    a, b = (x[..., :n:2], x[..., 1:n:2]) if interleaved else x[..., :n].chunk(2, -1)
    c, s = cos[:, None], sin[:, None]
    pair = a * c - b * s, b * c + a * s
    y = torch.stack(pair, -1).flatten(-2) if interleaved else torch.cat(pair, -1)
    return torch.cat((y, x[..., n:]), -1)


class WindowCache:
    """One absolute-position ring per sequence. Call from exclusive inference."""

    def __init__(self, rows, heads, width, window, *, dtype=torch.float32):
        require(
            torch.is_inference_mode_enabled()
            and all(type(n) is int and n > 0 for n in (rows, heads, width, window))
            and 2 * rows * heads * width * window < 2**31
        )
        require(dtype in (torch.float32, torch.bfloat16, torch.float16))
        self.bank = torch.zeros(
            rows, window, 2, heads, width, dtype=dtype, device="mps"
        )
        self.lengths = [0] * rows
        self.window = window

    def _validate(self, r):
        require(
            torch.is_inference_mode_enabled()
            and type(r) is int
            and 0 <= r < len(self.lengths),
            "Invalid cache row",
        )

    def select_rows(self, rows):
        require(type(rows) in (list, tuple) and len(rows) > 0)
        for r in rows:
            self._validate(r)
        out = WindowCache(
            len(rows), *self.bank.shape[-2:], self.window, dtype=self.bank.dtype
        )
        out.bank.copy_(self.bank.index_select(0, torch.tensor(rows, device="mps")))
        out.lengths = [self.lengths[r] for r in rows]
        return out

    def read(self, row):
        self._validate(row)
        end = self.lengths[row]
        pos = torch.arange(max(0, end - self.window), end, device="mps")
        kv = self.bank[row].index_select(0, pos % self.window)
        return pos, kv[:, 0].transpose(0, 1), kv[:, 1].transpose(0, 1)

    def append(self, rows, positions, k, v, *, cos=None, sin=None, interleaved=False):
        require(
            type(rows) in (tuple, list)
            and type(positions) in (tuple, list)
            and len(rows) == len(positions) > 0
        )
        for r, p in zip(rows, positions):
            self._validate(r)
            require(
                type(p) is int and p == self.lengths[r] and p < 2**31 - 1,
                "Unexpected absolute position",
            )
        require(len(set(rows)) == len(rows), "Duplicate cache destination")
        for t in (k, v):
            require(
                type(t) is torch.Tensor
                and t.shape == (len(rows), *self.bank.shape[-2:])
                and t.is_mps
                and t.dtype == self.bank.dtype
                and t.layout == torch.strided
            )
        require((cos is None) == (sin is None))
        if cos is not None:
            k = rotary(k, cos, sin, interleaved)
        values = torch.stack((k, v), 1)
        idx = torch.tensor(
            [r * self.window + p % self.window for r, p in zip(rows, positions)],
            device="mps",
        )
        flat = self.bank.flatten(0, 1)
        backup = flat.index_select(0, idx)
        try:
            flat.index_copy_(0, idx, values)
            torch.mps.synchronize()
        except BaseException:
            flat.index_copy_(0, idx, backup)
            raise
        for r in rows:
            self.lengths[r] += 1
