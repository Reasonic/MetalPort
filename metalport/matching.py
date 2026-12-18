"""Bidirectional descriptor matching with bounded score storage."""
from functools import lru_cache
from pathlib import Path

import torch

from .runtime import Unsupported


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def nearest(a, b, *, metal=True, workspace=96 << 20):
    """Return both directions of maximum dot product. Use finite unit FP32 rows for cosine."""
    if (a.device != b.device or a.ndim != 2 or b.ndim != 2
            or a.dtype != torch.float32 or b.dtype != a.dtype
            or min(*a.shape, len(b)) < 1 or a.shape[1] != b.shape[1]
            or type(workspace) is not int or not 4*len(b) <= workspace < 2**31
            or max(a.numel(), b.numel()) >= 2**31):
        raise Unsupported("Expected compatible FP32 descriptor matrices and room for a score row")
    step = min(len(a), workspace//(4*len(b)))
    use_shader = metal and a.device.type == "mps"
    if use_shader:
        nx, ny = (len(b)+31)//32, (step+63)//64
        if max(step, len(b), nx*ny)*32 >= 2**31 or max(step*nx, len(b)*ny)*2 >= 2**31:
            raise Unsupported("Metal matching launch exceeds 32-bit dispatch limits")
    dtype = torch.int32 if use_shader else torch.long
    forward = torch.empty(len(a), device=a.device, dtype=dtype)
    backward = torch.zeros(len(b), device=a.device, dtype=dtype)
    best = b.new_full((len(b),), -torch.inf)
    if use_shader:
        shader = _library()
        maxima = a.new_empty(len(a))
    for start in range(0, len(a), step):
        scores = a[start:start+step] @ b.T
        h, w = scores.shape
        if use_shader:
            nx, ny = (w+31)//32, (h+63)//64
            rows, cols = scores.new_empty((h, nx, 2)), scores.new_empty((w, ny, 2))
            shader.tile_max(rows, cols, scores, h, w, start, threads=nx*ny*32, group_size=32)
            shader.merge_max(forward, maxima, rows, nx, start, 0, threads=h*32, group_size=32)
            shader.merge_max(backward, best, cols, ny, 0, 1, threads=w*32, group_size=32)
        else:
            forward[start:start+h] = scores.argmax(1)
            values, row = scores.max(0)
            backward = torch.where(values > best, row + start, backward)
            best = torch.maximum(values, best)
    return forward.long(), backward.long()
