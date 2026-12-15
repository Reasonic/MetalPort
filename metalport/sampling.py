"""Deterministic stratified key/value selection for non-causal attention."""
import numpy as np


def stratified_indices(length: int, stride: int, layer: int) -> np.ndarray:
    """Pick one position in each contiguous group. Rotate coverage across layers.

    Apply the same indices to keys, values and position information before
    projection. All queries remain at their original positions. This is an
    approximation for unmasked, global self-attention only.
    """
    if not 1 <= stride <= length or layer < 0:
        raise ValueError("Expected 1 <= stride <= sequence length and layer >= 0")
    starts = np.arange(0, length, stride, dtype=np.int64)
    sizes = np.minimum(length-starts, stride)
    # Independent phases avoid a repeating spatial grid or a fixed subset of frames.
    phases = np.random.Generator(np.random.PCG64(0)).integers(sizes)
    return (starts + (phases+layer) % sizes).astype(np.int32)
