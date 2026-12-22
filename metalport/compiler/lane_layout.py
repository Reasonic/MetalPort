"""Checked 1-D Triton index expressions, independent of any device tensor.

A range can be scaled, translated and wrapped at a positive stride. A
prefix mask is compiled into a list of disjoint active slices before a
device load. No tensor value is copied to the CPU to resolve an address.
"""

from dataclasses import dataclass
from functools import lru_cache

from .ir import require


@dataclass(frozen=True)
class Prefix:
    width: int
    count: int


@dataclass(frozen=True)
class Range:
    start: int
    size: int
    step: int = 1
    modulus: int = 0

    def __post_init__(self):
        require(
            0 < self.size <= 65536
            and 0 < self.step < 2**31
            and 0 <= self.modulus < 2**31
        )
        require(
            0 <= self.start <= self.start + (self.size - 1) * self.step < 2**31,
            "Lane index outside signed i32 range",
        )
        require(not self.modulus or self.step == 1)

    def prefix(self, stop):
        require(not self.modulus and type(stop) is int and -(2**31) <= stop < 2**31)
        return Prefix(
            self.size,
            max(0, min(self.size, (stop - self.start + self.step - 1) // self.step)),
        )


@lru_cache(maxsize=512)
def segments(layout, mask, offset, total):
    """Produce (first lane, storage start, length, stride) without retaining buffers."""
    require(type(layout) is Range and type(offset) is int)
    if mask is not None:
        require(
            type(mask) is Prefix
            and mask.width == layout.size
            and 0 <= mask.count <= layout.size,
            "Incompatible lane mask",
        )
    count = layout.size if mask is None else mask.count
    pieces = []
    pos = 0
    while pos < count:
        raw = layout.start + pos * layout.step
        start = raw % layout.modulus if layout.modulus else raw
        size = (
            min(count - pos, layout.modulus - start) if layout.modulus else count - pos
        )
        require(
            0 <= offset + start <= offset + start + (size - 1) * layout.step < total,
            "Active lane outside tensor",
        )
        pieces.append((pos, offset + start, size, layout.step))
        require(len(pieces) <= 512, "Too many wrapped ranges")
        pos += size
    return tuple(pieces)
