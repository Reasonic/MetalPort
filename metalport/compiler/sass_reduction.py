"""Prove when a warp-aggregated integer add can be distributed to its lanes."""

from .ir import require


def distribute(words, pc, targets, labels, limit):
    """Track the lane election and symbolic sum, rejecting observable votes.

    Eligible sinks discard the atomic result. The shared sink must reconverge
    immediately at a barrier. Global additions must terminate the kernel.
    All temporaries become unavailable, including the leader predicate.
    """
    values = {}

    def put(reg, value, uniform=False):
        require(reg < (63 if uniform else limit))
        values[reg + (256 if uniform else 0)] = value

    def read(reg, uniform=False):
        key = reg + (256 if uniform else 0)
        require(key in values)
        return values[key]

    def source(reg):
        require(reg < limit and reg not in values)
        return ("sum", reg)

    for i in range(pc, min(pc + 16, len(words) - 1)):
        w, b = words[i]
        op = w & 65535
        dst = w >> 16 & 255
        src = w >> 24 & 255
        arg = w >> 32
        require(i == pc or i not in labels)
        if op == 0x7919 and not src and not arg and not b:
            put(dst, "lane")
        elif op == 0x7886 and not src and not arg and b == 0x38E0100:
            put(dst, "mask", True)
        elif op == 0x72BD and not src and b == 0x80E0000:
            require(read(arg, True) == "mask")
            put(dst, "leader", True)
        elif op == 0x73C4 and not arg and b == 0xC000:
            put(dst, source(src), True)
        elif op in (0x72BF, 0x7D09) and not src and b == 0x8000000:
            require(read(arg, True) == "mask")
            put(dst, ("sum", None), op == 0x72BF)
        elif op == 0x7C24 and b == 0xF8E02FF:
            # A block-uniform multiplier can be distributed over the
            # population count. Require a fixed shared cell read directly
            # after a barrier, with no intervening stores or alternate entry.
            require(read(arg, True) == ("sum", None))
            require(
                pc >= 5
                and words[pc - 5] == (0x7B1D, 0x10000)
                and words[pc - 4] == (0xFF007984 | src << 16, 0x800)
                and all(
                    words[j][0] & 4095 in (0x20C, 0x80C, 0x94D)
                    for j in range(pc - 3, pc)
                )
                and all(j not in labels for j in range(pc - 4, pc + 1))
            )
            put(dst, source(src))
        elif op == 0x7C02 and not src and b == 0x8000F00:
            put(dst, read(arg, True))
        elif (
            op == 0x7A02
            and not src
            and b == 0xF00
            or op == 0x7624
            and src == 255
            and b == 0x78E00FF
        ):
            put(dst, ("param", arg))
        elif op == 0x7C0C and not dst and b & ~0xE0000 == 0xBF02070:
            require(read(src) == "lane" and read(arg, True) == "leader")
            values[512 + (b >> 17 & 7)] = "elected"
        elif w & ~0x7000 == 0x8947 and b == 0x3800000:
            require(
                values.get(512 + (w >> 12 & 7)) == "elected" and targets.get(i) == i + 2
            )
            a, m = words[i + 1]
            data = read(a >> 32)
            require(isinstance(data, tuple) and data[0] == "sum")
            if a & 0xFFFFFFFF == 0xFFFF738C and m == 0:
                j = i + 2
                while j < len(words) and words[j][0] & ~0xFF0000 == 0x7941:
                    j += 1
                require(j < len(words) and words[j] == (0x7B1D, 0x10000))
                return i + 1, values, data[1], None, None
            require(
                a & 0xFFFFFF == 0x798E
                and m & ~63 == 0xC10E180
                and i + 3 == len(words)
                and words[i + 2] == (0x794D, 0x3800000)
            )
            addr = a >> 24 & 255
            lo = read(addr)
            desc = m & 63
            require(
                not addr % 2
                and isinstance(lo, tuple)
                and lo[0] == "param"
                and read(addr + 1) == ("param", lo[1] + 256)
                and not desc % 2
                and desc < 62
                and 256 + desc not in values
                and 257 + desc not in values
            )
            return i + 1, values, data[1], lo[1], desc
        else:
            require(False, "Unproven SASS lane reduction")
    require(False, "Missing SASS reduction sink")


def cas_read(words, edges, labels, writes, pc):
    """Find the defining aligned word read of a shared CAS comparison.

    Only link a read to the atomic in the same straight-line region.
    The expected word and address must survive every intervening instruction.
    """
    w, _ = words[pc]
    base, expected = w >> 24 & 255, w >> 32 & 255
    if expected == 255 or expected == base:
        return None
    for j in range(pc - 1, max(-1, pc - 17), -1):
        if edges[j] != (j + 1,) or j + 1 in labels:
            return None
        a, b = words[j]
        if base in writes[j]:
            return None
        if expected in writes[j]:
            if a == (w & 0xFFFFFF00FF000000) | (expected << 16) | 0x7984 and b == 0x800:
                return j
            return None
        if a & 4095 in (0x388, 0x988, 0x38C, 0x38D, 0xB1D):
            return None
    return None
