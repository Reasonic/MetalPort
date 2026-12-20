"""Prove when a warp-aggregated integer add can be distributed to its lanes."""

from .ir import require


def distribute(words, pc, targets, labels, limit, *, direct=False, hopper=False):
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
        elif hopper and op == 0x79C3 and not src and not arg and b == 0x8800:
            put(dst, "cluster", True)
        elif hopper and op == 0x7882 and not src and arg == 1024 and not b:
            put(dst, "reserved", True)
        elif hopper and op == 0x7291 and b == 0xF8EC03F:
            require(read(src, True) == "cluster" and read(arg, True) == "reserved")
            put(dst, "cell", True)
        elif hopper and op == 0x7E24 and src == 255 and b == 0xF8E00FF:
            put(dst, read(arg, True))
        elif hopper and op == 0x7B82 and src == 255 and b == 0xA00 and not dst % 2:
            put(dst, ("param", arg))
            put(dst + 1, ("param", arg + 256))
        elif direct and op == 0x7806 and not src and not arg and b == 0x38E0100:
            put(dst, "mask")
        elif direct and op == 0x7300 and not src and b == 0xE0000:
            require(read(arg) == "mask")
            put(dst, "leader")
        elif direct and op == 0x7309 and not src and not b:
            require(read(arg) == "mask")
            put(dst, ("sum", None))
        elif direct and op == 0x720C and not dst and b & ~0xE0000 == 0x3F02070:
            require({read(src), read(arg)} == {"lane", "leader"})
            values[512 + (b >> 17 & 7)] = "elected"
        elif direct and op == 0x7AB9 and not src and b == 0xA00 and not dst % 2:
            put(dst, ("param", arg), True)
            put(dst + 1, ("param", arg + 256), True)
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
        elif (
            op == 0x7C24
            and b == 0xF8E02FF
            or direct
            and op == 0x7224
            and b == 0x78E02FF
        ):
            # A block-uniform multiplier can be distributed over the
            # population count. Require a fixed shared cell read directly
            # after a barrier, with no intervening stores or alternate entry.
            require(read(arg, op == 0x7C24) == ("sum", None))
            # SM90 materializes the cluster-local CTA base before the
            # shared read. The cluster and byte offset must be invariant.
            cluster = (
                hopper
                and pc >= 8
                and words[pc - 8 : pc - 4]
                == [
                    (0x579C3, 0x8800),
                    (0x7B1D, 0x10000),
                    (0x40000047882, 0),
                    (0x405047291, 0xF8EC03F),
                ]
                and words[pc - 4] == (0x4FF007984 | src << 16, 0x8000800)
                and all(j not in labels for j in range(pc - 7, pc - 4))
            )
            require(
                (
                    cluster
                    or pc >= 5
                    and words[pc - 5] == (0x7B1D, 0x10000)
                    and words[pc - 4] == (0xFF007984 | src << 16, 0x800)
                )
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
            shared = hopper and a & 0xFFFFFFFF == 0xFFFF798C and m & ~63 == 0x8000000
            if shared:
                require(read(m & 63, True) == "cell")
            if shared or a & 0xFFFFFFFF == 0xFFFF738C and m == 0:
                j = i + 2
                while j < len(words) and words[j][0] & ~0xFF0000 == 0x7941:
                    j += 1
                if (
                    shared
                    and j < len(words)
                    and words[j][0] & ~0xFF0000 == 0x79C3
                    and words[j][1] == 0x8800
                ):
                    j += 1
                require(j < len(words) and words[j] == (0x7B1D, 0x10000))
                return i + 1, values, data[1], None, None
            if direct:
                uniform = m & ~63 == 0xC114100
                require(
                    (uniform or m == 0x114100)
                    and a & 0xFFFFFF == 0x798E
                    and i + 3 == len(words)
                    and words[i + 2] == (0x794D, 0x3800000)
                )
                addr = a >> 24 & 255
                if uniform:
                    require(addr == 255)
                    addr = m & 63
                lo = read(addr, uniform)
                require(
                    not addr % 2
                    and isinstance(lo, tuple)
                    and lo[0] == "param"
                    and read(addr + 1, uniform) == ("param", lo[1] + 256)
                )
                return i + 1, values, data[1], lo[1], 62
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
        if a & 4095 in (0x388, 0x988, 0x38C, 0x38D, 0x58D, 0xB1D):
            return None
    return None


def butterfly(words, pc, limit, targets):
    """Prove a full-warp butterfly and the partial-warp fallback add the same sum.

    The integer result is observable only after the following barrier.
    Each source lane contributes exactly once on either branch. Reject
    external jumps, missing stages, live masks, and reused scratch values.
    """
    chunk = words[pc : pc + 17]
    require(len(chunk) == 17)
    vote, ctrl = chunk[0]
    mask = vote >> 16
    require(vote & 65535 == 0x7806 and ctrl == 0x38E0100 and mask < limit)
    test, b = chunk[1]
    flag = b >> 17 & 7
    require(
        test == 0xFFFFFFFF0000780C | mask << 24
        and b & ~0xE0000 == 0x3F02070
        and flag < 7
    )
    value = chunk[2][0] >> 32
    require(value < limit and mask != value)
    require(
        chunk[2] == (value << 32 | flag << 12 | 0xFFFF838C, 0xFF)
        and chunk[3] == (0xD000008947 | flag << 12, 0x3800000)
        and targets[pc + 3] == pc + 17
    )
    j = pc + 17
    require(j < len(words) and words[j][0] & ~0xFF0000 == 0x7941)
    while j < len(words) and (
        words[j][0] & ~0xFF0000 == 0x7941 or words[j] == (0x7918, 0)
    ):
        j += 1
    require(
        j < len(words)
        and words[j] == (0x7B1D, 0x10000)
        and not any(pc < t < pc + 17 for t in targets.values())
    )
    dead = {mask, 512 + flag}
    acc = value
    # Each stage pairs distinct partial sums by flipping a fresh lane bit.
    for shift, k in enumerate((4, 8, 10, 12, 14)):
        sh, mode = chunk[k]
        other = sh >> 16 & 255
        require(
            other < limit
            and other != acc
            and mode == 0xE0000
            and sh == 0xC001F0000007F89 | (1 << (53 + shift)) | acc << 24 | other << 16
        )
        dead.add(other)
        if not shift:
            lane = chunk[5][0] >> 16
            require(
                lane < limit
                and lane not in (other, acc)
                and chunk[5] == (lane << 16 | 0x7919, 0)
                and chunk[7] == (0xFF0000720C | lane << 24, 0x3F02070 | flag << 17)
            )
            dead.add(lane)
        add, mode = chunk[k + 1 if shift else 6]
        dst = add >> 16 & 255
        require(dst < limit and (shift or dst != lane))
        left = add >> 24 & 255
        if add & 65535 == 0x7824:
            require(add >> 32 == 1 and mode >> 8 == 0x78E02)
            right = mode & 255
        else:
            require(add & 65535 == 0x7210 and mode == 0x7FFE0FF)
            right = add >> 32
        require({left, right} == {acc, other})
        dead.add(dst)
        acc = dst
    require(chunk[-1] == (acc << 32 | 0xFFFF038C | flag << 12, 0xFF))
    return value, dead
