"""CUDA 12.6 target-specific entry metadata and instruction decoding."""

import struct

from .ir import require

TOOLKIT = bytes.fromhex("043704007e000000")
_AMPERE = TOOLKIT + bytes.fromhex("01350000")
_VOLTA = bytes.fromhex("0436040001000000") + TOOLKIT
ENTRY_PREFIX = {
    70: _VOLTA,
    72: _VOLTA,
    75: _VOLTA,
    80: _AMPERE,
    86: _AMPERE,
    87: bytes.fromhex("0436040002000000") + _AMPERE,
    89: TOOLKIT,
    90: TOOLKIT,
}

_MASK = (1 << 41) - 1
# SM87 entry setup conditionally clears the sixteen convergence registers.
# The translated graph starts with an empty reconvergence stack. P0 and
# UR2 stay undefined so any later read before a fresh definition fails.
_CLEAR = (
    (0x2FF007C0C, 0xBF05070),
    (0x12000000947, 0x3800000),
    (0xFFFFFFFF00007956, 0),
    *((i << 24 | (i + 1) << 16 | 0x7F55, 0x100000) for i in range(15)),
    (0xF007956, 0),
    (0x100027882, 0),
)


def decode(code, arch):
    """Keep PC offsets, predicate bits and scheduling fields intact."""
    require(
        arch in ENTRY_PREFIX and not len(code) % 16,
        "Unsupported SASS target or partial instruction",
    )
    if arch in (86, 89):
        return code
    if arch == 87:
        require(len(code) >= 16 * len(_CLEAR), "Truncated SM87 entry setup")
    out = bytearray(code)
    for pc, (word, control) in enumerate(struct.iter_unpack("<QQ", code)):
        mod = control & _MASK
        op = word & 4095
        if arch == 90 and pc == 0:
            require((word, mod) == (0xA00FF017B82, 0x800), "Invalid SM90 stack setup")
            word, mod = 0xA0000017A02, 0xF00
        elif arch == 90 and op in (0x947, 0x944, 0x950):
            # Hopper stores displacement bits 2..9 above the predicate.
            # The branch flags remain at the bottom of the high word.
            require(not word & 0x30000, "Misaligned SM90 control target")
            offset = word >> 32
            offset = (offset & 3) | ((offset & ~3) << 8) | ((word >> 16 & 255) << 2)
            require(offset >> 31 in (0, 511), "Out-of-range SM90 displacement")
            word = (word & 0xFF00FFFF) | ((offset & 0xFFFFFFFF) << 32)
        elif arch in (70, 72) and (word, mod) == (0xFFFFFFF389, 0xE00FF):
            # @!PT SHFL.IDX has no participating lanes.
            word, mod = 0x7918, 0
        elif arch <= 75 and op == 0x984 and mod & ~0x8000FFF == 0x1000:
            mod ^= 0x1000
        elif arch <= 75 and (word, mod) == (0x7B1D, 0):
            mod = 0x10000
        elif arch <= 75 and op in (0x381, 0x386):
            # LDG.E.SYS/STG.E.SYS encode the byte displacement but have
            # no descriptor register. Use the impossible pair UR62:URZ to
            # distinguish them internally. All addresses are still checked.
            load = op == 0x381
            base = 0x1E0000 if load else 0x100000
            require(
                (word >> 32 if load else mod) & 255 == 0,
                "Invalid direct memory operand",
            )
            require(
                mod - base
                in (
                    (
                        0xE100,
                        0xE300,
                        0xE900,
                        0xEB00,
                        0xED00,
                        0x6100,
                        0x6900,
                        0x6B00,
                        0x6D00,
                        0x14D00,
                    )
                    if load
                    else (0xE100, 0xE900, 0xEB00, 0xED00)
                ),
                "Unsupported direct access",
            )
            word += 0x600
            mod = 0xC1EFD00 if mod == 0x1F4D00 else (mod ^ 0xF000) | 0xC000000
            if load:
                word |= 62 << 32
            else:
                mod |= 62
        elif arch <= 75 and op in (0x981, 0x986):
            require(
                (word >> 32 if op == 0x981 else mod) & 255 < 62,
                "Invalid memory descriptor",
            )
            require(mod & 0xF000 in (0x6000, 0xE000), "Unsupported memory scope")
            mod ^= 0xF000
        elif arch == 87 and pc < len(_CLEAR):
            require((word, mod) == _CLEAR[pc], "Invalid SM87 entry setup")
            word, mod = 0x7918, 0
        elif word & 0xFF00FFFF == 0xFF007435 and mod == 0x1FF:
            # HFMA2.MMA dst, -RZ, RZ, imm. Negative zero plus a finite
            # half preserves its bits, including the sign of zero. The
            # same is not true of all NaN payloads.
            imm = word >> 32
            require(
                all((imm >> shift & 31) != 31 for shift in (10, 26)),
                "Nonfinite SASS packed constant",
            )
            word, mod = (word & ~0xFF00FFFF) | 0x7802, 0xF00
        else:
            if arch == 87 and word & 4095 in (0x947, 0x945, 0x944):
                offset = struct.unpack_from("<i", code, pc * 16 + 4)[0]
                require((pc + 1) * 16 + offset >= 320, "Branch into SM87 setup")
            continue
        struct.pack_into("<QQ", out, pc * 16, word, (control & ~_MASK) | mod)
    return bytes(out)


def resolve_yields(words, arch, limit, last_exit):
    """Resolve PTXAS warp progress loops for lane-independent execution.

    A saved mask A is compared against mask B after YIELD. The branch
    retries while A & ~B is nonzero. The lane simulator has a stable active
    set here. Neither mask nor the comparison may escape the sequence.
    Keep the physical PC numbering so calls and return PCs remain valid.
    """
    first = 0x7806
    if arch > 75 or not any(w & 65535 == first for w, _ in words):
        return last_exit

    def delta(w):
        value = w >> 32
        return value - (1 << 32) if value >> 31 else value

    destinations = {}
    for i, (w, b) in enumerate(words):
        if w & 4095 in (0x947, 0x944, 0x945):
            destinations[i] = i + 1 + delta(w) // 16
    stop = last_exit
    for retry in range(5, len(words)):
        # The retry starts at the snapshot (or Volta shuffle padding).
        n = 6 if arch == 75 else 7
        start = retry + 1 - n
        if start < 0 or words[retry] != (
            ((-(n + int(arch < 75)) * 16 & 0xFFFFFFFF) << 32) | 0x7947,
            0x383FFFF,
        ):
            continue
        if words[start + 1] != (0x7946, 0x3800000):
            continue
        x, xm = words[start]
        y, ym = words[retry - 3]
        a, b = x >> 16, y >> 16
        rev = x & 65535 == 0x7886
        require(xm == ym == 0x38E0100, "Invalid SASS yield mask")
        if arch == 75:
            r, ur = (b, a) if rev else (a, b)
            require(
                (x & 65535, y & 65535)
                == ((0x7886, 0x7806) if rev else (0x7806, 0x7886))
                and r < limit
                and ur < 63,
                "Invalid Turing vote pair",
            )
            expected = (ur << 32 | r << 24 | 0xFF7C12, 0xF8030FF if rev else 0xF800CFF)
            dead = (r, 256 + ur)
        else:
            require(
                start > 0
                and words[start - 1] == (0x7918, 0)
                and x & 65535 == y & 65535 == 0x7806
                and a != b
                and max(a, b) < limit
                and words[start + 2] == (0xFFFFFB82, 0x800),
                "Invalid Volta vote pair",
            )
            expected = (b << 32 | a << 24 | 0xFF7212, 0x7800CFF)
            dead = (a, b)
        logic, m = words[retry - 2]
        # LOP3.LUT P0, RZ, Ra, Rb, RZ, 0x0c (0x30 for reversed inputs).
        flag = m >> 17 & 7
        require(
            flag < 7 and (logic, m & ~0xE0000) == expected, "Invalid yield comparison"
        )
        branch, flags = words[retry - 1]
        require(
            branch & 0xFFFFFFFF == (0x8947 | flag << 12)
            and delta(branch) < 0
            and delta(branch) % 16 == 1
            and flags == 0x383FFFF
            and destinations[retry - 1] < start
            and not any(
                start < t <= retry for j, t in destinations.items() if j != retry
            ),
            "Invalid yield backedge",
        )
        # A marker above the physical modifier width cannot be supplied
        # by an input cubin. Retire the two masks and predicate in the CFG.
        words[start] = (0x7918, (1 << 41) | dead[0] | (dead[1] << 9) | (flag << 18))
        for j in range(start + 1, retry):
            words[j] = (0x7918, 0)
        words[retry] = (((delta(branch) - 17) & 0xFFFFFFFF) << 32 | 0x7947, 0x383FFFF)
        if start == last_exit or (
            arch < 75 and start == last_exit + 1 and words[last_exit] == (0x7918, 0)
        ):
            stop = retry + 1
    return stop
