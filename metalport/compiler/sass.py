"""Lift a small SM89 SASS subset from CUDA 12.6 ELF64 to the checked PTX IR.

Single-entry programs must guard memory accesses with an early bounds
check and end in validated stores. No relocation, linking or driver calls.
"""

import re
import struct
from typing import NamedTuple

from .ir import require

_ELF = struct.Struct("<16sHHIQQQIHHHHHH")
_SECTION = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")
_BANK = 0x160


def _string(table, index):
    end = table.find(b"\0", index)
    require(index < end <= index + 520, "Invalid ELF string")
    return table[index:end]


def _module(data):
    require(_ELF.size <= len(data) <= 1 << 20, "Invalid cubin size")
    ident, kind, machine, toolkit, entry, ph, sh, flags, *sizes = _ELF.unpack_from(data)
    require(
        ident == b"\x7fELF\x02\x01\x013\x07".ljust(16, b"\0")
        and (kind, machine, toolkit, entry, flags) == (2, 190, 126, 0, 0x590559)
        and sizes == [64, 56, 3, 64, 12, 1]
        and sh >= 64
        and sh + 12 * 64 == ph
        and ph + 168 == len(data),
        "Expected a single-entry CUDA 12.6 sm_89 executable",
    )
    headers = list(_SECTION.iter_unpack(data[sh:ph]))
    require(not any(headers[0]), "Invalid null section")
    parts = [b""]
    last = 64
    for header in headers[1:]:
        _, _, _, addr, start, size, _, _, align, _ = header
        require(
            not addr
            and last <= start
            and start + size <= sh
            and align in (1, 4, 8, 128)
            and start % align == 0,
            "Invalid cubin section range",
        )
        parts.append(data[start : start + size])
        last = start + size
    # Reject inconsistent execution mappings, even though the translator
    # consumes section bytes directly and never maps an ELF segment.
    span = last - headers[10][4]
    require(
        list(struct.iter_unpack("<IIQQQQQQ", data[ph:]))
        == [
            (6, 5, ph, 0, 0, 168, 168, 8),
            (1, 5, headers[10][4], 0, 0, span, span, 8),
            (1, 5, ph, 0, 0, 168, 168, 8),
        ],
        "Invalid cubin program headers",
    )
    names = [_string(parts[1], h[0]) for h in headers[1:]]
    code = parts[11]
    require(
        len(code) % 128 == 0
        and 0 < len(code) <= 2048
        and len(parts[3]) == 7 * _SYMBOL.size,
        "Unsupported code or symbol table",
    )
    symbols = list(_SYMBOL.iter_unpack(parts[3]))
    slot = headers[11][7] & 0xFFFFFF
    require(0 < slot < len(symbols), "Missing CUDA entry point")
    offset, binding, other, section, value, size = symbols[slot]
    name = _string(parts[2], offset)
    require(
        binding in (2, 0x12, 0x22)
        and (other, section, value, size) == (16, 11, 0, len(code))
        and re.fullmatch(rb"[a-zA-Z_$][a-zA-Z0-9_$]{0,511}", name),
        "Invalid kernel symbol",
    )
    require(
        names
        == [
            b".shstrtab",
            b".strtab",
            b".symtab",
            b".debug_frame",
            b".nv.info",
            b".nv.info." + name,
            b".nv.callgraph",
            b".nv.rel.action",
            b".rel.debug_frame",
            b".nv.constant0." + name,
            b".text." + name,
        ]
        and [h[1:3] for h in headers[1:]]
        == [
            (3, 0),
            (3, 0),
            (2, 0),
            (1, 0),
            (0x70000000, 0),
            (0x70000000, 64),
            (0x70000001, 0),
            (0x7000000B, 0),
            (9, 64),
            (1, 66),
            (1, 6),
        ]
        and headers[9][7] == 4
        and headers[6][7] == headers[10][7] == 11,
        "Unexpected CUDA sections or relocations",
    )
    info = parts[6]
    if info.endswith(bytes.fromhex("041e040000000000")):
        # Accept only the zero-valued trailing record for a validated branch.
        info = info[:-8]
        require(
            any(
                a & 65535 in (0x0947, 0x8947)
                for a, _ in struct.iter_unpack("<QQ", code)
            ),
            "Missing SASS control branch",
        )
    # EIATTR_EXIT_INSTR_OFFSETS contains one byte offset per EXIT, including
    # conditional early returns. Match the record against the code below.
    count = 3 if len(info) % 16 == 12 else 2
    size = 32 + 4 * count
    require(
        size < len(info) <= size + 16 * 32 and (len(info) - size) % 16 == 0,
        "Invalid CUDA parameter table",
    )
    build, bank, symbol, base, length, tag, nbytes = struct.unpack_from(
        "<QIIHHHH", info
    )
    require(
        (build, bank, base, tag, nbytes)
        == (0x7E00043704, 0x80A04, _BANK, 0x1903, length)
        and symbol < len(symbols)
        and symbols[symbol][1:4] == (3, 0, 10)
        and len(parts[10]) == base + length
        and info[-8 - 4 * count : -4 * count]
        == struct.pack("<IHH", 0xFF1B03, 0x1C04, 4 * count),
        "Invalid CUDA constant bank",
    )
    exits = struct.unpack_from("<" + "I" * count, info, len(info) - 4 * count)
    actual = tuple(
        pc * 16
        for pc, (a, _) in enumerate(struct.iter_unpack("<QQ", code))
        if a in (0x794D, 0x094D, 0x894D)
    )
    require(exits == actual, "Mismatched SASS exit table")
    params = {}
    cursor = 0
    for j, (tag, index, ordinal, offset, desc) in enumerate(
        reversed(list(struct.iter_unpack("<IIHHI", info[24 : -8 - 4 * count])))
    ):
        require(
            tag == 0xC1704
            and not index
            and ordinal == j
            and desc in (0x11F000, 0x21F000, 0x31F000),
            "Unknown kernel parameter layout",
        )
        width = desc >> 18
        # A three-word by-value record starts on a four-byte boundary.
        align = 4 if width == 12 else width
        cursor = (cursor + align - 1) // align * align
        require(offset == cursor, "Invalid kernel parameter offset")
        params[base + offset] = (j, width)
        cursor += width
    require(cursor == length, "Invalid kernel argument size")
    return (
        name.decode("ascii"),
        params,
        code,
        exits,
        headers[11][7] >> 24,
    )


class _Stride(NamedTuple):
    head: int
    tail: int
    axis: int
    bound: int
    compare: int
    update: int


def _loop(code, exits):
    """Recognize a single natural loop closed by @!P0 BRA.

    The body must recheck the same signed upper bound after advancing by
    blockDim.x or blockDim.x * gridDim.x. Validate the branch displacement
    before emitting any PTX. The register pass checks the remaining live-ins.
    """
    words = [(a, b & ((1 << 41) - 1)) for a, b in struct.iter_unpack("<QQ", code)]
    jumps = [pc for pc, (a, _) in enumerate(words) if a & 65535 == 0x8947]
    if not jumps:
        return None
    require(len(jumps) == 1, "Unexpected SASS branch count")
    tail = jumps[0]
    first = exits[0] // 16
    branch, flags = words[tail]
    distance = (branch >> 32) - (1 << 32)
    head = tail + 1 + distance // 16
    require(
        0 < first < head < tail
        and distance % 16 == 0
        and branch & 0xFFFFFFFF == 0x8947
        and flags == 0x383FFFF
        and exits[1] == (tail + 1) * 16,
        "Invalid SASS loop target",
    )
    check, mod = words[first - 1]
    require(
        check & 0xFFFFFF == 0x7A0C and mod == 0x3F06270,
        "Expected signed SASS loop guard",
    )
    axis = (check >> 24) & 255
    tests = [pc for pc in range(head, tail) if words[pc] == (check, mod)]
    require(len(tests) == 1, "Missing SASS loop bound")
    updates = [
        pc
        for pc in range(head, tests[0])
        if ((words[pc][0] >> 16) & 255) == axis
        and words[pc][0] & 65535 in (0x7A24, 0x7A10)
    ]
    require(len(updates) == 1, "Expected one SASS loop step")
    return _Stride(head, tail, axis, check >> 32, tests[0], updates[0])


def translate(data):
    name, params, code, exits, limit = _module(data)
    # Virtual register names are single assignment. An overwritten half
    # invalidates its wide value. Only address constructors can produce
    # a pointer operand for global memory.
    regs = {}
    lines = []
    serial = 0
    used = set()
    pointers = set()
    doubles = set()
    addresses = set()
    axes = {
        0x2100: "%tid.x",
        0x2200: "%tid.y",
        0x2300: "%tid.z",
        0x2500: "%ctaid.x",
        0x2600: "%ctaid.y",
        0x2700: "%ctaid.z",
    }
    geometry = {
        0: "%ntid.x",
        256: "%ntid.y",
        512: "%ntid.z",
        768: "%nctaid.x",
        1024: "%nctaid.y",
        1280: "%nctaid.z",
    }
    descriptor = False
    guarded = False
    stored = False
    finished = False
    branch = False
    predicate = None
    selectors = {}
    carry = None
    index_sum = None
    additions = {}
    shift_low = None
    loop = _loop(code, exits)
    require(not loop or len(exits) == 2, "Early return in SASS loop")
    conditional_store = None
    alternate = None
    null_check = None
    checked_tables = set()
    table_addresses = set()
    live = set()
    written = set()
    dimensions = {}
    induction = None
    in_body = False
    pointer_high = None

    def emit(kind, expr):
        nonlocal serial
        serial += 1
        val = f"%{kind}{serial}"
        lines.append(f"{expr[0]} {val}, {expr[1]};")
        return val

    def get(i):
        require(i in regs and regs[i] is not None, "Undefined or partial SASS register")
        if in_body and i not in written:
            live.add(i)
        return regs[i]

    def setreg(i, val, wide=False):
        require(
            i + int(wide) < limit and (not wide or i % 2 == 0),
            "Invalid SASS destination",
        )
        if loop and exits[0] < pc * 16 and pc != loop.update:
            require(
                not i <= loop.axis <= i + int(wide), "Clobbered SASS induction value"
            )
        if in_body:
            written.add(i)
            if wide:
                written.add(i + 1)
        if (
            i % 2
            and regs.get(i - 1, "")
            and regs[i - 1].startswith(("%d", "%fd"))
            and regs.get(i) is None
        ):
            regs.pop(i - 1)
        regs[i] = val
        if wide:
            regs[i + 1] = None

    fields = {
        base + i: (j, i)
        for base, (j, w) in params.items()
        if w == 12
        for i in range(0, w, 4)
    }

    def param(raw, width=4, pointer=False, double=False):
        offset = raw >> 6
        if offset in fields:
            require(
                not raw % 256 and width == 4 and not pointer and not double,
                "Invalid SASS record field access",
            )
            j, delta = fields[offset]
            used.add(j)
            return emit("r", ("ld.param.u32", f"[arg{j}+{delta}]"))
        require(
            not raw % 256 and offset in params and params[offset][1] == width,
            "Invalid SASS constant operand",
        )
        j = params[offset][0]
        require(
            j not in used or ((j in pointers) == pointer and (j in doubles) == double),
            "Inconsistent SASS parameter type",
        )
        used.add(j)
        if double:
            doubles.add(j)
            return emit("fd", ("ld.param.f64", f"[arg{j}]"))
        if pointer:
            pointers.add(j)
        return emit("r" if width == 4 else "d", (f"ld.param.u{8 * width}", f"[arg{j}]"))

    def address(idx, scale, raw, *, unsigned=False):
        ptr = emit("d", ("cvta.to.global.u64", param(raw, 8, True)))
        mul = "mul.wide.u32" if unsigned else "mul.wide.s32"
        delta = emit("d", (mul, f"{idx}, {scale}"))
        return add_pointer(ptr, delta)

    def add_pointer(ptr, delta):
        addr = emit("d", ("add.s64", f"{ptr}, {delta}"))
        addresses.add(addr)
        return addr

    # A wide index is consumable only as a matched pair by .EX and LEA.
    pairs = {}

    def wide(idx, high):
        require((idx, high) in pairs, "Unmatched SASS register pair")
        return pairs[idx, high]

    def as_float(value):
        if value.isdecimal():
            value = emit("r", ("mov.u32", value))
        require(value.startswith("%r"), "Expected a 32-bit SASS operand")
        return emit("f", ("mov.b32", value))

    def float_operand(index):
        return as_float("0" if index == 255 else get(index))

    def float_result(dst, op, *args):
        value = emit("f", (op, ", ".join(args)))
        setreg(dst, emit("r", ("mov.b32", value)))

    for pc, (low, high) in enumerate(struct.iter_unpack("<QQ", code)):
        # Bits 105..125 carry scheduling and reuse hints only.
        require(high >> 62 == 0, "Unknown SASS control flags")
        mod = high & ((1 << 41) - 1)
        op = low & 65535
        dst = (low >> 16) & 255
        src = (low >> 24) & 255
        imm = low >> 32
        extra = mod & 255
        if finished:
            if not branch:
                require(
                    (low, mod) == (0xFFFFFFF000007947, 0x0383FFFF),
                    "Unexpected SASS epilogue",
                )
                branch = True
            else:
                require((low, mod) == (0x7918, 0), "Unexpected code after SASS exit")
            continue
        if index_sum is not None:
            require(op == 0x7211 and mod == 0xF0EFF, "Broken SASS index carry")
        if carry is not None:
            # The validated loop increment writes only the induction register.
            require(
                op in (0x7AB9, 0x7A11) or (loop and pc == loop.update),
                "Broken SASS address pair",
            )
        if pointer_high is not None:
            require(op in (0x7AB9, 0x7A02), "Broken SASS pointer pair")
        if additions:
            require(op in (0x7AB9, 0x7A10), "Broken SASS offset pair")
        if shift_low is not None:
            require(op == 0x7819, "Broken SASS shift pair")
        if pc == 0:
            require(
                (low, mod) in ((0x0A0000017A02, 0xF00), (0x0A00FF017624, 0x078E00FF)),
                "Unknown SASS prologue",
            )
            continue
        if null_check is not None:
            # A two-instruction comparison tests both halves of the loaded
            # pointer. Neither half is otherwise usable as an integer.
            reg, upper = null_check
            require(
                (low, mod)
                == (
                    (255 << 32) | ((reg + int(upper)) << 24) | 0x720C,
                    0x03F05300 if upper else 0x03F05070,
                ),
                "Incomplete SASS 64-bit comparison",
            )
            if upper:
                selectors[0] = emit("p", ("setp.ne.s64", f"{get(reg)}, 0"))
                checked_tables.add(get(reg))
                null_check = None
            else:
                null_check = (reg, True)
            continue
        if conditional_store is not None:
            require(
                (low, mod) == (conditional_store, 0x03800000),
                "Mismatched predicated store and exit",
            )
        if alternate is not None and pc * 16 == exits[1]:
            require(
                stored and (low, mod) == (0x794D, 0x03800000),
                "Expected terminal true arm",
            )
            lines.extend(("bra done;", "alternative:"))
            regs, selectors = alternate
            alternate = None
            stored = False
            continue
        if len(exits) == 3 and pc * 16 == exits[1]:
            require(
                guarded
                and 0 in selectors
                and low in (0x094D, 0x894D)
                and mod == 0x03800000,
                "Unexpected SASS early return",
            )
            if conditional_store is None:
                invert = "!" if low == 0x894D else ""
                lines.append(f"@{invert}{selectors[0]} bra done;")
            else:
                lines.extend(("bra done;", "after_store:"))
                conditional_store = None
            continue
        if (low, mod) == (0x794D, 0x03800000):
            require(stored and pc * 16 == exits[-1], "Unexpected SASS exit")
            finished = True
            continue
        if loop and pc == loop.head:
            require(
                guarded
                and not stored
                and not selectors
                and not carry
                and not additions
                and pointer_high is None
                and shift_low is None,
                "Bad SASS loop entry",
            )
            induction = get(loop.axis)
            require(induction.startswith("%r"), "Invalid SASS induction register")
            lines.append("stride_loop:")
            in_body = True
        if loop and pc == loop.update:
            if op == 0x7A10:
                require(
                    src == loop.axis and not imm and mod == 0x07FFE0FF,
                    "Invalid SASS block increment",
                )
                step = emit("r", ("mov.u32", "%ntid.x"))
            else:
                require(
                    mod == (0x078E0200 | loop.axis)
                    and imm in (0, 768)
                    and dimensions.get(get(src)) == 768 - imm,
                    "Invalid SASS grid increment",
                )
                block = emit("r", ("mov.u32", geometry[imm]))
                step = emit("r", ("mul.lo.s32", f"{get(src)}, {block}"))
            setreg(dst, emit("r", ("add.s32", f"{induction}, {step}")))
            continue
        if loop and pc == loop.compare:
            require(guarded and in_body, "Missing SASS loop guard")
            selectors.pop(0, None)
            lines.append(f"setp.lt.s32 %p2, {get(loop.axis)}, {param(loop.bound)};")
            continue
        if loop and pc == loop.tail:
            require(
                in_body and stored and not ((live & written) - {loop.axis}),
                "Unsupported loop-carried SASS register",
            )
            lines.extend(
                (f"mov.u32 {induction}, {get(loop.axis)};", "@%p2 bra stride_loop;")
            )
            in_body = False
            continue
        require(not stored or op == 0x7986, "Expected terminal SASS stores")
        # S2R and IMAD with register or constant-bank operands.
        if op == 0x0947 and not dst and not src and mod == 0x03800000:
            # Only a forward branch to the instruction after the middle EXIT.
            # Restore the live-ins at the split, never import then-arm writes.
            require(
                not loop
                and len(exits) == 3
                and alternate is None
                and guarded
                and 0 in selectors
                and imm > 0
                and pc * 16 + imm == exits[1]
                and not (carry or additions or index_sum or shift_low or pointer_high),
                "Unexpected SASS branch target",
            )
            lines.append(f"@{selectors[0]} bra alternative;")
            alternate = (regs.copy(), selectors.copy())
        elif op == 0x7919 and not src and not imm and mod in axes:
            setreg(dst, emit("r", ("mov.u32", axes[mod])))
        elif op == 0x7A24 and mod >> 8 == 0x078E02:
            mul = (
                emit("r", ("mov.u32", geometry[imm])) if imm in geometry else param(imm)
            )
            addend = get(extra) if extra != 255 else "0"
            setreg(dst, emit("r", ("mad.lo.s32", f"{get(src)}, {mul}, {addend}")))
        elif op == 0x7624 and mod >> 8 == 0x078E02:
            setreg(
                dst,
                emit("r", ("mad.lo.s32", f"{get(src)}, {get(extra)}, {param(imm)}")),
            )
        elif op == 0x7224 and src == imm == 255 and mod == 0x078E00FF:
            setreg(dst, "0")
        elif op == 0x7224 and src == imm == 255 and mod >> 8 == 0x078E0A:
            setreg(dst, emit("r", ("sub.s32", f"0, {get(extra)}")))
        elif op == 0x7224 and mod == 0x078E02FF:
            setreg(dst, emit("r", ("mul.lo.s32", f"{get(src)}, {get(imm)}")))
        elif op == 0x7224 and mod >> 8 == 0x078E02:
            setreg(
                dst, emit("r", ("mad.lo.s32", f"{get(src)}, {get(imm)}, {get(extra)}"))
            )
        elif op == 0x7217 and mod in (0x03800200, 0x07800200):
            kind = "min.s32" if mod == 0x03800200 else "max.s32"
            setreg(dst, emit("r", (kind, f"{get(src)}, {get(imm)}")))
        elif op == 0x7A25 and not imm and mod >> 8 == 0x078E00:
            require(
                get(extra + 1) == "0" and extra % 2 == 0 and dst % 2 == 0,
                "Invalid wide addend",
            )
            factor = emit("r", ("mov.u32", "%ntid.x"))
            product = emit("d", ("mul.wide.u32", f"{get(src)}, {factor}"))
            addend = emit("d", ("cvt.u64.u32", get(extra)))
            full = emit("d", ("add.s64", f"{product}, {addend}"))
            pairs[full, full + "hi"] = full
            setreg(dst + 1, full + "hi")
            setreg(dst, full)
        elif op == 0x7819 and src == 255 and imm == 31 and mod >> 8 == 0x114:
            idx = get(extra)
            full = emit("d", ("cvt.s64.s32", idx))
            pairs[idx, full + "hi"] = full
            setreg(dst, full + "hi")
        # ISETP.GE.EX, LEA and LEA.HI.X consume matched register halves.
        elif op == 0x7A0C and not dst and mod in (0x03F06100, 0x03F06300):
            require(
                type(predicate) is tuple and predicate[1] + 256 == imm,
                "Unmatched extended compare",
            )
            idx = (
                emit("d", ("cvt.u64.u32", predicate[0]))
                if src == 255
                else wide(predicate[0], get(src))
            )
            bound = param(predicate[1], 8)
            sign = "u" if mod == 0x03F06100 else "s"
            lines.append(f"setp.ge.{sign}64 %p1, {idx}, {bound};")
            predicate = True
        elif op == 0x7824 and guarded and mod == 0x078E00FF and imm in (2, 4, 8):
            # IMAD.SHL gives the low word and SHF.L.U64.HI the high.
            shift_low = (dst, get(src), imm.bit_length() - 1)
            setreg(dst, None)
        elif op == 0x7819 and shift_low is not None and mod >> 8 == 0x102:
            low_reg, value, bits = shift_low
            require(
                dst != low_reg and get(src) == value and imm == bits,
                "Mismatched SASS shift",
            )
            full = emit("d", ("shl.b64", f"{wide(value, get(extra))}, {bits}"))
            pairs[full, full + "hi"] = full
            setreg(low_reg, full)
            setreg(dst, full + "hi")
            shift_low = None
        elif op == 0x7A10 and guarded and mod in (0x07F1E0FF, 0x07F3E0FF):
            # IADD3 and IADD3.X pairs may interleave with separate carry
            # predicates. Neither half can be used as an address alone.
            bit = (mod >> 17) & 1
            require(
                dst % 2 == 0
                and bit not in additions
                and all(other[0] != dst for other in additions.values()),
                "Overlapping SASS carry",
            )
            additions[bit] = (dst, get(src), imm)
            setreg(dst, None, True)
        elif op == 0x7A10 and mod in (0x007FE4FF, 0x00FFE4FF):
            bit = mod >> 23
            require(bit in additions, "Missing SASS carry")
            low_reg, value, address_raw = additions.pop(bit)
            require(
                dst == low_reg + 1 and imm == address_raw + 256,
                "Mismatched SASS offset",
            )
            delta = wide(value, get(src))
            ptr = emit("d", ("cvta.to.global.u64", param(address_raw, 8, True)))
            setreg(low_reg, add_pointer(ptr, delta), True)
        elif op == 0x7A11 and mod in (0x078010FF, 0x078018FF):
            require(guarded and carry is None and dst % 2 == 0, "Invalid SASS LEA")
            carry = (dst, get(src), imm, (mod >> 11) & 31)
            # LEA writes only the low register. Its high companion can
            # still read the old upper register before replacing it.
            selectors.pop(0, None)
            setreg(dst, None)
        elif op == 0x7A11 and mod >> 8 in (0xF14, 0xF1C):
            shift = (mod >> 11) & 31
            require(
                carry == (dst - 1, get(src), imm - 256, shift), "Missing SASS carry"
            )
            idx = (
                emit("d", ("cvt.u64.u32", get(src)))
                if extra == 255
                else wide(get(src), get(extra))
            )
            ptr = emit("d", ("cvta.to.global.u64", param(imm - 256, 8, True)))
            delta = emit("d", ("shl.b64", f"{idx}, {shift}"))
            setreg(dst - 1, add_pointer(ptr, delta), True)
            carry = None
        elif op == 0x7A0C and not dst and mod in (0x03F06270, 0x03F06070):
            require(not guarded and predicate is None, "Repeated SASS predicate")
            if mod == 0x03F06270 or (imm >> 6 in params and params[imm >> 6][1] == 4):
                sign = "s" if mod == 0x03F06270 else "u"
                lines.append(f"setp.ge.{sign}32 %p1, {get(src)}, {param(imm)};")
                predicate = True
            else:
                predicate = (get(src), imm)
        elif (
            op == 0x720C and not dst and mod in (0x701670, 0x703670, 0x704670, 0x706670)
        ):
            # ISETP.<relation>.OR P0, PT, Ra, Rb, P0. Only the pre-exit
            # guard can accumulate a register comparison into P0.
            require(predicate is True and not guarded, "Missing SASS bounds predicate")
            comparison = {1: "lt", 3: "le", 4: "gt", 6: "ge"}[(mod >> 12) & 7]
            lines.append(f"setp.{comparison}.s32 %p2, {get(src)}, {get(imm)};")
            lines.append("or.pred %p1, %p1, %p2;")
        elif op == 0x7A0C and not dst and mod in (0x706670, 0x705670):
            require(predicate is True and not guarded, "Missing first SASS predicate")
            comparison = "ge" if mod == 0x706670 else "ne"
            lines.append(f"setp.{comparison}.s32 %p2, {get(src)}, {param(imm)};")
            lines.append("or.pred %p1, %p1, %p2;")
        elif (low, mod) == (0x094D, 0x03800000):
            require(
                not guarded and predicate is True and pc * 16 == exits[0],
                "Unsupported SASS branch",
            )
            lines.append("@%p1 bra done;")
            guarded = True
        # MOV, ULDC and IMAD.WIDE prepare data and the global descriptor.
        elif op == 0x7424 and src == 255 and mod == 0x078E00FF:
            setreg(dst, str(imm))
        elif op == 0x7802 and not src and mod == 0xF00:
            setreg(dst, str(imm))
        elif (low, mod) == (0x460000047AB9, 0xA00):
            descriptor = True
        elif op == 0x7A02 and not src and mod == 0xF00 and pointer_high is not None:
            require(
                pointer_high == (dst + 1, imm + 256), "Unmatched SASS pointer halves"
            )
            ptr = emit("d", ("cvta.to.global.u64", param(imm, 8, True)))
            addresses.add(ptr)
            setreg(dst, ptr, True)
            pointer_high = None
        elif (
            op == 0x7A02
            and not src
            and mod == 0xF00
            and dst % 2
            and imm % 256 == 0
            and params.get((imm >> 6) - 4, (0, 0))[1] == 8
        ):
            pointer_high = (dst, imm)
            setreg(dst, None)
        elif op == 0x7A02 and not src and mod == 0xF00 and imm in geometry:
            value = emit("r", ("mov.u32", geometry[imm]))
            dimensions[value] = imm
            setreg(dst, value)
        elif (op == 0x7A02 and not src and mod == 0xF00) or (
            op == 0x7624 and src == 255 and mod == 0x078E00FF
        ):
            setreg(dst, param(imm))
        elif op == 0x7625 and mod >> 8 in (0x078E02, 0x078E00):
            require(get(extra) in ("4", "8", "16"), "Invalid SASS stride")
            setreg(
                dst,
                address(get(src), get(extra), imm, unsigned=mod >> 8 == 0x078E00),
                True,
            )
        # LDG.E, arithmetic and STG.E. No unverified memory offsets.
        elif op == 0x7981 and mod == 0xC1E1300 and imm == 4:
            require(
                descriptor and guarded and get(src) in addresses, "Invalid byte load"
            )
            setreg(dst, emit("r", ("ld.global.s8", f"[{get(src)}]")))
        elif op == 0x7981 and mod in (0xC1E1900, 0xC1E9900) and imm in (4, 0x404):
            require(
                descriptor and guarded and get(src) in addresses,
                "Invalid SASS load",
            )
            suffix = "+4" if imm == 0x404 else ""
            if get(src) in table_addresses:
                # This indirect ABI accepts FP32 segments. Bitcast into the
                # register file without changing the checked segment tag.
                word = emit("f", ("ld.global.f32", f"[{get(src)}{suffix}]"))
                setreg(dst, emit("r", ("mov.b32", word)))
            else:
                setreg(dst, emit("r", ("ld.global.u32", f"[{get(src)}{suffix}]")))
        elif op == 0x7825 and imm in (4, 8, 16) and mod >> 8 == 0x078E02:
            require(
                get(extra) in checked_tables and len(exits) == 3 and pc * 16 > exits[1],
                "Expected checked SASS pointer table",
            )
            ptr = emit("d", ("cvta.to.global.u64", get(extra)))
            delta = emit("d", ("mul.wide.s32", f"{get(src)}, {imm}"))
            target = add_pointer(ptr, delta)
            table_addresses.add(target)
            setreg(dst, target, True)
        elif op == 0x7981 and mod == 0xC1E1B00 and imm == 4:
            require(
                descriptor and guarded and get(src) in addresses, "Invalid double load"
            )
            if (
                len(exits) == 3
                and exits[1] == (pc + 3) * 16
                and struct.unpack_from("<Q", code, exits[1])[0] == 0x894D
                and (struct.unpack_from("<Q", code, 16 * (pc + 1))[0] & 0xFFFF)
                == 0x720C
            ):
                setreg(dst, emit("d", ("ld.global.u64", f"[{get(src)}]")), True)
                null_check = (dst, False)
            else:
                setreg(dst, emit("fd", ("ld.global.f64", f"[{get(src)}]")), True)
        elif op == 0x7310 and not src and mod == 0x201800:
            setreg(dst, emit("fd", ("cvt.f64.f32", float_operand(imm))), True)
        elif op == 0x7310 and not src and mod == 0x301000:
            require(get(imm).startswith("%fd"), "Expected aligned double")
            float_result(dst, "cvt.rn.f32.f64", get(imm))
        elif op == 0x7228 and mod == 0:
            require(
                all(get(i).startswith("%fd") for i in (src, imm)),
                "Expected double operands",
            )
            setreg(dst, emit("fd", ("mul.f64", f"{get(src)}, {get(imm)}")), True)
        elif op == 0x7429 and mod == 0x100:
            require(get(src).startswith("%fd"), "Expected double operand")
            scalar = emit("fd", ("mov.f64", f"0d{imm:08X}00000000"))
            setreg(dst, emit("fd", ("sub.f64", f"{scalar}, {get(src)}")), True)
        elif op in (0x7A28, 0x7629) and mod == 0:
            require(get(src).startswith("%fd"), "Invalid double operand")
            instr = "mul.f64" if op == 0x7A28 else "add.f64"
            setreg(
                dst,
                emit("fd", (instr, f"{get(src)}, {param(imm, 8, double=True)}")),
                True,
            )
        elif op == 0x7986 and mod == 0xC101B04 and not dst:
            require(
                guarded and descriptor and get(src) in addresses and imm % 2 == 0,
                "Invalid wide store",
            )
            if get(imm).startswith("%fd"):
                lines.append(f"st.global.f64 [{get(src)}], {get(imm)};")
            else:
                value = wide(get(imm), get(imm + 1))
                lines.append(f"st.global.u64 [{get(src)}], {value};")
            stored = True
        elif op == 0x7210 and mod == 0x07F1E0FF and in_body:
            # IADD3 followed by LEA.HI.X.SX32 adds a sign-extended index to
            # an unsigned low word. The upper half is only usable as a pair.
            require(
                pc < loop.update and imm == loop.axis and dst != imm,
                "Invalid index add",
            )
            selectors.pop(0, None)
            base = emit("d", ("cvt.u64.u32", get(src)))
            inc = emit("d", ("cvt.s64.s32", get(imm)))
            index_sum = (dst, emit("d", ("add.s64", f"{base}, {inc}")))
            setreg(dst, None)
        elif op == 0x7211 and mod == 0xF0EFF and index_sum is not None:
            lo, value = index_sum
            require(
                src == loop.axis and imm == 255 and dst != lo, "Invalid index high word"
            )
            pairs[value, value + "hi"] = value
            setreg(lo, value)
            setreg(dst, value + "hi")
            index_sum = None
        elif op == 0x7A10 and mod >> 8 == 0x07FFE9:
            first = emit("r", ("sub.s32", f"{param(imm)}, {get(src)}"))
            setreg(dst, emit("r", ("sub.s32", f"{first}, {get(extra)}")))
        elif op == 0x7210 and mod == 0x07FFE0FF:
            setreg(dst, emit("r", ("add.s32", f"{get(src)}, {get(imm)}")))
        elif op == 0x7810 and mod == 0x07FFE0FF:
            setreg(dst, emit("r", ("add.s32", f"{get(src)}, {imm}")))
        elif op == 0x7211 and mod == 0x078F08FF and src == imm:
            # LEA.HI adds the high bits of the shifted source to the addend.
            bit = emit("r", ("shr.u32", f"{get(src)}, 31"))
            setreg(dst, emit("r", ("add.s32", f"{get(imm)}, {bit}")))
        elif op in (0x7811, 0x7211) and mod == 0x078FFAFF:
            half = emit("r", ("shr.s32", f"{get(src)}, 1"))
            addend = get(imm) if op == 0x7211 else str(imm)
            setreg(dst, emit("r", ("add.s32", f"{half}, {addend}")))
        elif op == 0x7245 and src == 0 and mod in (0x201400, 0x201000):
            float_result(
                dst, "cvt.rn.f32.s32" if mod == 0x201400 else "cvt.rn.f32.u32", get(imm)
            )
        elif (
            op in (0x720C, 0x780C)
            and guarded
            and not dst
            and mod == 0x03F04270
            and not loop
        ):
            rhs = (
                get(imm) if op == 0x720C else str(imm - (1 << 32) if imm >> 31 else imm)
            )
            selectors[0] = emit("p", ("setp.gt.s32", f"{get(src)}, {rhs}"))
        elif (
            op == 0x720C
            and guarded
            and not dst
            and imm == 255
            and mod == 0x03F06270
            and not loop
        ):
            selectors[0] = emit("p", ("setp.ge.s32", f"{get(src)}, 0"))
        elif (
            op == 0x7A0B
            and not dst
            and guarded
            and mod in (0x03F0C000, 0x04706000, 0x03F04000, 0x03F0D000, 0x03F0E000)
        ):
            require(not loop or pc < loop.compare, "SASS loop predicate overwritten")
            cmp = {4: "gt", 6: "ge", 12: "gtu", 13: "neu", 14: "geu"}[(mod >> 12) & 15]
            pred = emit(
                "p",
                (f"setp.{cmp}.f32", f"{float_operand(src)}, {as_float(param(imm))}"),
            )
            if mod == 0x04706000:
                require(0 in selectors, "Missing SASS comparison predicate")
                inv = emit("p", ("not.pred", selectors[0]))
                pred = emit("p", ("and.pred", f"{pred}, {inv}"))
            selectors[0] = pred
        elif (op in (0x720A, 0x7A0A) and mod in (0x03804000, 0x03803000)) or (
            op == 0x720A and mod == 0x03802000
        ):
            # FSET.BF materializes 1.0 or 0.0 without writing P0. LE is
            # ordered, so a NaN cannot be implemented by inverting GT.
            rhs = float_operand(imm) if op == 0x720A else as_float(param(imm))
            cmp = {0x03804000: "gt", 0x03803000: "le", 0x03802000: "eq"}[mod]
            pred = emit("p", (f"setp.{cmp}.f32", f"{float_operand(src)}, {rhs}"))
            float_result(dst, "selp.f32", "0f3f800000", "0f00000000", pred)
        elif op == 0x7A0C and guarded and not dst and mod == 0x03F04070:
            # ISETP.GT.U32.AND P0, PT, Ra, constant, PT
            require(not loop or pc < loop.compare, "SASS loop predicate overwritten")
            selectors[0] = emit("p", ("setp.gt.u32", f"{get(src)}, {param(imm)}"))
        elif op == 0x7807 and mod == 0x04000000 and src == 255:
            require(0 in selectors, "Missing SASS immediate selection predicate")
            # SEL Rd, RZ, immediate, !P0 copies the immediate when P0 holds.
            setreg(dst, emit("r", ("selp.u32", f"{imm}, 0, {selectors[0]}")))
        elif op == 0x8A20 and mod == 0x400000:
            # @!P0 FMUL preserves the prior destination when P0 is true.
            require(0 in selectors, "Missing SASS multiply predicate")
            prior = as_float(get(dst))
            args = f"{float_operand(src)}, {as_float(param(imm))}"
            product = emit("f", ("mul.f32", args))
            float_result(dst, "selp.f32", prior, product, selectors[0])
        elif (
            op == 0x720B
            and guarded
            and not dst
            and mod in (0x03F04000, 0x03F06000, 0x03F0D000, 0x03F2D000, 0x03F0E000)
        ):
            # FSETP.AND with PT. These write data predicates after the
            # bounds branch. Keep both P0 and P1 live for nested choices.
            require(not loop or pc < loop.compare, "SASS loop predicate overwritten")
            comparison = {4: "gt", 6: "ge", 13: "neu", 14: "geu"}[(mod >> 12) & 15]
            selectors[(mod >> 17) & 1] = emit(
                "p",
                (
                    f"setp.{comparison}.f32",
                    f"{float_operand(src)}, {float_operand(imm)}",
                ),
            )
        elif (op == 0x7808 and mod == 0) or (
            op == 0x7208 and mod in (0, 0x100, 0x800000)
        ):
            pred = mod >> 23
            require(pred in selectors, "Missing SASS selection predicate")
            lhs = float_operand(src)
            if mod & 0x100:
                lhs = emit("f", ("neg.f32", lhs))
            rhs = as_float(str(imm)) if op == 0x7808 else float_operand(imm)
            float_result(dst, "selp.f32", lhs, rhs, selectors[pred])
        elif op == 0x7221 and mod == 0x200 and imm == 0x800000FF:
            float_result(dst, "abs.f32", float_operand(src))
        elif op in (0x7220, 0x7A20) and mod == 0x400000:
            rhs = get(imm) if op == 0x7220 else param(imm)
            float_result(dst, "mul.f32", as_float(get(src)), as_float(rhs))
        elif op in (0x7221, 0x7621) and mod in (0, 0x100):
            lhs = as_float(get(src))
            rhs = as_float(get(imm) if op == 0x7221 else param(imm))
            if mod == 0x100:  # FADD -Ra, Rb
                float_result(dst, "sub.f32", rhs, lhs)
            else:
                float_result(dst, "add.f32", lhs, rhs)
        elif op == 0x7421 and mod in (0, 0x100):
            rhs = as_float(emit("r", ("mov.u32", str(imm))))
            if mod:
                float_result(dst, "sub.f32", rhs, as_float(get(src)))
            else:
                float_result(dst, "add.f32", as_float(get(src)), rhs)
        elif op == 0x7209 and mod in (0x03800000, 0x07800000):
            kind = "min.f32" if mod == 0x03800000 else "max.f32"
            float_result(dst, kind, float_operand(src), float_operand(imm))
        elif op == 0x7820 and mod == 0x400000:
            float_result(dst, "mul.f32", float_operand(src), f"0f{imm:08X}")
        elif op == 0x7A09 and mod in (0x03800000, 0x07800000):
            rhs = as_float(param(imm & 0x7FFFFFFF))
            if imm >> 31:
                rhs = emit("f", ("neg.f32", rhs))
            kind = "min.f32" if mod == 0x03800000 else "max.f32"
            float_result(dst, kind, as_float(get(src)), rhs)
        elif op == 0x7819 and mod == 0x6FF and imm < 32:
            # SHF.L.U32 with a zero low source is a logical shift.
            word = get(src)
            require(word.startswith("%r") or word.isdecimal(), "Invalid shift source")
            setreg(dst, emit("r", ("shl.b32", f"{word}, {imm}")))
        elif op == 0x7308 and not src and mod == 0x800:
            float_result(dst, "ex2.approx.ftz.f32", float_operand(imm))
        elif op == 0x7423 and mod >> 8 in (0x20, 0x40):
            # FFMA with immediate addend. Preserve the distinct rounding
            # modes used for range reduction before MUFU.EX2.
            # Expose MOV immediates as PTX constants so the shared LLVM
            # backend can prove its supported downward-rounding range.
            word = "0" if extra == 255 else get(extra)
            factor = f"0f{int(word):08X}" if word.isdecimal() else as_float(word)
            args = f"{float_operand(src)}, {factor}, 0f{imm:08X}"
            if mod & 0x2000:
                value = emit("f", ("fma.rn.f32", args))
                float_result(dst, "cvt.sat.f32.f32", value)
            else:
                value = emit("f", ("fma.rm.f32", args))
                setreg(dst, emit("r", ("mov.b32", value)))
        elif op == 0x7423 and mod == (0x100 | extra):
            lhs = emit("f", ("neg.f32", float_operand(src)))
            float_result(
                dst, "fma.rn.f32", lhs, float_operand(extra), as_float(str(imm))
            )
        elif op in (0x7223, 0x7823, 0x7A23) and mod in (extra, 0x800 | extra):
            rhs = str(imm) if op == 0x7823 else get(imm) if op == 0x7223 else param(imm)
            addend = as_float(get(extra))
            if mod & 0x800:
                addend = emit("f", ("neg.f32", addend))
            float_result(dst, "fma.rn.f32", as_float(get(src)), as_float(rhs), addend)
        elif op in (0x0986, 0x8986) and mod == 0xC101904 and not dst:
            # Combine a predicated store immediately followed by an EXIT
            # on the same predicate into a conditional block in the IR.
            require(
                guarded
                and descriptor
                and get(src) in addresses
                and 0 in selectors
                and len(exits) == 3
                and exits[1] == 16 * (pc + 1),
                "Invalid conditional store",
            )
            conditional_store = 0x094D if op == 0x0986 else 0x894D
            invert = "!" if op == 0x0986 else ""
            value = "0" if imm == 255 else get(imm)
            lines.extend(
                (
                    f"@{invert}{selectors[0]} bra after_store;",
                    f"st.global.u32 [{get(src)}], {value};",
                )
            )
        elif op == 0x7986 and mod == 0xC101904 and not dst:
            require(
                guarded and descriptor and get(src) in addresses,
                "Invalid SASS store",
            )
            value = "0" if imm == 255 else get(imm)
            if get(src) in table_addresses:
                word = as_float(value)
                lines.append(f"st.global.f32 [{get(src)}], {word};")
            else:
                lines.append(f"st.global.u32 [{get(src)}], {value};")
            stored = True
        else:
            require(False, f"Unsupported SM89 instruction 0x{op:04x}")
    require(
        branch and len(used) == len(params) and carry is None, "Incomplete SASS program"
    )
    args = ", ".join(
        f".param .align 4 .b8 arg{j}[{w}]"
        if w == 12
        else f".param .{'f' if j in doubles else 'u'}{8 * w} arg{j}"
        for j, w in params.values()
    )
    require(serial < 128, "SASS program too large")
    return "\n".join(
        [
            ".version 8.5",
            ".target sm_89",
            ".address_size 64",
            f".visible .entry {name}({args})",
            "{",
            ".reg .pred %p<128>;",
            ".reg .b32 %r<128>;",
            ".reg .b64 %d<128>;",
            ".reg .f32 %f<128>;",
            ".reg .f64 %fd<128>;",
            *lines,
            "done:",
            "ret;",
            "}",
        ]
    )
