"""Lift a small SM89 SASS subset from CUDA 12.6 ELF64 to the checked PTX IR.

Only single-entry programs with register arithmetic, an early bound check
and one final 32-bit or 64-bit store qualify. No relocation, linking or driver calls.
"""

import re
import struct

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
    require(
        40 < len(info) <= 40 + 16 * 32 and (len(info) - 40) % 16 == 0,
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
        and info[-16:-8] == bytes.fromhex("031bff00041c0800"),
        "Invalid CUDA constant bank",
    )
    params = {}
    cursor = 0
    for j, (tag, index, ordinal, offset, desc) in enumerate(
        reversed(list(struct.iter_unpack("<IIHHI", info[24:-16])))
    ):
        require(
            tag == 0xC1704
            and not index
            and ordinal == j
            and desc in (0x11F000, 0x21F000),
            "Unknown kernel parameter layout",
        )
        width = desc >> 18
        cursor = (cursor + width - 1) // width * width
        require(offset == cursor, "Invalid kernel parameter offset")
        params[base + offset] = (j, width)
        cursor += width
    require(cursor == length, "Invalid kernel argument size")
    return (
        name.decode("ascii"),
        params,
        code,
        struct.unpack_from("<II", info, len(info) - 8),
        headers[11][7] >> 24,
    )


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
    carry = None

    def emit(kind, expr):
        nonlocal serial
        serial += 1
        val = f"%{kind}{serial}"
        lines.append(f"{expr[0]} {val}, {expr[1]};")
        return val

    def get(i):
        require(i in regs and regs[i] is not None, "Undefined or partial SASS register")
        return regs[i]

    def setreg(i, val, wide=False):
        require(
            i + int(wide) < limit and (not wide or i % 2 == 0),
            "Invalid SASS destination",
        )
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

    def param(raw, width=4, pointer=False, double=False):
        offset = raw >> 6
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

    def address(idx, scale, raw):
        ptr = emit("d", ("cvta.to.global.u64", param(raw, 8, True)))
        delta = emit("d", ("mul.wide.s32", f"{idx}, {scale}"))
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
        if carry is not None:
            require(op in (0x7AB9, 0x7A11), "Broken SASS address pair")
        if pc == 0:
            require(
                (low, mod) in ((0x0A0000017A02, 0xF00), (0x0A00FF017624, 0x078E00FF)),
                "Unknown SASS prologue",
            )
            continue
        if (low, mod) == (0x794D, 0x03800000):
            require(stored and pc * 16 == exits[1], "Unexpected SASS exit")
            finished = True
            continue
        require(not stored, "Expected final SASS store")
        # S2R and IMAD with register or constant-bank operands.
        if op == 0x7919 and not src and not imm and mod in axes:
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
        elif op == 0x7A0C and not dst and mod == 0x03F06100:
            require(
                type(predicate) is tuple and predicate[1] + 256 == imm,
                "Unmatched extended compare",
            )
            idx = wide(predicate[0], get(src))
            bound = param(predicate[1], 8)
            lines.append(f"setp.ge.u64 %p1, {idx}, {bound};")
            predicate = True
        elif op == 0x7A11 and mod == 0x078010FF:
            require(guarded and carry is None and dst % 2 == 0, "Invalid SASS LEA")
            carry = (dst, get(src), imm)
            setreg(dst, None, True)
        elif op == 0x7A11 and mod >> 8 == 0xF14:
            require(carry == (dst - 1, get(src), imm - 256), "Missing SASS carry")
            idx = wide(get(src), get(extra))
            ptr = emit("d", ("cvta.to.global.u64", param(imm - 256, 8, True)))
            delta = emit("d", ("shl.b64", f"{idx}, 2"))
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
        elif (low, mod) == (0x094D, 0x03800000):
            require(
                not guarded and predicate is True and pc * 16 == exits[0],
                "Unsupported SASS branch",
            )
            lines.append("@%p1 bra done;")
            guarded = True
        # MOV, ULDC and IMAD.WIDE prepare data and the global descriptor.
        elif op == 0x7802 and not src and mod == 0xF00:
            setreg(dst, str(imm))
        elif (low, mod) == (0x460000047AB9, 0xA00):
            descriptor = True
        elif (op == 0x7A02 and not src and mod == 0xF00) or (
            op == 0x7624 and src == 255 and mod == 0x078E00FF
        ):
            setreg(dst, param(imm))
        elif op == 0x7625 and mod >> 8 == 0x078E02:
            require(get(extra) in ("4", "8", "16"), "Invalid SASS stride")
            setreg(dst, address(get(src), get(extra), imm), True)
        # LDG.E, arithmetic and STG.E. No unverified memory offsets.
        elif op == 0x7981 and mod in (0xC1E1900, 0xC1E9900) and imm in (4, 0x404):
            require(
                descriptor and guarded and get(src) in addresses,
                "Invalid SASS load",
            )
            suffix = "+4" if imm == 0x404 else ""
            setreg(dst, emit("r", ("ld.global.u32", f"[{get(src)}{suffix}]")))
        elif op == 0x7981 and mod == 0xC1E1B00 and imm == 4:
            require(
                descriptor and guarded and get(src) in addresses, "Invalid double load"
            )
            setreg(dst, emit("fd", ("ld.global.f64", f"[{get(src)}]")), True)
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
                guarded
                and descriptor
                and get(src) in addresses
                and get(imm).startswith("%fd"),
                "Invalid double store",
            )
            lines.append(f"st.global.f64 [{get(src)}], {get(imm)};")
            stored = True
        elif op == 0x7210 and mod == 0x07FFE0FF:
            setreg(dst, emit("r", ("add.s32", f"{get(src)}, {get(imm)}")))
        elif op in (0x7220, 0x7A20) and mod == 0x400000:
            a = emit("f", ("mov.b32", get(src)))
            b = emit("f", ("mov.b32", get(imm) if op == 0x7220 else param(imm)))
            val = emit("f", ("mul.f32", f"{a}, {b}"))
            setreg(dst, emit("r", ("mov.b32", val)))
        elif op == 0x7986 and mod == 0xC101904 and not dst:
            require(
                guarded and descriptor and get(src) in addresses,
                "Invalid SASS store",
            )
            lines.append(f"st.global.u32 [{get(src)}], {get(imm)};")
            stored = True
        else:
            require(False, f"Unsupported SM89 instruction 0x{op:04x}")
    require(
        branch and len(used) == len(params) and carry is None, "Incomplete SASS program"
    )
    args = ", ".join(
        f".param .{'f' if j in doubles else 'u'}{8 * w} arg{j}"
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
            ".reg .pred %p<2>;",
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
