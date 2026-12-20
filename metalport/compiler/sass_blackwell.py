"""CUDA 12.8 single-entry Blackwell image checks and native section mapping.

Only the SASS image is executable. The parallel .nv.merc representation is
neither interpreted nor passed to a secondary compiler.
"""

import struct
from .ir import require

TARGETS = (100, 101, 120)
IDENT = b"\x7fELF\x02\x01\x01A\x08"
COMPAT = (
    bytes.fromhex("02020100020505000203000002060100"),
    bytes.fromhex("02020200020505000203000002060100"),
)
_CUVER = bytes.fromhex(
    "0c0000000c000000e80300004e564944494120436f72700001005a000100000001000000"
)
_TOOL = bytes.fromhex(
    "0c00000088000000d00700004e564944494120436f72700080000000000000000100000007000000360000006000000000"
)
_TOOL += b"ptxas\0Cuda compilation tools, release 12.8, V12.8.93\0Build cuda_12.8.r12.8/compiler.35583870_0\0-arch sm_"


def profile(arch, flags):
    return arch in TARGETS and flags == 0x6000002 | (arch << 8)


def _sidecar(names, headers, name, rela, relocated, initialized):
    # No shadow section can alias a native range, have SHF_ALLOC, or
    # introduce another native symbol table or code/relocation section.
    expected = [
        (b".nv.capmerc.text." + name, 0x70000016, 0),
        (b".nv.merc.debug_frame", 1, 0),
        (b".nv.merc.nv.info", 0x70000083, 0),
        (b".nv.merc.nv.info." + name, 0x70000083, 64),
    ]
    if rela:
        expected.append((b".nv.merc.rela.text." + name, 0x70000082, 64))
    if relocated:
        expected.append((b".nv.merc.rela.nv.constant.pic", 0x70000082, 64))
    expected.append((b".nv.merc.rela.debug_frame", 0x70000082, 64))
    if relocated:
        expected.append((b".nv.merc.nv.constant.pic", 0x7000007D, 2))
    if initialized:
        expected.append((b".nv.merc.nv.global.init", 0x70000008, 3))
    expected.extend(
        [
            (b".nv.merc.nv.shared.reserved.0", 0x70000015, 3),
            (b".nv.merc.symtab", 0x70000085, 0),
        ]
    )
    require(
        [(n, t, flags | 0x10000000) for n, t, flags in expected]
        == [(n, h[1], h[2]) for n, h in zip(names, headers)],
        "Unknown Blackwell sidecar",
    )


def sections(data, headers, parts, names, ph, n):
    from .sass import _SYMBOL, _string
    from .sass_targets import TOOLKIT

    arch = data[49]
    labels = [b"", *names]
    require(
        labels[5:7] == [b".note.nv.tkinfo", b".note.nv.cuver"]
        and labels[9] == b".nv.compat"
        and headers[5][1:3] == (7, 0x2000000)
        and headers[6][1:3] == (7, 0x1000040)
        and headers[9][1:3] == (0x70000086, 0)
        and parts[5] == _TOOL + str(arch).encode() + b" \0\0\0"
        and parts[6] in (_CUVER, _CUVER[:26] + bytes([arch]) + _CUVER[27:])
        and parts[9] in (COMPAT if arch == 120 else COMPAT[:1]),
        "Unverified Blackwell target or toolchain",
    )
    rela = labels[11].startswith(b".rela.text.")
    relocated = labels[11 + rela] == b".rela.nv.constant4"
    first = 12 + rela + relocated
    text = first + relocated
    name = labels[text].removeprefix(b".text.")
    shared = labels[text + 1] == b".nv.shared." + name
    initialized = labels[text + 1] == b".nv.global.init"
    reserved = text + 1 + int(shared or initialized)
    bank = text + 2 + int(shared or relocated)
    require(
        not (shared and relocated)
        and (not initialized or relocated)
        and labels[reserved] == b".nv.shared.reserved.0"
        and headers[reserved][1:3] == (8, 3)
        and headers[reserved][5:]
        == ((192, 0, 0, 16, 0) if arch == 101 else (64, 0, 0, 1, 0))
        and labels[bank] == b".nv.constant0." + name
        and headers[bank][7] == text
        and headers[8][7] == text
        and headers[6][6:] == (5, 9, 4, 0)
        and headers[first - 1][6:] == (3, 4, 8, 24)
        and len(parts[first - 1]) % 24 == 0
        and (not rela or headers[11][5:] == (0, 3, text, 8, 24)),
        "Invalid native Blackwell sections",
    )
    _sidecar(
        labels[bank + 1 :], headers[bank + 1 :], name, rela, relocated, initialized
    )
    program = [(kind, 4, ph, 0, 0, n * 56, n * 56, 8) for kind in (6, 1)]
    if relocated:
        program.append(
            (1, 4, headers[first][4], 0, 0, len(parts[first]), len(parts[first]), 8)
        )
    program.append(
        (1, 5, headers[text][4], 0, 0, len(parts[text]), len(parts[text]), 8)
    )
    align = 16 if arch == 101 else 1
    initial = (len(parts[text + 1]) + align - 1) // align * align
    size = (
        (sum(headers[j][5] for j in range(text + 1, bank)) + align - 1) // align * align
    )
    start = headers[text + 1][4]
    if relocated and not initialized:
        size = sum(headers[j][5] for j in range(text + 1, bank))
    require(
        all(
            headers[j][4] == start + (initial if j > text + 1 else 0)
            for j in range(text + 1, bank)
        ),
        "Noncontiguous native storage",
    )
    program.append((1, 6, start, 0, 0, initial, size, 8))
    program.append(
        (1, 4, headers[bank][4], 0, 0, len(parts[bank]), len(parts[bank]), 8)
    )
    require(
        list(struct.iter_unpack("<IIQQQQQQ", data[ph:])) == program,
        "Invalid Blackwell program headers",
    )
    # Compact the native section indices. Keep symbol ordinals intact for
    # relocations, EIATTR records and parameter bank references.
    kept = [i for i in range(bank + 1) if i not in (5, 6, 9, reserved)]
    index = {j: i for i, j in enumerate(kept)}
    hs = [headers[i] for i in kept]
    ps = [parts[i] for i in kept]
    ns = [labels[i] for i in kept[1:]]
    for i in (8, bank, *range(11, first), *range(text + 1, bank)):
        if i == reserved:
            continue
        h = headers[i]
        require(h[7] in index)
        hs[index[i]] = (*h[:7], index[h[7]], *h[8:])
    pending = {
        b".nv.reservedSmem.offset0": (33, 0, 0, 64, 4),
        b"__nv_reservedSMEM_offset_0_alias": (32, 160, reserved, 64, 0),
    }
    if arch == 101:
        pending[b".nv.shared.reserved.0"] = (3, 0, reserved, 0, 0)
        pending[b"__nv_reservedSMEM_gb10b_war_var"] = (33, 0, reserved, 64, 128)
    if shared:
        pending[b".nv.reservedSmem.cap"] = (33, 0, 0, 1024, 4)
    require(len(ps[3]) % 24 == 0 and len(ps[3]) <= 20 * 24)
    symbols = bytearray()
    for off, bind, attr, seg, start, extent in _SYMBOL.iter_unpack(ps[3]):
        if bind in (32, 33) or seg == reserved:
            key = _string(ps[2], off)
            require(
                pending.pop(key, None) == (bind, attr, seg, start, extent),
                "Invalid shared reservation",
            )
            symbols += _SYMBOL.pack(0, 0, int(key == b".nv.reservedSmem.cap"), 0, 0, 0)
        else:
            require(
                seg in index and (not attr or attr == 16), "Unexpected Blackwell symbol"
            )
            symbols += _SYMBOL.pack(off, bind, attr, index[seg], start, extent)
    require(not pending)
    ps[3] = bytes(symbols)
    info = ps[6]
    if arch == 101:
        cursor = 8
        while info[cursor : cursor + 4] == bytes.fromhex("04170c00"):
            cursor += 16
        require(info[cursor : cursor + 4] == bytes.fromhex("01410000"))
        info = info[:cursor] + info[cursor + 4 :]
    tail = struct.pack("<II", 0x43604, 0 if arch == 120 else 8)
    require(
        info.startswith(bytes.fromhex("0437040080000000")) and info.endswith(tail),
        "Invalid Blackwell kernel attributes",
    )
    # The native parameter and exit records have the Hopper representation.
    ps[6] = TOOLKIT + info[8:-8] + struct.pack("<II", 0x43604, 8)
    return hs, ps, ns, index[text], index[first], False, shared, relocated


def arithmetic(alu, op, dst, src, imm, mod):
    ins = alu.ins
    if op in (0x217, 0x817, 0xC17):
        require(mod & ~0x4000600 == (0xBFFE000 if op == 0xC17 else 0x3FFE000))
        maximum = mod & 0x4000000
        signed = mod & 512
        if not mod & 1024:
            fn = ("max" if maximum else "min") + (".s32" if signed else ".u32")
            alu.put(dst, ins(fn, alu.get(src), alu.operand(op, imm)))
        else:
            require(dst % 2 == 0)
            a = alu.pair(src)
            b = alu.pair(imm) if op == 0x217 else str(imm - (imm >> 31 << 32))
            if op == 0xC17:
                require(not imm % 2 and imm < 62)
                b = alu.join(alu.uniform(imm), alu.uniform(imm + 1))
            test = ("gt" if maximum else "lt") + (".s64" if signed else ".u64")
            flag = ins("setp." + test, a, b, kind="p")
            left = alu.split(a)
            right = (
                alu.split(b) if op != 0x817 else (imm, 0xFFFFFFFF if imm >> 31 else 0)
            )
            for k in (0, 1):
                alu.put(dst + k, ins("selp.u32", left[k], right[k], flag))
        return
    if op == 0x253:
        require(mod & ~0xE0000 == 0xBF0D000 and not dst)
        x = alu.f(alu.uniform(src))
        y = alu.f(0 if imm == 255 else alu.uniform(imm))
        alu.set_pred(8 + (mod >> 17 & 7), ins("setp.neu.f32", x, y, kind="p"))
        return
    if op == 0x851:
        require(mod & ~0x7800100 == 0x8000000)
        x, y = 0 if src == 255 else alu.uniform(src), imm
        if mod & 256:
            x = ins("xor.b32", x, 0x80000000)
        if mod & 0x4000000:
            x, y = y, x
        alu.set_uniform(dst, ins("selp.u32", x, y, alu.pred(8 + (mod >> 23 & 7))))
        return
    if op in (0x455, 0x255, 0x855):
        require(mod & ~0x28FF == 0x8000000)
        x, y = alu.uniform(src), alu.uniform(mod & 255)
        if mod & 0x800:
            y = ins("xor.b32", y, 0x80000000)
        z = alu.uniform(imm) if op == 0x255 else imm
        if op != 0x455:
            y, z = z, y
        value = ins("fma.rn.f32", alu.f(x), alu.f(y), alu.f(z), kind="f")
        if mod & 0x2000:
            value = ins("cvt.sat.f32.f32", value, kind="f")
        alu.set_uniform(dst, alu.bits(value))
        return
    if op in (0x25A, 0x85A, 0x25E):
        require(not src and mod == (0x8201400 if op == 0x25E else 0x8209000))
        x = imm if op == 0x85A else alu.uniform(imm)
        if op == 0x25E:
            out = alu.bits(ins("cvt.rn.f32.s32", x, kind="f"))
        else:
            # Round towards +infinity. The nearest float can equal 2**32,
            # so perform the reverse conversion one width wider.
            nearest = ins("cvt.rn.f32.u32", x, kind="f")
            back = ins("cvt.rzi.u64.f32", nearest, kind="d")
            low = ins("setp.lt.u64", back, ins("cvt.u64.u32", x, kind="d"), kind="p")
            out = ins("add.u32", alu.bits(nearest), ins("selp.u32", 1, 0, low))
        alu.set_uniform(dst, out)
        return
    if op in (0xD07, 0xD08):
        require(not src)
        if op == 0xD07:
            require(mod in (0x820D000, 0x8205000))
            fn = "cvt.rzi.f32.f32" if mod == 0x820D000 else "cvt.rmi.f32.f32"
        else:
            require(mod in (0x8001000, 0x8000800))
            fn = "rcp.approx.ftz.f32" if mod == 0x8001000 else "ex2.approx.ftz.f32"
        alu.put(dst, alu.bits(ins(fn, alu.f(alu.uniform(imm)), kind="f")))
        return
    if op in (0x454, 0x856, 0x256):
        require(mod in ((0x8000100, 0x8000000) if op == 0x454 else (0x8400000,)))
        x = alu.uniform(src)
        if mod & 256:
            x = ins("xor.b32", x, 0x80000000)
        val = ins(
            "add.rn.f32" if op == 0x454 else "mul.rn.f32",
            alu.f(x),
            alu.f(alu.uniform(imm) if op == 0x256 else imm),
            kind="f",
        )
        alu.set_uniform(dst, alu.bits(val))
        return
    require(not dst % 2, "Unaligned Blackwell word pair")
    uniform = op in (0x482, 0xC87, 0x297, 0x897)
    write = alu.set_uniform if uniform else alu.put

    def pair(i):
        if i == 255:
            return ("0", "0")
        require(not i % 2)
        read = alu.uniform if uniform else alu.get
        return (read(i), read(i + 1))

    if op in (0x402, 0x482):
        require(mod >> 24 == int(uniform) * 8)
        literal = src | (imm << 8) | ((mod & 0xFFFFFF) << 40)
        values = (literal & 0xFFFFFFFF, literal >> 32)
    elif op in (0x297, 0x897):
        require(mod == 0xFFFE0FF)
        rhs = (
            alu.join(*pair(imm & 0x7FFFFFFF))
            if op == 0x297
            else imm - (imm >> 31 << 32)
        )
        result = ins(
            "sub.u64" if op == 0x297 and imm >> 31 else "add.u64",
            alu.join(*pair(src)),
            rhs,
            kind="d",
        )
        values = alu.split(result)
    else:
        require(mod & ~0x7800001 == (0x8000000 if uniform else 0))
        left = pair(src)
        if op == 0x407:
            require(mod & 1 == imm >> 31)
            right = (imm, 0xFFFFFFFF if imm >> 31 else 0)
        else:
            require(not mod & 1)
            right = pair(imm)
        gate = mod >> 23 & 15
        flag = alu.pred((gate & 7) + 8 * uniform)
        if gate & 8:
            left, right = right, left
        values = [ins("selp.u32", x, y, flag) for x, y in zip(left, right)]
    for k, v in enumerate(values):
        write(dst + k, v)
