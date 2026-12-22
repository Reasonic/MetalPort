"""Lift a checked SASS subset from CUDA ELF64 to the PTX IR.

Single-entry programs use checked Metal memory accesses and validated
stores. Direct calls require validated helper bodies and checked returns.
Symbolic constant relocations only. No dynamic linking or driver calls.
"""

import re
import struct

from .ir import require
from . import sass_hopper, sass_blackwell
from .sass_targets import ENTRY_PREFIX, TOOLKIT, decode, is_trap
from .sass_flow import stride_loop
from .sass_alu import scalar as scalar_alu

_ELF = struct.Struct("<16sHHIQQQIHHHHHH")
_SECTION = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")
_BANK = 0x160


def _string(table, index):
    end = table.find(b"\0", index)
    require(index < end <= index + 520, "Invalid ELF string")
    return table[index:end]


class Arguments(dict):
    """Parameter offsets plus the validated storage owned by this entry."""

    # Linked modules require CUDA 12.6. The single-entry reader opts into
    # the 12.8 parameter records only after validating the ELF header.
    cuda128 = False
    literals = b""
    shared = None
    assertion = None
    traps = frozenset()
    globals = ()
    frame = 0


def _sections(data):
    """Read the bounded CUDA ELF layouts. No OS mapping or dynamic linker."""
    require(_ELF.size <= len(data) <= 1 << 20, "Invalid cubin size")
    ident, kind, machine, toolkit, entry, ph, sh, flags, *sizes = _ELF.unpack_from(data)
    n, count = sizes[2], sizes[4]
    modern = ident == sass_blackwell.IDENT.ljust(16, b"\0")
    if modern:
        require(
            (kind, machine, toolkit, entry) == (2, 190, 1, 0)
            and sass_blackwell.profile(data[49], flags)
            and sizes == [64, 56, n, 64, count, 1]
            and n in (5, 6)
            and 22 <= count <= 32,
            "Unexpected Blackwell ELF layout",
        )
    else:
        require(
            ident == b"\x7fELF\x02\x01\x013\x07".ljust(16, b"\0")
            and (kind, machine, entry) == (2, 190, 0)
            and (toolkit == 126 or (toolkit == 128 and flags & 255 == 89))
            and flags & 255 in ENTRY_PREFIX
            and flags & 255 <= 90
            and flags == ((flags & 255) * 0x10001 | 0x500)
            and sizes == [64, 56, n, 64, count, 1]
            and (
                (n in (4, 5, 6) and 11 <= count <= 15)
                if flags & 255 == 90
                else (n in (3, 4) and 12 <= count <= 16)
            ),
            "Unexpected CUDA ELF layout",
        )
    require(
        sh >= 64 and sh + count * 64 == ph and ph + n * 56 == len(data),
        "Expected a supported single-entry CUDA executable",
    )
    headers, parts, names = _payload(data, sh, ph, modern)
    if modern:
        return sass_blackwell.sections(data, headers, parts, names, ph, n)
    if flags & 255 == 90:
        return sass_hopper.sections(data, headers, parts, names, ph, n)
    shared = names[-1].startswith(b".nv.shared.")
    relocated = names[-1] == b".nv.global.init"
    text = count - 1 - int(shared or relocated)
    first = 11 if relocated else 10
    bank = text - 1
    literals = bank != first + int(relocated)
    require(
        n == 3 + int(shared or relocated)
        and bank == first + int(relocated) + int(literals),
        "Unsupported CUDA storage layout",
    )
    start = headers[first][4]
    span = headers[text][4] + headers[text][5] - start
    program = [(6, 5, ph, 0, 0, n * 56, n * 56, 8), (1, 5, start, 0, 0, span, span, 8)]
    if shared or relocated:
        program.append((1, 6, headers[-1][4], 0, 0, len(parts[-1]), headers[-1][5], 8))
    program.append((1, 5, ph, 0, 0, n * 56, n * 56, 8))
    require(
        list(struct.iter_unpack("<IIQQQQQQ", data[ph:])) == program,
        "Invalid cubin program headers",
    )
    return headers, parts, names, text, first, literals, shared, relocated


def _payload(data, sh, ph, modern=False):
    headers = list(_SECTION.iter_unpack(data[sh:ph]))
    require(not any(headers[0]), "Invalid null section")
    parts = [b""]
    last = 64
    for header in headers[1:]:
        _, section, _, addr, start, size, _, _, align, _ = header
        # CUDA 12.8 shadow data aliases exactly the native constant or
        # initialized global section. It has no independently loaded bytes.
        if modern and section in (0x7000007D, 0x70000008):
            source = b".nv.constant4" if section == 0x7000007D else b".nv.global.init"
            require(
                not addr
                and size
                and any(
                    h[4:6] == (start, size)
                    and h[1] == 1
                    and _string(parts[1], h[0]) == source
                    for h in headers[1 : len(parts)]
                ),
                "Invalid CUDA sidecar alias",
            )
            parts.append(b"")
            continue
        end = start + (0 if section == 8 else size)
        require(
            not addr
            and last <= start <= end <= sh
            and align in (1, 4, 8, 16, 128)
            and start % align == 0,
            "Invalid cubin section range",
        )
        parts.append(data[start:end])
        last = end
    names = [_string(parts[1], h[0]) for h in headers[1:]]
    return headers, parts, names


def _relocations(params, headers, parts, symbols, first):
    # Only local, immutable data and the assertion intrinsic can be named.
    # Retain symbolic references. Never turn a symbol into a host address.
    hopper = params.arch >= 90
    obj = len(parts) - (2 if hopper else 1)
    data = parts[obj]
    if hopper and headers[obj][1] == 8:
        # A BSS object has no initializer. Preserve the bound and zero contents.
        require(0 < headers[obj][5] <= 4096, "Invalid SM90 global size")
        data = bytes(headers[obj][5])
    stride = 24 if hopper else 16
    table = parts[first]
    reloc = parts[first - 2]
    require(
        headers[first - 2][6:] == (3, first, 8, stride)
        and headers[first][6:] == (0, 0, 8, 0)
        and 0 < len(table) <= 128
        and len(table) % 8 == 0
        and not any(table)
        and len(reloc) == stride * (len(table) // 8)
        and 0 < len(data) <= 4096,
        "Invalid CUDA constant relocations",
    )
    refs = {}
    objects = set()
    used = set()
    for offset, kind, index, *addend in struct.iter_unpack(
        "<QIIq" if hopper else "<QII", reloc
    ):
        require(
            not any(addend)
            and kind == 2
            and offset % 8 == 0
            and offset < len(table)
            and offset not in refs
            and 0 < index < len(symbols)
            and index not in used,
            "Invalid CUDA constant reference",
        )
        used.add(index)
        name, binding, attr, section, start, size = symbols[index]
        label = _string(parts[2], name)
        if binding == 18:
            require(
                offset == 0
                and label == b"__assertfail"
                and not any((attr, section, start, size)),
                "Unsupported CUDA external symbol",
            )
            params.assertion = index
            refs[offset] = None
        else:
            require(
                binding == 1
                and not attr
                and section == obj
                and size
                and start + size <= len(data),
                "Invalid CUDA data object",
            )
            objects.add((start, start + size))
            refs[offset] = data[start : start + size]
    cursor = 0
    for start, end in sorted(objects):
        require(start == cursor, "Overlapping or incomplete CUDA globals")
        cursor = end
    require(cursor == len(data) and len(objects) + bool(params.assertion) == len(used))
    params.globals = tuple(refs[i] for i in range(0, len(table), 8))
    return used


def _assertion(words, site, refs, limit):
    """Validate the nonreturning ABI before folding a CUDA assertion.

    Only pure register setup is permitted. Every string pointer must
    come from a known, bounded object, and the indirect callee must
    come from slot zero of the validated relocation table.
    """
    require(site >= 18 and refs and refs[0] is None, "Invalid CUDA assertion target")
    block = tuple((a, b & ((1 << 41) - 1)) for a, b in words[site - 18 : site + 1])
    # LEPC and the target address are register allocated independently.
    # Recover both additions from their operands. The continuation must
    # point immediately past CALL, with no overlap with the callee or args.
    pc_base, ret, here, high, zero = (a >> 16 & 255 for a, b in block[-8:-3])
    callee = block[-1][0] >> 24
    scratch = (pc_base, pc_base + 1, ret, here, high, zero, callee, callee + 1)
    require(
        callee in (2, 14)
        and 22 <= limit <= 255
        and 20 not in (zero, high, pc_base + 1)
        and pc_base % 2 == 0
        and len(set(scratch)) == 8
        and all(
            r < limit and r not in (1, 4, 5, 6, 7, 8, 10, 11, 12, 13) for r in scratch
        )
        and block[-8:]
        == (
            (pc_base << 16 | 0x734E, 0),
            (((site + 1) * 16) << 32 | ret << 16 | 0x7802, 0xF00),
            (((site - 7) * 16) << 32 | here << 16 | 0x7802, 0xF00),
            (high << 16 | 0x7802, 0xF00),
            (zero << 16 | 0x7802, 0xF00),
            (ret << 32 | here << 24 | 0x147210, 0x791E100 | pc_base),
            (high << 32 | zero << 24 | 0x157210, 0x7E2500 | (pc_base + 1)),
            (callee << 24 | 0x7343, 0x3C00000),
        ),
        "Invalid CUDA assertion continuation",
    )
    regs = {}
    for a, b in block[:-8]:
        op, dst, src, imm = a & 65535, (a >> 16) & 255, (a >> 24) & 255, a >> 32
        require(
            dst in (0, callee, 4, 5, 6, 7, 8, 10, 11, 12, 13),
            "Invalid assertion register",
        )
        if op == 0x7B82 and b == 0xA00 and imm == 0x1000000:
            require(
                dst == callee and regs.get(src) == 0, "Unproved CUDA assertion callee"
            )
            regs[callee] = regs[callee + 1] = "callee"
        elif (
            op == 0x7802
            and b == 0xF00
            and not src
            or op == 0x7424
            and b == 0x78E00FF
            and src == 255
        ):
            regs[dst] = imm
        elif (
            op == 0x7202
            and b == 0xF00
            and not src
            and imm == 255
            or op == 0x7224
            and b == 0x78E00FF
            and src == imm == 255
        ):
            regs[dst] = 0
        elif (
            op == 0x7624
            and b == 0x78E00FF
            and src == 255
            or op == 0x7A02
            and not src
            and b == 0xF00
        ):
            offset = imm - 0x1000000
            require(
                512 <= offset < len(refs) * 512 and offset % 512 == (dst & 1) * 256,
                "Invalid CUDA assertion reference",
            )
            require(
                refs[offset // 512].endswith(b"\0"),
                "Unterminated CUDA assertion argument",
            )
            regs[dst] = ("literal", offset // 512)
        else:
            require(False, "Unsupported CUDA assertion setup")
    require(
        regs.get(callee) == regs.get(callee + 1) == "callee"
        and regs.get(12) == 1
        and regs.get(13) == 0
        and type(regs.get(8)) is int
        and all(
            isinstance(regs.get(j), tuple) and regs[j] == regs.get(j + 1)
            for j in (4, 6, 10)
        ),
        "Mismatched CUDA assertion arguments",
    )
    return block


def _entry_records(info, code, params, count, complete=None):
    # Optional instruction offset tables follow the parameter descriptors.
    end = len(info) - 4 * (count + 1)
    cursor = 24
    while info[cursor : cursor + 4] == bytes.fromhex("04170c00"):
        cursor += 16
    require(
        info[cursor : cursor + 4] == bytes.fromhex("031bff00"),
        "Invalid CUDA parameter table",
    )
    cursor += 4
    head = info[:cursor]
    words = list(struct.iter_unpack("<QQ", code))
    if params.arch <= 75:
        words_all = struct.iter_unpack("<QQ", complete)
        sites = [
            16 * i
            for i, (w, _) in enumerate(words_all)
            if w & 4095 in (0x886, 0x3C4, 0x389, 0x806, 0xF89)
        ]
        if sites:
            prefix = struct.pack(
                "<HH" + "I" * len(sites), 0x3104, 4 * len(sites), *sites
            )
            start = cursor + (8 if params.assertion is not None else 0)
            if info[start : start + 2] == b"\x04\x44":
                start += 4 + int.from_bytes(info[start + 2 : start + 4], "little")
            require(info.startswith(prefix, start), "Invalid SASS collective offsets")
            info = info[:start] + info[start + len(prefix) :]
            end -= len(prefix)
    if params.assertion is not None:
        sites = [16 * i for i, (a, _) in enumerate(words) if a & 4095 == 0x343]
        payload = struct.pack(
            "<HHIHH", 0xF04, 4, params.assertion, 0x4604, 4 * len(sites)
        )
        payload += struct.pack("<" + "I" * len(sites), *sites)
        require(
            sites and info[cursor:end] == payload, "Mismatched CUDA assertion table"
        )
        params.traps = frozenset(
            (sass_hopper.assertion if params.arch >= 90 else _assertion)(
                words, offset // 16, params.globals, params.register_count
            )
            for offset in sites
        )
        cursor = end
    if cursor + 4 <= end:
        tag, length = struct.unpack_from("<HH", info, cursor)
        require(
            cursor + 4 + length == end and length and not length % 4,
            "Invalid CUDA metadata extent",
        )
        values = struct.unpack_from("<" + "I" * (length // 4), info, cursor + 4)
        if tag == 0x3104 and params.arch > 75:
            require(
                list(values)
                == [
                    16 * i
                    for i, (a, _) in enumerate(words)
                    if a & 4095 in (0x886, 0x3C4)
                ],
                "Invalid SASS collective offsets",
            )
        elif tag == 0x4404:
            require(
                params.shared
                and not length % 8
                and list(values[::2]) == sorted(set(values[::2]))
                and all(
                    offset % 16 == 0
                    and offset < len(code)
                    and words[offset // 16][0] & 4095 == 0x984
                    and mask in (0xFFF0, 0xFFF)
                    for offset, mask in zip(values[::2], values[1::2])
                ),
                "Invalid SASS shared metadata",
            )
        else:
            require(False, "Unknown CUDA entry attributes")
        cursor = end
    require(cursor == end, "Invalid CUDA parameter table")
    return head + info[end:]


def _module(data):
    headers, parts, names, text, first, literals, shared, relocated = _sections(data)
    arch = data[49] if data.startswith(sass_blackwell.IDENT) else data[48]
    hopper = arch >= 90
    bank = len(headers) - 1 if hopper else text - 1
    code = parts[text]
    params = Arguments()
    params.arch = arch
    params.cuda128 = data[20] == 128
    params.register_count = headers[text][7] >> 24
    require(
        len(code) % 128 == 0 and 0 < len(code) <= 32768,
        "Invalid SM89 code size",
    )
    require(
        len(parts[3]) % _SYMBOL.size == 0
        and (6 if hopper else 7)
        <= len(parts[3]) // _SYMBOL.size
        <= (20 if arch == 101 else 18 if arch >= 100 else 16),
        "Invalid SM89 symbol count",
    )
    params.setup_words = 20 if params.arch == 87 else 0
    code = decode(code, params.arch)
    decoded = code
    symbols = list(_SYMBOL.iter_unpack(parts[3]))
    slot = headers[text][7] & 0xFFFFFF
    if hopper:
        require(not params.register_count, "Invalid SM90 text attributes")
        params.register_count = sass_hopper.registers(parts[5], slot)
    require(0 < slot < len(symbols), "Missing CUDA entry point")
    offset, binding, other, section, value, size = symbols[slot]
    name = _string(parts[2], offset)
    require(
        binding in (2, 0x12, 0x22)
        and (other, section, value, size) == (16, text, 0, len(code))
        and re.fullmatch(rb"[a-zA-Z_$][a-zA-Z0-9_$]{0,511}", name),
        "Invalid kernel symbol",
    )
    layout = [
        (b".shstrtab", 3, 0),
        (b".strtab", 3, 0),
        (b".symtab", 2, 0),
        (b".debug_frame", 1, 0),
        (b".nv.info", 0x70000000, 0),
        (b".nv.info." + name, 0x70000000, 64),
        (b".nv.callgraph", 0x70000001, 0),
        (b".nv.rel.action", 0x7000000B, 0),
    ]
    if relocated:
        layout.append((b".rel.nv.constant4", 9, 64))
    layout.append((b".rel.debug_frame", 9, 64))
    if relocated:
        layout.append((b".nv.constant4", 1, 2))
    if literals:
        layout.append((b".nv.constant2." + name, 1, 66))
        params.literals = parts[bank - 1]
        require(
            headers[bank - 1][7] == text
            and 0 < len(params.literals) <= 4096
            and len(params.literals) % 4 == 0,
            "Invalid CUDA literal bank",
        )
    barriers = any(a & 4095 == 0xB1D for a, _ in struct.iter_unpack("<QQ", code))
    layout.extend(
        [
            (b".nv.constant0." + name, 1, 66),
            (b".text." + name, 1, 6 | (int(barriers) << 20)),
        ]
    )
    if shared:
        layout.append((b".nv.shared." + name, 8, 67))
        storage = headers[text + 1]
        params.shared = storage[5] - (1024 if hopper else 0)
        require(
            storage[7] == text
            and 0 <= params.shared <= 32768
            and storage[4] == headers[text][4] + len(code),
            "Invalid CUDA shared storage",
        )
    if relocated:
        layout.append((b".nv.global.init", 1, 3))
    if hopper:
        layout = layout[:7] + sass_hopper.layout(
            name,
            shared,
            relocated,
            bool(parts[-2]),
            names[7].startswith(b".rela.text."),
            barriers and arch < 100,
        )
    require(
        layout == [(label, *h[1:3]) for label, h in zip(names, headers[1:])]
        and headers[first - 1][7] == 4
        and headers[6][7] == headers[bank][7] == text,
        "Unexpected CUDA sections or relocations",
    )
    used = _relocations(params, headers, parts, symbols, first) if relocated else set()
    # CUDA may append math subroutines to the entry's text segment. Check
    # the full symbol partition before interpreting the entry. Never treat a
    # helper as another entry or let its instructions fall through.
    sections = {4, 7, 8, *range(first, text + 1)}
    if params.shared or relocated or (hopper and shared):
        sections.add(text + 1)
    if hopper:
        sections.remove(8)
        sections.add(bank)
    helpers = []
    shared_marker = False
    for pos, (off, bind, attr, seg, start, extent) in enumerate(symbols):
        if not pos:
            require(not any(symbols[pos]), "Invalid null SASS symbol")
            continue
        if pos == slot or pos in used or not any(symbols[pos]):
            continue
        if hopper and shared and symbols[pos] == (0, 0, 1, 0, 0, 0):
            require(not shared_marker, "Duplicate SM90 shared symbol")
            shared_marker = True
            continue
        if bind == 3:
            require(
                not attr
                and seg in sections
                and not start
                and not extent
                and (not off or _string(parts[2], off) == names[seg - 1]),
                "Invalid section symbol",
            )
            sections.remove(seg)
            continue
        require(
            bind in (2, 0x22)
            and not attr
            and seg == text
            and start > 0
            and not start % 16
            and extent > 0
            and not extent % 16
            and start + extent <= len(code)
            and _string(parts[2], off).startswith(b"$__internal_"),
            "Invalid internal SASS function",
        )
        helpers.append((start, start + extent))
    if hopper and shared:
        require(shared_marker, "Missing SM90 shared marker")
        static_shared = text + 1 not in sections
        sections.discard(text + 1)
    else:
        static_shared = False
    helpers.sort()
    require(
        (not sections or not (literals or shared or relocated))
        and len(symbols)
        == (10 if arch == 101 else 8 if arch >= 100 else 6 if hopper else 7)
        + len(helpers)
        + int(literals)
        + int(shared if hopper else bool(params.shared))
        + int(static_shared)
        + 2 * int(relocated)
        + len(used)
        and all(a[1] == b[0] for a, b in zip(helpers, helpers[1:]))
        and (not helpers or helpers[-1][1] == len(code)),
        "Invalid SASS function spans",
    )
    if helpers:
        code = code[: helpers[0][0]]
        require(
            struct.unpack_from("<Q", code, len(code) - 16)[0] == 0x794D
            or params.arch <= 75
            and struct.unpack_from("<I", code, len(code) - 16)[0] == 0x7947,
            "Expected terminal main exit before SASS function",
        )
    if any(w & 4095 in (0x983, 0x387) for w, _ in struct.iter_unpack("<QQ", code)):
        # Require matching frame and minimum stack size records for the
        # entry. A relative local offset must never denote a device pointer.
        require(len(parts[5]) % 12 == 0, "Malformed CUDA frame records")
        records = [
            (kind, n)
            for kind, symbol, n in struct.iter_unpack("<III", parts[5])
            if symbol == slot and kind in (0x81104, 0x81204)
        ]
        require(
            len(records) == 2
            and {k for k, _ in records} == {0x81104, 0x81204}
            and records[0][1] == records[1][1]
            and 0 < records[0][1] <= 4096
            and records[0][1] % 4 == 0,
            "Invalid CUDA local frame",
        )
        params.frame = records[0][1]
    return _signature(
        params,
        parts[6],
        parts[text],
        code,
        decoded,
        helpers,
        name,
        bank,
        len(parts[bank]),
        symbols,
        barriers,
    )


def _signature(
    params,
    info,
    complete,
    code,
    decoded,
    helpers,
    name,
    bank,
    bank_size,
    symbols,
    barriers,
):
    arch = params.arch
    hopper = arch >= 90
    info = sass_hopper.entry_info(info) if hopper else info
    prefix = (
        bytes.fromhex("0437040080000000")
        if params.cuda128
        else ENTRY_PREFIX[params.arch]
    )
    require(info.startswith(prefix), "Invalid CUDA target attributes")
    info = TOOLKIT + info[len(prefix) :]
    if info.endswith(bytes.fromhex("041e040000000000")):
        # Accept only the zero-valued trailing record for a validated branch.
        info = info[:-8]
        require(
            any(
                a & 4095 in (0x947, 0x944, 0x945) and a != 0xFFFFFFF000007947
                for a, _ in struct.iter_unpack("<QQ", code)
            ),
            "Missing SASS control branch",
        )
    if params.cuda128:
        require(
            len(info) >= 16 and info[-16:-12] == bytes.fromhex("04100c00"),
            "Missing CUDA block dimensions",
        )
        x, y, z = struct.unpack("<III", info[-12:])
        require(
            x and y and 0 < z <= 64 and x * y * z <= 1024,
            "Invalid CUDA block dimensions",
        )
        params.required_block = (x, y, z)
        info = info[:-16]
    if info.endswith(bytes.fromhex("01040000")):
        require(
            any(
                a & 65535 in (0x7919, 0x79C3)
                and (b & 0xFFFF) in (0x2200, 0x2300, 0x2700)
                for a, b in struct.iter_unpack("<QQ", code)
            ),
            "Unsupported CUDA entry metadata",
        )
        info = info[:-4]
    # EIATTR_EXIT_INSTR_OFFSETS contains one byte offset per EXIT, including
    # conditional early returns. Match the record against the code below.
    count = sum(a & 0xFFF == 0x94D for a, _ in struct.iter_unpack("<QQ", code))
    require(1 <= count <= 8, "Invalid SASS exit count")
    if arch >= 100:
        # Fixed Blackwell attribute immediately precedes the call/exit list.
        marker = bytes.fromhex("024a0000")
        pos = 24
        while info[pos : pos + 4] == bytes.fromhex("04170c00"):
            pos += 16
        pos += 4
        while info[pos : pos + 2] in (b"\x02L", b"\x04D", b"\x04\x0f", b"\x041"):
            pos += 4 + (
                int.from_bytes(info[pos + 2 : pos + 4], "little")
                if info[pos] == 4
                else 0
            )
        require(info[pos : pos + 4] == marker, "Invalid Blackwell exit attributes")
        info = info[:pos] + info[pos + 4 :]
        marker = 24
        while info[marker : marker + 4] == bytes.fromhex("04170c00"):
            marker += 16
        marker += 4
        if barriers:
            require(
                info[marker : marker + 4] == bytes.fromhex("024c0100"),
                "Missing Blackwell barrier resource",
            )
            info = info[:marker] + info[marker + 4 :]
    info = _entry_records(info, code, params, count, complete)
    size = 32 + 4 * count
    require(
        size < len(info) <= size + 16 * 32 and (len(info) - size) % 16 == 0,
        "Invalid CUDA parameter table",
    )
    build, attribute, symbol, base, length, tag, nbytes = struct.unpack_from(
        "<QIIHHHH", info
    )
    require(
        (build, attribute, base, tag, nbytes)
        == (
            0x7E00043704,
            0x80A04,
            0x380 if arch >= 100 else 0x210 if hopper else _BANK,
            0x1903,
            length,
        )
        and symbol < len(symbols)
        and symbols[symbol][1:4] == (3, 0, bank)
        and bank_size == base + length
        and info[-8 - 4 * count : -4 * count]
        == struct.pack("<IHH", 0xFF1B03, 0x1C04, 4 * count),
        "Invalid CUDA constant bank",
    )
    exits = struct.unpack_from("<" + "I" * count, info, len(info) - 4 * count)
    actual = tuple(
        pc * 16
        for pc, (a, _) in enumerate(struct.iter_unpack("<QQ", code))
        if a & 0xFFF == 0x94D
    )
    require(exits == actual, "Mismatched SASS exit table")
    cursor = 0
    for j, (tag, index, ordinal, offset, desc) in enumerate(
        reversed(list(struct.iter_unpack("<IIHHI", info[24 : -8 - 4 * count])))
    ):
        require(
            tag == 0xC1704
            and not index
            and ordinal == j
            and (
                desc in (0x5F000, 0x11F000, 0x21F000, 0x31F000)
                or (params.cuda128 and desc == 0x21F400)
            ),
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
        params.register_count,
        {a: decoded[a:b] for a, b in helpers},
    )


def translate(data):
    module = _module(data)
    text = _lift(*module)
    if module[1].cuda128:
        dims = ", ".join(map(str, module[1].required_block))
        text, n = re.subn(r"\)\s*\{", f")\n.reqntid {dims}\n{{", text, count=1)
        require(n == 1, "Missing lifted CUDA entry")
    return text


def _lift(name, params, code, exits, limit, helpers):
    from .sass_cfg import lower
    from ..runtime import Unsupported

    if (
        not helpers
        and not getattr(params, "cuda128", False)
        and params.arch < 90
        and not (
            params.arch <= 75
            and any(
                w & 4095 in (0x981, 0x986)
                and (w >> 32 if w & 4095 == 0x981 else b) & 255 != 62
                for w, b in struct.iter_unpack("<QQ", code)
            )
        )
        and not params.literals
        and params.shared is None
        and not params.globals
    ):
        try:
            return _translate(name, params, code, exits, limit)
        except Unsupported as failure:
            words = list(struct.iter_unpack("<QQ", code[: exits[-1]]))
            branches = [(i, a) for i, (a, _) in enumerate(words) if a & 4095 == 0x947]
            conditional = any(
                a >> 12 & 15 != 7
                and a & 4095 != 0x94D
                or (
                    a & 4095 in (0x20C, 0xA0C)
                    and b & 0x100
                    or a & 4095 == 0x211
                    and b & 0x400
                )
                for a, b in words
            )
            # A malformed simple stride loop must not escape its
            # induction and store checks via the general CFG path.
            extended = any(a & 4095 in (0xA07, 0x899, 0x981) for a, _ in words)
            if not branches and not (extended or len(exits) >= 2 and conditional):
                raise
            if (
                len(branches) == 1
                and branches[0][1] >> 63
                and len(exits) == 2
                and (branches[0][0] + 1) * 16 == exits[-1]
            ):
                # Fall through only for instructions outside the linear
                # decoder, a split 64-bit guard or a renamed loop axis.
                reason = str(failure)
                if reason == "Expected signed SASS loop guard":
                    first = exits[0] // 16
                    if not first or not (
                        words[first - 1][0] & 4095 == 0x20C
                        or words[first - 1][0] & 4095 in (0xA0C, 0xC0C)
                        and words[first - 1][1] & 0x100
                    ):
                        raise
                elif reason == "Missing SASS loop bound":
                    first = exits[0] // 16
                    test = words[first - 1][0]
                    if not any(
                        (
                            w & 0xFF00FFFF == 0x7202
                            and w >> 32 == test >> 24 & 255
                            or w & ~0xFF0000 == 0xFFFF007224
                            and b & 0x1FFFFFFFFFF == 0x78E0000 | (test >> 24 & 255)
                        )
                        and any(
                            c == test & ~0xFF000000 | (w & 0xFF0000) << 8
                            for c, _ in words[first + 1 :]
                        )
                        for w, b in words[first + 1 :]
                    ):
                        raise
                elif not (
                    reason.startswith("Unsupported SM89 instruction")
                    or params.arch <= 75
                    and reason
                    in (
                        "Broken SASS address pair",
                        "Undefined or partial SASS register",
                    )
                    and any(w & 4095 == 0xA11 for w, b in words)
                    or reason == "Broken SASS shift pair"
                    and params.arch < 86
                    or reason == "Broken SASS pointer pair"
                    and any(
                        w & 65535 == 0x7986 and b >> 8 & 0xFFFFFF == 0xC101B
                        for w, b in words
                    )
                    or reason == "Invalid SASS constant operand"
                    and (
                        words[exits[0] // 16 - 1][1] & 0x100
                        or any(w & 65535 == 0x762A for w, b in words)
                    )
                ):
                    raise
    # Retry only ambiguities in instruction scheduling and register types.
    # Every attempt is independently data-flow verified.
    for grouped, infer, scalar_index in (
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ):
        try:
            lines = lower(
                params,
                code,
                exits,
                limit,
                helpers,
                grouped=grouped,
                infer=infer,
                scalar_index=scalar_index,
            )
            break
        except Unsupported as exc:
            reason = str(exc)
            if reason in (
                "Undefined or inconsistent SASS high at join",
                "Undefined or inconsistent SASS offset-high at join",
            ):
                try:
                    lines = lower(
                        params,
                        code,
                        exits,
                        limit,
                        helpers,
                        grouped=grouped,
                        infer=infer,
                        promote=True,
                        scalar_index=scalar_index,
                    )
                except Unsupported as promoted:
                    if grouped or str(promoted) != reason:
                        raise
                    continue
                break
            if scalar_index or reason not in (
                *(
                    (
                        "Unsupported SASS graph instruction 0x7c11",
                        "Modified SASS indexed operand",
                    )
                    if params.arch >= 100
                    else ()
                ),
                "Conditional R2UR input",
                "Split SASS pointer crosses a block",
                "Nonadjacent selected address halves",
                "Conditional split address",
                "Undefined or inconsistent SASS address at join",
                "Undefined or inconsistent SASS word at join",
                "Invalid SASS wide scalar",
                "SASS scalar used as pointer",
                *(
                    (
                        "Unsupported SASS pointer export",
                        "Undefined or inconsistent SASS uniform at join",
                    )
                    if params.arch >= 90
                    else ()
                ),
            ):
                raise
    largest = max(
        (int(n) for n in re.findall(r"%[a-z]+(\d+)", "\n".join(lines))), default=0
    )
    if params.frame:
        lines.insert(0, f".local .align 4 .b8 frame[{params.frame}];")
    # Only materialize objects referenced by the accepted lowering.
    # Relocations used solely for assertion metadata need no storage.
    for index, data in enumerate(params.globals):
        if not any(line.endswith(f", data{index};") for line in lines):
            continue
        values = ",".join(str(b) for b in data)
        lines.insert(
            0, f".global .align 4 .b8 data{index}[{len(data)}] = {{{values}}};"
        )
    if params.shared is not None:
        lines.insert(
            0,
            f".shared .align 4 .b8 scratch[{params.shared}];"
            if params.shared
            else ".extern .shared .align 4 .b8 scratch[];",
        )
    return _program(
        name,
        params,
        getattr(params, "doubles", set()),
        lines,
        8192 if largest >= 4096 else 4096 if largest >= 2048 else 2048,
    )


def _translate(name, params, code, exits, limit):
    # Keep the stricter stride recognizer for a single loop ending
    # immediately before its second EXIT. Other loop shapes require
    # a meet over register types on all incoming edges.
    tails = [
        pc
        for pc, (a, _) in enumerate(struct.iter_unpack("<QQ", code))
        if a & 4095 == 0x947 and a >> 63 and pc * 16 < exits[-1]
    ]
    if tails and (
        len(tails) > 1 or len(exits) != 2 or (tails[0] + 1) * 16 != exits[-1]
    ):
        from .sass_cfg import lower

        return _program(name, params, set(), lower(params, code, exits, limit), 2048)
    skip = set()
    # Virtual register names are single assignment. An overwritten half
    # invalidates its wide value. Only address constructors can produce
    # a pointer operand for global memory.
    regs = {}
    lines = []
    # %p1 and %p2 are reserved for the bounds and loop predicates.
    serial = 2
    # Unreferenced arguments retain their ABI slots, even if ptxas
    # eliminated every load. Enforce consistent types for all uses.
    used = set()
    pointers = set()
    doubles = set()
    addresses = set()
    conditional_addresses = {}
    conditional_stride = {}
    conditional_immediate = {}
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
    uniform = {}
    uniform_bound = None
    direct = getattr(params, "arch", 89) <= 75
    descriptor = 62 if direct else None
    # Some kernels rely entirely on the launch geometry. The Metal backend
    # still has to prove each memory access against the supplied buffers.
    guarded = struct.unpack_from("<Q", code, exits[0])[0] == 0x794D
    split_exit = exits[-2] if len(exits) >= 2 else None
    stored = False
    finished = False
    branch = False
    predicate = None
    selectors = {}
    carry = None
    index_sum = None
    additions = {}
    shift_low = None
    require(1 <= len(exits) <= 8, "Multiple conditional SASS exits")
    loop = stride_loop(code, exits)
    require(not loop or len(exits) == 2, "Early return in SASS loop")
    sync = None
    conditional_store = None
    alternate = None
    null_check = None
    deferred_compare = 0
    checked_tables = set()
    table_addresses = set()
    live = set()
    written = set()
    dimensions = {}
    invariant = {}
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
        if regs[i] in conditional_addresses:
            require(
                op in (0x0981, 0x0986)
                and selectors.get(0) == conditional_addresses[regs[i]]
                and i == src,
                "Unprotected SASS conditional pointer",
            )
        if in_body and i not in written:
            live.add(i)
        return regs[i]

    def setreg(i, val, wide=False):
        require(
            i + int(wide) < limit and (not wide or i % 2 == 0),
            "Invalid SASS destination",
        )
        if loop and exits[0] < pc * 16 and pc not in (loop.update, loop.rename):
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
        conditional_stride.pop(i, None)
        conditional_immediate.pop(i, None)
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
        if width == 1:
            h = emit("h", ("ld.param.u8", f"[arg{j}]"))
            return emit("r", ("cvt.u32.u16", h))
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
        if pc in skip:
            require(
                not (
                    finished
                    or additions
                    or carry
                    or pointer_high
                    or index_sum
                    or shift_low
                    or null_check
                    or conditional_store
                )
                and (
                    not loop
                    or pc not in loop[:2]
                    and pc not in (loop.compare, loop.update)
                )
                and pc * 16 not in exits,
                "Invalid SASS side exit",
            )
            continue
        if direct and (low, mod) == (0x7918, 0) and not finished and pc != 0:
            continue
        if op & 0xFFF in (0x981, 0x986):
            require(descriptor is not None, "Missing SASS descriptor")
            if op & 0xFFF == 0x981:
                require(imm & 255 == descriptor, "Mismatched SASS load descriptor")
                imm = (imm & ~255) | 4
            else:
                require(mod & 255 == descriptor, "Mismatched SASS store descriptor")
                mod = (mod & ~255) | 4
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
                op in (0x7AB9, 0x7A11)
                or (
                    carry[-1] == 1
                    and op in (0x0423, 0x720B)
                    and dst != carry[0]
                    and (op != 0x720B or not mod & 0x20000)
                )
                or (loop and pc == loop.update),
                "Broken SASS address pair",
            )
        if pointer_high is not None:
            require(op in (0x7AB9, 0x7A02), "Broken SASS pointer pair")
        if additions:
            require(op in (0x7AB9, 0x7A10), "Broken SASS offset pair")
        if shift_low is not None:
            require(op == 0x7819, "Broken SASS shift pair")
        if pc < getattr(params, "setup_words", 0):
            require((low, mod) == (0x7918, 0))
            continue
        if pc == getattr(params, "setup_words", 0):
            require(
                (low, mod) in ((0x0A0000017A02, 0xF00), (0x0A00FF017624, 0x078E00FF)),
                "Unknown SASS prologue",
            )
            continue
        if null_check is not None and pc < deferred_compare:
            require(
                op in (0x7802, 0x7A24, 0x7625)
                and dst not in (null_check[0], null_check[0] + 1)
                and src != null_check[0],
                "Clobbered SASS table pointer",
            )
        if null_check is not None and pc >= deferred_compare:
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
        if op == 0x7945 and not src and not dst and mod == 0x3800000:
            require(
                guarded
                and sync is None
                and imm > 0
                and imm % 16 == 0
                and pc + imm // 16 < exits[-1] // 16,
                "Invalid SASS reconvergence",
            )
            sync = (pc + imm // 16, None)
            continue
        if sync is not None and pc == sync[0]:
            require(
                (low, mod) == (0x7941, 0x3800000) and sync[1] is not None,
                "Expected SASS reconvergence",
            )
            # Insert incoming assignments before the conditional branch.
            # Only 32-bit values from both paths can be joined here.
            where, before, preds, desc, uni = sync[1]
            require(
                not stored
                and descriptor == desc
                and uniform == uni
                and not carry
                and not additions
                and not conditional_stride
                and not conditional_immediate,
                "Unsupported SASS branch state",
            )
            joined = {}
            for index in sorted(before.keys() & regs.keys()):
                a, b = before[index], regs[index]
                if a == b:
                    joined[index] = a
                elif all(v and (v.isdecimal() or v.startswith("%r")) for v in (a, b)):
                    serial += 1
                    var = f"%r{serial}"
                    lines.insert(where, f"mov.u32 {var}, {a};")
                    lines.append(f"mov.u32 {var}, {b};")
                    joined[index] = var
            regs = joined
            selectors = {i: v for i, v in preds.items() if selectors.get(i) == v}
            lines.append(f"join{pc}:")
            sync = None
            continue
        if sync and op in (0x0947, 0x8947) and not src and not dst and mod == 0x3800000:
            require(
                pc + 1 + imm // 16 == sync[0]
                and not imm % 16
                and sync[1] is None
                and 0 in selectors
                and not carry
                and not additions
                and not stored,
                "Unsupported SASS branch",
            )
            sync = (
                sync[0],
                (len(lines), regs.copy(), selectors.copy(), descriptor, uniform.copy()),
            )
            invert = "!" if op == 0x8947 else ""
            lines.append(f"@{invert}{selectors[0]} bra join{sync[0]};")
            continue
        if alternate is not None and pc * 16 == split_exit:
            require(
                stored and (low, mod) == (0x794D, 0x03800000),
                "Expected terminal true arm",
            )
            lines.extend(("bra done;", "alternative:"))
            regs, selectors, descriptor, uniform = alternate
            alternate = None
            stored = False
            continue
        if pc * 16 in exits[1:-1]:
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
                lines.extend(("bra done;", f"after_store{pc}:"))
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
                and set(selectors) <= {0}
                and (not selectors or loop.pred != 0)
                and not carry
                and not additions
                and pointer_high is None
                and shift_low is None,
                "Bad SASS loop entry",
            )
            invariant = selectors.copy()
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
            selectors.pop(loop.pred, None)
            if loop.uniform:
                require(
                    uniform_bound is not None
                    and uniform.get(loop.bound) == uniform_bound,
                    "Changed uniform loop bound",
                )
                bound = uniform_bound
            else:
                bound = param(loop.bound)
            lines.append(f"setp.lt.s32 %p2, {get(loop.axis)}, {bound};")
            continue
        if loop and loop.second_bound is not None and pc == loop.compare + 1:
            other = emit(
                "p", ("setp.lt.s32", f"{get(loop.axis)}, {get(loop.second_bound)}")
            )
            lines.append(f"and.pred %p2, %p2, {other};")
            continue
        if loop and pc == loop.tail:
            require(
                in_body
                and stored
                and all(selectors.get(i) == x for i, x in invariant.items())
                and not ((live & written) - {loop.axis}),
                "Unsupported loop-carried SASS register",
            )
            lines.extend(
                (f"mov.u32 {induction}, {get(loop.axis)};", "@%p2 bra stride_loop;")
            )
            in_body = False
            continue
        if stored and op != 0x7986:
            # Intermediate writes remain in program order. Require another
            # checked store before reaching the final EXIT or back edge.
            stored = False
        # Conditional arithmetic merges the old and new register values.
        # Predicated memory operations require separate control-flow checks.
        pred = op >> 12
        if (
            guarded
            and op in (0x1802, 0x0802)
            and imm == 0x7F800000
            and not src
            and mod == 0xF00
        ):
            which = op >> 12
            require(which in selectors and dst not in conditional_immediate)
            setreg(dst, None)
            conditional_immediate[dst] = selectors[which]
            continue
        if guarded and op in (0x1423, 0x0423) and imm == 0x7F800000 and mod == extra:
            which = op >> 12
            require(
                which in selectors
                and extra in conditional_immediate
                and regs.get(extra) is None
                and conditional_immediate.pop(extra) == selectors[which]
            )
            prev = float_operand(dst)
            result = emit(
                "f", ("fma.rn.f32", f"{float_operand(src)}, 0f7f800000, 0f7f800000")
            )
            float_result(dst, "selp.f32", result, prev, selectors[which])
            continue
        if (
            guarded
            and op == 0x780B
            and not dst
            and mod in (0x3F0E000, 0x3F2E000, 0x3F06000)
        ):
            which = (mod >> 17) & 1
            require(not loop or pc < loop.compare)
            cmp = "geu" if mod & 0x8000 else "ge"
            selectors[which] = emit(
                "p", (f"setp.{cmp}.f32", f"{float_operand(src)}, 0f{imm:08x}")
            )
            continue
        if guarded and op in (0x8820, 0x9820) and mod == 0x400000:
            which = (op >> 12) & 1
            require(which in selectors)
            prev = float_operand(dst)
            result = emit("f", ("mul.f32", f"{float_operand(src)}, 0f{imm:08x}"))
            float_result(dst, "selp.f32", prev, result, selectors[which])
            continue
        if (
            guarded
            and (op, src, mod) in ((0x0424, 255, 0x78E00FF), (0x0802, 0, 0xF00))
            and imm in (4, 8)
            and 0 in selectors
        ):
            setreg(dst, None)
            conditional_stride[dst] = (selectors[0], str(imm))
            continue
        if op == 0x0625 and guarded and mod >> 8 == 0x78E02 and 0 in selectors:
            if extra in conditional_stride:
                pred_id, scale = conditional_stride[extra]
                require(regs.get(extra) is None and pred_id == selectors[0])
            else:
                scale = get(extra)
            require(scale in ("4", "8"))
            pointer = address(get(src), scale, imm)
            conditional_addresses[pointer] = selectors[0]
            setreg(dst, pointer, True)
            continue
        if (
            op == 0x0981
            and guarded
            and mod == 0xC1E1900
            and imm == 4
            and 0 in selectors
        ):
            pointer = get(src)
            require(pointer in conditional_addresses)
            old = get(dst)
            require(old.startswith("%r") or old.isdecimal())
            target = emit("r", ("mov.u32", old))
            lines.extend(
                (
                    f"@!{selectors[0]} bra no_load{pc};",
                    f"ld.global.u32 {target}, [{pointer}];",
                    f"no_load{pc}:",
                )
            )
            setreg(dst, target)
            continue
        if guarded:
            result = scalar_alu(
                (op & 4095) | 0x7000, src, imm, mod, get, param, emit, selectors
            )
            if result is not None:
                if pred != 7:
                    require(
                        pred & 7 in selectors and pred != 15,
                        "Missing arithmetic predicate",
                    )
                    old = get(dst)
                    require(
                        old.startswith("%r") or old.isdecimal(),
                        "Expected old SASS word",
                    )
                    a, b = (old, result) if pred >= 8 else (result, old)
                    result = emit("r", ("selp.u32", f"{a}, {b}, {selectors[pred & 7]}"))
                setreg(dst, result)
                continue
        if (
            guarded
            and op in (0x720C, 0x7A0C, 0x780C)
            and not dst
            and mod & ~0xE7000 in (0x3F00270, 0x3F00070)
        ):
            require(
                not loop or pc < loop.compare or (mod >> 17) & 7 != loop.pred,
                "Late SASS comparison",
            )
            which = (mod >> 17) & 7
            relation = (mod >> 12) & 7
            require(which < 7 and 1 <= relation <= 6)
            cmp = ("", "lt", "eq", "le", "gt", "ne", "ge")[relation]
            sign = "s" if mod & 512 else "u"
            a = "0" if src == 255 else get(src)
            b = (
                param(imm)
                if op == 0x7A0C
                else str(imm)
                if op == 0x780C
                else "0"
                if imm == 255
                else get(imm)
            )
            if sign == "s" and op == 0x780C and imm >> 31:
                b = str(imm - (1 << 32))
            selectors[which] = emit("p", (f"setp.{cmp}.{sign}32", f"{a}, {b}"))
            continue
        # S2R and IMAD with register or constant-bank operands.
        if op in (0x0947, 0x8947) and not dst and not src and mod == 0x03800000:
            # Only a forward branch to the instruction after the middle EXIT.
            # Restore the live-ins at the split, never import then-arm writes.
            require(
                not loop
                and len(exits) in (2, 3)
                and alternate is None
                and guarded
                and 0 in selectors
                and imm > 0
                and pc * 16 + imm == split_exit
                and not (carry or additions or index_sum or shift_low or pointer_high),
                "Unexpected SASS branch target",
            )
            invert = "!" if op == 0x8947 else ""
            lines.append(f"@{invert}{selectors[0]} bra alternative;")
            alternate = (regs.copy(), selectors.copy(), descriptor, uniform.copy())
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
        elif op == 0x7824 and mod >> 8 == 0x78E02:
            addend = "0" if extra == 255 else get(extra)
            setreg(dst, emit("r", ("mad.lo.s32", f"{get(src)}, {imm}, {addend}")))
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
            setreg(
                dst,
                emit(
                    "r",
                    (
                        kind,
                        f"{get(src) if src != 255 else 0}, {get(imm) if imm != 255 else 0}",
                    ),
                ),
            )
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
        elif op == 0x7211 and mod == 0x78E28FF:
            shifted = emit("r", ("shl.b32", f"{get(src)}, 5"))
            setreg(dst, emit("r", ("add.u32", f"{shifted}, {get(imm)}")))
        elif op == 0x7819 and src == 255 and imm < 31 and mod >> 8 == 0x114:
            setreg(dst, emit("r", ("shr.s32", f"{get(extra)}, {imm}")))
        elif op == 0x7812 and mod >> 8 == 0x78EE2:
            high = emit("r", ("and.b32", f"{get(src)}, {imm}"))
            lowbits = emit("r", ("and.b32", f"{get(extra)}, {(1 << 32) - 1 - imm}"))
            setreg(dst, emit("r", ("or.b32", f"{high}, {lowbits}")))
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
        elif op == 0x7A11 and mod in (0x078010FF, 0x078018FF, 0x078210FF):
            require(guarded and carry is None and dst % 2 == 0, "Invalid SASS LEA")
            carry = (dst, get(src), imm, (mod >> 11) & 31, (mod >> 17) & 1)
            # LEA writes only the low register. Its high companion can
            # still read the old upper register before replacing it.
            selectors.pop((mod >> 17) & 1, None)
            setreg(dst, None)
        elif op == 0x7A11 and mod >> 8 in (0xF14, 0xF1C, 0x8F14):
            shift = (mod >> 11) & 31
            require(
                carry == (dst - 1, get(src), imm - 256, shift, mod >> 23),
                "Missing SASS carry",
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
        elif op == 0x7AB9 and not in_body and not src and mod == 0x200 and dst < 63:
            require(descriptor is None or dst not in (descriptor, descriptor + 1))
            uniform[dst] = param(imm, 1)
        elif (
            op == 0x7C0C
            and mod == 0xBF05270
            and imm in uniform
            and not dst
            and src == 255
            and guarded
        ):
            selectors[0] = emit("p", ("setp.ne.s32", f"0, {uniform[imm]}"))
        elif op == 0x8A24 and mod >> 8 == 0x78E02 and 0 in selectors:
            candidate = emit(
                "r", ("mad.lo.s32", f"{get(src)}, {param(imm)}, {get(extra)}")
            )
            setreg(
                dst, emit("r", ("selp.u32", f"{get(dst)}, {candidate}, {selectors[0]}"))
            )
        elif op == 0x7AB9 and not in_body and not src and mod in (0x800, 0xA00):
            require(
                dst < 62 and (mod == 0x800 or dst % 2 == 0), "Invalid uniform register"
            )
            width = 1 if mod == 0x800 else 2
            for ur in range(dst, dst + width):
                uniform.pop(ur, None)
                if descriptor is not None and descriptor <= ur <= descriptor + 1:
                    descriptor = None
            if imm == 0x4600 and width == 2:
                descriptor = dst
            else:
                for i in range(width):
                    uniform[dst + i] = param(imm + 256 * i)
        elif (
            op == 0x72A4
            and not in_body
            and mod == 0xF8E023F
            and src in uniform
            and imm in uniform
            and dst < 62
        ):
            require(descriptor is None or dst not in (descriptor, descriptor + 1))
            uniform[dst] = emit("r", ("mul.lo.s32", f"{uniform[src]}, {uniform[imm]}"))
        elif (
            op == 0x7C0C
            and mod in (0xBF06270, 0xBF04270)
            and imm in uniform
            and not dst
            and not guarded
        ):
            require(predicate is None)
            uniform_bound = uniform[imm]
            cmp = "ge" if mod == 0xBF06270 else "gt"
            lines.append(f"setp.{cmp}.s32 %p1, {get(src)}, {uniform_bound};")
            predicate = True
        elif (
            op in (0x7A02, 0x7624)
            and (
                op == 0x7A02
                and not src
                and mod == 0xF00
                or op == 0x7624
                and src == 255
                and mod == 0x78E00FF
            )
            and pointer_high is None
            and dst % 2 == 0
            and not imm % 256
            and params.get(imm >> 6, (0, 0))[1] == 8
        ):
            # Immediate low/high loads from one parameter form a pointer
            # only when both register halves and both offsets are adjacent.
            require(pc + 1 < len(code) // 16, "Missing SASS pointer high")
            a, b = struct.unpack_from("<QQ", code, 16 * (pc + 1))
            require(
                a >> 32 == imm + 256
                and (a >> 16) & 255 == dst + 1
                and (a & 0xFF00FFFF, b & ((1 << 41) - 1))
                in ((0x7A02, 0xF00), (0xFF007624, 0x78E00FF)),
                "Invalid SASS pointer halves",
            )
            require(
                b >> 62 == 0
                and (
                    not loop
                    or pc + 1 not in (loop.head, loop.compare, loop.tail, loop.update)
                ),
                "Split pointer across loop",
            )
            pointer = emit("d", ("cvta.to.global.u64", param(imm, 8, True)))
            addresses.add(pointer)
            setreg(dst, pointer, True)
            skip.add(pc + 1)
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
        elif (
            (op == 0x7A02 and not src and mod == 0xF00)
            or (op == 0x7624 and src == 255 and mod == 0x78E00FF)
        ) and imm in geometry:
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
                descriptor is not None and guarded and get(src) in addresses,
                "Invalid byte load",
            )
            setreg(dst, emit("r", ("ld.global.s8", f"[{get(src)}]")))
        elif (
            op == 0x7981
            and mod in (0xC1E1900, 0xC1E9900)
            and imm in (4, 0x404, 0x804, 0xC04)
        ):
            require(
                descriptor is not None and guarded and get(src) in addresses,
                "Invalid SASS load",
            )
            suffix = f"+{imm >> 8}" if imm != 4 else ""
            if get(src) in table_addresses:
                # This indirect ABI accepts FP32 segments. Bitcast into the
                # register file without changing the checked segment tag.
                word = emit("f", ("ld.global.f32", f"[{get(src)}{suffix}]"))
                setreg(dst, emit("r", ("mov.b32", word)))
            else:
                setreg(dst, emit("r", ("ld.global.u32", f"[{get(src)}{suffix}]")))
        elif op == 0x7825 and imm in (4, 8, 16) and mod >> 8 == 0x078E02:
            require(
                get(extra) in checked_tables
                and len(exits) == 3
                and (
                    pc * 16 > exits[1]
                    or (
                        alternate is not None
                        and pc == deferred_compare + 3
                        and struct.unpack_from("<Q", code, 16 * (pc - 1))[0] & 65535
                        == 0x8947
                    )
                ),
                "Expected checked SASS pointer table",
            )
            ptr = emit("d", ("cvta.to.global.u64", get(extra)))
            delta = emit("d", ("mul.wide.s32", f"{get(src)}, {imm}"))
            target = add_pointer(ptr, delta)
            table_addresses.add(target)
            setreg(dst, target, True)
        elif op == 0x7981 and mod == 0xC1E1B00 and imm == 4:
            require(
                descriptor is not None and guarded and get(src) in addresses,
                "Invalid double load",
            )
            if (
                len(exits) == 3
                and pc + 6 < len(code) // 16
                and struct.unpack_from("<Q", code, 16 * (pc + 4))[0]
                == ((255 << 32) | (dst << 24) | 0x720C)
                and struct.unpack_from("<Q", code, 16 * (pc + 6))[0] & 0xFFFFFFFF
                == 0x8947
            ):
                setreg(dst, emit("d", ("ld.global.u64", f"[{get(src)}]")), True)
                null_check = (dst, False)
                deferred_compare = pc + 4
            elif (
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
                guarded
                and descriptor is not None
                and get(src) in addresses
                and imm % 2 == 0,
                "Invalid wide store",
            )
            if get(imm).startswith("%fd"):
                lines.append(f"st.global.f64 [{get(src)}], {get(imm)};")
            else:
                lo, hi = get(imm), get(imm + 1)
                if (lo, hi) in pairs:
                    value = wide(lo, hi)
                else:
                    require(
                        all(v.isdecimal() or v.startswith("%r") for v in (lo, hi)),
                        "Expected SASS word pair",
                    )
                    a = emit("d", ("cvt.u64.u32", lo))
                    b = emit("d", ("cvt.u64.u32", hi))
                    upper = emit("d", ("shl.b64", f"{b}, 32"))
                    value = emit("d", ("or.b64", f"{a}, {upper}"))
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
        elif op == 0x7C45 and not src and mod == 0x8201400 and imm in uniform:
            float_result(dst, "cvt.rn.f32.s32", uniform[imm])
        elif op == 0x7245 and src == 0 and mod in (0x201400, 0x201000):
            float_result(
                dst, "cvt.rn.f32.s32" if mod == 0x201400 else "cvt.rn.f32.u32", get(imm)
            )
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
        elif (op == 0x7808 and mod in (0, 0x800000)) or (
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
        elif op in (0x7220, 0x7A20) and mod in (0x400000, 0x410000):
            rhs = get(imm) if op == 0x7220 else param(imm)
            float_result(dst, "mul.f32", as_float(get(src)), as_float(rhs))
        elif op in (0x7221, 0x7621) and mod in (0, 0x100):
            lhs = as_float(get(src))
            rhs = (
                float_operand(imm & 0x7FFFFFFF)
                if op == 0x7221
                else as_float(param(imm & 0x7FFFFFFF))
            )
            if imm >> 31:
                rhs = emit("f", ("neg.f32", rhs))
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
        elif op == 0x7820 and mod in (0x400000, 0x410000):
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
        elif op == 0x7308 and not src and mod == 0x1400:
            root = emit("f", ("sqrt.rn.f32", float_operand(imm)))
            float_result(dst, "rcp.rn.f32", root)
        elif op == 0x7221 and mod == 0x10100 and imm == 0x800000FF:
            float_result(dst, "neg.f32", float_operand(src))
        elif op == 0x7308 and not src and mod == 0x800:
            float_result(dst, "ex2.approx.ftz.f32", float_operand(imm))
        elif op == 0x7423 and mod >> 8 in (0x20, 0x21, 0x40):
            # FFMA with immediate addend. Preserve the distinct rounding
            # modes used for range reduction before MUFU.EX2.
            # Expose MOV immediates as PTX constants so the shared LLVM
            # backend can prove its supported downward-rounding range.
            word = "0" if extra == 255 else get(extra)
            factor = f"0f{int(word):08X}" if word.isdecimal() else as_float(word)
            first = float_operand(src)
            if mod & 256:
                first = emit("f", ("neg.f32", first))
            args = f"{first}, {factor}, 0f{imm:08X}"
            if mod & 0x2000:
                value = emit("f", ("fma.rn.f32", args))
                float_result(dst, "cvt.sat.f32.f32", value)
            else:
                value = emit("f", ("fma.rm.f32", args))
                setreg(dst, emit("r", ("mov.b32", value)))
        elif op == 0x7423 and mod == extra:
            float_result(
                dst,
                "fma.rn.f32",
                float_operand(src),
                float_operand(extra),
                as_float(str(imm)),
            )
        elif op == 0x7423 and mod == (0x800 | extra):
            float_result(
                dst,
                "fma.rn.f32",
                float_operand(src),
                emit("f", ("neg.f32", float_operand(extra))),
                as_float(str(imm)),
            )
        elif op == 0x7423 and mod == (0x100 | extra):
            lhs = emit("f", ("neg.f32", float_operand(src)))
            float_result(
                dst, "fma.rn.f32", lhs, float_operand(extra), as_float(str(imm))
            )
        elif op in (0x7223, 0x7823, 0x7A23) and mod in (
            extra,
            0x800 | extra,
            0x100 | extra,
            0x900 | extra,
        ):
            rhs = (
                as_float(str(imm))
                if op == 0x7823
                else float_operand(imm & 0x7FFFFFFF)
                if op == 0x7223
                else as_float(param(imm & 0x7FFFFFFF))
            )
            if op != 0x7823 and imm >> 31:
                rhs = emit("f", ("neg.f32", rhs))
            addend = float_operand(extra)
            if mod & 0x800:
                addend = emit("f", ("neg.f32", addend))
            first = float_operand(src)
            if mod & 256:
                first = emit("f", ("neg.f32", first))
            float_result(dst, "fma.rn.f32", first, rhs, addend)
        elif op in (0x0986, 0x8986) and mod == 0xC101904 and not dst:
            # Combine a predicated store immediately followed by an EXIT
            # on the same predicate into a conditional block in the IR.
            require(
                guarded
                and descriptor is not None
                and get(src) in addresses
                and 0 in selectors
                and 16 * (pc + 1) in exits[1:-1],
                "Invalid conditional store",
            )
            conditional_store = 0x094D if op == 0x0986 else 0x894D
            invert = "!" if op == 0x0986 else ""
            value = "0" if imm == 255 else get(imm)
            lines.extend(
                (
                    f"@{invert}{selectors[0]} bra after_store{pc + 1};",
                    f"st.global.u32 [{get(src)}], {value};",
                )
            )
        elif op == 0x7986 and mod == 0xC101904 and not dst:
            require(
                guarded and descriptor is not None and get(src) in addresses,
                "Invalid SASS store",
            )
            offset = imm >> 8
            require(offset in (0, 4, 8, 12), "Invalid SASS store offset")
            suffix = f"+{offset}" if offset else ""
            value = "0" if imm & 255 == 255 else get(imm & 255)
            if get(src) in table_addresses:
                require(not offset)
                word = as_float(value)
                lines.append(f"st.global.f32 [{get(src)}], {word};")
            else:
                lines.append(f"st.global.u32 [{get(src)}{suffix}], {value};")
            stored = True
        elif is_trap(params, low, mod):
            lines.append("trap;")
        else:
            require(False, f"Unsupported SM89 instruction 0x{op:04x}")
    require(
        not conditional_immediate
        and not null_check
        and alternate is None
        and not conditional_store
        and not (index_sum or pointer_high or shift_low or additions)
        and branch
        and sync is None
        and carry is None,
        "Incomplete SASS program",
    )
    require(serial < 512, "SASS program too large")
    return _program(name, params, doubles, lines, 512)


def _program(name, params, doubles, lines, count):
    args = ", ".join(
        f".param .align 4 .b8 arg{j}[{w}]"
        if w == 12
        else f".param .{'f' if j in doubles else 'u'}{8 * w} arg{j}"
        for j, w in params.values()
    )
    return "\n".join(
        [
            ".version 8.7" if getattr(params, "arch", 89) >= 100 else ".version 8.5",
            f".target sm_{getattr(params, 'arch', 89)}",
            ".address_size 64",
            f".visible .entry {name}({args})",
            "{",
            f".reg .b16 %h<{count}>;",
            f".reg .pred %p<{count}>;",
            f".reg .b32 %r<{count}>;",
            f".reg .b64 %d<{count}>;",
            f".reg .f32 %f<{count}>;",
            f".reg .f64 %fd<{count}>;",
            *lines,
            "done:",
            "ret;",
            "}",
        ]
    )
