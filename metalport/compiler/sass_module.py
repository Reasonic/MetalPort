"""Bounded CUDA 12.6 SM89 ELF modules with per-entry ABI validation.

Resolve direct calls in a closed image. No symbol lookup outside the file.
The only external storage accepted here is a single dynamic shared array.
"""

import re
import struct

from . import sass
from .ir import require

MASK = (1 << 41) - 1


def _word(blob, off):
    require(0 <= off <= len(blob) - 16 and off % 16 == 0, "Bad instruction relocation")
    x, y = struct.unpack_from("<QQ", blob, off)
    require(y >> 62 == 0, "Invalid control bits")
    return x, y & MASK


def _tail(code, start):
    require(
        _word(code, start) == (0xFFFFFFF000007947, 0x383FFFF)
        and all(
            _word(code, j) == (0x7918, 0) for j in range(start + 16, len(code), 16)
        ),
        "Invalid function padding",
    )


def _relocate(text, slot, code, records, helper, constant, shared):
    """Resolve absolute helper calls into entry-relative calls before CFG expansion."""
    exits = [i for i in range(0, len(code), 16) if _word(code, i)[0] == 0x794D]
    require(len(exits) == 1, "Expected a single final exit")
    end = exits[0] + 16
    _tail(code, end)
    main = bytearray(code[:end])
    body = bytearray(helper[1])
    patches = records[helper[0]]
    require(len(patches) == 1, "Expected one helper constant relocation")
    ((offset, (symbol, kind, addend)),) = patches.items()
    a, b = _word(body, offset)
    require(
        (symbol, kind, addend) == (constant, 64, None)
        and a >> 32 == 0
        and a & 65535 == 0x7A10,
        "Unsupported helper constant relocation",
    )
    struct.pack_into("<I", body, offset + 4, 0xC00000)
    reloc = records[text].copy()
    calls = [j for j in range(0, end, 16) if _word(main, j) == (0x7943, 0x3C00000)]
    require(calls, "No absolute calls")
    ret = [j for j in range(0, len(body), 16) if _word(body, j)[0] & 4095 == 0x950]
    require(len(ret) == 1, "Expected one helper return")
    j = ret[0]
    a, b = _word(body, j)
    require(
        a & 0xFFFFFFFF00FFFFFF == 0x7950
        and b == 0x3E00000
        and a >> 24 < 254
        and not (a >> 24) & 1,
        "Invalid absolute return",
    )
    reg = a >> 24
    _tail(body, j + 16)
    struct.pack_into("<QQ", body, j, a | ((1 << 32) - end - j - 16) << 32, 0x3C3FFFF)
    for pc in calls:
        require(reloc.pop(pc, None) == (helper[2], 58, None), "Invalid call relocation")
        for shift in (0, 1):
            pos = pc - 32 + 16 * shift
            require(
                reloc.pop(pos, None) == (slot, 56 + shift, pc + 16)
                and _word(main, pos) == (0x7802 | ((reg + shift) << 16), 0xF00),
                "Invalid return relocation",
            )
        struct.pack_into("<I", main, pc - 28, pc + 16)
        struct.pack_into("<QQ", main, pc, ((end - pc - 16) << 32) | 0x7944, 0x3C00000)
    # WARPSYNC with all lanes is redundant only in this straight-line,
    # unconditional call subset. Keep all CTA barriers.
    for pos in range(0, end, 16):
        a, b = _word(main, pos)
        require(
            a & 0xF000 == 0x7000
            and a & 4095 not in (0x947, 0x941, 0x942, 0x943, 0x950),
            "Unsupported relocatable control flow",
        )
        if (a, b) == (0xFFFFFFFF00007948, 0x3800000):
            require(pos - 32 in calls, "Unexpected warp synchronization")
            struct.pack_into("<QQ", main, pos, 0x7918, 0)
        if a & 4095 in (0x388, 0x984):
            require(
                reloc.pop(pos, None) == (shared, 74, None) and not (a >> 40),
                "Invalid shared relocation",
            )
    require(not reloc, "Unused text relocation")
    return bytes(main + body), [(end, end + len(body))]


def images(data):
    if len(data) < 64:
        return None
    ident, kind, machine, version, entry, ph, sh, flags, *sizes = sass._ELF.unpack_from(
        data
    )
    n, count = sizes[2], sizes[4]
    if flags != 0x590559 or (kind != 1 and count <= 16):
        return None
    end = sh + 64 * count
    obj = kind == 1
    require(
        ident == b"\x7fELF\x02\x01\x013\x07".ljust(16, b"\0")
        and kind in (1, 2)
        and (machine, version, entry) == (190, 126, 0)
        and sizes == [64, 56, n, 64, count, 1]
        and 12 <= count <= 128
        and 64 <= sh
        and end + 56 * n == len(data) <= 1 << 20
        and ((n == ph == 0) if obj else (ph == end and n == 4)),
        "Invalid SM89 module layout",
    )
    h, p, names = sass._payload(data, sh, end)
    ix = {k: i for i, k in enumerate(names, 1)}
    require(
        len(ix) == len(names)
        and names[:5]
        == [b".shstrtab", b".strtab", b".symtab", b".debug_frame", b".nv.info"]
        and [e[1] for e in h[1:6]] == [3, 3, 2, 1, 0x70000000]
        and h[3][6] == 2
        and h[3][9] == 24
        and 24 <= len(p[3]) <= 256 * 24
        and not len(p[3]) % 24,
        "Invalid SM89 module tables",
    )
    syms = list(sass._SYMBOL.iter_unpack(p[3]))
    require(not any(syms[0]), "Invalid null symbol")
    functions = {}
    entries = {}
    pool = ix.get(b".nv.constant3", 0)
    shared = constant = None
    require(
        pool
        and h[pool][1:3] == (0x70000067 if obj else 1, 2)
        and 4 <= len(p[pool]) <= 65536
        and not len(p[pool]) % 4,
        "Invalid constant bank 3",
    )
    if not obj:
        first = h[pool][4]
        span = sh - first
        require(
            list(struct.iter_unpack("<IIQQQQQQ", data[ph:]))
            == [
                (6, 5, ph, 0, 0, n * 56, n * 56, 8),
                (1, 5, first, 0, 0, span, span, 8),
                (1, 6, sh, 0, 0, 0, 0, 8),
                (1, 5, ph, 0, 0, n * 56, n * 56, 8),
            ],
            "Invalid module program headers",
        )
    for j, (idx, attr, other, section, start, size) in enumerate(syms[1:], 1):
        name = sass._string(p[2], idx)
        require(
            section < count and (not section or start + size <= h[section][5]),
            "Invalid symbol span",
        )
        if attr == 3:
            require(
                section and names[section - 1] == name and not (other or start or size),
                "Invalid section symbol",
            )
        elif attr in (2, 18):
            require(
                section
                and h[section][1] == 1
                and names[section - 1].startswith(b".text.")
                and size
                and not (start % 16 or size % 16)
                and re.fullmatch(rb"[A-Za-z_$][A-Za-z_0-9$]{0,511}", name),
                "Invalid function span",
            )
            if other == 16:
                require(
                    attr == 18
                    and not start
                    and name not in entries
                    and names[section - 1] == b".text." + name
                    and size == len(p[section]),
                    "Duplicate or inconsistent entry",
                )
                entries[name] = (section, j)
            else:
                require(not other and attr == 2, "Invalid function binding")
                functions.setdefault(section, []).append((start, start + size, j))
        elif section == pool:
            require(
                (attr, other) == ((13, 128) if obj else (1, 0))
                and start % 4 == 0
                and size % 4 == 0,
                "Invalid constant",
            )
            if obj:
                require(
                    constant is None and start == 0 and size == 4,
                    "Expected one scalar constant",
                )
                constant = j
        elif obj and attr == 29:
            require(
                shared is None and (other, section, start, size) == (64, 0, 0, 0),
                "Invalid external storage",
            )
            shared = j
        else:
            require(
                obj
                and attr == 13
                and other == 129
                and section
                and names[section - 1].startswith(b".nv.constant0.")
                and start == 352
                and size + 352 == len(p[section]),
                "Unsupported module symbol",
            )
    require(2 <= len(entries) <= 16, "Expected multiple entry points")
    allowed = set(names[:5]) | {b".nv.callgraph", b".rel.debug_frame", b".nv.constant3"}
    records = {}
    if obj:
        require(
            len(functions) == 1 and constant and shared, "Expected one shared helper"
        )
        ((sec, spans),) = functions.items()
        require(
            len(spans) == 1
            and spans[0][:2] == (0, len(p[sec]))
            and len(p[sec]) <= 4096,
            "Invalid relocatable helper",
        )
        helper = sec, p[sec], spans[0][2]
        suffix = names[sec - 1][5:]
        allowed.update((b".rela.debug_frame", b".text" + suffix, b".nv.info" + suffix))
        for key, t in ix.items():
            if key.startswith((b".rel.text.", b".rela.text.")):
                explicit = key.startswith(b".rela.")
                target = h[t][7]
                fmt = struct.Struct("<QQq" if explicit else "<QQ")
                require(
                    0 < target < count
                    and names[target - 1] == key[5 if explicit else 4 :]
                    and h[t][1:3] == (4 if explicit else 9, 64)
                    and h[t][6] == 3
                    and h[t][9] == fmt.size
                    and 0 < len(p[t]) <= fmt.size * 128
                    and len(p[t]) % fmt.size == 0,
                    "Invalid relocation table",
                )
                dst = records.setdefault(target, {})
                for pos, sym, *extra in fmt.iter_unpack(p[t]):
                    require(
                        pos not in dst and pos % 16 == 0 and pos < len(p[target]),
                        "Duplicate or misaligned relocation",
                    )
                    dst[pos] = (
                        sym >> 32,
                        sym & 0xFFFFFFFF,
                        extra[0] if explicit else None,
                    )
                allowed.add(key)
        require(
            set(records) == {sec, *(v[0] for v in entries.values())},
            "Missing relocation table",
        )
    else:
        allowed.add(b".nv.rel.action")
        require(
            p[ix.get(b".nv.rel.action", 0)]
            == bytes.fromhex("73000000000000000000001125000536"),
            "Invalid relocation policy",
        )
    require(len(p[5]) % 12 == 0 and len(p[5]) <= 12 * 1024, "Invalid module attributes")
    registers = {}
    for tag, index, value in struct.iter_unpack("<III", p[5]):
        require(
            0 < index < len(syms) and syms[index][1] in (2, 18),
            "Invalid module attribute target",
        )
        if tag == 0x82F04:
            require(index not in registers, "Duplicate register count")
            registers[index] = value
        else:
            require(
                tag in (0x81104, 0x81204, 0x82304) and not value,
                "Unsupported module stack",
            )
    result = []
    for name, (text, slot) in entries.items():
        info, bank = [
            ix.get(key + name, 0) for key in (b".nv.info.", b".nv.constant0.")
        ]
        require(
            h[info][1:3] == (0x70000000, 64)
            and h[info][6:8] == (3, text)
            and h[bank][1:3] == (0x70000064 if obj else 1, 66)
            and h[bank][6:8] == (0, text)
            and h[text][6] == 3
            and (h[text][7] & 0xFFFFFF) == slot
            and h[text][2] == 0x100006
            and 0 < len(p[text]) <= 32768
            and len(p[text]) % 128 == 0,
            "Invalid text or ABI section",
        )
        allowed.update(names[t - 1] for t in (text, info, bank))
        params = sass.Arguments()
        params.arch = 89
        params.setup_words = 0
        params.literal_base = 0xC00000
        params.literals = p[pool]
        params.register_count = h[text][7] >> 24
        params.shared = 0
        require(
            1 <= params.register_count <= 255
            and registers.get(slot) == params.register_count,
            "Invalid register count",
        )
        if obj:
            full, spans = _relocate(
                text, slot, p[text], records, helper, constant, shared
            )
        else:
            scratch = ix.get(b".nv.shared." + name, 0)
            require(
                h[scratch][1:3] == (8, 67) and h[scratch][5:8] == (0, 0, text),
                "Invalid dynamic shared declaration",
            )
            allowed.add(names[scratch - 1])
            full = p[text]
            spans = sorted((a, b) for a, b, _ in functions.get(text, ()))
        require(
            spans
            and spans[-1][1] == len(full)
            and all(x[1] == y[0] for x, y in zip(spans, spans[1:]))
            and spans[0][0] >= 16,
            "Invalid helper partition",
        )
        code = full[: spans[0][0]]
        require(
            _word(code, len(code) - 16)[0] == 0x794D
            and any(_word(code, i)[0] == 0x7B1D for i in range(0, len(code), 16)),
            "Missing shared barrier or exit",
        )
        result.append(
            sass._signature(
                params,
                p[info],
                full,
                code,
                full,
                spans,
                name,
                bank,
                len(p[bank]),
                syms,
                True,
            )
        )
    require(set(names) == allowed, "Unsupported module sections")
    return [sass._lift(*args) for args in result]
