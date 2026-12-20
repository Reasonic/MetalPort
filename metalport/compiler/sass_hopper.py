"""Bounded ELF and kernel metadata for single-entry CUDA 12.6 SM90 files."""

import struct

from .ir import require
from .sass_targets import TOOLKIT


def sections(data, headers, parts, names, ph, n):
    # PTXAS puts executable and constant memory in separate load
    # segments. Never treat the final read-only bank as instructions.
    shared = names[-2].startswith(b".nv.shared.")
    global_data = names[-2] in (b".nv.global.init", b".nv.global")
    text = len(headers) - 2 - int(shared or global_data)
    has_rela = names[7].startswith(b".rela.text.")
    first = 9 + int(has_rela) + int(global_data)
    require(
        text == first + int(global_data)
        and n == 4 + int(shared) + 2 * int(global_data)
        and (not has_rela or (headers[8][5:] == (0, 3, text, 8, 24)))
        and headers[first - 1][6:] == (3, 4, 8, 24)
        and headers[first - 1][5] % 24 == 0,
        "Invalid SM90 storage layout or nonempty text relocation",
    )
    program = [(k, 4, ph, 0, 0, n * 56, n * 56, 8) for k in (6, 1)]
    for j in range(first, len(headers)):
        flags = (
            5 if j == text else 6 if j == text + 1 and (shared or global_data) else 4
        )
        program.append((1, flags, headers[j][4], 0, 0, len(parts[j]), headers[j][5], 8))
    require(
        list(struct.iter_unpack("<IIQQQQQQ", data[ph:])) == program,
        "Invalid SM90 program headers",
    )
    return headers, parts, names, text, first, False, shared, global_data


def layout(name, shared, relocated, initialized, rela, barriers):
    expected = []
    if rela:
        expected.append((b".rela.text." + name, 4, 64))
    if relocated:
        expected.append((b".rela.nv.constant4", 4, 64))
    expected.append((b".rela.debug_frame", 4, 64))
    if relocated:
        expected.append((b".nv.constant4", 1, 2))
    expected.append((b".text." + name, 1, 6 | (int(barriers) << 20)))
    if shared:
        expected.append((b".nv.shared." + name, 8, 67))
    if relocated:
        expected.append(
            (b".nv.global.init", 1, 3) if initialized else (b".nv.global", 8, 3)
        )
    expected.append((b".nv.constant0." + name, 1, 66))
    return expected


def registers(records, slot):
    require(len(records) % 12 == 0, "Invalid SM90 entry records")
    values = [
        n
        for kind, i, n in struct.iter_unpack("<III", records)
        if kind == 0x82F04 and i == slot
    ]
    require(len(values) == 1 and 2 <= values[0] <= 255, "Invalid SM90 register count")
    return values[0]


def entry_info(info):
    """Check SM90-specific records, then use the shared parameter and exit checks."""
    cursor = len(TOOLKIT)
    while info[cursor : cursor + 4] == bytes.fromhex("04170c00"):
        cursor += 16
    require(
        info.startswith(TOOLKIT)
        and info[cursor : cursor + 4] == bytes.fromhex("03500000")
        and info[-24:-22] == bytes.fromhex("0319")
        and info.endswith(bytes.fromhex("0436040008000000")),
        "Invalid SM90 metadata",
    )
    return (
        TOOLKIT + info[-20:-8] + info[-24:-20] + info[8:cursor] + info[cursor + 4 : -24]
    )


def parameter_hints(words, params, infer):
    """Suggest ABI types from uses. CFG verification proves all address pairs."""
    wide = {base << 6 for base, (_, size) in params.items() if size == 8}
    scalar = set()
    pointers = set()
    uniform = {}
    regs = {}
    committed = set()
    additions = {}
    for w, m in words:
        op, dst, src, imm = w & 4095, w >> 16 & 255, w >> 24 & 255, w >> 32
        extra = m & 255
        if op in (0xC11, 0x291) and m & ~0xEF800 in (0xF8000FF, 0xF80003F):
            committed.add(uniform.get(imm))
        if op in (0xC24, 0xC25, 0x224, 0x225) and src in additions:
            scalar.add(additions[src])
        additions.pop(dst, None)
        if op == 0xC10 and dst != 255 and m & ~0x7E00FF == 0xF81E000:
            pointers.add(uniform.get(imm))
            additions[dst] = uniform.get(imm)
        if op == 0x211 and m & ~0xEF800 == 0x78000FF:
            committed.add(regs.get(imm))
        if op in (0x2A5, 0x8A5) and m >> 8 in (0xF8E00, 0xF8E02):
            committed.add(uniform.get(extra))
        if op == 0xE25 and m >> 8 == 0xF8E00:
            committed.add(uniform.get(imm))
        if op == 0x290 and m & ~0x7E00FF == 0xF81E000:
            pointers.add(uniform.get(imm))
        if op == 0xE24 and src == 255 and m == 0xF8E00FF:
            regs[dst] = uniform.get(imm)
            continue
        if op == 0xC02 and not src and m == 0x8000F00:
            regs[dst] = uniform.get(imm)
            continue
        if op == 0x210 and m & ~0xE0000 == 0x7F1E0FF and imm in regs:
            pointers.add(regs[imm])
        if op in (0xC25, 0xC24, 0xE24) and src != 255:
            scalar.add(uniform.get(imm))
        if op == 0xC0C and src != 255:
            scalar.add(uniform.get(imm))
        if op in (0x2A4, 0x2A5):
            scalar.update([uniform.get(src), uniform.get(imm)])
        if op in (0xB82, 0xAB9) and m == 0x800:
            scalar.add(imm & ~511)
        if infer:
            if op == 0xC11 and m & ~0x3800000 == 0x80F0EFF:
                scalar.add(uniform.get(imm - 1))
            if op in (0x20C, 0xC0C, 0x80C, 0xC24, 0xC25, 0x824, 0x225, 0x825):
                scalar.add(regs.get(src))
            if op in (0x20C, 0x202):
                scalar.add(regs.get(imm))
            if op == 0xC25:
                scalar.add(regs.get(extra))
            if op == 0x986 and m >> 8 == 0xC101B:
                scalar.add(regs.get(imm & 255))
        if op in (
            0xAB9,
            0x9C3,
            0x290,
            0x890,
            0x882,
            0x282,
            0x291,
            0x891,
            0x2A4,
            0x2A5,
            0x8A5,
            0x8A4,
            0x896,
            0x292,
            0x892,
            0x2CA,
            0x899,
        ):
            uniform.pop(dst, None)
            if op == 0xAB9 and m == 0xA00 and imm in wide:
                uniform[dst] = imm
        elif op not in (
            0x20C,
            0xC0C,
            0x80C,
            0x20B,
            0x80B,
            0xC0B,
            0x986,
            0x947,
            0x945,
            0x941,
            0x94D,
            0x918,
        ):
            regs.pop(dst, None)
            if op == 0xB82 and src == 255 and m == 0xA00 and imm in wide:
                pointers.add(imm)
                regs[dst] = imm
    return ((pointers - scalar) | committed) & wide


def double_arguments(words, params):
    loaded = {}
    for w, m in words:
        if w & 4095 == 0xAB9:
            j, size = params.get(w >> 38, (None, 0))
            loaded[w >> 16 & 255] = j if size == 8 and m == 0xA00 else None
        if (
            w & 4095 in (0xE29, 0xE2A, 0xC28, 0xE2B, 0xC2B)
            and loaded.get(w >> 32 & 0x7FFFFFFF) is not None
        ):
            yield loaded[w >> 32 & 0x7FFFFFFF]


def assertion(words, site, refs, limit):
    """Prove a complete non-returning __assertfail invocation, including LEPC."""
    require(
        site >= 15 and limit >= 22 and refs and refs[0] is None,
        "Missing SM90 assertion ABI",
    )
    block = tuple((a, b & ((1 << 41) - 1)) for a, b in words[site - 15 : site + 1])
    callee = block[-1][0] >> 24
    require(
        callee in (2, 14)
        and block[-2:] == ((0x1014794E, 0), (callee << 24 | 0x7343, 0x3C00000)),
        "Invalid SM90 assertion target",
    )
    regs = {}
    uniform = {}
    for word, m in block[:-2]:
        op, dst, src, imm = word & 65535, word >> 16 & 255, word >> 24 & 255, word >> 32
        if op == 0x7AB9 and not src and m == 0xA00:
            i = (imm - 0x1000000) // 512
            require(
                not imm % 512
                and 0 < i < len(refs)
                and dst % 2 == 0
                and dst < 62
                and refs[i].endswith(b"\0"),
                "Invalid SM90 assertion message",
            )
            uniform[dst] = (i, 0)
            uniform[dst + 1] = (i, 1)
            continue
        require(
            dst in (0, callee, 4, 5, 6, 7, 8, 10, 11, 12, 13),
            "Invalid SM90 assertion register",
        )
        if op == 0x7B82 and m == 0xA00 and imm == 0x1000000:
            require(
                dst == callee and regs.get(src) == 0, "Unproven SM90 assertion callee"
            )
            regs[dst] = regs[dst + 1] = "callee"
        elif (
            op == 0x7C02
            and not src
            and m == 0x8000F00
            or op == 0x7E24
            and src == 255
            and m == 0xF8E00FF
        ):
            require(imm in uniform, "Missing SM90 assertion message")
            regs[dst] = uniform[imm]
        elif (
            op == 0x7802
            and not src
            and m == 0xF00
            or op == 0x7424
            and src == 255
            and m == 0x78E00FF
        ):
            regs[dst] = imm
        elif op == 0x7224 and src == imm == 255 and m == 0x78E00FF:
            regs[dst] = 0
        else:
            require(False, "Invalid SM90 assertion setup")
    require(
        regs.get(callee) == regs.get(callee + 1) == "callee"
        and regs.get(12) == 1
        and regs.get(13) == 0
        and type(regs.get(8)) is int
        and all(
            isinstance(regs.get(r), tuple)
            and regs[r][1] == 0
            and regs.get(r + 1) == (regs[r][0], 1)
            for r in (4, 6, 10)
        ),
        "Invalid SM90 assertion arguments",
    )
    return block


def normalize_carries(words, edges, labels, returns):
    """Order adjacent duplicate low sums with the carry producer first."""
    words = list(words)
    for i, (w, m) in enumerate(words[:-1]):
        if w & 65535 != 0x7C36 or m != 0x8000000 or w >> 32 >= 63:
            continue
        a, b = words[i + 1]
        if (
            a == (w & ~0xFFFFFF | 0xFF7C10)
            and b & ~0xE0000 == 0xFF1E0FF
            and w >> 16 & 255 != w >> 24 & 255
            and i + 1 not in labels
            and edges[i] == (i + 1,)
            and edges[i + 1] == (i + 2,)
            and i not in returns
            and i + 1 not in returns
        ):
            words[i], words[i + 1] = words[i + 1], words[i]
    return words


def uniform_address(pc, reg, words, edges, labels, returns, writes, moves):
    """Recognize straight-line copies of a uniform address before LDG.

    Skip only simple forward branches over unrelated work. Reject any
    alternate entry, lane-derived half or bypassed copy. The ordinary CFG
    verifier independently proves both halves form one valid address.
    """
    pending = {reg: "address", reg + 1: "high"}
    copies = []
    for j in range(pc - 1, max(-1, pc - 65), -1):
        if j in returns:
            return False
        if j + 1 in labels:
            incoming = [k for k, succ in edges.items() if j + 1 in succ and k != j]
            if any(
                k >= j
                or k < pc - 64
                or len(edges[k]) != 2
                or edges[k][1] != k + 1
                or any(
                    not pending.keys().isdisjoint(writes[t])
                    for t in range(k + 1, j + 1)
                )
                for k in incoming
            ):
                return False
        if j + 1 not in edges[j]:
            return False
        for key in pending.keys() & writes[j].keys():
            move = moves.get(j)
            if (
                not move
                or len(move) != 2
                or move[0] != key
                or not 256 <= move[1] < 319
                or writes[j][key] != pending[key]
            ):
                return False
            copies.append((j, move[1]))
            del pending[key]
        if not pending:
            # Uniform register values must themselves be established
            # before any divergent branch in this prefix.
            return all(
                edges[t] == (t + 1,) and t not in labels and t not in returns
                for t in range(j + 1)
            ) and all(
                all(source not in writes[k] for k in range(j, site))
                for site, source in copies
            )
    return False
