"""Inline direct, nonrecursive SM89 device calls into the checked CFG.

CUDA 12.6 emits CALL.REL.NOINC with a byte displacement from the following
instruction. Its register-pair return is relative to the original entry.
Clone per call site so the continuation is fixed, then check the actual
return registers at execution before permitting the continuation.
"""

import struct
from .ir import require

_TAIL = (0xFFFFFFF000007947, 0x383FFFF)


def _body(start, data):
    words = []
    tail = False
    for i, (a, b) in enumerate(struct.iter_unpack("<QQ", data)):
        require(b >> 62 == 0, "Unknown SASS device control flags")
        b &= (1 << 41) - 1
        if tail:
            require((a, b) == (0x7918, 0), "Unexpected code after SASS device tail")
            continue
        if words and words[-1][0] & 4095 == 0x950:
            require((a, b) == _TAIL, "Unexpected code after SASS device return")
            tail = True
            continue
        if a & 4095 == 0x950:
            require(
                a & 0xFFFFFF == 0x7950
                and b == 0x3C3FFFF
                and (a >> 32) + start + (i + 1) * 16 == 1 << 32
                and (a >> 24) & 1 == 0,
                "Invalid SASS device return",
            )
        require(a & 4095 not in (0x944, 0x94D), "Nested SASS call or exit")
        words.append((a, b))
    require(words and words[-1][0] & 4095 == 0x950, "Missing SASS device return")
    return words


def expand(main, helpers, graph):
    """Validate each original control-flow region before cloning its edges."""
    bodies = {start: _body(start, data) for start, data in helpers.items()}
    require(
        all(a & 4095 != 0x950 for a, _ in main), "SASS return outside device function"
    )
    # In-entry calls have no RET (checked above). A conditional call
    # immediately over an unconditional loop back edge is a loop break.
    # The original graph still validates both edges and join regions.
    main = list(main)
    for pc, (a, b) in enumerate(main):
        if a & 4095 != 0x944:
            continue
        target = pc + 1 + (a >> 32) // 16
        if target < len(main):
            require(
                not (a >> 32) % 16
                and a & 0xFFFF0000 == 0
                and b == 0x3C00000
                and (
                    main[target] == (0x794D, 0x3800000)
                    or (
                        target == pc + 2
                        and a >> 12 & 7 != 7
                        and main[pc + 1][0] & 0xFFFFFFFF == 0x7947
                        and main[pc + 1][1] == 0x383FFFF
                        and main[pc + 1][0] >> 32 >= 0x80000000
                    )
                ),
                "Invalid SASS tail call",
            )
            main[pc] = (a + 3, 0x3800000)
    original, branches = graph(main)
    words = []
    edges = {}
    jumps = {}
    returns = {}
    starts = {}
    called = set()
    for pc, (a, b) in enumerate(main):
        starts[pc] = len(words)
        if a & 4095 != 0x944:
            words.append((a, b))
            continue
        target = (pc + 1) * 16 + (a >> 32)
        require(
            a & 0xFFFFFFFF == 0x7944 and b == 0x3C00000 and target in bodies,
            "Invalid SASS direct call",
        )
        body = bodies[target]
        called.add(target)
        # Verify the isolated function with a synthetic terminal EXIT.
        inner, local = graph([*body[:-1], (0x794D, 0x3800000)])
        base = len(words)
        require(base + len(body) <= 4096, "SASS device expansion too large")
        for i, successors in inner.items():
            if successors:
                edges[base + i] = tuple(base + t for t in successors)
        jumps.update({base + i: base + t for i, t in local.items()})
        words.extend(body)
        returns[len(words) - 1] = (pc + 1) * 16
    require(
        called == bodies.keys() and len(words) <= 4096,
        "Unused or oversized SASS function",
    )
    for pc, successors in original.items():
        last = starts.get(pc + 1, len(words)) - 1
        edges[last] = tuple(starts[t] for t in successors)
        if pc in branches:
            jumps[last] = starts[branches[pc]]
    return words, edges, jumps, returns


def schedule_addresses(words, edges, labels, returns, *, grouped=True):
    """Sink predicated address arithmetic across independent work.

    Moving only integer arithmetic preserves memory order. Track both
    register and predicate hazards and never cross a control-flow edge.
    """
    words = list(words)
    if grouped:
        defer_carries(words, edges, labels, returns)
    for end in range(1, len(words)):
        a, b = words[end]
        op, src, dst, imm = a & 4095, a >> 24 & 255, a >> 16 & 255, a >> 32
        if op == 0xA07 and b & ~0x7800000 == 0 and a >> 12 & 15 == 7:
            # A high-half SEL can be scheduled between the low LEA and
            # its carry consumer. Move it across just that independent LEA.
            w, m = words[end - 1]
            if (
                w & 65535 == 0x7211
                and m & ~0xEF800 == 0x78000FF
                and m >> 17 & 7 != b >> 23 & 7
                and (w >> 16 & 255) not in (src, dst)
                and dst not in (w >> 24 & 255, w >> 32)
                and end not in labels
                and end not in returns
                and end - 1 not in returns
                and edges[end - 1] == (end,)
                and edges[end] == (end + 1,)
            ):
                words[end - 1], words[end] = words[end], words[end - 1]
            continue
        if not grouped:
            continue
        if op == 0x221 and b == 0 and imm < 256 and a >> 12 & 15 != 7:
            inputs, output = {src, imm}, dst
        elif op == 0x824 and b >> 8 == 0x78E02 and imm == 1 and a >> 12 & 15 == 7:
            inputs, output = {src, b & 255}, dst
        elif op == 0x223 and b & ~0x1FF == 0 and imm < 256:
            inputs, output = {src, imm, b & 255}, dst
        elif op == 0xA11 and b & ~0x380F8FF == 0xF0400:
            inputs, output = {src, b & 255}, dst
        elif op == 0x421 and b == 256:
            inputs, output = {src}, dst
        elif op == 0x623 and b < 256:
            inputs, output = {src, b}, dst
        elif op == 0x986 and b >> 8 == 0xC1019 and not dst:
            inputs, output = {src, src + 1, imm & 255}, None
        else:
            continue
        for j in range(end - 1, max(-1, end - 33), -1):
            if (
                j + 1 in labels
                or j in returns
                or j + 1 in returns
                or edges[j] != (j + 1,)
                or edges[j + 1] != (j + 2,)
            ):
                break
            w, m = words[j]
            opcode, gate = w & 4095, w >> 12 & 15
            target, left, right = w >> 16 & 255, w >> 24 & 255, w >> 32
            if (
                gate >= 15
                or gate == a >> 12 & 15
                and not (gate == 7 and opcode == 0xA11 and op == 0x223)
                or target in inputs
                or target == output
            ):
                break
            reads = {left}
            flag = 7
            if opcode == 0x810 and m & ~0xE0000 == 0x7F1E0FF and op == 0x221:
                flag = m >> 17 & 7
            elif opcode == 0xA24 and m >> 8 == 0x78E02 and op in (0x824, 0xA11):
                reads.add(m & 255)
            elif opcode == 0xA10 and m & ~0xE0000 == 0x7F1E0FF:
                flag = m >> 17 & 7
            elif opcode == 0xA10 and m & ~0x3800000 == 0x7FE4FF:
                pass
            elif opcode == 0xA11 and m & ~0xEF800 == 0x78000FF:
                flag = m >> 17 & 7
            elif opcode == 0xA11 and m & ~0x380F8FF == 0xF0400:
                reads.add(m & 255)
            elif opcode == 0x211 and m & ~0x3800000 == 0xF0EFF:
                reads.add(right)
            elif opcode == 0x210 and m & ~0xE0000 == 0x7F1E0FF:
                reads.add(right)
                flag = m >> 17 & 7
            elif opcode == 0x224 and m == 0x78E02FF:
                reads.add(right)
            else:
                break
            # A high address calculation consumes a carry. It may
            # precede independent predicated arithmetic only if nothing
            # writes its carry. A guarded high half may cross a low
            # LEA from another arm only when both flags are independent.
            if op == 0xA11 and (
                flag == b >> 23 & 7
                or gate == 7
                or a >> 12 & 15 != 7
                and not (
                    opcode == 0xA11
                    and flag < 7
                    and j > 0
                    and j not in labels
                    and j - 1 not in returns
                    and edges[j - 1] == (j,)
                    and words[j - 1][0] & 65535 == a & 65535
                    and words[j - 1][0] >> 32 == imm - 256
                    and words[j - 1][1] & ~0xEF800 == 0x78000FF
                    and words[j - 1][1] >> 17 & 7 == b >> 23 & 7
                    and not (words[j - 1][1] ^ b) & 0xF800
                )
            ):
                break
            if output in reads or flag != 7 and flag == (a >> 12 & 7):
                break
            words[j], words[j + 1] = words[j + 1], words[j]
    return words


def unpredicate(words, edges, jumps, returns, *, grouped=False, separate=False):
    """Turn predicated instruction runs into conditional basic blocks.

    Permit interleaved zero moves by replaying just these on the skipped
    path. Never move them across a dependent instruction on the taken path.
    """
    starts = {}
    labels = set(jumps.values())
    words = schedule_addresses(words, edges, labels, returns, grouped=grouped)
    result = []
    guards = {}
    old = {}
    out_edges = {}
    out_jumps = {}
    i = 0
    while i < len(words):
        starts[i] = len(result)
        a, b = words[i]
        cond = a >> 12 & 15
        # Uniform instructions read UP, including when an adjacent
        # lane instruction uses the same numbered P predicate.
        uniform_ops = (
            0x892,
            0x891,
            0x290,
            0x890,
            0x882,
            0xC82,
            0x89C,
            0x455,
            0x255,
            0x855,
            0x454,
            0x256,
            0x856,
            0x851,
            0x253,
            0x482,
            0x297,
            0x897,
            0xC87,
            0x25A,
            0x85A,
            0x25E,
        )
        uniform = a & 4095 in uniform_ops
        if cond == 7 or i in jumps or a & 4095 in (0x94D, 0x942):
            old[len(result)] = i
            result.append((a, b))
            i += 1
            continue
        require(cond != 15, "Invalid SASS predicate")
        # Preserve both schedules when opposite predicates alternate.
        # Clone interleaved unpredicated arithmetic in program order.
        arms = {cond: [], cond ^ 8: []}
        terminal = None
        while i < len(words):
            a, b = words[i]
            gate = a >> 12 & 15
            if gate != 7 and (a & 4095 in uniform_ops) != uniform:
                break
            if uniform and gate == 7:
                break
            if arms[cond] and i in labels:
                break
            if i in jumps:
                if gate in arms and b >> 23 == 7 and arms[gate]:
                    terminal = (i, gate)
                    i += 1
                break
            # The graph already validated the BSSY target and nesting.
            # It has no lane-local data effect. Keep the two halves of
            # a predicated address together across the join declaration.
            # BSYNC, BREAK, labels and control transfers still end the run.
            if a & 4095 in (0x94D, 0x941, 0x950, 0x942) or (
                a & 4095 == 0x945 and not grouped
            ):
                break
            if gate == 7:
                if separate:
                    break
                if grouped:
                    # Keep a scheduled pointer computation inside one arm
                    # even when independent unguarded instructions intervene.
                    # No duplication across labels, writes to the deciding
                    # predicate, control flow or a different guard.
                    end = i
                    while end < min(i + 32, len(words)):
                        x, y = words[end]
                        if (
                            end in labels
                            or end in jumps
                            or x & 4095 in (0x94D, 0x941, 0x950, 0x942)
                        ):
                            break
                        if (
                            x >> 12 & 15 != 7
                            or x & 4095 in (0x22A, 0xE2A, 0x62A)
                            or (
                                x & 4095
                                in (
                                    0x20C,
                                    0x80C,
                                    0xA0C,
                                    0x20B,
                                    0x80B,
                                    0xA0B,
                                    0xC0B,
                                    0x81C,
                                    0xC0C,
                                )
                                and y >> 17 & 7 == cond & 7
                            )
                        ):
                            break
                        end += 1
                    if (
                        end == len(words)
                        or end in labels
                        or end in jumps
                        or words[end][0] >> 12 & 15 not in arms
                    ):
                        break
                elif (
                    i + 1 >= len(words)
                    or (
                        a & 4095
                        not in (
                            0x224,
                            0x211,
                            0x824,
                            0x210,
                            0x802,
                            0x202,
                            0x625,
                            0x221,
                            0x223,
                        )
                        and not (
                            a & 4095 in (0x810, 0xC10, 0x20C, 0x80C, 0xA0C)
                            and b >> 17 & 7 != cond & 7
                        )
                    )
                    or not (
                        words[i + 1][0] >> 12 & 15 in arms
                        and i + 1 not in jumps
                        and i + 1 not in labels
                        or i + 2 < len(words)
                        and a & 4095 in (0x221, 0x223)
                        and words[i + 1][0] & 65535 in (0x7221, 0x7223)
                        and words[i + 2][0] >> 12 & 15 in arms
                        and all(
                            j not in jumps and j not in labels for j in (i + 1, i + 2)
                        )
                    )
                ):
                    break
                for arm in arms.values():
                    arm.append((a, b))
            elif gate in arms:
                arms[gate].append((a & ~0xF000 | 0x7000, b))
            else:
                break
            require(edges[i] == (i + 1,), "Predicated SASS control transfer")
            i += 1
        require(arms[cond] and i < len(words), "Invalid SASS conditional run")
        start = len(result)
        # Marker lies above the physical width of the modifier.
        result.append((0x947 | (cond ^ 8) << 12, 0x3800000 | (int(uniform) << 43)))
        join = None
        for gate, arm in arms.items():
            if gate != cond:
                out_jumps[start] = len(result)
                out_edges[start] = (len(result), start + 1)
            for pos, item in enumerate(arm):
                j = len(result)
                result.append(item)
                out_edges[j] = (j + 1,)
                if pos + 1 < len(arm) or terminal:
                    guards[j] = (520 if uniform else 512) + (cond & 7)
            if terminal and terminal[1] == gate:
                old[len(result)] = terminal[0]
                result.append((0x7947, 0x3800000))
            elif gate == cond and arms[gate ^ 8]:
                join = len(result)
                result.append((0x7947, 0x3800000))
        if join is not None:
            out_jumps[join] = len(result)
            out_edges[join] = (len(result),)
    require(len(result) <= 5120, "Oversized SASS conditional expansion")
    for pc, i in old.items():
        if i in jumps:
            out_jumps[pc] = starts[jumps[i]]
        if i in jumps and result[pc][0] == 0x7947:
            out_edges[pc] = (out_jumps[pc],)
        else:
            out_edges[pc] = tuple(starts[t] for t in edges[i])
    return (
        result,
        out_edges,
        out_jumps,
        {starts[k]: v for k, v in returns.items()},
        guards,
    )


def defer_carries(words, edges, labels, returns):
    """Sink a low add across independent instructions up to its carry.

    Mixed guards can otherwise split a single address calculation at
    several CFG joins. Only reorder register arithmetic, never memory.
    Every crossed instruction must have known lane and predicate effects.
    """

    def effects(w, m):
        op, src, dst, imm = w & 4095, w >> 24 & 255, w >> 16 & 255, w >> 32
        flag = m >> 17 & 7
        gate = w >> 12 & 7
        read = {512 + gate}
        write = {dst}
        if op in (0x810, 0x210) and m & ~0xE0000 == 0x7F1E0FF:
            read.add(src)
            if op == 0x210:
                read.add(imm)
            write.add(512 + flag)
        elif op == 0xC10 and m & ~0xE0000 == 0xFF1E0FF and imm < 63 and dst != 255:
            read.update((src, 256 + imm))
            if flag != 7:
                write.add(512 + flag)
        elif op == 0xC11 and m & ~0xEF800 == 0xF8000FF and imm < 63:
            read.update((src, 256 + imm))
            if flag != 7:
                write.add(512 + flag)
        elif op == 0xB82 and src == 255 and m in (0x800, 0xA00):
            if m == 0xA00:
                write.add(dst + 1)
        elif op == 0x223 and m < 512:
            read.update((src, imm, m & 255))
        elif op == 0x235 and m == 0x78E0200 and imm & 0x7FFFFFFF < 256:
            rhs = imm & 0x7FFFFFFF
            read.update((src, src + 1, rhs, rhs + 1))
            write.add(dst + 1)
        elif op == 0x211 and m & ~0xEF800 == 0x78000FF:
            read.update((src, imm))
            if flag != 7:
                write.add(512 + flag)
        elif op == 0x211 and m & ~0x380F8FF == 0xF0400:
            read.update((src, imm, m & 255, 512 + (m >> 23 & 7)))
        elif op == 0x824 and m & ~0x38000FF == 0xE0600:
            read.update((src, m & 255, 512 + (m >> 23 & 7)))
        elif op == 0x810 and m & ~0x3800000 == 0x7FE4FF:
            read.update((src, 512 + (m >> 23 & 7)))
        elif op == 0x986 and m >> 8 == 0xC101B:
            read.update(
                (
                    src,
                    src + 1,
                    imm & 255,
                    (imm & 255) + 1,
                    256 + (m & 255),
                    257 + (m & 255),
                )
            )
            write = set()
        elif op == 0xC0C and not dst and imm < 63:
            read.update((src, 256 + imm, 512 + (m >> 23 & 7), 512 + (m >> 4 & 7)))
            write = {512 + flag}
        elif op == 0x981 and m & ~0xFF == 0xC1E1900:
            read.update((src, src + 1, 256 + (imm & 255), 257 + (imm & 255)))
        elif op == 0x220 and m == 0x400000:
            read.update((src, imm))
        elif op == 0x224 and m >> 8 in (0x78E00, 0x78E02):
            read.update((src, imm, m & 255))
        elif op in (0x824, 0xA24) and m >> 8 == 0x78E02:
            read.update((src, m & 255))
        elif op == 0x211 and m & ~0x3800000 == 0xF0EFF:
            read.update((src, imm, 512 + (m >> 23 & 7)))
        elif op == 0xA0C and m & ~0x78E7370 == 0x700400:
            read.update((src, 512 + (m >> 23 & 7), 512 + (m >> 4 & 7)))
            write = {512 + flag}
        elif op == 0x986 and m >> 8 == 0xC1019:
            read.update((src, src + 1, imm & 255))
            write = set()
        elif op in (0x290, 0x890) and gate == 7:
            # Uniform ALU instructions do not access lane registers.
            write = set()
        elif w == 0x781C and m & ~0xE0000 == 0x3F0E170:
            write = {512 + flag}
        else:
            return None
        return read, write

    for start in reversed(range(len(words))):
        a, b = words[start]
        if not (
            a & 4095 in (0x810, 0x210)
            and b & ~0xE0000 == 0x7F1E0FF
            or a & 4095 == 0xC10
            and b & ~0xE0000 == 0xFF1E0FF
            and a >> 32 < 63
            and a >> 16 & 255 != 255
            or a & 4095 == 0xB82
            and a >> 24 & 255 == 255
            and b == 0xA00
            and a >> 12 & 15 != 7
            or a & 4095 == 0x211
            and b & ~0xEF800 == 0x78000FF
            and a >> 32 < 255
            or a & 4095 == 0xC11
            and b & ~0xEF800 == 0xF8000FF
            and a >> 32 < 63
        ):
            continue
        flag = b >> 17 & 7
        if flag == 7 or start in returns or edges[start] != (start + 1,):
            continue
        reads, writes = effects(a, b)
        last = start
        for end in range(start + 1, min(start + 17, len(words))):
            if end in labels or end in returns or edges[end] != (end + 1,):
                break
            w, m = words[end]
            dep = effects(w, m)
            if dep is None:
                break
            r, d = dep
            if reads & d or writes & (r | d):
                break
            if w >> 12 & 15 not in (7, a >> 12 & 15):
                last = end
        if last > start:
            words.insert(last, words.pop(start))
