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
    # The compiler may encode a conditional jump to an in-entry
    # EXIT as a non-returning call. Check the actual target, not its name.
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
                and main[target] == (0x794D, 0x3800000),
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
        require(base + len(body) <= 2048, "SASS device expansion too large")
        for i, successors in inner.items():
            if successors:
                edges[base + i] = tuple(base + t for t in successors)
        jumps.update({base + i: base + t for i, t in local.items()})
        words.extend(body)
        returns[len(words) - 1] = (pc + 1) * 16
    require(
        called == bodies.keys() and len(words) <= 2048,
        "Unused or oversized SASS function",
    )
    for pc, successors in original.items():
        last = starts.get(pc + 1, len(words)) - 1
        edges[last] = tuple(starts[t] for t in successors)
        if pc in branches:
            jumps[last] = starts[branches[pc]]
    return words, edges, jumps, returns


def unpredicate(words, edges, jumps, returns):
    """Turn predicated instruction runs into conditional basic blocks.

    Permit interleaved zero moves by replaying just these on the skipped
    path. Never move them across a dependent instruction on the taken path.
    """
    starts = {}
    labels = set(jumps.values())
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
        if cond == 7 or i in jumps or a & 4095 == 0x94D:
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
            if arms[cond] and i in labels:
                break
            if i in jumps:
                if gate in arms and b >> 23 == 7 and arms[gate]:
                    terminal = (i, gate)
                    i += 1
                break
            if a & 4095 in (0x94D, 0x945, 0x941, 0x950):
                break
            if gate == 7:
                if (
                    i + 1 >= len(words)
                    or i + 1 in labels
                    or i + 1 in jumps
                    or words[i + 1][0] >> 12 & 15 not in arms
                    or a & 4095 not in (0x224, 0x211, 0x824, 0x210, 0x802, 0x202, 0x625)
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
        result.append((0x947 | (cond ^ 8) << 12, 0x3800000))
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
                    guards[j] = 512 + (cond & 7)
            if terminal and terminal[1] == gate:
                old[len(result)] = terminal[0]
                result.append((0x7947, 0x3800000))
            elif gate == cond and arms[gate ^ 8]:
                join = len(result)
                result.append((0x7947, 0x3800000))
        if join is not None:
            out_jumps[join] = len(result)
            out_edges[join] = (len(result),)
    require(len(result) <= 2048, "Oversized SASS conditional expansion")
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
