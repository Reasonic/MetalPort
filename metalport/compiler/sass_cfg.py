"""Direct SM89 branches with register data flow across joins and back edges.

Use mutable PTX registers so LLVM can construct loop PHIs. Check SASS types
separately first: overwriting either word of an address invalidates the pair,
even if the corresponding PTX pointer register still has an old value.
"""

from collections import deque
import struct

from .ir import require
from .sass_alu import scalar

_EPILOGUE = (0xFFFFFFF000007947, 0x383FFFF)
_GEOMETRY = ("%ntid.x", "%ntid.y", "%ntid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z")
_AXES = {
    0x2100: "%tid.x",
    0x2200: "%tid.y",
    0x2300: "%tid.z",
    0x2500: "%ctaid.x",
    0x2600: "%ctaid.y",
    0x2700: "%ctaid.z",
}


def graph(words, *, yield_tail=False):
    """Build instruction successors and verify reconvergence regions."""
    edges = {}
    active = []
    regions = []
    targets = {}
    for pc, (a, b) in enumerate(words):
        op = a & 4095
        pred = a >> 12 & 15
        regions.append(tuple(active))
        edges[pc] = (pc + 1,)
        if op == 0x355:
            require(
                a & 0xFFFFFFFFF0FFFFFF == 0xFF7355
                and b == 0x100000
                and all(slot != a >> 24 for slot, _ in active),
                "Clearing live SASS join",
            )
        if op == 0x947:
            delta = a >> 32
            if delta >> 31:
                delta -= 1 << 32
            target = pc + 1 + delta // 16
            require(
                a & 0xFFFF0000 == 0
                and pred != 15
                and delta % 16 == 0
                and 0 < target < len(words)
                and target != pc
                and b & ~0x7800000 == (0x3FFFF if delta < 0 else 0)
                and b >> 23 != 15,
                "Invalid SASS direct branch",
            )
            targets[pc] = target
            edges[pc] = (target,) if pred == 7 and b >> 23 == 7 else (target, pc + 1)
        elif op == 0x94D:
            require(
                a < 65536 and pred != 15 and not b & ~0x7800000 and b >> 23 != 15,
                "Invalid SASS return",
            )
            edges[pc] = () if pred == 7 and b >> 23 == 7 else (pc + 1,)
        elif op == 0x945:
            end = pc + (a >> 32) // 16
            slot = a >> 16 & 255
            require(
                a & 0xFF00FFFF == 0x7945
                and not (a >> 32) % 16
                and b == 0x3800000
                and pc < end < len(words)
                and slot < 16
                and all(slot != s and end < e for s, e in active)
                and words[end] == (0x7941 | slot << 16, 0x3800000),
                "Invalid SASS join",
            )
            active.append((slot, end))
        elif op == 0x941:
            require(active and active[-1][1] == pc, "Unpaired SASS join")
            active.pop()
    tail = len(words) - 1
    require(
        not active
        and (
            not edges[tail]
            or yield_tail
            and len(edges[tail]) == 1
            and tail in targets
            and targets[tail] < tail
            and any(w & 4095 == 0x94D for w, b in words)
        ),
        "Missing SASS final exit",
    )
    # BREAK may release multiple nested joins. Lanes taking the branch
    # must release exactly the exited suffix, innermost first. No edge
    # may enter in the middle and bypass any of these releases.
    breaks = set()
    destinations = set(targets.values())
    for pc, t in targets.items():
        source, goal = regions[pc], regions[t]
        if source == goal:
            continue
        released = source[len(goal) :]
        start = pc - len(released)
        pred = words[pc][0] >> 12 & 15
        require(
            released
            and source[: len(goal)] == goal
            and start >= 0
            and words[pc][1] == 0x3800000
            and released[0][1] < t
            and all(j not in destinations for j in range(start + 1, pc + 1))
            and all(
                words[j] == (slot << 16 | pred << 12 | 0x942, 0x3800000)
                for j, (slot, _) in enumerate(reversed(released), start)
            ),
            "Branch crosses SASS join region",
        )
        breaks.update(range(start, pc))
    require(
        breaks == {pc for pc, (w, _) in enumerate(words) if w & 4095 == 0x942},
        "Unpaired SASS break",
    )
    return edges, targets


def transfer(pairs, writes, move, advance, finish, defined=None):
    # Facts (lo, hi, carry) relate physical register halves. A pending
    # carry invalidates the pair for memory use until its high add.
    keep = {
        (lo, hi, c)
        for lo, hi, c in pairs
        if lo not in writes and hi not in writes and c not in writes
    }
    if defined:
        keep.add((*defined, None))
    elif move and len(move) == 3:
        # One ULDC.64 gives both halves new aliases of an immutable ABI
        # pair. Keep existing aliases only if they were not overwritten.
        dst, hi, root = move
        require(root >= 1024 and (root, root + 1, None) in keep)
        prior = tuple(keep)
        keep.add((dst, hi, None))
        keep.update((dst, h, None) for low, h, c in prior if low == root and c is None)
        keep.update(
            (low, hi, None) for low, h, c in prior if h == root + 1 and c is None
        )
    elif move:
        dst, src = move
        for lo, hi, c in pairs:
            if lo == src and hi != dst:
                keep.add((dst, hi, c))
            if hi == src and lo != dst:
                keep.add((lo, dst, c))
    elif advance:
        dst, flag, *source = advance
        base = source[0] if source else dst
        keep.update(
            (dst, hi, flag)
            for lo, hi, c in pairs
            if lo == base and hi != dst and c is None
        )
    elif finish:
        dst, flag, *source = finish
        high = source[0] if source else dst
        keep.update(
            (lo, dst, None)
            for lo, hi, c in pairs
            if hi == high and c == flag and lo != dst
        )
    else:
        keep.update(
            (i, i + 1, None)
            for i, k in writes.items()
            if k == "address" and writes.get(i + 1) == "high"
        )
    require(len(keep) <= 512, "Too many SASS address aliases")
    return keep


def guarded_word(words, incoming, writes, use, reg, kind="word", sites=None):
    """Check all feasible definitions of a conditionally initialized word.

    Walk backwards through the acyclic region before the read. Discard
    a path only for opposite tests of the same unchanged predicate.
    Stop at a definition. Reject unresolved loops and budget exhaustion.
    """
    pending = [(use, 0, 0, False)]
    seen = set()
    found = False
    while pending:
        pc, yes, no, poison = pending.pop()
        if (pc, yes, no, poison) in seen:
            continue
        if pc == 0 or len(seen) >= 2048 or not incoming[pc]:
            return False
        seen.add((pc, yes, no, poison))
        for prev, taken in incoming[pc]:
            a, b = words[prev]
            op, gate = a & 4095, a >> 12 & 15
            pos, neg = yes, no
            if gate & 7 != 7 and op in (0x94D, 0x947) and b >> 23 == 7:
                bit = 1 << (gate & 7)
                if taken != bool(gate & 8):
                    pos |= bit
                else:
                    neg |= bit
                if pos & neg:
                    continue
            invalid = poison
            if kind == "pair":
                # A clobbered pair cannot be repaired by an older definition.
                # Keep following this path only to prove it infeasible via
                # opposite tests of the same unchanged predicate.
                if not invalid and (reg in writes[prev] or reg + 1 in writes[prev]):
                    if (
                        writes[prev].get(reg) == "address"
                        and writes[prev].get(reg + 1) == "high"
                    ):
                        if sites is not None:
                            sites.add(prev)
                        found = True
                        continue
                    invalid = True
            elif not invalid and reg in writes[prev]:
                if writes[prev][reg] == kind:
                    if sites is not None:
                        sites.add(prev)
                    found = True
                    continue
                # The conflicting definition poisons this path. Only
                # opposite tests of an unchanged predicate can exclude it.
                invalid = True
            if prev >= pc:
                return False
            for key in writes[prev]:
                if 512 <= key < 519:
                    mask = ~(1 << (key - 512))
                    pos &= mask
                    neg &= mask
            pending.append((prev, pos, neg, invalid))
    return found


def parameter_root(pc, reg, parents, writes, offsets):
    """Prove that all paths reach a single unmodified parameter pair."""
    pending = [pc]
    visited = set()
    roots = set()
    while pending:
        pos = pending.pop()
        if pos in visited:
            continue
        if not pos or not parents[pos] or len(visited) >= 128:
            return None
        visited.add(pos)
        for j, _ in parents[pos]:
            if j >= pos:
                return None
            if reg in writes[j] or reg + 1 in writes[j]:
                key = (j, reg) if (j, reg) in offsets else j
                entry = offsets.get(key)
                if (
                    not entry
                    or entry[:2] != (reg, reg + 1)
                    or entry[3] != "0"
                    or isinstance(entry[2], tuple)
                ):
                    return None
                roots.add(key)
            else:
                pending.append(j)
    if len(roots) > 1 and len({offsets[k] for k in roots}) == 1:
        # Multiple reaching loads of the very same immutable ABI pair.
        return min(roots, key=lambda k: k if isinstance(k, int) else k[0])
    return roots.pop() if len(roots) == 1 else None


def predecessors(words, edges):
    parents = [[] for _ in words]
    for idx, targets in edges.items():
        for j, t in enumerate(targets):
            parents[t].append((idx, j == 0 and words[idx][0] & 4095 == 0x947))
    return parents


def verify(
    edges,
    reads,
    writes,
    moves,
    advances,
    finishes,
    accesses,
    definitions=None,
    words=None,
    roots=(),
    dynamic=None,
    recover=None,
):
    """Meet incoming register types until stable, including loop-carried values."""
    proven = set()
    proven_pairs = set()
    parents = None
    incoming = {0: {}}
    pairs = {0: {(k, k + 1, None) for k in roots}}
    pending = deque([0])
    while pending:
        pc = pending.popleft()
        state = incoming[pc]
        if dynamic is not None or recover is not None:
            for lo in accesses.get(pc, ()):
                if (
                    isinstance(lo, int)
                    and lo < 255
                    and (lo, lo + 1, None) not in pairs[pc]
                    and reads[pc].get(lo) == "address"
                    and reads[pc].get(lo + 1) == "high"
                    and len(proven_pairs) < 64
                ):
                    if parents is None:
                        parents = predecessors(words, edges)
                    sites = set()
                    if guarded_word(words, parents, writes, pc, lo, "pair", sites):
                        if recover is not None:
                            recover[pc, lo] = sites
                        proven_pairs.add((pc, lo))
        for reg, kind in reads[pc].items():
            if (
                kind in ("address", "high")
                and (pc, reg - int(kind == "high")) in proven_pairs
            ):
                continue
            if state.get(reg) == kind or (pc, reg) in proven:
                continue
            if (
                words is not None
                and (
                    kind == "word"
                    and reg < 255
                    or kind == "predicate"
                    and 512 <= reg < 519
                    or kind in ("cache-low", "cache-high")
                    and 256 <= reg < 318
                )
                and len(proven) < 64
            ):
                if parents is None:
                    parents = predecessors(words, edges)
                if guarded_word(words, parents, writes, pc, reg, kind):
                    proven.add((pc, reg))
                    continue
            if (
                dynamic is not None
                and kind == "word"
                and reg < 255
                and (
                    reg not in state
                    or recover is not None
                    and state.get(reg) in ("address", "high", "offset-high")
                )
                and any(row.get(reg) == "word" for row in writes[:pc])
            ):
                # A path-dependent initialization in a barrier kernel can
                # require a lane-local run-time check. Never synthesize an
                # address, predicate or carry in this way.
                dynamic.add((pc, reg))
                require(len(dynamic) <= 64, "Too many conditional register reads")
                continue
            require(False, f"Undefined or inconsistent SASS {kind} at join")
        for i in accesses.get(pc, ()):
            pair = i if isinstance(i, tuple) else (i, i + 1)
            require(
                (*pair, None) in pairs[pc] or (pc, i) in proven_pairs,
                "Mismatched SASS pointer halves",
            )
        updated = transfer(
            pairs[pc],
            writes[pc],
            moves.get(pc),
            advances.get(pc),
            finishes.get(pc),
            (definitions or {}).get(pc),
        )
        after = state | writes[pc]
        for j in edges[pc]:
            if j not in incoming:
                incoming[j] = after
                pairs[j] = updated
            else:
                old = incoming[j]
                merged = {r: k for r, k in old.items() if after.get(r) == k}
                if merged == old and pairs[j] <= updated:
                    continue
                incoming[j] = merged
                pairs[j] = pairs[j] & updated
            pending.append(j)
    require(len(incoming) == len(edges), "Unreachable SASS block")
    return {reg for _, reg in proven}


_WIDE_ATOM = {
    0: "add.u64",
    1: "min.u64",
    2: "max.u64",
    5: "and.b64",
    6: "or.b64",
    7: "xor.b64",
    8: "exch.b64",
}


def _wide_atomic(op, mod, direct, blackwell):
    """Recognize 64-bit integer ATOMG and RED forms with GPU scope."""
    # Bits 23..26 select the update. Bits 0..5 encode the memory
    # descriptor on targets with indirect addressing.
    selector = (mod >> 23) & 15
    if op == 0x798E:
        if blackwell and mod & ~((7 << 23) | 63) == 0xC12E500:
            return _WIDE_ATOM.get(selector & 7)
        if direct and mod == 0x114500:
            return "add.u64"
        if not direct and not blackwell and mod & ~63 == 0xC10E580:
            return "add.u64"
    elif op == (0x73A8 if direct else 0x79A8):
        base = mod & ~(15 << 23)
        if direct:
            valid = base == 0x1F45FF
        else:
            valid = base & ~63 == (0x81EF500 if blackwell else 0x81EE5C0)
        if valid:
            return _WIDE_ATOM.get(selector)
    return None


def lower(
    params,
    code,
    exits,
    limit,
    helpers=None,
    *,
    grouped=False,
    infer=False,
    promote=False,
    scalar_index=False,
    table_reads=None,
):
    raw = list(struct.iter_unpack("<QQ", code))
    require(all(b >> 62 == 0 for a, b in raw), "Unknown SASS control flags")
    words = [(a, b & ((1 << 41) - 1)) for a, b in raw]
    from .sass_targets import resolve_yields, is_trap

    stop = resolve_yields(
        words, getattr(params, "arch", 89), limit, exits[-1] // 16 + 1
    )

    def entry_graph(sequence):
        return graph(sequence, yield_tail=stop > exits[-1] // 16 + 1)

    returns = {}
    guards = {}
    butterflies = {}
    if getattr(params, "arch", 89) <= 75 and not helpers and params.shared is not None:
        from .sass_reduction import butterfly

        for start in range(stop - 16):
            if (
                words[start][0] & 65535 != 0x7806
                or words[start + 4][0] & 65535 != 0x7F89
            ):
                continue
            _, jumps = entry_graph(words[:stop])
            butterflies[start] = butterfly(words, start, limit, jumps)
            words[start] = (0x7918, (1 << 42) | start)
            words[start + 1 : start + 17] = [(0x7918, 0)] * 16
    if helpers:
        from .sass_calls import expand, unpredicate

        require(stop == len(words), "Unexpected device entry epilogue")
        words, edges, targets, returns, guards = unpredicate(
            *expand(words, helpers, entry_graph), grouped=grouped
        )
    else:
        require(
            stop < len(words)
            and words[stop] == _EPILOGUE
            and all(w == (0x7918, 0) for w in words[stop + 1 :]),
            "Unexpected SASS epilogue",
        )
        words = words[:stop]
        if helpers is None:
            edges, targets = entry_graph(words)
        else:
            from .sass_calls import expand, unpredicate

            words, edges, targets, returns, guards = unpredicate(
                *expand(words, {}, entry_graph),
                grouped=grouped,
                separate=getattr(params, "cuda128", False) and not grouped,
            )
    labels = set(targets.values())
    if getattr(params, "arch", 89) >= 90:
        from .sass_hopper import normalize_carries

        words = normalize_carries(words, edges, labels, returns)
    heads = {t for pc, t in targets.items() if t < pc}
    require(
        (heads or returns or helpers is not None and stop > 1)
        and len(targets)
        <= (
            768
            if helpers is not None and getattr(params, "arch", 0) >= 100
            else 384
            if helpers
            else 256
            if helpers is not None
            else 64
        ),
        "Unsupported SASS loop graph",
    )
    reads = [{} for _ in words]
    writes = [{} for _ in words]
    # A malformed increment must never make a lane spin forever. Count
    # all loop header visits together, even for data-dependent nested loops.
    # r0..254 are words, r256..318 uniform words, r320 is private.
    # Predicate facts use keys 512..518, p7 is private to the loop guard.
    lines = ["mov.u32 %r320, 65536;"]
    serial = {"fd": 0, "r": limit - 1, "d": 320, "p": 15, "h": 0, "f": 0}
    stores = 0

    moves, advances, finishes, accesses = {}, {}, {}, {}
    definitions = {}
    exports = {}
    partial = {}
    saved_high = {}
    parameter_offsets = {}
    two_offsets = {}
    pending_increments = {}
    moved_low = {}
    uniform_pending = {}
    uniform_dual = {}
    indexed = {}
    uniform_reads = {}
    table_nulls = {}
    # Use the linear pass only to propose the type of an untyped MOV.
    # The CFG verifier must independently prove it on every incoming edge.
    hints = {}

    def need(i, kind):
        require(reads[pc].setdefault(i, kind) == kind, "Conflicting SASS reads")

    def emit(kind, expr):
        serial[kind] += 1
        if kind == "r" and serial[kind] == 255:
            serial[kind] = 321
        out = f"%{kind}{serial[kind]}"
        if expr[0] in ("mov.b64.low", "mov.b64.high"):
            pair = f"{out}, %temp" if expr[0].endswith("low") else f"%temp, {out}"
            lines.append(f"{{ .reg .b32 %temp; mov.b64 {{{pair}}}, {expr[1]}; }}")
        else:
            lines.append(f"{expr[0]} {out}, {expr[1]};")
        return out

    def get(i):
        if i == 255:
            return "0"
        require(0 <= i < limit, "Invalid SASS register")
        need(i, "word")
        return f"%r{i}"

    direct = getattr(params, "arch", 89) <= 75
    hopper = getattr(params, "arch", 89) >= 90
    blackwell = getattr(params, "arch", 89) >= 100
    cuda128 = getattr(params, "cuda128", False)
    parents = predecessors(words, edges) if hopper or cuda128 else None

    def check_descriptor(desc):
        if direct and desc == 62:
            return
        require(desc < 62 and desc % 2 == 0)
        need(256 + desc, "descriptor")
        need(257 + desc, "descriptor-high")

    def uniform(i):
        if i == 63:
            return "0"
        require(i < 63)
        need(i + 256, "uniform")
        return f"%r{i + 256}"

    def ptr(i, write=False):
        require(i % 2 == 0 and i + 1 < limit, "Invalid SASS address pair")
        adjusted = not write and hints.get(i + 1) == "offset-high"
        for k, kind in enumerate(("address", "offset-high" if adjusted else "high")):
            if write:
                writes[pc][i + k] = kind
            else:
                need(i + k, kind)
        if not write:
            accesses.setdefault(pc, set()).add(i)
            if adjusted or promote:
                delta = integer.join("0", f"%r{i + 1}")
                return emit("d", ("add.s64", f"%d{i}, {delta}"))
        return f"%d{i}"

    def load_address(reg, raw):
        argument = params[raw >> 6][0]
        parameter_offsets[pc, reg] = (reg, reg + 1, argument, "0")
        lines.append(f"add.s64 %d{reg}, {constant(raw, 8)}, 0;")
        writes[pc].update({reg: "address", reg + 1: "high"})

    def wide_source(reg, uni=False):
        if reg == 255:
            return "0", False
        require(
            reg % 2 == 0 and reg + 1 < (63 if uni else limit), "Invalid wide register"
        )
        key = reg + 256 if uni else reg
        if (
            hints.get(key) == "address"
            or hints.get(key) is None
            and (
                parameter_root(pc, key, parents, writes, parameter_offsets) is not None
                or not uni
                and grouped
                and guarded_word(words, parents, writes, pc, key, "pair")
            )
        ):
            if not uni:
                return ptr(reg), True
            need(key, "address")
            need(key + 1, "high")
            accesses.setdefault(pc, set()).add(key)
            return f"%d{key}", True
        if uni:
            return integer.join(uniform(reg), uniform(reg + 1)), False
        return integer.pair(reg), False

    def pred(i):
        require(i < 7 or 8 <= i < 15)
        key = i + 512
        if hints.get(key) == "division check":
            # A conservative range check may choose the slow algorithm
            # earlier than hardware. Never expose it as a general value.
            require(
                pc in targets
                and condition == i + 8
                and mod == 0x3800000
                and any(pc < end < targets[pc] for end in returns),
                "Unsupported standalone FCHK",
            )
            need(key, "division check")
            writes[pc][key] = "spent"
        else:
            need(key, "predicate")
        return f"%p{i}"

    scalar64 = set()
    addresses = set()
    # DSETP consumes both words as a single binary64 scalar, even if
    # the following conditional moves read each half independently.
    doubles = {
        params[w >> 38][0]
        for w, b in words
        if w & 65535 == 0x762A
        and not (w >> 32) % 512
        and params.get(w >> 38, (None, 0))[1] == 8
    }
    if hopper:
        from .sass_hopper import double_arguments

        doubles.update(double_arguments(words, params))
    if doubles:
        params.doubles = doubles

    def literal(raw, width):
        pool = getattr(params, "literals", b"")
        offset = (raw - getattr(params, "literal_base", 0x800000)) >> 6
        require(
            raw % 64 == 0 and offset % width == 0 and 0 <= offset <= len(pool) - width,
            "Invalid SASS literal bank address",
        )
        return str(int.from_bytes(pool[offset : offset + width], "little"))

    def wide_arg(raw):
        if raw >= 0x800000:
            return literal(raw, 8)
        require(raw % 256 == 0 and raw >> 6 in params, "Misaligned SASS wide scalar")
        j, size = params[raw >> 6]
        require(size == 8 and j not in addresses, "Invalid SASS wide scalar")
        scalar64.add(j)
        if j in doubles:
            value = emit("fd", ("ld.param.f64", f"[arg{j}]"))
            return integer.join(
                emit("r", ("mov.b64.low", value)), emit("r", ("mov.b64.high", value))
            )
        return emit("d", ("ld.param.u64", f"[arg{j}]"))

    def constant(raw, width=4):
        if raw >= 0x800000:
            require(width in (1, 4), "Literal bank cannot supply a pointer")
            return literal(raw, width)
        require(not raw % (64 if width == 1 else 256), "Unaligned SASS constant")
        if raw // 256 < len(_GEOMETRY) and width == 4:
            return emit("r", ("mov.u32", _GEOMETRY[raw // 256]))
        offset = raw >> 6
        for base, (j, size) in params.items():
            if (
                helpers is not None
                and size == 8
                and width == 4
                and offset - base in (0, 4)
            ):
                x = wide_arg(base << 6)
                if offset != base:
                    x = emit("d", ("shr.u64", f"{x}, 32"))
                return emit("r", ("cvt.u32.u64", x))
            if size == 12 and width == 4 and 0 <= offset - base < 12:
                return emit("r", ("ld.param.u32", f"[arg{j}+{offset - base}]"))
        require(
            offset in params and params[offset][1] == width,
            "Invalid SASS constant operand",
        )
        j = params[offset][0]
        if width == 8:
            require(j not in scalar64, "SASS scalar used as pointer")
            addresses.add(j)
            base = emit("d", ("ld.param.u64", f"[arg{j}]"))
            return emit("d", ("cvta.to.global.u64", base))
        if width == 1:
            h = emit("h", ("ld.param.u8", f"[arg{j}]"))
            return emit("r", ("cvt.u32.u16", h))
        return emit("r", ("ld.param.u32", f"[arg{j}]"))

    def put(i, val):
        require(i < limit, "Invalid SASS destination")
        if condition != 7:
            old = get(i)
            yes, no = (old, val) if condition & 8 else (val, old)
            val = emit("r", ("selp.u32", f"{yes}, {no}, {pred(condition & 7)}"))
        writes[pc][i] = "word"
        lines.append(f"mov.u32 %r{i}, {val};")

    def input_b():
        if op & 0xF00 == 0x200:
            return get(imm)
        if op & 0xF00 == 0xA00:
            return constant(imm)
        if op & 0xF00 == 0xC00:
            return uniform(imm)
        return str(imm)

    def set_pred(i, value):
        require(i < 7 or 8 <= i < 15, "Invalid SASS predicate output")
        writes[pc][512 + i] = (
            "division check" if op in (0x7302, 0x7902, 0x7B02) else "predicate"
        )
        lines.append(f"mov.pred %p{i}, {value};")

    def set_uniform(i, value):
        require(i < 63)
        require(condition == 7, "Unresolved SASS uniform guard")
        writes[pc][256 + i] = "uniform"
        lines.append(f"mov.u32 %r{256 + i}, {value};")

    if helpers is not None:
        from .sass_float import Floating

        integer = Floating(
            emit, get, put, pred, set_pred, uniform, set_uniform, constant, wide_arg
        )

    pointer_bases = {
        a >> 32 for a, b in words if a & 4095 == 0xA11 and b & ~0xEF800 == 0x78000FF
    }
    pointer_bases.update(
        a >> 32 for a, b in words if a & 4095 == 0x625 and b >> 8 == 0x78E02
    )
    # IADD3 may materialize a parameter pointer with a later LEA.HI.X.
    for word, ctrl in words:
        if word & 65535 == 0x7A11 and ctrl & ~0x380FAFF == 0xF0400:
            pointer_bases.add((word >> 32) - 256)
    # A later direct load/store establishes the ABI of earlier uses
    # where the pointer halves were scheduled far apart.
    for i, (word, ctrl) in enumerate(words):
        if word & 65535 != 0x7A10 or ctrl & ~0xE0000 != 0x7F1E0FF:
            continue
        low = word >> 16 & 255
        for j in range(i + 1, min(i + 5, len(words) - 1)):
            w, m = words[j]
            if (
                w & 65535 == 0x7A10
                and w >> 32 == (word >> 32) + 256
                and w >> 16 & 255 == low + 1
                and m & ~255 == 0x7FE400 | ((ctrl >> 17 & 7) << 23)
                and any(
                    access & 65535 in (0x7981, 0x7986) and access >> 24 & 255 == low
                    for access, _ in words[j + 1 : j + 4]
                )
            ):
                pointer_bases.add(word >> 32)
    # Discover parameter bases loaded into uniform registers even when the
    # address is formed much later. These are hints only: both halves must
    # still be proven to belong to the same pointer at the use site.
    uniform_loads = {}
    for w, b in words:
        if direct and w & 4095 in (0x981, 0x986, 0x9A8):
            ur = (
                b & 63
                if w & 4095 == 0x9A8
                else (w >> 32 if w & 4095 == 0x981 else b) & 255
            )
            if ur in uniform_loads and (
                infer or w >> 24 & 255 == 255 or b == 0x81E9900
            ):
                pointer_bases.add(uniform_loads[ur])
        if (
            direct
            and w & 65535 == 0x7290
            and b & ~0xE0000 == 0xFF1E03F
            and w >> 32 in uniform_loads
        ):
            # Initial classification is provisional. A matching signed
            # high instruction and reaching definitions are mandatory.
            if infer:
                pointer_bases.add(uniform_loads[w >> 32])
        if w & 65535 == 0x7AB9 and b == 0xA00:
            uniform_loads[w >> 16 & 255] = w >> 32
        if (
            w & 65535 in (0x7291, 0x7C11)
            and b & ~0xEF800 in (0xF80003F, 0xF8000FF)
            and w >> 32 in uniform_loads
        ):
            pointer_bases.add(uniform_loads[w >> 32])
    # A pointer may be computed many blocks before the first memory
    # instruction. Retry ambiguous parameter uses with symbolic bases,
    # never permitting a scalar interpretation in the same translation.
    roots = set()
    if infer:
        halves = set()
        wide_params = {base << 6 for base, (_, size) in params.items() if size == 8}
        for i, (w, b) in enumerate(words):
            if (
                w & 65535 == 0x7A10
                and b & ~0xE0000 == 0x7F1E0FF
                and w >> 32 in wide_params
            ):
                if any(
                    v >> 32 == (w >> 32) + 256
                    and (
                        v & 65535 == 0x7624
                        and v >> 24 & 255 == 255
                        and m & ~0x3800000 == 0xE06FF
                        or v & 65535 == 0x7A10
                        and m & ~0x38000FF == 0x7FE400
                    )
                    for v, m in words[i + 1 : i + 20]
                ):
                    pointer_bases.add(w >> 32)
        scalar_uses = set()
        for i, (w, b) in enumerate(words):
            op = w & 65535
            if op == 0x7625 and b >> 8 == 0x78E00 and w >> 32 < 0x800000:
                pointer_bases.add(w >> 32)
            if (
                op == 0x7A24
                or op == 0x7A0C
                and (w >> 24 & 255 != 255 or b >> 12 & 7 not in (2, 5))
            ):
                scalar_uses.add(w >> 32)
            if (
                op == 0x7624
                and w >> 24 & 255 == 255
                and b == 0x78E00FF
                or op == 0x7A02
                and not (w >> 24 & 255)
                and b == 0xF00
            ):
                halves.add(w >> 32)
                reg = w >> 16 & 255
                for v, m in words[i + 1 : i + 12]:
                    if v & 65535 in (0x7981, 0x7986) and v >> 24 & 255 == reg:
                        break
                    if (
                        v & 65535 == 0x7986
                        and m >> 8 == 0xC101B
                        and (v >> 32 & 255) == reg
                    ):
                        scalar_uses.add(w >> 32)
                        break
        pointer_bases.difference_update(scalar_uses)
        pointer_bases.update(
            raw
            for raw in halves
            if raw + 256 in halves
            and raw not in scalar_uses
            and raw + 256 not in scalar_uses
            and raw % 256 == 0
            and params.get(raw >> 6, (None, 0))[1] == 8
        )
    if hopper:
        from .sass_hopper import parameter_hints

        pointer_bases = parameter_hints(words, params, infer)
        if blackwell:
            pointer_bases.difference_update(
                raw << 6 for raw, (j, _) in params.items() if j in doubles
            )
    consumed = set()

    # Keep selected pointer halves symbolic. Each candidate retains its
    # own buffer identity. A memory operation will access only one of them.
    alternatives = {
        raw >> 32 & ~511
        for raw, b in words
        if raw & 65535 == 0x7A07 and b & ~0x7800000 == 0
    }

    def choice(lo, hi):
        left = hints.get(lo)
        if not isinstance(left, tuple) or left[0] != "select-low":
            return None
        _, x, y, test, first = left
        right = hints.get(hi)
        require(
            isinstance(right, tuple) and right[:-1] == ("select-high", x, y, test),
            "Mismatched SASS pointer choices",
        )
        first, last = sorted((first, right[-1]))
        require(
            first < last < pc
            and all(
                512 + (test & 7) not in writes[i]
                and (
                    i not in labels
                    or all(first <= j < i for j, t in targets.items() if t == i)
                )
                for i in range(first + 1, pc + 1)
            ),
            "Unstable SASS pointer selection",
        )
        need(lo, left)
        need(hi, right)
        return x, y, test

    def select_address(options, delta):
        x, y, test = options
        require(dst % 2 == 0 and dst + 1 < limit)
        flag = emit("p", ("mov.pred", pred(test & 7)))
        if test & 8:
            x, y = y, x
        bases = tuple(
            emit("d", ("add.s64", f"{constant(z, 8)}, {delta}")) for z in (x, y)
        )
        writes[pc].update(
            {dst: ("choice", pc, flag, *bases), dst + 1: ("choice-high", pc)}
        )

    shared_loads = {}

    def shared_address(index, offset):
        if hopper:
            # SM90 reserves the first 1 KiB below CTA shared memory.
            index = emit("r", ("sub.u32", f"{index}, 1024"))
        if offset:
            delta = offset if offset < 1 << 23 else offset - (1 << 24)
            index = emit("r", ("add.u32", f"{index}, {delta}"))
        delta = emit("d", ("cvt.u64.u32", index))
        base = emit("d", ("mov.u64", "scratch"))
        return emit("d", ("add.s64", f"{base}, {delta}"))

    def shared_access():
        # The offset is in bytes. A vector access uses the same original
        # address even when the destination aliases an index register.
        require(getattr(params, "shared", None) is not None and condition == 7)
        read = op == 0x7984
        register = dst if read else imm & 255
        uniform_mode = bool(mod & 0x8000000)
        if uniform_mode:
            require((src == 255 or hopper) and (read or op == 0x7988))
            require(not (mod & 255) if read else not dst)
            index = uniform(imm & 255 if read else mod & 255)
            if src != 255:
                index = integer.ins("add.u32", get(src), index)
        else:
            require((read and not imm & 255) or (op == 0x7388 and not dst))
            index = get(src)
        mode = mod & ~0x80000FF
        require(mode in (0, 0x800, 0xA00, 0xC00) and (uniform_mode or not mod & 255))
        lanes = {0: 1, 0x800: 1, 0xA00: 2, 0xC00: 4}[mode]
        require(
            (register == 255 and not read)
            or (not register % lanes and register + lanes <= limit)
        )
        addr = shared_address(index, imm >> 8)
        kind = "u32" if mode else "u8"
        for j in range(lanes):
            cell = f"[{addr}+{j * 4}]"
            if read:
                value = emit("r" if mode else "h", (f"ld.shared.{kind}", cell))
                if mode == 0x800 and not uniform_mode:
                    shared_loads[pc] = (len(lines) - 1, cell, value)
                put(register + j, value if mode else emit("r", ("cvt.u32.u16", value)))
            else:
                value = "0" if register == 255 else get(register + j)
                lines.append(f"st.shared.{kind} {cell}, {value};")

    def pair(end):
        require(
            end < len(words) and all(i not in labels for i in range(pc + 1, end + 1)),
            "Branch splits SASS pair",
        )
        consumed.update(range(pc + 1, end + 1))

    # Physical registers are reused across disjoint arms. Decode from
    # forward predecessors instead of the lexically preceding instruction.
    # verify() checks the fixed point including backedges after lowering.
    beginnings = {}
    ends = {}
    displaced = set()

    def address_hint(reg):
        return hints.get(reg) == "address" or (
            blackwell
            and grouped
            and hints.get(reg) is None
            and reg < limit
            and reg % 2 == 0
            and guarded_word(words, parents, writes, pc, reg, "pair")
        )

    def on_path(start, stop):
        # Only consider intervening instructions that can reach this
        # use. A complementary arm consumes its own snapshot of the
        # carry and may independently reuse the same physical lanes.
        if not blackwell or stop - start > 128:
            return range(start + 1, stop)
        seen = set()
        pending = [stop]
        while pending:
            pos = pending.pop()
            for pred_idx, _ in parents[pos]:
                if pred_idx == start or pred_idx == joined.get(start):
                    continue
                if not start < pred_idx < pos:
                    return range(start + 1, stop)
                if pred_idx not in seen:
                    seen.add(pred_idx)
                    pending.append(pred_idx)
        return seen

    alternatives_in = {}
    pending_halves = {}
    converging = {}
    duplicate = {}
    joined = {}
    copies = {}
    start_new_arm = False
    bridges = {}
    forward = {}
    for pc, (a, mod) in enumerate(words):
        if pc:
            if promote:
                # Every physical high word carries a displacement. Initialize
                # it to zero for full pointer definitions, so a loop PHI may
                # join a plain pointer and a separately adjusted high word.
                for reg, kind in writes[pc - 1].items():
                    if reg < 255 and kind == "high" and pc - 1 not in displaced:
                        lines.append(f"mov.u32 %r{reg}, 0;")
            ends[pc - 1] = len(lines)
            hints.update(writes[pc - 1])
            if helpers is not None:
                for target in edges[pc - 1]:
                    if target >= pc and target in labels:
                        if target in forward:
                            old = forward[target]
                            forward[target] = {
                                k: v for k, v in old.items() if hints.get(k) == v
                            }
                        else:
                            forward[target] = hints.copy()
                if pc in forward:
                    hints = forward.pop(pc)
        if pc in consumed:
            continue
        if pc in labels:
            lines.append(f"block{pc}:")
        if pc in heads:
            lines.extend(
                (
                    "setp.eq.u32 %p7, %r320, 0;",
                    f"@!%p7 bra enter{pc};",
                    "trap;",
                    "bra done;",
                    f"enter{pc}:",
                    "sub.u32 %r320, %r320, 1;",
                )
            )
        beginnings[pc] = len(lines)
        dst, src, imm, extra = (a >> 16) & 255, (a >> 24) & 255, a >> 32, mod & 255
        condition = a >> 12 & 15
        op = a & 4095 | 0x7000
        if pc == getattr(params, "setup_words", 0) and (a, mod) in (
            (0xA0000017A02, 0xF00),
            (0xA00FF017624, 0x78E00FF),
        ):
            if getattr(params, "frame", 0):
                put(1, str(params.frame))
            continue
        if start_new_arm:
            partial, indexed = {}, {}
            start_new_arm = False
        if pc in converging:
            # The same low add is scheduled separately on both arms.
            # Copy the first arm's snapshots into the second arm's
            # virtual registers before the jump, creating an SSA join.
            jump, left, uniform_add = converging.pop(pc)
            current = indexed if uniform_add else partial
            require(
                not (
                    pending_increments
                    or uniform_pending
                    or uniform_dual
                    or moved_low
                    or two_offsets
                )
            )
            require(
                len(indexed) + len(partial) == 1 and current.keys() == left.keys(),
                "Mismatched SASS split address",
            )
            key = next(iter(left))
            x, y = left[key], current[key]
            if uniform_add:
                require(x[1:5] == y[1:5] and x[6] is y[6] is None)
                first, last = x[0], y[0]
                copy = [f"mov.u64 {y[5]}, {x[5]};"]
            else:
                require(
                    x[:2] == y[:2]
                    and x[4] not in ("pending", None)
                    and y[4] not in ("pending", None)
                )
                first, last = x[3], y[3]
                copy = [f"mov.u64 {y[4]}, {x[4]};", f"mov.u32 {y[2]}, {x[2]};"]
            require(
                first < jump < last < pc
                and words[first] == words[last]
                and last not in duplicate
            )
            duplicate[last] = (first, jump)
            joined[last] = jump
            copies[beginnings[jump]] = copy
            bridges[pc] = (partial.copy(), indexed.copy())
        if pc in alternatives_in:
            require(
                not (
                    partial
                    or indexed
                    or pending_increments
                    or uniform_pending
                    or uniform_dual
                    or moved_low
                    or two_offsets
                ),
                "Incomplete conditional address",
            )
            partial, indexed = alternatives_in.pop(pc)
            bridges[pc] = (partial.copy(), indexed.copy())
        bridge = bridges.pop(pc, None)
        if bridge is not None:
            require(
                bridge == (partial, indexed)
                and not (pending_increments or uniform_pending),
                "Conditional split address",
            )
        if uniform_dual:
            require(
                pc not in labels and pc not in returns and edges[pc] == (pc + 1,),
                "Split uniform address crosses a block",
            )
        if partial or pending_increments or uniform_pending or indexed:
            # A scheduled predicated instruction between halves must
            # reconverge before the carry is consumed. Reject other
            # incoming edges and any change to outstanding definitions.
            target = targets.get(pc, pc)
            across = (
                (partial or hopper and indexed)
                and not (pending_increments or uniform_pending)
                and (hopper or not indexed)
                and op == 0x7947
                and edges[pc] == (target, pc + 1)
                and pc + 1 < target <= pc + 32
                and all(
                    j not in labels and edges[j] == (j + 1,) and j not in returns
                    for j in range(pc + 1, target)
                )
                and list(targets.values()).count(target) == 1
            )
            # A diamond may finish the low half independently on each
            # arm. Save the incoming carries and require both arms to
            # consume them before the join, with no external entrants.
            fork = (
                blackwell
                and (partial or indexed)
                and not (
                    pending_increments or uniform_pending or moved_low or two_offsets
                )
                and op == 0x7947
                and edges[pc] == (target, pc + 1)
                and pc + 1 < target <= pc + 32
                and words[target - 1][0] & 65535 == 0x7947
                and len(edges[target - 1]) == 1
                and target < edges[target - 1][0] <= target + 32
                and all(
                    parents[j] == [(pc, True)]
                    if j == target
                    else len(parents[j]) == 1 and parents[j][0][0] == j - 1
                    for j in range(pc + 1, edges[target - 1][0])
                )
            )
            if (
                blackwell
                and len(indexed) + len(partial) == 1
                and not (
                    pending_increments
                    or uniform_pending
                    or uniform_dual
                    or moved_low
                    or two_offsets
                )
                and a & 65535 == 0x7947
                and pc + 1 < target <= pc + 48
                and len(parents[pc + 1]) == 1
                and parents[pc + 1][0][0] < pc
                and sorted(parents[target]) == [(pc, True), (target - 1, False)]
                and all(
                    edges[j] == (j + 1,) and (j == pc + 1 or j not in labels)
                    for j in range(pc + 1, target)
                )
            ):
                require(target not in converging)
                converging[target] = (pc, (indexed or partial).copy(), bool(indexed))
                start_new_arm = True
            if fork:
                alternatives_in[target] = (partial.copy(), indexed.copy())
            if across:
                bridges[target] = partial.copy(), indexed.copy()
            require(
                (pc not in labels or bridge is not None)
                and pc not in returns
                and (
                    start_new_arm
                    or fork
                    or across
                    or (edges[pc] == (pc + 1,) and op not in (0x7947, 0x794D))
                ),
                "Split SASS pointer crosses a block",
            )
        if (
            op == 0x720C
            and condition == 7
            and imm == 255
            and not dst
            and src in table_nulls
        ):
            prior = table_nulls[src]
            flag = mod >> 17 & 7
            direct_null = blackwell and mod & ~0xE0200 in (0x3F15070, 0x3F12070)
            split_null = (
                mod & ~0xE0000 == 0x3F05070
                and pc + 1 < len(words)
                and words[pc + 1]
                == ((src + 1) << 24 | 0xFF0000720C, 0x3F05300 | flag << 17 | flag << 4)
            )
            if (
                (direct_null or split_null)
                and flag < 7
                and pc - prior <= 8
                and all(
                    j + 1 not in labels
                    and edges[j] == (j + 1,)
                    and j not in returns
                    and (
                        j == prior
                        or (src not in writes[j] and src + 1 not in writes[j])
                    )
                    for j in range(prior, pc)
                )
            ):
                if split_null:
                    pair(pc + 1)
                cmp = "ne" if mod & 0x4000 else "eq"
                set_pred(flag, emit("p", (f"setp.{cmp}.u64", f"{ptr(src)}, 0")))
                continue
        if pc in returns:
            require(src + 1 < limit, "Invalid SASS return register pair")
            low = emit("p", ("setp.eq.u32", f"{get(src)}, {returns[pc]}"))
            high = emit("p", ("setp.eq.u32", f"{get(src + 1)}, 0"))
            ok = emit("p", ("and.pred", f"{low}, {high}"))
            lines.extend(
                (f"@{ok} bra resume{pc};", "trap;", "bra done;", f"resume{pc}:")
            )
            continue
        if is_trap(params, a, mod):
            lines.append("trap;")
            continue
        trap_width = 16 if hopper else 19
        if (
            getattr(params, "traps", None)
            and (op == 0x7802 or hopper and op == 0x7AB9)
            and tuple(words[pc : pc + trap_width]) in params.traps
        ):
            # No edge may bypass initialization and enter in the middle.
            pair(pc + trap_width - 1)
            lines.append("trap;")
            continue
        if (
            hopper
            and op == 0x72CA
            and hints.get(src) in ("descriptor", "descriptor-high")
        ):
            require(
                not imm
                and condition == 7
                and mod == 0xE0000
                and src < limit
                and dst < 62
                and dst % 2 == src % 2
            )
            need(src, hints[src])
            writes[pc][256 + dst] = hints[src]
            continue
        if (
            cuda128
            and op == 0x7882
            and not src
            and not mod
            and dst < 62
            and condition == 7
            and imm == (0x14F00000 if dst % 2 else 0)
        ):
            writes[pc][256 + dst] = "cache-high" if dst % 2 else "cache-low"
            continue
        if (op == 0x73C2 or hopper and op == 0x72CA) and helpers is not None:
            # R2UR broadcasts one active lane. For an uninterrupted
            # sequence of pure scalar operations on parameters and
            # uniform registers every lane computes the same word.
            require(not imm and condition == 7 and mod == 0xE0000 and src < limit)
            if cuda128 and dst < 62:
                # A cache hint consists of two exact constant words, sometimes
                # initialized under the same guard in disjoint basic blocks.
                # Track these only as policy tags, never as addresses.
                sites = set()
                bits = 0x14F00000 if dst % 2 else 0
                if (
                    guarded_word(words, parents, writes, pc, src, "word", sites)
                    and sites
                    and all(
                        words[j]
                        in (
                            (bits << 32 | src << 16 | 0x7802, 0xF00),
                            (bits << 32 | 0xFF000000 | src << 16 | 0x7424, 0x78E00FF),
                        )
                        for j in sites
                    )
                ):
                    writes[pc][256 + dst] = "cache-high" if dst % 2 else "cache-low"
                    continue
            pending = {src}
            skip_until = pc
            for j in range(pc - 1, max(-1, pc - 129), -1):
                if not pending:
                    break
                require(
                    (
                        j + 1 not in labels
                        and edges[j] == (j + 1,)
                        or blackwell
                        and j + 1 in edges[j]
                        and all(k <= j for k, _ in parents[j + 1])
                    )
                    and j not in returns,
                    "Conditional R2UR input",
                )
                if blackwell:
                    skip_until = min(skip_until, *(k for k, _ in parents[j + 1]))
                if pending.isdisjoint(writes[j]):
                    continue
                require(j <= skip_until, "Conditional R2UR definition")
                if (
                    blackwell
                    and words[j][0] & 65535 == 0x7B82
                    and words[j][0] >> 24 & 255 == 255
                    and words[j][1] in (0x800, 0xA00)
                    and all(kind == "word" for kind in writes[j].values())
                ):
                    pending.difference_update(writes[j])
                    continue
                if hopper and j in uniform_reads:
                    # Both halves are copies of a uniform address. Ask the
                    # PTX backend to additionally prove that the allocation
                    # is never written, including through a pointer alias.
                    k = uniform_reads[j]
                    lines[k] = lines[k].replace("ld.global.u64 ", "ld.global.nc.u64 ")
                    require("ld.global.nc.u64 " in lines[k])
                    pending.difference_update(writes[j])
                    continue
                require(
                    words[j][0] & 65535
                    in (
                        0x7A13,
                        0x7213,
                        0x7E24,
                        0x7D06,
                        0x7308,
                        0x7810,
                        0x7305,
                        0x7224,
                        0x7202,
                        0x7836,
                        0x7802,
                        0x7624,
                        0x7424,
                        0x7C10,
                        0x7423,
                        0x7C02,
                    ),
                    "Unproven R2UR source",
                )
                pending.difference_update(writes[j])
                for reg, kind in reads[j].items():
                    if kind == "word" and reg < 255:
                        pending.add(reg)
                    else:
                        require(kind == "uniform", "Divergent R2UR input")
            require(not pending, "Missing R2UR source")
            set_uniform(dst, get(src))
            continue
        if direct and a == 0x7918 and mod >> 42 == 1:
            reg, dead = butterflies[mod ^ (1 << 42)]
            addr = emit("d", ("mov.u64", "scratch"))
            emit("r", ("atom.shared.add.u32", f"[{addr}], {get(reg)}"))
            writes[pc].update(dict.fromkeys(dead, "consumed reduction"))
            continue
        if direct and a == 0x7918 and mod >> 41 == 1:
            for r in (mod & 511, mod >> 9 & 511, 512 + (mod >> 18 & 7)):
                writes[pc][r] = "retired"
            continue
        if direct and op == 0x7355:
            continue
        if op in (0x7941, 0x7942, 0x7945) or (a, mod) in (
            (0x7946, 0x3800000),
            (0x7918, 0),
        ):
            continue
        if op in (0x7947, 0x794D):
            target = f"block{targets[pc]}" if op == 0x7947 else "done"
            uniform_branch = op == 0x7947 and mod >> 43 == 1
            mod &= ~(1 << 43)
            gate = (
                ""
                if condition == 7
                else ("@!" if condition & 8 else "@")
                + pred((8 if uniform_branch else 0) + (condition & 7))
                + " "
            )
            if mod >> 23 != 7:

                def logic(selector):
                    value = pred(selector & 7)
                    return emit("p", ("not.pred", value)) if selector & 8 else value

                combined = logic(mod >> 23)
                if condition != 7:
                    combined = emit(
                        "p", ("and.pred", f"{combined}, {logic(condition)}")
                    )
                gate = f"@{combined} "
            lines.append(f"{gate}bra {target};")
            continue
        if helpers is not None:
            if op in (0x7983, 0x7387):
                require(
                    getattr(params, "frame", 0) and mod == 0x100800 and condition == 7
                )
                require(
                    (not imm & 255 if op == 0x7983 else not dst) and not imm & 0x300
                )
                offset = imm >> 8
                base = get(src)
                if offset:
                    offset = offset if offset < 1 << 23 else offset - (1 << 24)
                    base = emit("r", ("add.u32", f"{base}, {offset}"))
                frame = emit("d", ("mov.u64", "frame"))
                delta = emit("d", ("cvt.u64.u32", base))
                addr = emit("d", ("add.s64", f"{frame}, {delta}"))
                if op == 0x7983:
                    put(dst, emit("r", ("ld.local.u32", f"[{addr}]")))
                else:
                    lines.append(f"st.local.u32 [{addr}], {get(imm & 255)};")
                continue
            if (
                direct
                and op == 0x7624
                and src == 255
                and mod == 0x78E00FF
                and imm >> 22 == 4
            ):
                index = (imm & 0x3FFFFF) // 512
                require(
                    condition == 7
                    and not imm % 256
                    and index < len(params.globals)
                    and dst < limit
                    and 0 < len(params.globals[index]) <= 2048
                )
                root = 2048 + 2 * index
                roots.add(root)
                moves[pc] = (dst, root + (imm >> 8 & 1))
                if imm & 256:
                    writes[pc][dst] = "high"
                else:
                    writes[pc][dst] = "address"
                    lines.append(f"mov.u64 %d{dst}, data{index};")
                continue
            if op == 0x7AB9 and imm >> 22 == 4:
                index = (imm & 0x3FFFFF) // 512
                require(
                    condition == 7
                    and not src
                    and dst < 62
                    and not dst % 2
                    and mod == 0xA00
                    and not imm % 512
                    and index < len(params.globals),
                    "Invalid SASS constant object reference",
                )
                data = params.globals[index]
                require(
                    data and len(data) <= 2048 and len(data) % 4 == 0,
                    "Invalid SASS constant object",
                )
                key = 256 + dst
                lines.append(f"mov.u64 %d{key}, data{index};")
                writes[pc].update({key: "address", key + 1: "high"})
                continue
            if op == 0x738D or getattr(params, "arch", 89) >= 100 and op == 0x758D:
                # ATOMS.CAST.SPIN returns the success bit. Preserve the
                # caller's retry loop and compare the original word by bits.
                require(
                    getattr(params, "shared", None) is not None
                    and condition == 7
                    and mod >> 8 == 0x18000
                    and dst < limit,
                    "Unsupported SASS shared compare-and-swap",
                )
                from .sass_reduction import cas_read

                origin = cas_read(words, edges, labels, writes, pc)
                if origin in shared_loads:
                    # A compare-exchange loop reads an initial guess from
                    # the same cell. Make the read atomic too. Adding zero
                    # preserves every bit, including NaN and signed zero.
                    line, cell, value = shared_loads[origin]
                    lines[line] = f"atom.shared.add.u32 {value}, {cell}, 0;"
                addr = shared_address(get(src), imm >> 8)
                expected, desired = get(imm & 255), get(extra)
                old = emit(
                    "r", ("atom.shared.cas.b32", f"[{addr}], {expected}, {desired}")
                )
                ok = emit("p", ("setp.eq.u32", f"{old}, {expected}"))
                if op == 0x758D:
                    require(dst < 7)
                    set_pred(dst, ok)
                else:
                    put(dst, emit("r", ("selp.u32", f"1, 0, {ok}")))
                continue
            if (
                hopper
                and op in (0x7919, 0x79C3)
                and not src
                and not imm
                and mod == 0x8800
            ):
                # Single CTA per cluster, only. No cluster launches in this ABI.
                require(params.shared is not None and condition == 7)
                (put if op == 0x7919 else set_uniform)(dst, "0")
                continue
            if op in (0x7388, 0x7984, 0x7988):
                shared_access()
                continue
            if a & ~0xFF0000 == 0x7919 and not mod:
                from .sass_reduction import distribute

                end, dead, reg, raw, desc = distribute(
                    words, pc, targets, labels, limit, direct=direct, hopper=hopper
                )
                pair(end)
                value = get(reg) if reg is not None else "1"
                if raw is None:
                    require(getattr(params, "shared", None) is not None)
                    addr = emit("d", ("mov.u64", "scratch"))
                    location = "shared"
                else:
                    check_descriptor(desc)
                    addr = constant(raw, 8)
                    location = "global"
                    stores += 1
                emit("r", (f"atom.{location}.add.u32", f"[{addr}], {value}"))
                writes[pc].update(dict.fromkeys(dead, "consumed reduction"))
                continue
            if (
                (a, mod) == (0x7B1D, 0x10000)
                or hopper
                and (a, mod) == (0x7948, 0x3800000)
            ):
                lines.append("bar.sync 0;")
                continue
            if alternatives and condition == 7:
                if (
                    (
                        op == 0x7624
                        and src == 255
                        and mod == 0x78E00FF
                        or op == 0x7A02
                        and src == 0
                        and mod == 0xF00
                    )
                    and not imm % 256
                    and params.get((imm & ~511) >> 6, (0, 0))[1] == 8
                    and any(
                        w & 65535 == 0x7A07
                        and w >> 24 & 255 == dst
                        and (w >> 32) % 512 == imm % 512
                        and (w >> 32 & ~511) in alternatives
                        for w, _ in words[pc + 1 : pc + 12]
                    )
                ):
                    require(dst < limit)
                    writes[pc][dst] = ("param-half", imm)
                    continue
                origin = hints.get(src)
                if (
                    op == 0x7A07
                    and mod & ~0x7800000 == 0
                    and isinstance(origin, tuple)
                    and origin[0] == "param-half"
                ):
                    raw = origin[1]
                    require(
                        dst < limit and imm % 512 == raw % 512 and mod >> 23 & 7 < 7
                    )
                    need(src, origin)
                    pred(mod >> 23 & 7)
                    kind = "select-high" if raw % 512 else "select-low"
                    writes[pc][dst] = (kind, raw & ~511, imm & ~511, mod >> 23, pc)
                    continue
                if op == 0x7825 and mod >> 8 in (0x78E02, 0x78E00) and extra % 2 == 0:
                    options = choice(extra, extra + 1)
                    if options:
                        mul = "mul.wide.s32" if mod & 512 else "mul.wide.u32"
                        select_address(options, emit("d", (mul, f"{get(src)}, {imm}")))
                        continue
                if (
                    op == 0x7211
                    and mod & ~0xEF800 == 0x78000FF
                    and pc + 1 < len(words)
                    and isinstance(hints.get(imm), tuple)
                    and hints[imm][0] == "select-low"
                ):
                    high, ctrl = words[pc + 1]
                    shift = mod >> 11 & 31
                    carry = mod >> 17 & 7
                    require(
                        carry < 7
                        and high >> 32 < limit
                        and high & 0xFFFFFFFF == src << 24 | (dst + 1) << 16 | 0x7211
                        and ctrl & ~255 == 0xF0400 | shift << 11 | carry << 23
                        and dst not in (src, ctrl & 255, high >> 32),
                        "Nonadjacent selected address halves",
                    )
                    options = choice(imm, high >> 32)
                    require(options[2] & 7 != carry)
                    pair(pc + 1)
                    full = integer.join(get(src), get(ctrl & 255))
                    select_address(options, emit("d", ("shl.b64", f"{full}, {shift}")))
                    writes[pc][512 + carry] = "clobbered"
                    continue
                if (
                    op in (0x7981, 0x7986)
                    and isinstance(origin, tuple)
                    and origin[0] == "choice"
                ):
                    _, prior, flag, yes, no = origin
                    need(src, origin)
                    need(src + 1, ("choice-high", prior))
                    desc = imm & 255 if op == 0x7981 else extra
                    require(imm < 256)
                    check_descriptor(desc)
                    if op == 0x7981:
                        require(mod in (0xC1E1900, 0xC1E9900) and dst < limit)
                        writes[pc][dst] = "word"
                        template = f"ld.global.u32 %r{dst}, [{{}}];"
                    else:
                        require(not dst and mod >> 8 == 0xC1019)
                        template = f"st.global.u32 [{{}}], {get(imm)};"
                        stores += 1
                    lines.extend(
                        (
                            f"@!{flag} bra alternate{pc};",
                            template.format(yes),
                            f"bra selected{pc};",
                            f"alternate{pc}:",
                            template.format(no),
                            f"selected{pc}:",
                        )
                    )
                    continue
            if op == 0x7625 and imm >= 0x800000 and mod >> 8 in (0x78E00, 0x78E02):
                require(not dst % 2 and condition == 7)
                product = emit(
                    "d",
                    (
                        "mul.wide.s32" if mod & 512 else "mul.wide.u32",
                        f"{get(src)}, {get(extra)}",
                    ),
                )
                val = emit("d", ("add.u64", f"{product}, {wide_arg(imm)}"))
                lo, hi = integer.split(val)
                put(dst, lo)
                put(dst + 1, hi)
                continue
            if (
                hopper
                and op in (0x7B82, 0x7AB9)
                and src == (255 if op == 0x7B82 else 0)
                and mod == 0x800
            ):
                raw = imm & ~511
                if (
                    raw in pointer_bases
                    and imm - raw in (0, 256)
                    and params.get(raw >> 6, (None, 0))[1] == 8
                ):
                    is_uniform = op == 0x7AB9
                    require(dst < (63 if is_uniform else limit) and condition == 7)
                    reg = dst + 256 * is_uniform
                    root = 1024 + 2 * params[raw >> 6][0]
                    roots.add(root)
                    moves[pc] = (reg, root + int(raw != imm))
                    writes[pc][reg] = "high" if raw != imm else "address"
                    if imm == raw:
                        lines.append(f"add.s64 %d{reg}, {constant(raw, 8)}, 0;")
                    continue
            if (
                hopper
                and op == 0x7B82
                and src == 255
                and mod == 0x800
                and not imm % 512
                and params.get(imm >> 6, (None, 0))[1] == 8
                and not dst % 2
                and pc + 1 < len(words)
                and words[pc + 1] == (a + (256 << 32) + (1 << 16), mod)
                and hints.get(dst) == "address"
            ):
                pair(pc + 1)
                require(condition == 7 and dst + 1 < limit)
                lines.append(f"add.s64 %d{dst}, {constant(imm, 8)}, 0;")
                writes[pc].update({dst: "address", dst + 1: "high"})
                continue
            if getattr(params, "arch", 89) >= 100:
                # New single-instruction word-pair operations. Keep the
                # instruction PC and both register definitions together.
                family = op & 4095
                if family == 0xAB9 and mod == 0x400 and not src:
                    require(not imm % 256 and params.get(imm >> 6, (None, 0))[1] == 4)
                    set_uniform(dst, integer.ins("and.b32", constant(imm), 65535))
                    continue
                if family in (0x24A, 0x84A) and mod in (0xBFE0100, 0xFFE0100):
                    fn = "max.s32" if mod & 0x4000000 else "min.s32"
                    set_uniform(
                        dst,
                        integer.ins(
                            fn,
                            0 if src == 255 else uniform(src),
                            uniform(imm) if family == 0x24A else imm,
                        ),
                    )
                    continue
                if family in (0xC82, 0x897) and (
                    mod == 0x8010000 and not src
                    if family == 0xC82
                    else mod == 0xFFFE0FF
                ):
                    require(dst % 2 == 0 and dst < 62 and condition == 7)
                    value, addr = wide_source(imm if family == 0xC82 else src, True)
                    if family == 0x897:
                        value = (
                            integer.ins(
                                "add.u64", value, imm - (imm >> 31 << 32), kind="d"
                            )
                            if not addr
                            else emit(
                                "d", ("add.s64", f"{value}, {imm - (imm >> 31 << 32)}")
                            )
                        )
                    if addr:
                        reg = dst + 256
                        writes[pc].update({reg: "address", reg + 1: "high"})
                        lines.append(f"add.s64 %d{reg}, {value}, 0;")
                    else:
                        lo, hi = integer.split(value)
                        set_uniform(dst, lo)
                        set_uniform(dst + 1, hi)
                    continue
                if family in (
                    0x402,
                    0x482,
                    0x407,
                    0x607,
                    0xC87,
                    0x297,
                    0x25A,
                    0x85A,
                    0x25E,
                    0x454,
                    0x856,
                    0x256,
                    0xD08,
                    0xD07,
                    0x897,
                    0x217,
                    0x817,
                    0xC17,
                    0x455,
                    0x855,
                    0x255,
                    0x851,
                    0x253,
                ):
                    from .sass_blackwell import arithmetic

                    arithmetic(integer, family, dst, src, imm, mod)
                    continue
                # Combine adjacent low/high comparisons of a parameter
                # pointer with zero. The intermediate predicate is
                # consumed, never exposed as a test of the low bits.
                if (
                    a & 65535 == 0x720C
                    and not dst
                    and imm == 255
                    and hints.get(src) == "address"
                    and mod & ~0xE0000 in (0x3F02070, 0x3F05070)
                    and pc + 1 < len(words)
                    and words[pc + 1][0] == a + (1 << 24)
                ):
                    low_flag = mod >> 17 & 7
                    next_word, high = words[pc + 1]
                    require(
                        next_word == a + (1 << 24)
                        and low_flag < 7
                        and high & 0x1FF == 0x100 | (low_flag << 4)
                        and high & 0x7000 == mod & 0x7000
                        and high >> 23 & 7 != low_flag,
                        "Unpaired Blackwell pointer comparison",
                    )
                    pair(pc + 1)
                    mod = (high & ~0x1FF) | 0x10070
                    writes[pc][512 + low_flag] = "clobbered"
                if family in (0x20C, 0xC0C, 0x80C) and mod & 65536 and not dst:
                    combine = mod & 1024
                    require(
                        condition == 7
                        and (mod & ~0x78E7600)
                        == (0x8710070 if family == 0xC0C else 0x710070),
                        "Unsupported Blackwell wide predicate",
                    )
                    rel = mod >> 12 & 7
                    require(1 <= rel <= 6)
                    x, xptr = wide_source(src)
                    y, yptr = (
                        (str(imm - (1 << 32) if imm >> 31 else imm), False)
                        if family == 0x80C
                        else wide_source(imm, family == 0xC0C)
                    )
                    cmp = ("", "lt", "eq", "le", "gt", "ne", "ge")[rel]
                    if xptr or yptr:
                        require(
                            rel in (2, 5)
                            and ((xptr and y == "0") or (yptr and x == "0")),
                            "Only a direct pointer null check is supported",
                        )
                        key = src if xptr else imm + (256 if family == 0xC0C else 0)
                        root = parameter_root(
                            pc, key, parents, writes, parameter_offsets
                        )
                        require(root is not None, "Derived Blackwell null comparison")
                        argument = parameter_offsets[root][2]
                        raw = next(
                            k << 6 for k, (a, _) in params.items() if a == argument
                        )
                        x, y = constant(raw, 8), "0"
                    kind = "s64" if mod & 512 and not (xptr or yptr) else "u64"
                    test = integer.ins(f"setp.{cmp}.{kind}", x, y, kind="p")
                    gate = (mod >> 23) & 15
                    if gate != 7:
                        flag = pred(gate & 7)
                        if gate & 8:
                            flag = integer.ins("not.pred", flag, kind="p")
                        test = integer.ins(
                            "or.pred" if combine else "and.pred", test, flag, kind="p"
                        )
                    else:
                        require(not combine)
                    set_pred(mod >> 17 & 7, test)
                    continue
                if (family in (0x202, 0xC02) and mod & 0x10000) or family in (
                    0x235,
                    0x835,
                    0xC35,
                ):
                    move = family in (0x202, 0xC02)
                    uni = family in (0xC02, 0xC35)
                    if move:
                        require(
                            not src and mod == (0x8010F00 if uni else 0x10F00),
                            "Unsupported 64-bit move",
                        )
                        x, xptr = "0", False
                    else:
                        require(
                            mod & ~0x100 == (0xF8E0200 if uni else 0x78E0200),
                            "Invalid 64-bit addition",
                        )
                        x, xptr = wide_source(src)
                    neg = family != 0x835 and imm >> 31
                    y, yptr = (
                        (str(imm - (1 << 32) if imm >> 31 else imm), False)
                        if family == 0x835
                        else wide_source(imm & 0x7FFFFFFF, uni)
                    )
                    require(
                        not (xptr and yptr) and dst % 2 == 0 and dst + 1 < limit,
                        "Invalid 64-bit operands",
                    )
                    if neg:
                        require(not yptr)
                        y = integer.ins("sub.u64", 0, y, kind="d")
                    if mod & 0x100:
                        require(not xptr)
                        x = integer.ins("sub.u64", 0, x, kind="d")
                    if xptr or yptr:
                        require(condition == 7, "Predicated Blackwell pointer")
                        base, delta = (x, y) if xptr else (y, x)
                        lines.append(f"add.s64 {ptr(dst, True)}, {base}, {delta};")
                        source = src if xptr else imm + (256 if uni else 0)
                        if source < 255:
                            if hints.get(source + 1) == "offset-high":
                                delta = integer.ins(
                                    "add.u64",
                                    delta,
                                    integer.join(0, f"%r{source + 1}"),
                                    kind="d",
                                )
                            parameter_offsets[pc] = (dst, dst + 1, (source, pc), delta)
                    else:
                        lo, hi = integer.split(integer.ins("add.u64", x, y, kind="d"))
                        put(dst, lo)
                        put(dst + 1, hi)
                    continue
            # ptxas can overwrite one arm of a pointer choice with two
            # separate parameter loads. Keep the pair unusable until the
            # high half arrives from the same argument on the same path.
            if blackwell and a & 65535 == 0x7B82 and src == 255 and mod == 0x800:
                if pc in pending_halves:
                    prev, reg, raw = pending_halves.pop(pc)
                    require(
                        (dst, imm) == (reg + 1, raw + 256)
                        and all(
                            reg not in writes[k] and reg not in reads[k]
                            for k in range(prev + 1, pc)
                        )
                    )
                    load_address(reg, raw)
                    continue
                if (
                    not dst % 2
                    and dst + 1 < limit
                    and hints.get(dst) == "address"
                    and params.get(imm >> 6, (None, 0))[1] == 8
                    and not imm % 256
                ):
                    for k in range(pc + 1, min(pc + 16, len(words))):
                        if k in labels or edges[k - 1] != (k,):
                            break
                        if words[k] == (a + (256 << 32) + (1 << 16), mod):
                            require(k not in pending_halves)
                            pending_halves[k] = pc, dst, imm
                            writes[pc][dst] = "parameter-low"
                            break
                    if dst in writes[pc]:
                        continue
            if hopper and op == 0x7B82 and src == 255 and mod in (0x800, 0xA00):
                require(condition == 7, "Predicated SM90 parameter load")
                if mod == 0x800:
                    put(dst, constant(imm))
                else:
                    require(
                        not dst % 2 and dst + 1 < limit, "Invalid SM90 pointer register"
                    )
                    if imm == 0x8200:
                        writes[pc].update(
                            {dst: "descriptor", dst + 1: "descriptor-high"}
                        )
                        continue
                    if (
                        params.get(imm >> 6, (None, None))[1] != 8
                        or imm not in pointer_bases
                    ):
                        lo, hi = constant(imm), constant(imm + 256)
                        put(dst, lo)
                        put(dst + 1, hi)
                        continue
                    lines.append(f"add.s64 %d{dst}, {constant(imm, 8)}, 0;")
                    writes[pc][dst] = "address"
                    writes[pc][dst + 1] = "high"
                    parameter_offsets[pc] = (dst, dst + 1, params[imm >> 6][0], "0")
                continue
            if op == 0x7B82 and src == 255 and mod == 0:
                put(dst, constant(imm, 1))
                continue
            if op == 0x7B82 and src == 255 and mod == 0x200:
                x = emit("r", ("shl.b32", f"{constant(imm, 1)}, 24"))
                put(dst, emit("r", ("shr.s32", f"{x}, 24")))
                continue
            if (
                hopper
                and op in (0x7C0C, 0x728C)
                and not dst
                and condition == 7
                and (
                    (src == 255 and imm < 62)
                    or (op == 0x728C and imm == 63 and src < 62)
                )
            ):
                bank = 8 if op == 0x728C else 0
                if bank:
                    imm = src
                flag = mod >> 17 & 7
                rel = mod >> 12 & 7
                lo = 256 + (imm & ~1)
                if hints.get(lo) == "address" and flag < 7 and rel in (2, 5):
                    if not imm % 2 and mod & ~0xE7000 == 0xBF00070:
                        need(lo, "address")
                        root = parameter_root(
                            pc, lo, parents, writes, parameter_offsets
                        )
                        require(root is not None, "Missing SM90 null test source")
                        writes[pc][512 + bank + flag] = ("uniform-null", lo, rel, root)
                        continue
                    if imm % 2 and (
                        mod & ~0xE7070 == 0xBF00300 or mod & ~0x78E7070 == 0x8700700
                    ):
                        root = parameter_root(
                            pc, lo, parents, writes, parameter_offsets
                        )
                        require(root is not None, "Missing SM90 null test source")
                        need(
                            512 + bank + (mod >> 4 & 7), ("uniform-null", lo, rel, root)
                        )
                        need(lo, "address")
                        need(lo + 1, "high")
                        accesses.setdefault(pc, set()).add(lo)
                        cmp = "eq" if rel == 2 else "ne"
                        # Compare the original parameter so LLVM sees a
                        # direct nullable argument. Both tests must reach
                        # the same definition on every incoming path.
                        w, m = words[root[0] if isinstance(root, tuple) else root]
                        raw = w >> 32
                        if isinstance(root, tuple):
                            delta = lo - 256 - (w >> 16 & 255)
                            require(
                                m == 0xC00
                                and w & 0xFF00FFFF == 0x7AB9
                                and delta in (0, 2)
                            )
                            raw += delta * 256
                        else:
                            require(
                                w & 0xFFFFFFFF == ((lo - 256) << 16 | 0x7AB9)
                                and m == 0xA00,
                                "Derived SM90 null test",
                            )
                        value = emit("p", (f"setp.{cmp}.u64", f"{constant(raw, 8)}, 0"))
                        if mod & 0x400:
                            gate = pred(mod >> 23 & 7)
                            if mod & 0x4000000:
                                gate = emit("p", ("not.pred", gate))
                            value = emit("p", ("or.pred", f"{value}, {gate}"))
                        set_pred(bank + flag, value)
                        continue
                imm = a >> 32
            if op == 0x7A0C and not dst and src == 255:
                flag = mod >> 17 & 7
                key = 512 + flag
                if (
                    flag < 7
                    and imm in pointer_bases
                    and mod & ~0xE0000 in (0x3F05070, 0x3F02070)
                ):
                    # A null test of a pointer must consume both words.
                    # Mark the temporary flag unusable until its .EX.
                    writes[pc][key] = ("null-low", imm, mod >> 12 & 7)
                    continue
                if (
                    flag < 7
                    and imm - 256 in pointer_bases
                    and (
                        mod & ~0xE0270 in (0x3F05100, 0x3F02100)
                        or mod & ~0x78E0070 in (0x705700, 0x702700)
                    )
                ):
                    arg = imm - 256
                    need(512 + (mod >> 4 & 7), ("null-low", arg, mod >> 12 & 7))
                    cmp = "eq" if mod >> 12 & 7 == 2 else "ne"
                    value = emit("p", (f"setp.{cmp}.u64", f"{constant(arg, 8)}, 0"))
                    if mod & 0x400:
                        gate = pred(mod >> 23 & 7)
                        if mod & 0x4000000:
                            gate = emit("p", ("not.pred", gate))
                        value = emit("p", ("or.pred", f"{value}, {gate}"))
                    set_pred(flag, value)
                    continue
            if (
                op == 0x7625
                and mod >> 8 == 0x78E00
                and pc + 1 < len(words)
                and (
                    params.get(imm >> 6, (None,))[0] in addresses
                    or imm in pointer_bases
                    or (
                        params.get(imm >> 6, (None,))[0] not in scalar64
                        and any(
                            (w >> 24) & 255 == dst
                            and w & 65535 in (0x7981, 0x7986, 0x79A8)
                            for w, b in words[pc + 1 : pc + 13]
                        )
                    )
                )
            ):
                delta = emit("d", ("mul.wide.u32", f"{get(src)}, {get(extra)}"))
                lines.append(f"add.s64 {ptr(dst, True)}, {constant(imm, 8)}, {delta};")
                parameter_offsets[pc] = (dst, dst + 1, params[imm >> 6][0], delta)
                continue
            if infer and (
                (op == 0x7624 and src == 255 and mod == 0x78E00FF)
                or (op == 0x7A02 and src == 0 and mod == 0xF00)
            ):
                raw = imm if imm in pointer_bases else imm - 256
                if raw in pointer_bases and params.get(raw >> 6, (None, 0))[1] == 8:
                    # Use immutable virtual register pairs for the parameter
                    # bank. The CFG tracks aliases even when a high MOV
                    # occurs first or in a different basic block.
                    require(dst < limit)
                    root = 1024 + 2 * params[raw >> 6][0]
                    roots.add(root)
                    moves[pc] = (dst, root + int(raw != imm))
                    writes[pc][dst] = "high" if raw != imm else "address"
                    if imm == raw:
                        lines.append(f"add.s64 %d{dst}, {constant(raw, 8)}, 0;")
                    continue
            if (
                op == 0x7624
                and src == 255
                and mod == 0x78E00FF
                and dst % 2 == 0
                and pc + 2 < len(words)
            ):
                high = ((imm + 256) << 32 | (dst + 1) << 16 | 0x7A02, 0xF00)
                if (
                    words[pc + 1] == high
                    and words[pc + 2][0] & 0xFF00FFFF == 0x7AB9
                    and pc + 3 < len(words)
                    and words[pc + 3][0] & 0xFF00FFFF == dst << 24 | 0x7981
                ):
                    pair(pc + 1)
                    lines.append(f"add.s64 {ptr(dst, True)}, {constant(imm, 8)}, 0;")
                    continue
                if (
                    words[pc + 1] in (high, (a + (1 << 16) + (256 << 32), mod))
                    and (words[pc + 2][0] >> 24) & 255 == dst
                    and words[pc + 2][0] & 65535 in (0x7981, 0x7986, 0x79A8)
                ):
                    pair(pc + 1)
                    lines.append(f"add.s64 {ptr(dst, True)}, {constant(imm, 8)}, 0;")
                    continue
            if (
                op == 0x7890
                and (src == dst or hopper)
                and hints.get(256 + src) == "address"
                and imm < 1 << 31
                and mod & ~0xE0000 == 0xFF1E03F
            ):
                flag = 520 + (mod >> 17 & 7)
                require(flag < 527 and dst < 63)
                key = 256 + dst
                need(256 + src, "address")
                advances[pc] = (key, flag, 256 + src)
                writes[pc][key] = "address"
                writes[pc][flag] = "carry"
                lines.append(f"add.s64 %d{key}, %d{256 + src}, {imm};")
                continue
            if (
                op == 0x7290
                and src == 63
                and (imm == dst or direct or hopper)
                and (520 + (mod >> 23 & 7)) not in indexed
                and hints.get(256 + imm) == "high"
                and mod & ~0x3800000 == 0x87FE43F
            ):
                flag = 520 + (mod >> 23 & 7)
                key = 256 + dst
                need(flag, "carry")
                require(dst < 63 and imm < 63)
                need(256 + imm, "high")
                finishes[pc] = (key, flag, 256 + imm)
                writes[pc][key] = "high"
                continue
            if (
                op in (0x72A5, 0x78A5)
                and mod >> 8 in (0xF8E00, 0xF8E02)
                and hints.get(256 + extra) == "address"
            ):
                require(extra < 62 and not extra % 2 and dst < 62 and not dst % 2)
                base = 256 + extra
                need(base, "address")
                need(base + 1, "high")
                accesses.setdefault(pc, set()).add(base)
                data = emit(
                    "d",
                    (
                        "mul.wide.s32" if mod & 512 else "mul.wide.u32",
                        f"{uniform(src)}, {uniform(imm) if op == 0x72A5 else imm}",
                    ),
                )
                lines.append(f"add.s64 %d{256 + dst}, %d{base}, {data};")
                writes[pc].update({256 + dst: "address", 257 + dst: "high"})
                continue
            if (
                direct
                and op == 0x7C82
                and not src
                and mod == 0x8000000
                and hints.get(256 + imm) in ("address", "high")
            ):
                require(dst < 63 and imm < 63 and condition == 7)
                key = 256 + imm
                need(key, hints[key])
                moves[pc] = (256 + dst, key)
                writes[pc][256 + dst] = hints[key]
                if hints[key] == "address":
                    lines.append(f"add.s64 %d{256 + dst}, %d{key}, 0;")
                continue
            if (
                hopper
                and op == 0x7883
                and src == 63
                and mod == 0x8000000
                and 0 < imm < 128
            ):
                mask = "0"
                for i in range(7):
                    if imm & 1 << i:
                        bit = integer.ins("selp.u32", 1 << i, 0, pred(i + 8))
                        mask = integer.ins("or.b32", mask, bit)
                set_uniform(dst, mask)
                continue
            if op == 0x7803 and src == 255 and mod == 0 and 0 < imm < 128:
                mask = "0"
                for i in range(7):
                    if imm & (1 << i):
                        bit = emit("r", ("selp.u32", f"{1 << i}, 0, {pred(i)}"))
                        mask = integer.ins("or.b32", mask, bit)
                put(dst, mask)
                continue
            # A discarded low add may regenerate the exact low result with
            # VIADD while the carry remains live. Consume only adjacent,
            # identical operands with a single entry.
            if (
                hopper
                and op == 0x7C10
                and dst == 255
                and mod & ~0xE0000 == 0xFF1E0FF
                and hints.get(256 + imm) == "address"
                and pc + 1 < len(words)
            ):
                w, b = words[pc + 1]
                require(
                    (w & ~0xFF0000, b)
                    in (
                        (imm << 32 | src << 24 | 0x7C36, 0x8000000),
                        (imm << 32 | src << 24 | 0x7C10, 0xFFFE0FF),
                    ),
                    "Unproved SM90 carry regeneration",
                )
                pair(pc + 1)
                dst = w >> 16 & 255
                require(dst < limit)
            if (
                hopper
                and op == 0x7E25
                and mod >> 8 == 0xF8E00
                and hints.get(256 + imm) == "address"
            ):
                require(not dst % 2 and dst + 1 < limit and not imm % 2 and imm < 62)
                key = 256 + imm
                need(key, "address")
                need(key + 1, "high")
                accesses.setdefault(pc, set()).add(key)
                delta = emit("d", ("mul.wide.u32", f"{get(src)}, {get(extra)}"))
                lines.append(f"add.s64 {ptr(dst, True)}, %d{key}, {delta};")
                continue
            # A UIADD3 pair forms a uniform pointer from two unsigned
            # offsets and a 64-bit base. A low lane copy may be scheduled
            # early. Delay making that copy usable until the high add.
            if (
                hopper
                and op == 0x7290
                and mod & ~0x7E003F == 0xF81E000
                and hints.get(256 + imm) == "address"
                and extra < 63
            ):
                f, g = 520 + (mod >> 17 & 7), 520 + (mod >> 20 & 7)
                require(
                    f != g
                    and f < 527
                    and g < 527
                    and f not in uniform_dual
                    and dst < 63
                    and imm < 62
                    and not imm % 2
                )
                key = 256 + imm
                require(256 + dst != key + 1)
                need(key, "address")
                need(key + 1, "high")
                accesses.setdefault(pc, set()).add(key)
                origin = emit("d", ("add.s64", f"%d{key}, 0"))
                x = emit("r", ("mov.u32", uniform(src)))
                y = emit("r", ("mov.u32", uniform(extra)))
                uniform_dual[f] = (pc, g, 256 + dst, key, origin, x, y, [])
                writes[pc].update({f: "ucarry", g: "ucarry", 256 + dst: "ulow"})
                continue
            if hopper and op in (0x7E24, 0x7C02) and hints.get(256 + imm) == "ulow":
                require(
                    dst < limit
                    and (
                        op == 0x7E24
                        and src == 255
                        and mod == 0xF8E00FF
                        or op == 0x7C02
                        and not src
                        and mod == 0x8000F00
                    )
                )
                early = [
                    entry[-1]
                    for entry in uniform_dual.values()
                    if entry[2] == 256 + imm
                ]
                require(len(early) == 1 and not early[0])
                early[0].append((pc, dst))
                need(256 + imm, "ulow")
                writes[pc][dst] = "early"
                continue
            if (
                hopper
                and op == 0x7290
                and mod & ~0x380E000 == 0x87E043F
                and 520 + (mod >> 23 & 7) in uniform_dual
            ):
                f = 520 + (mod >> 23 & 7)
                prior, g, lo, key, origin, x, y, early = uniform_dual.pop(f)
                hi = 256 + dst
                require(
                    256 + imm == key + 1
                    and 520 + (mod >> 13 & 7) == g
                    and dst < 63
                    and hi != lo
                    and all(
                        {lo, key + 1, f, g}.isdisjoint(row)
                        for row in writes[prior + 1 : pc]
                    ),
                    "Invalid uniform carries",
                )
                need(f, "ucarry")
                need(g, "ucarry")
                need(lo, "ulow")
                need(key + 1, "high")
                left = integer.join(x, uniform(src))
                right = integer.join(y, "0")
                delta = emit("d", ("add.u64", f"{left}, {right}"))
                lines.append(f"add.s64 %d{lo}, {origin}, {delta};")
                writes[pc].update({lo: "address", hi: "high"})
                definitions[pc] = (lo, hi)
                if early:
                    sent, reg = early[0]
                    require(all(reg not in row for row in writes[sent + 1 : pc]))
                    need(reg, "early")
                    writes[pc][reg] = "address"
                    lines.append(f"mov.u64 %d{reg}, %d{lo};")
                    definitions[pc] = (reg, hi)
                    writes[pc][lo] = "retired"
                continue
            # LEA and ULEA can index a uniform base into a distinct pair.
            # Delay emission until the high instruction validates the shift,
            # carry and source. Forbid uses of the unfinished low half.
            signed_base = (
                (direct or hopper)
                and op == 0x7290
                and mod & ~0xE0000 == 0xFF1E03F
                and hints.get(256 + imm) == "address"
            )
            if (
                blackwell
                and op == 0x7E24
                and src == 255
                and mod & ~0x3800000 == 0x80E06FF
                and 512 + (mod >> 23 & 7) in indexed
            ):
                # IMAD.X RZ * RZ + URhi + carry.
                op = 0x7C10
                mod = 0x87FE4FF | (mod & 0x3800000)
            if (
                op in (0x7291, 0x7C11)
                or signed_base
                or hopper
                and op == 0x7C10
                and (
                    hints.get(256 + imm) == "address"
                    or 512 + (mod >> 23 & 7) in indexed
                )
                or (direct or hopper)
                and op == 0x7290
                and (520 + (mod >> 23 & 7)) in indexed
            ):
                uni = op in (0x7290, 0x7291)
                split = direct and uni or hopper
                word_add = (
                    hopper
                    and dst < limit
                    and op == 0x7C10
                    and mod & ~0xE0000 == 0xFF1E0FF
                )
                off = 256 if uni else 0
                bank = 520 if uni else 512
                bound = 63 if uni else limit
                shift = mod >> 11 & 31
                negate_index = (
                    blackwell and op == 0x7C11 and mod & ~0xEF800 == 0xF8001FF
                )
                if (
                    (
                        signed_base
                        or negate_index
                        or word_add
                        or mod & ~0xEF800 == (0xF80003F if uni else 0xF8000FF)
                    )
                    and (
                        not uni or imm != dst or split and (src % 2 == 1 or signed_base)
                    )
                    and hints.get(256 + imm) == "address"
                ):
                    key = 256 + imm
                    lo = off + dst
                    flag = bank + (mod >> 17 & 7)
                    require(
                        imm < (63 if blackwell else 62)
                        and (hopper or not imm % 2)
                        and (split and dst < bound or not dst % 2 and dst + 1 < bound)
                        and flag < bank + 7
                        and flag not in indexed
                        and (signed_base or word_add or lo != off + src)
                        and (split and lo == key or lo not in (key, key + 1))
                    )
                    need(key, "address")
                    origin = emit("d", ("add.s64", f"%d{key}, 0"))
                    saved = (
                        emit("r", ("mov.u32", uniform(src))) if signed_base else None
                    )
                    if negate_index:
                        saved = (integer.ins("shl.b32", get(src), shift),)
                    if word_add:
                        saved = (emit("r", ("mov.u32", get(src))),)
                    indexed[flag] = (pc, lo, key, src, shift, origin, saved)
                    writes[pc].update({lo: "index-low", flag: "index-carry"})
                    continue
                flag = bank + (mod >> 23 & 7)
                signed_hi = split and op == 0x7291 and mod & ~0x3800000 == 0x80F0E3F
                zero_hi = (
                    split
                    and op == 0x7290
                    and mod & ~0x3800000 == 0x87FE43F
                    and src == 63
                )
                shifted_hi = hopper and op == 0x7C11 and mod & ~0x380F800 == 0x80F06FF
                inverted_hi = (
                    blackwell and op == 0x7C10 and mod & ~0x3800000 == 0x87FE5FF
                )
                add_hi = (
                    inverted_hi
                    or shifted_hi
                    or hopper
                    and op == 0x7C10
                    and mod & ~0x38000FF == 0x87FE400
                )
                if (
                    signed_hi or zero_hi or add_hi or mod & ~0x380F8FF == 0x80F0400
                ) and flag in indexed:
                    prior, lo, key, base, bits, origin, saved = indexed.pop(flag)
                    require(
                        (
                            dst + off == lo + 1
                            or split
                            and dst < bound
                            and dst + off != lo
                        )
                        and (
                            hopper
                            and imm < (64 if blackwell else 63)
                            or imm + 255 == key
                        )
                        and (zero_hi or add_hi or src == base)
                        and (signed_hi or zero_hi or add_hi) == (saved is not None)
                        and add_hi == isinstance(saved, tuple)
                        and (saved is not None or (shift == bits and extra + off != lo))
                    )
                    high_key = 256 + imm
                    if prior in duplicate:
                        first, jump = duplicate.pop(prior)
                        require(
                            all(
                                {flag, high_key, lo, off + src}.isdisjoint(w)
                                for w in writes[first + 1 : jump]
                            )
                        )
                        require(reads[first].setdefault(high_key, "high") == "high")
                        accesses.setdefault(first, set()).add((key, high_key))
                    require(high_key != lo)
                    require(reads[prior].setdefault(high_key, "high") == "high")
                    accesses.setdefault(prior, set()).add((key, high_key))
                    stable = {flag, high_key, lo}
                    if not add_hi:
                        stable.add(off + src)
                    require(
                        all(stable.isdisjoint(writes[k]) for k in on_path(prior, pc)),
                        "Modified SASS indexed operand",
                    )
                    need(lo, "index-low")
                    need(flag, "index-carry")
                    read = uniform if uni else get
                    require(
                        bool(inverted_hi)
                        == (
                            words[prior][0] & 65535 == 0x7C11
                            and bool(words[prior][1] & 256)
                        )
                    )
                    if inverted_hi:
                        delta = integer.ins(
                            "sub.u64", 0, integer.join(saved[0], get(src)), kind="d"
                        )
                    elif shifted_hi:
                        high = emit("r", ("shr.s32", f"{get(src)}, {32 - shift}"))
                        delta = integer.join(saved[0], high)
                    elif add_hi:
                        high = get(src)
                        if extra != 255:
                            high = integer.ins("add.u32", high, get(extra))
                        delta = integer.join(saved[0], high)
                    elif saved is not None:
                        delta = emit(
                            "d", ("cvt.s64.s32" if signed_hi else "cvt.u64.u32", saved)
                        )
                    else:
                        delta = integer.join(read(src), read(extra))
                        delta = emit("d", ("shl.b64", f"{delta}, {shift}"))
                    lines.append(f"add.s64 %d{lo}, {origin}, {delta};")
                    writes[pc].update({lo: "address", off + dst: "high"})
                    definitions[pc] = (lo, off + dst)
                    if hopper and not uni:
                        root = parameter_root(
                            prior, key, parents, writes, parameter_offsets
                        )
                        if root is not None:
                            raw = next(
                                k << 6
                                for k, (j, _) in params.items()
                                if j == parameter_offsets[root][2]
                            )
                            parameter_offsets[pc] = (
                                lo,
                                dst,
                                parameter_offsets[root][2],
                                delta,
                            )
                            if saved is None and shift == 2:
                                exports[lo] = (pc, dst, raw, delta)
                    continue
            if (
                op == 0x7291
                and mod & ~0xEF800 == 0xF80003F
                and imm == dst
                and hints.get(256 + dst) == "address"
            ):
                flag = mod >> 17 & 7
                require(flag < 7 and dst < 62 and not dst % 2 and not src % 2)
                key = 256 + dst
                need(key, "address")
                need(key + 1, "high")
                accesses.setdefault(pc, set()).add(key)
                low = emit("r", ("mov.u32", uniform(src)))
                shift = mod >> 11 & 31
                require(520 + flag not in uniform_pending)
                uniform_pending[520 + flag] = (pc, low)
                advances[pc] = (key, 520 + flag)
                writes[pc].update(
                    {key: "address", 520 + flag: ("ulea", src, dst, shift)}
                )
                continue
            if op == 0x7291 and mod & ~0x380F83F == 0x80F0400 and imm == dst:
                require(dst < 63 and dst % 2 and (extra == src + 1 or hopper))
                flag = 520 + (mod >> 23 & 7)
                key = 256 + dst
                require(flag in uniform_pending)
                prior, low = uniform_pending.pop(flag)
                stable = {flag, key, key - 1, 256 + src}
                require(
                    all(stable.isdisjoint(writes[k]) for k in on_path(prior, pc)),
                    "Clobbered uniform address",
                )
                shift = mod >> 11 & 31
                need(flag, ("ulea", src, dst - 1, shift))
                delta = integer.join(low, uniform(extra))
                delta = emit("d", ("shl.b64", f"{delta}, {shift}"))
                lines.append(f"add.s64 %d{key - 1}, %d{key - 1}, {delta};")
                need(key, "high")
                finishes[pc] = (key, flag)
                writes[pc][key] = "high"
                continue
            if (
                op == 0x7AB9
                and mod == 0xA00
                and not src
                and (
                    imm in pointer_bases
                    or not hopper
                    and any(
                        w & 65535 == 0x7291
                        and w >> 32 == dst
                        and (w >> 16) & 255 == dst
                        and b & ~0xEF800 == 0xF80003F
                        for w, b in words[pc + 1 : pc + 5]
                    )
                )
            ):
                require(dst < (64 if blackwell else 62) and not dst % 2)
                key = 256 + dst
                if hopper:
                    argument = params[imm >> 6][0]
                    parameter_offsets[pc] = (key, key + 1, argument, "0")
                    root = 1024 + 2 * argument
                    roots.add(root)
                    moves[pc] = (key, key + 1, root)
                lines.append(f"add.s64 %d{key}, {constant(imm, 8)}, 0;")
                writes[pc][key] = "address"
                writes[pc][key + 1] = "high"
                continue
            if (
                (
                    (op == 0x7E24 and mod == 0xF8E00FF and src == 255)
                    or (op == 0x7C02 and mod == 0x8000F00 and not src)
                )
                and imm < 63
                and hints.get(256 + imm) in ("address", "high")
            ):
                require(dst < limit)
                key = 256 + imm
                need(key, hints[key])
                moves[pc] = (dst, key)
                writes[pc][dst] = hints[key]
                if hints[key] == "address":
                    lines.append(f"add.s64 %d{dst}, %d{key}, 0;")
                continue
            if (
                (
                    op in (0x7825, 0x7A25)
                    and mod >> 8 in (0x78E02, 0x78E00)
                    or op == 0x7C25
                    and mod >> 8 in (0xF8E02, 0xF8E00)
                )
                and (extra == 255 or hints.get(extra) == "word")
                and not (
                    hopper
                    and grouped
                    and extra != 255
                    and hints.get(extra) == "word"
                    and any(
                        row.get(extra) == "address"
                        for row in writes[max(pc - 64, 0) : pc]
                    )
                    and guarded_word(
                        words, predecessors(words, edges), writes, pc, extra, "pair"
                    )
                )
            ):
                require(dst % 2 == 0)
                product = emit(
                    "d",
                    (
                        "mul.wide.s32" if mod & 512 else "mul.wide.u32",
                        f"{get(src)}, {input_b()}",
                    ),
                )
                val = emit("d", ("add.u64", f"{product}, {integer.pair(extra)}"))
                lo, hi = integer.split(val)
                put(dst, lo)
                put(dst + 1, hi)
                continue
            # The pointer may be a lane operand instead of the uniform
            # operand. Keep both independent carries until the matching
            # high half. The original lane pair is checked at the low add.
            if (
                hopper
                and (op in (0x7210, 0x7C10) or blackwell and op == 0x7810)
                and mod & ~0x7E00FF == (0xF81E000 if op == 0x7C10 else 0x781E000)
                and (mod >> 17 & 7) < 7
                and (mod >> 20 & 7) < 7
                and (
                    address_hint(src)
                    or address_hint(extra)
                    or op == 0x7210
                    and address_hint(imm)
                )
            ):
                flag, other = mod >> 17 & 7, mod >> 20 & 7
                require(
                    flag != other
                    and dst < limit
                    and flag not in partial
                    and other not in partial
                )
                base = (
                    src if address_hint(src) else extra if address_hint(extra) else imm
                )
                need(base, "address")
                origin = emit("d", ("add.s64", f"%d{base}, 0"))
                x = emit(
                    "r",
                    (
                        "mov.u32",
                        input_b() if base == src or base == extra else get(src),
                    ),
                )
                y = emit("r", ("mov.u32", get(src if base == extra else extra)))
                partial[flag] = (dst, base, x, pc, origin)
                two_offsets[flag] = (other, y, "lane")
                writes[pc].update(
                    {dst: "partial", 512 + flag: "partial", 512 + other: "partial"}
                )
                continue
            # Three-input low and high adds can combine a base pointer
            # with two independent 64-bit offsets. Snapshot the low halves
            # before either register can be reused and consume both carries.
            if (
                (
                    op == 0x7A10
                    and mod & ~0x7E00FF == 0x781E000
                    or hopper
                    and op == 0x7C10
                    and mod & ~0x7E00FF == 0xF81E000
                    and hints.get(256 + imm) == "address"
                )
                and mod >> 17 & 7 < 7
                and extra != 255
                and (op == 0x7C10 or params.get(imm >> 6, (None,))[0] not in scalar64)
                and pc + 1 < len(words)
                and any(
                    w & 65535 == op
                    and w >> 32 == imm + (1 if op == 0x7C10 else 256)
                    and b & ~0x380E0FF == (0x87E0400 if op == 0x7C10 else 0x7E0400)
                    for w, b in words[pc + 1 : pc + 20]
                )
            ):
                flag, other = mod >> 17 & 7, mod >> 20 & 7
                require(
                    flag != other
                    and other < 7
                    and dst < limit
                    and flag not in partial
                    and other not in partial
                )
                x, y = (emit("r", ("mov.u32", get(j))) for j in (src, extra))
                origin = None
                if op == 0x7C10:
                    key = 256 + imm
                    require(imm < 62 and not imm % 2)
                    need(key, "address")
                    need(key + 1, "high")
                    accesses.setdefault(pc, set()).add(key)
                    origin = emit("d", ("add.s64", f"%d{key}, 0"))
                partial[flag] = (dst, imm, x, pc, origin)
                two_offsets[flag] = (other, y, "bank")
                writes[pc].update(
                    {dst: "partial", 512 + flag: "partial", 512 + other: "partial"}
                )
                continue
            if (
                op == 0x7A10
                and mod & ~0x380E0FF == 0x7E0400
                or hopper
                and op == 0x7C10
                and mod & ~0x380E0FF == 0x87E0400
                or hopper
                and op == 0x7210
                and mod & ~0x380E0FF == 0x7E0400
            ) and mod >> 23 & 7 in two_offsets:
                flag = mod >> 23 & 7
                require(flag in partial)
                other, y, mode = two_offsets.pop(flag)
                lo, base, x, prior, origin = partial.pop(flag)
                lane_uniform = mode == "lane" and op == 0x7C10 and blackwell
                if mode == "lane":
                    high = src if lane_uniform else imm
                    require(
                        (op == 0x7210 or lane_uniform)
                        and high < limit
                        and all(high not in row for row in writes[prior:pc])
                    )
                    need(high, "high")
                    if blackwell and high == base + 1:
                        require(reads[prior].setdefault(high, "high") == "high")
                        accesses.setdefault(prior, set()).add(base)
                        reads[pc].pop(high)
                    else:
                        accesses.setdefault(prior, set()).add((base, high))
                elif op == 0x7C10:
                    require(
                        origin is not None
                        and all(256 + imm not in row for row in writes[prior + 1 : pc])
                    )
                    need(256 + imm, "high")
                else:
                    require(origin is None and op == 0x7A10)
                require(
                    (mode == "lane" or imm == base + (1 if op == 0x7C10 else 256))
                    and other == mod >> 13 & 7
                    and dst < limit
                    and lo != dst
                    and all(
                        not {lo, 512 + flag, 512 + other}.intersection(row)
                        for row in writes[prior + 1 : pc]
                    ),
                    "Clobbered SASS paired carries",
                )
                need(lo, "partial")
                need(512 + flag, "partial")
                need(512 + other, "partial")
                left = integer.join(x, uniform(imm) if lane_uniform else get(src))
                right = integer.join(y, get(extra))
                delta = emit("d", ("add.u64", f"{left}, {right}"))
                lines.append(f"add.s64 %d{lo}, {origin or constant(base, 8)}, {delta};")
                writes[pc].update({lo: "address", dst: "high"})
                definitions[pc] = (lo, dst)
                continue
            if (
                (
                    op == 0x7C10
                    and mod == 0xFFFE0FF
                    or hopper
                    and op == 0x7C36
                    and mod == 0x8000000
                    and imm < 63
                )
                and condition == 7
                and hints.get(src) == "high"
            ):
                require(dst < limit)
                need(src, "high")
                index = uniform(imm)
                if promote:
                    lines.append(f"add.u32 %r{dst}, %r{src}, {index};")
                    displaced.add(pc)
                    writes[pc][dst] = "high"
                else:
                    lines.append(f"mov.u32 %r{dst}, {index};")
                    writes[pc][dst] = "offset-high"
                moves[pc] = (dst, src)
                continue
            # A full high word plus a scalar preserves the pointer's
            # identity, but changes the high displacement for the next add.
            if (
                op == 0x7824
                and imm == 1
                and mod >> 8 == 0x78E02
                or op == 0x7210
                and mod == 0x7FFE0FF
                and imm < 256
            ) and (
                hints.get(imm if op == 0x7210 else extra) == "high"
                or hints.get(src) == "high"
            ):
                require(dst < limit)
                if op == 0x7210:
                    extra = imm
                high, index = (
                    (extra, src) if hints.get(extra) == "high" else (src, extra)
                )
                need(high, "high")
                if promote:
                    lines.append(f"add.u32 %r{dst}, %r{high}, {get(index)};")
                    displaced.add(pc)
                    writes[pc][dst] = "high"
                else:
                    lines.append(f"mov.u32 %r{dst}, {get(index)};")
                    writes[pc][dst] = "offset-high"
                moves[pc] = (dst, high)
                continue
            # LEA may have independent instructions scheduled between
            # its low and high halves. Keep offsets separate from pointers.
            # Scheduled register-based pointer updates may use arbitrary
            # registers for the halves. Snapshot the low operands now and
            # prove the high half belongs to this base at the low read.
            lea = op == 0x7211 and mod & ~0xEF800 == 0x78000FF
            add = op == 0x7210 and mod & ~0xE0000 == 0x7F1E0FF
            add_arg = (
                op == 0x7810
                and mod & ~0xE0000 == 0x7F1E0FF
                or op == 0x7C10
                and mod & ~0xE0000 == 0xFF1E0FF
            ) and (
                hints.get(src) in ("address", "partial")
                or blackwell
                and op == 0x7810
                and src == dst
                and hints.get(src) == "index-low"
            )
            if (
                add_arg
                or (lea or add)
                and (
                    (hints.get(imm) == "partial" or address_hint(imm))
                    or add
                    and hints.get(src) in ("address", "partial")
                )
            ) and condition == 7:
                base, index = (
                    (imm, src)
                    if not add_arg
                    and (hints.get(imm) == "partial" or address_hint(imm))
                    else (src, imm)
                )
                flag = mod >> 17 & 7
                require(
                    flag < 7 and flag not in partial and dst < limit,
                    "Invalid SASS address carry",
                )
                if (
                    hints.get(base) in ("partial", "index-low")
                    and dst == base
                    and op == 0x7810
                ):
                    # A second constant increment can be scheduled before
                    # the first high half. Finish the first add, then apply
                    # the second at its high instruction. No intervening
                    # reader may observe the intermediate pointer.
                    require(
                        sum(x[0] == base for x in partial.values())
                        + sum(x[1] == base for x in indexed.values())
                        == 1
                    )
                    require(
                        flag not in pending_increments
                        and all(t[0] != base for t in pending_increments.values())
                    )
                    need(base, hints[base])
                    pending_increments[flag] = (base, imm, pc)
                    writes[pc][512 + flag] = "pending increment"
                    continue
                if hints.get(base) == "partial":
                    require(
                        dst != base and any(x[0] == base for x in partial.values()),
                        "Invalid chained SASS address",
                    )
                    need(base, "partial")
                    pointer = "pending"
                else:
                    need(base, "address")
                    pointer = emit("d", ("add.s64", f"%d{base}, 0"))
                negative = blackwell and add and index >> 31
                offset = (
                    input_b()
                    if add_arg
                    else get(index & 0x7FFFFFFF if negative else index)
                )
                low = emit(
                    "r", ("shl.b32", f"{offset}, {(mod >> 11 & 31) if lea else 0}")
                )
                partial[flag] = (dst, base, low, pc, pointer)
                writes[pc][dst] = "partial"
                writes[pc][512 + flag] = "partial"
                continue
            # Forward a low half moved between its add and carry.
            # Retire the old alias until the high half is proved.
            source_reg = (
                imm
                if op == 0x7202 and not src and mod == 0xF00
                else extra
                if op == 0x7224 and src == imm == 255 and mod >> 8 in (0x78E00, 0x78E02)
                else None
            )
            if hints.get(source_reg) == "partial":
                imm = source_reg
                require(
                    dst < limit
                    and dst != imm
                    and all(t[0] != imm for t in pending_increments.values())
                )
                matches = [k for k, v in partial.items() if v[0] == imm]
                require(len(matches) == 1, "Ambiguous partial pointer move")
                flag = matches[0]
                lo, base, low, prior, pointer = partial[flag]
                require(
                    flag not in moved_low
                    and pointer not in (None, "pending")
                    and all(
                        imm not in r and 512 + flag not in r
                        for r in writes[prior + 1 : pc]
                    )
                )
                need(imm, "partial")
                writes[pc][dst] = "partial"
                writes[pc][imm] = "retired"
                moved_low[flag] = pc
                partial[flag] = (dst, base, low, prior, pointer)
                continue
            xmad = (
                op == 0x7824 and imm == 1 or op == 0x7224 and src == imm == 255
            ) and mod & ~0x38000FF == 0xE0600
            complement = (
                blackwell and op == 0x7824 and imm == 1 and mod & ~0x38000FF == 0xE0E00
            )
            xmad = xmad or complement
            xadd = op in (0x7210, 0x7810) and mod & ~0x3800000 == 0x7FE4FF
            triple = (
                op == 0x7210
                and mod & ~0x38000FF == 0x7FE400
                and (
                    hints.get(src) in ("offset-high", "high")
                    or blackwell
                    and hints.get(imm) == "high"
                    or blackwell
                    and mod >> 23 & 7 in partial
                    and partial[mod >> 23 & 7][1] + 1 in (src, imm)
                )
            )
            flag = mod >> 23 & 7
            if flag in pending_increments and (xadd or xmad):
                lo, delta, prior = pending_increments.pop(flag)
                zero_add = blackwell and op == 0x7210 and src == 255
                hi = extra if xmad else imm if zero_add else src
                require((dst == hi or blackwell) and dst != lo and dst < limit)
                require(
                    (xmad and src == imm == 255)
                    or (op == 0x7810 and imm == 0xFFFFFFFF)
                    or zero_add
                )
                require(
                    sum(definitions.get(i) == (lo, hi) for i in range(prior + 1, pc))
                    == 1
                )
                for k in range(prior + 1, pc):
                    require(512 + flag not in writes[k])
                    require(lo not in reads[k] or definitions.get(k) == (lo, hi))
                    require(lo not in writes[k] or definitions.get(k) == (lo, hi))
                need(512 + flag, "pending increment")
                need(lo, "address")
                need(hi, "high")
                accesses.setdefault(pc, set()).add((lo, hi))
                if not (xmad or zero_add):
                    delta -= 1 << 32
                lines.append(f"add.s64 %d{lo}, %d{lo}, {delta};")
                writes[pc].update({lo: "address", dst: "high"})
                definitions[pc] = (lo, dst)
                continue
            flag = mod >> 23 & 7
            xuniform = op == 0x7C10 and mod & ~0x3800000 == 0x87FE4FF
            sign_extend = op == 0x7211 and mod & ~0x3800000 == 0xF0EFF
            xlea = op == 0x7211 and (mod & ~0x380F8FF == 0xF0400 or sign_extend)
            if (
                (xmad or xadd or xlea or xuniform or triple)
                and condition == 7
                and flag in partial
            ):
                lo, base, low, prior, pointer = partial.pop(flag)
                moved = moved_low.pop(flag, prior)
                other = extra if xmad else imm
                hi, index = (
                    (src, other)
                    if (
                        hints.get(src) in ("high", "offset-high")
                        or blackwell
                        and src == base + 1
                        and hints.get(src) is None
                    )
                    and not xlea
                    else (other, src)
                )
                require(
                    pointer is not None
                    and dst != lo
                    and dst < limit
                    and all(512 + flag not in writes[k] for k in on_path(prior, pc))
                    and all(lo not in writes[k] for k in on_path(moved, pc)),
                    "Clobbered SASS address carry",
                )
                need(lo, "partial")
                need(512 + flag, "partial")
                adjusted = hints.get(hi) == "offset-high"
                if prior in duplicate:
                    first, jump = duplicate.pop(prior)
                    require(not adjusted and pointer != "pending" and moved == prior)
                    require(
                        all(
                            {512 + flag, hi, lo}.isdisjoint(w)
                            for w in writes[first + 1 : jump]
                        )
                        and hi not in writes[first]
                    )
                    require(reads[first].setdefault(hi, "high") == "high")
                    accesses.setdefault(first, set()).add((base, hi))
                tag = "offset-high" if adjusted else "high"
                need(hi, tag)
                if adjusted and any(hi in row for row in writes[prior:pc]):
                    # A high displacement can be scheduled after the low
                    # add. Prove its ancestry against the original base.
                    require(
                        pointer != "pending"
                        and all(base not in row for row in writes[prior:pc])
                    )
                    need(base, "address")
                    accesses.setdefault(pc, set()).add((base, hi))
                elif pointer == "pending":
                    require(
                        all(
                            base not in writes[j] or definitions.get(j) == (base, hi)
                            for j in range(prior + 1, pc)
                        ),
                        "Reassigned SASS base",
                    )
                    need(base, "address")
                    accesses.setdefault(pc, set()).add((base, hi))
                    pointer = f"%d{base}"
                else:
                    require(
                        hi not in writes[prior]
                        and all(hi not in writes[k] for k in on_path(prior, pc)),
                        "Clobbered SASS high address",
                    )
                    require(reads[prior].setdefault(hi, tag) == tag)
                    accesses.setdefault(prior, set()).add(
                        base if blackwell and hi == base + 1 else (base, hi)
                    )
                    if blackwell and hi == base + 1 and not adjusted:
                        reads[pc].pop(hi)
                if sign_extend:
                    high = integer.ins("shr.s32", get(src), 31)
                elif xlea:
                    high = integer.upper(src, extra, mod >> 11 & 31)
                elif xuniform:
                    high = uniform(imm)
                elif op == 0x7810:
                    high = str(imm)
                else:
                    high = get(index)
                if triple:
                    high = integer.ins("add.u32", high, get(extra))
                if adjusted or promote:
                    high = integer.ins("add.u32", high, f"%r{hi}")
                delta = integer.join(low, high)
                subtract = words[prior][0] & 65535 == 0x7210 and words[prior][0] >> 63
                require(
                    bool(subtract) == bool(complement), "Unpaired SASS address negation"
                )
                if subtract:
                    require(index == extra and not adjusted and not promote)
                    delta = integer.ins("sub.u64", 0, delta, kind="d")
                if (direct or hopper) and pointer != f"%d{base}" and not promote:
                    root = (
                        parameter_root(prior, base, parents, writes, parameter_offsets)
                        if hopper and hi == base + 1
                        else None
                    )
                    source = (
                        parameter_offsets[root][2]
                        if root is not None
                        else (base, prior)
                    )
                    parameter_offsets[pc] = (lo, dst, source, delta)
                lines.append(f"add.s64 %d{lo}, {pointer}, {delta};")
                writes[pc][lo] = "address"
                writes[pc][dst] = "high"
                definitions[pc] = (lo, dst)
                continue
            # Some schedules keep the carry, discard the low result in
            # RZ, then rematerialize it elsewhere. Preserve the offset
            # rather than exposing pointer bits as integer registers.
            if (
                infer
                and op == 0x7A10
                and condition == 7
                and dst == 255
                and mod & ~0xE0000 == 0x7F1E0FF
                and params.get(imm >> 6, (None, 0))[1] == 8
                and not imm % 512
            ):
                flag = mod >> 17 & 7
                if flag < 7 and any(
                    w & 65535 == 0x7A10
                    and w >> 32 == imm + 256
                    and m == 0x7FE4FF | flag << 23
                    for w, m in words[pc + 1 : pc + 21]
                ):
                    require(flag not in partial)
                    low = emit("r", ("mov.u32", get(src)))
                    partial[flag] = (255, imm, low, pc, None)
                    writes[pc][512 + flag] = "partial"
                    continue
            if (
                infer
                and op == 0x7A10
                and condition == 7
                and mod == 0x7FFE0FF
                and dst + 1 in saved_high
                and saved_high[dst + 1][0] == imm
            ):
                base, low, delta, prior = saved_high[dst + 1]
                need(dst + 1, "high")
                need(1024 + dst + 1, ("saved high", prior))
                writes[pc][1024 + dst + 1] = ("saved high", prior)
                # Equality of the two offsets proves equality of the
                # carry for any address of the original allocation.
                test = emit("p", ("setp.eq.u32", f"{get(src)}, {low}"))
                lines.extend(
                    (f"@{test} bra matched{pc};", "trap;", "bra done;", f"matched{pc}:")
                )
                lines.append(f"add.s64 {ptr(dst, True)}, {constant(base, 8)}, {delta};")
                continue
            low_lea = (
                op == 0x7A11 and mod & ~0xEF800 == 0x78000FF and mod >> 17 & 7 != 7
            )
            if (
                op == 0x7A10
                and mod & ~0xE0000 == 0x7F1E0FF
                and imm % 512 == 0
                and dst < limit
                and params.get(imm >> 6, (None, None))[1] == 8
            ):
                # A scalar IADD3 instead uses the high half in IADD3.X.
                low_lea = any(
                    v >> 32 == imm + 256
                    and (
                        (
                            v & 65535 == 0x7A11
                            and m & 0x200
                            and (
                                not scalar_index
                                or any(
                                    z & 65535 in (0x7981, 0x7986)
                                    and z >> 24 & 255 == dst
                                    for z, _ in words[pc + 1 : pc + 12]
                                )
                            )
                        )
                        or (
                            (
                                v & 65535 == 0x7A10
                                and m & ~0x38000FF == 0x7FE400
                                or v & 0xFF00FFFF == 0xFF007624
                                and m & ~0x3800000 == 0xE06FF
                            )
                            and (
                                imm in pointer_bases
                                or params[imm >> 6][0] in addresses
                                or any(
                                    (
                                        z & 65535 in (0x7981, 0x7986)
                                        and z >> 24 & 255 == dst
                                    )
                                    or (
                                        z & 0xFF00FFFF == 0xFF007224
                                        and z >> 32 == 255
                                        and m2 == 0x78E0000 | dst
                                    )
                                    for z, m2 in words[pc + 1 : pc + 20]
                                )
                            )
                        )
                    )
                    for v, m in words[pc + 1 : pc + (128 if cuda128 else 20)]
                )
            if low_lea and condition == 7:
                flag = mod >> 17 & 7
                require(
                    flag < 7 and flag not in partial and dst < limit,
                    "Invalid SASS base carry",
                )
                shift = mod >> 11 & 31 if op == 0x7A11 else 0
                low = emit("r", ("shl.b32", f"{get(src)}, {shift}"))
                partial[flag] = (dst, imm, low, pc, None)
                writes[pc][dst] = "partial"
                writes[pc][512 + flag] = "partial"
                continue
            add_high = (
                op == 0x7A10
                and mod & ~0x38000FF == 0x7FE400
                or op == 0x7624
                and src == 255
                and mod & ~0x3800000 == 0xE06FF
            ) and mod >> 23 & 7 in partial
            if (
                infer
                and op == 0x7A11
                and mod & ~0x3800000 == 0xF0EFF
                and mod >> 23 & 7 not in partial
            ):
                require(imm >= 256 and params.get((imm - 256) >> 6, (None, 0))[1] == 8)
                hi = integer.ins("shr.s32", get(src), 31)
                high = integer.ins("add.u32", hi, constant(imm))
                put(dst, integer.ins("add.u32", high, integer.bit(mod >> 23 & 7)))
                continue
            if condition == 7 and (
                op == 0x7A11 and mod & ~0x380FAFF == 0xF0400 or add_high
            ):
                flag = mod >> 23 & 7
                require(flag in partial, "Missing SASS base carry")
                lo, raw_base, low, prior, register = partial.pop(flag)
                if direct and infer and op == 0x7624 and register is not None:
                    # Volta schedules a pointer low MOV before the IADD,
                    # then reads the high half directly from the bank.
                    # Require the MOV alias to still match this parameter
                    # at the low read, including every incoming edge.
                    require(
                        register != "pending" and imm >= 256 and not (imm - 256) % 512
                    )
                    param = params.get((imm - 256) >> 6)
                    require(param and param[1] == 8)
                    root = 1024 + 2 * param[0]
                    require(root in roots)
                    accesses.setdefault(prior, set()).add((raw_base, root + 1))
                    raw_base = imm - 256
                    register = None
                require(
                    register is None
                    and imm == raw_base + 256
                    and dst != lo
                    and dst < limit
                    and all(
                        lo not in row and 512 + flag not in row
                        for row in writes[prior + 1 : pc]
                    ),
                    "Clobbered SASS base carry",
                )
                if lo != 255:
                    need(lo, "partial")
                need(512 + flag, "partial")
                shift = mod >> 11 & 31
                if add_high:
                    high = get(src)
                    if extra != 255:
                        high = integer.ins("add.u32", high, get(extra))
                elif mod & 512:
                    require(extra == 255)
                    high = (
                        emit("r", ("shr.s32", f"{get(src)}, {32 - shift}"))
                        if shift
                        else emit("r", ("shr.s32", f"{get(src)}, 31"))
                    )
                else:
                    high = integer.upper(src, extra, shift)
                delta = integer.join(low, high)
                if lo == 255:
                    require(op == 0x7A10 and extra == 255 and dst % 2)
                    saved_high[dst] = (raw_base, low, delta, pc)
                    writes[pc][dst] = "high"
                    writes[pc][1024 + dst] = ("saved high", pc)
                    continue
                pointer = constant(raw_base, 8)
                parameter_offsets[pc] = (lo, dst, params[raw_base >> 6][0], delta)
                lines.append(f"add.s64 %d{lo}, {pointer}, {delta};")
                if words[prior][0] & 4095 == 0xA11 and words[prior][1] >> 11 & 31 == 2:
                    exports[lo] = (pc, dst, raw_base, delta)
                writes[pc][lo] = "address"
                writes[pc][dst] = "high"
                definitions[pc] = (lo, dst)
                continue
            if (
                op == 0x79C3
                and not src
                and not imm
                and mod in (0x2500, 0x2600, 0x2700)
                and condition == 7
            ):
                set_uniform(dst, _AXES[mod])
                continue
            if (wide := _wide_atomic(op, mod, direct, blackwell)) is not None:
                # Accept the verified zero-displacement encodings only.
                marker = 0x80000000 if blackwell and op == 0x79A8 else 0
                require(
                    condition == 7 and imm & ~255 == marker,
                    "Invalid wide atomic address",
                )
                if not direct:
                    check_descriptor(mod & 63)
                addr = ptr(src)
                value = integer.pair(imm & 255)
                if op == 0x798E:
                    require(dst == 0)
                    lines.append(f"red.global.{wide} [{addr}], {value};")
                else:
                    prior = emit("d", (f"atom.global.{wide}", f"[{addr}], {value}"))
                    if dst != 255:
                        require(
                            dst % 2 == 0 and dst + 1 < limit,
                            "Invalid atomic result pair",
                        )
                        lo, hi = integer.split(prior)
                        put(dst, lo)
                        put(dst + 1, hi)
                stores += 1
                continue
            if (
                direct
                and op in (0x798E, 0x73A8)
                and condition == 7
                and mod
                in ((0x114700, 0x114100) if op == 0x798E else (0x41F41FF, 0x1F41FF))
            ):
                require(imm < 1 << 31 and not imm & 0x300)
                disp = (imm - (1 << 32 if imm >> 31 else 0)) >> 8
                addr = ptr(src) + (f"{disp:+}" if disp else "")
                value = get(imm & 255)
                if op == 0x798E:
                    require(dst == 0)
                    if mod == 0x114700:
                        value = emit("f", ("mov.b32", value))
                        emit("f", ("atom.global.add.f32", f"[{addr}], {value}"))
                    else:
                        emit("r", ("atom.global.add.u32", f"[{addr}], {value}"))
                else:
                    method = "exch.b32" if mod == 0x41F41FF else "add.u32"
                    result = emit("r", (f"atom.global.{method}", f"[{addr}], {value}"))
                    if dst != 255:
                        put(dst, result)
                stores += 1
                continue
            if direct and op == 0x79A8 and mod & ~63 == 0xC1F4140:
                # Turing ATOMG.E.EXCH.STRONG.GPU with a uniform address.
                desc = mod & 63
                require(
                    src == dst == 255
                    and condition == 7
                    and imm < 256
                    and desc < 62
                    and not desc % 2
                )
                key = 256 + desc
                need(key, "address")
                need(key + 1, "high")
                accesses.setdefault(pc, set()).add(key)
                emit("r", ("atom.global.exch.b32", f"[%d{key}], {get(imm)}"))
                stores += 1
                continue
            if op == 0x79A8 and mod & ~63 in (0x81EE1C0, 0xC1EE1C0) and condition == 7:
                desc = mod & 63
                require(
                    desc % 2 == 0 and desc < 62 and imm < 1 << 31 and not imm & 0x300
                )
                need(256 + desc, "descriptor")
                need(257 + desc, "descriptor-high")
                disp = (imm - (1 << 32 if imm >> 31 else 0)) >> 8
                addr = ptr(src) + (f"{disp:+}" if disp else "")
                fn = "exch" if mod & 0x4000000 else "add"
                kind = "b32" if fn == "exch" else "u32"
                result = emit(
                    "r", (f"atom.global.{fn}.{kind}", f"[{addr}], {get(imm & 255)}")
                )
                if dst != 255:
                    put(dst, result)
                stores += 1
                continue
            if (
                (op == 0x798E or hopper and op == 0x79A6)
                and condition == 7
                and not dst
                and (op == 0x79A6 or imm < 1 << 31)
                and not imm & 0x300
                and mod & ~0x3F == (0xC10E780 if op == 0x798E else 0xC10F380)
            ):
                desc = mod & 63
                require(desc % 2 == 0 and desc < 62)
                need(256 + desc, "descriptor")
                need(257 + desc, "descriptor-high")
                value = emit("f", ("mov.b32", get(imm & 255)))
                disp = (imm - (1 << 32 if imm >> 31 else 0)) >> 8
                addr = ptr(src) + (f"{disp:+}" if disp else "")
                emit("f", ("atom.global.add.f32", f"[{addr}], {value}"))
                stores += 1
                continue
            if op == 0x7B12 and not src and mod == 0x301000 and condition == 7:
                f = emit("f", ("cvt.rn.f32.u64", wide_arg(imm)))
                put(dst, emit("r", ("mov.b32", f)))
                continue
            if (
                op == 0x720B
                and not dst
                and mod in (0x3F06000, 0x3F0E000)
                and condition == 7
            ):
                x, y = [emit("f", ("mov.b32", get(i))) for i in (src, imm)]
                cmp = "ge" if mod == 0x3F06000 else "geu"
                set_pred(0, emit("p", (f"setp.{cmp}.f32", f"{x}, {y}")))
                continue
        pointer_mad = (
            (
                op in (0x7825, 0x7A25)
                and mod >> 8 in (0x78E00, 0x78E02)
                or op == 0x7C25
                and mod >> 8 in (0xF8E02, 0xF8E00)
            )
            and (hints.get(extra) == "address" or hopper and grouped and extra != 255)
            and condition == 7
        )
        if (
            helpers is not None
            and not pointer_mad
            and integer.decode(op, dst, src, imm, mod, condition)
        ):
            continue
        if op == 0x7A11 and mod in (0x78010FF, 0x78410FF):
            # Matched LEA/LEA.HI.X. A predicated pair is allowed only
            # together with a consuming store under the same predicate.
            pair(pc + 1)
            high, flags = words[pc + 1]
            carry = (mod >> 17) & 7
            require(
                high == a + (1 << 16) + (256 << 32)
                and flags >> 8 == 0xF14 + (carry << 15)
                and src != dst
                and flags & 255 != dst,
                "Invalid SASS LEA pair",
            )
            lo = emit("d", ("cvt.u64.u32", get(src)))
            hi = emit("d", ("cvt.u64.u32", get(flags & 255)))
            upper = emit("d", ("shl.b64", f"{hi}, 32"))
            full = emit("d", ("or.b64", f"{lo}, {upper}"))
            delta = emit("d", ("shl.b64", f"{full}, 2"))
            address = emit("d", ("add.s64", f"{constant(imm, 8)}, {delta}"))
            writes[pc][512 + carry] = "clobbered"
            if condition == 7:
                lines.append(f"add.s64 {ptr(dst, True)}, {address}, 0;")
            else:
                pair(pc + 2)
                store, ctrl = words[pc + 2]
                require(
                    dst % 2 == 0
                    and dst + 1 < limit
                    and condition & 7 != carry
                    and store & 0xFFFFFFFF == dst << 24 | condition << 12 | 0x986
                    and ctrl >> 8 == 0xC1019
                    and store >> 32 not in (dst, dst + 1)
                )
                desc = ctrl & 255
                check_descriptor(desc)
                inverse = "@" if condition & 8 else "@!"
                lines.extend(
                    (
                        f"{inverse}{pred(condition & 7)} bra skip{pc};",
                        f"st.global.u32 [{address}], {get(store >> 32)};",
                        f"skip{pc}:",
                    )
                )
                writes[pc][dst] = writes[pc][dst + 1] = "clobbered"
                stores += 1
            continue
        if op == 0x7A10 and condition == 7 and mod == 0x7F1E0FF:
            # Signed input plus a 64-bit parameter with low-word carry.
            end = pc + 1
            while end < len(words) and (
                words[end][0] & 65535 == 0x7AB9
                or (
                    words[end][0] & 0xFFFFFFFFFF00FFFF == 0xFFFF007224
                    and words[end][1] == 0x78E00FF
                    and (words[end][0] >> 16) & 255 not in (src, dst, dst + 1)
                )
            ):
                end += 1
            require(
                end < len(words)
                and src != dst
                and end not in labels
                and all(i not in labels for i in range(pc + 1, end))
            )
            require(
                words[end] == (a + (1 << 16) + (256 << 32) + 1, 0xF0EFF),
                "Invalid SASS wide add",
            )
            consumed.add(end)
            writes[pc][512] = "clobbered"
            delta = emit("d", ("mul.wide.s32", f"{get(src)}, 1"))
            lines.append(f"add.s64 {ptr(dst, True)}, {constant(imm, 8)}, {delta};")
            continue
        copy = None
        if a & 65535 == 0x7202 and src == 0 and mod == 0xF00 and imm < 255:
            copy = imm
        if a & 65535 == 0x7224 and src == imm == 255 and mod >> 8 in (0x78E00, 0x78E02):
            copy = extra
        if copy is not None and hints.get(copy) in ("address", "high", "offset-high"):
            require(dst < limit)
            need(copy, hints[copy])
            moves[pc] = (dst, copy)
            writes[pc][dst] = hints[copy]
            if hints[copy] == "address":
                lines.append(
                    f"mov.u64 %d{dst}, %d{copy};"
                    if hopper
                    else f"add.s64 %d{dst}, %d{copy}, 0;"
                )
            elif hints[copy] == "offset-high" or promote:
                displaced.add(pc)
                lines.append(f"mov.u32 %r{dst}, %r{copy};")
            continue
        if (
            a & 65535 == 0x7810
            and (mod >> 17 & 7) != 7
            and mod & ~0xE0000 == 0x7F1E0FF
            and src == dst
            and imm < 1 << 31
        ):
            flag = 512 + (mod >> 17 & 7)
            require(flag < 519 and dst < limit)
            need(dst, "address")
            advances[pc] = (dst, flag)
            writes[pc][dst] = "address"
            writes[pc][flag] = "carry"
            lines.append(f"add.s64 %d{dst}, %d{dst}, {imm};")
            continue
        if (
            a & 65535 == 0x7210
            and src == 255
            and imm == dst
            and mod & ~0x3800000 == 0x7FE4FF
        ) or (
            a & 65535 == 0x7224
            and src == imm == 255
            and extra == dst
            and mod & ~0x3800000 == 0xE0600 | extra
        ):
            flag = 512 + (mod >> 23 & 7)
            need(flag, "carry")
            need(dst, "high")
            finishes[pc] = (dst, flag)
            writes[pc][dst] = "high"
            continue
        if op == 0x7A0C and mod == 0x706670 and not dst and condition == 7:
            ge = emit("p", ("setp.ge.s32", f"{get(src)}, {constant(imm)}"))
            lines.append(f"or.pred %p0, {pred(0)}, {ge};")
            continue
        if op == 0x720C and mod == 0x705670 and not dst and condition == 7:
            ne = emit("p", ("setp.ne.s32", f"{get(src)}, {get(imm)}"))
            lines.append(f"or.pred %p0, {pred(0)}, {ne};")
            continue
        if op in (0x7306, 0x7B06) and mod in (0x209000, 0x209400):
            # I2F.RP and the shared nearest conversion agree for exact
            # integers. Avoid silently rounding a large division input.
            require(condition == 7)
            x = get(imm) if op == 0x7306 else constant(imm)
            if mod == 0x209400:
                x = emit("r", ("abs.s32", x))
            lines.extend(
                (
                    f"setp.le.u32 %p7, {x}, 16777216;",
                    f"@%p7 bra exact{pc};",
                    "trap;",
                    "bra done;",
                    f"exact{pc}:",
                )
            )
        if op in (0x7207, 0x7807):
            pred(mod >> 23 & 7)
        if op in (0x7226, 0x7214) and getattr(params, "arch", 0) == 89:
            # Register-only IDP.2A, IDP.4A and VABSDIFF forms observed on SM89.
            # Reject other encodings, including lane and source modifiers.
            require(condition == 7 and imm < 256, "Invalid packed operands")
            if op == 0x7226:
                forms = {0: "dp4a", 0x1000: "dp2a.lo", 0x3000: "dp2a.hi"}
                mode = mod & ~0x6FF
                require(mode in forms, "Unknown IDP mode")
                left = "s32" if mod & 0x200 else "u32"
                right = "s32" if mod & 0x400 else "u32"
                ins = f"{forms[mode]}.{left}.{right}"
            else:
                require(mod & ~0x2FF == 0xE0000, "Unknown SAD mode")
                ins = "sad.s32" if mod & 0x200 else "sad.u32"
            args = [get(reg) for reg in (src, imm, mod & 255)]
            require(all(v.isdecimal() or v.startswith("%r") for v in args))
            put(dst, emit("r", (ins, ", ".join(args))))
            continue
        value = scalar(
            op, src, imm, mod, get, constant, emit, {i: f"%p{i}" for i in range(7)}
        )
        if value is not None:
            put(dst, value)
            continue
        require(condition == 7, "Unsupported predicated SASS operation")
        if op == 0x7919 and not imm and not src and mod in _AXES:
            put(dst, _AXES[mod])
        elif op in (0x7802, 0x7A02) and mod == 0xF00 and not src:
            put(dst, input_b())
        elif op in (0x7424, 0x7624) and mod == 0x78E00FF and src == 255:
            put(dst, constant(imm) if op == 0x7624 else str(imm))
        elif (
            op == 0x7AB9
            and not src
            and dst < 62
            and mod in (0, 0x200, 0x800, 0xA00, 0xC00)
        ):
            if mod == 0xA00 and imm == (
                0x8200 if getattr(params, "arch", 0) >= 90 else 0x4600
            ):
                require(dst % 2 == 0)
                writes[pc].update(
                    {256 + dst: "descriptor", 257 + dst: "descriptor-high"}
                )
            else:
                if mod == 0xC00:
                    require(
                        getattr(params, "arch", 89) >= 100
                        and dst % 4 == 0
                        and dst + 3 < 63
                    )
                for k in range(4 if mod == 0xC00 else 1 + (mod == 0xA00)):
                    if mod == 0xC00 and imm + 512 * (k // 2) in pointer_bases:
                        if k % 2 == 0:
                            load_address(256 + dst + k, imm + 256 * k)
                        continue
                    x = constant(imm + 256 * k, 1 if mod in (0, 0x200) else 4)
                    if mod == 0x200:
                        x = emit("r", ("shl.b32", f"{x}, 24"))
                        x = emit("r", ("shr.s32", f"{x}, 24"))
                    writes[pc][256 + dst + k] = "uniform"
                    lines.append(f"mov.u32 %r{256 + dst + k}, {x};")
        elif op in (0x7290, 0x7890) and mod == 0xFFFE03F and dst < 63:
            lhs = uniform(src)
            rhs = uniform(imm & 0x7FFFFFFF) if op == 0x7290 else str(imm)
            ins = "sub" if op == 0x7290 and imm >> 31 else "add"
            writes[pc][256 + dst] = "uniform"
            lines.append(f"{ins}.u32 %r{256 + dst}, {lhs}, {rhs};")
        elif op == 0x72A4 and mod == 0xF8E023F and dst < 63:
            writes[pc][256 + dst] = "uniform"
            lines.append(f"mul.lo.u32 %r{256 + dst}, {uniform(src)}, {uniform(imm)};")
        elif op == 0x7906 and not src and mod == 0x209000 and imm <= 1 << 24:
            val = emit("f", ("cvt.rn.f32.u32", str(imm)))
            put(dst, emit("r", ("mov.b32", val)))
        elif op == 0x7819 and imm == 31 and src == 255 and mod >> 8 == 0x114:
            put(dst, emit("r", ("shr.s32", f"{get(extra)}, 31")))
        elif op == 0x7211 and mod == 0x78E29FF and imm == 255:
            v = emit("r", ("shl.b32", f"{get(src)}, 5"))
            put(dst, emit("r", ("neg.s32", v)))
        elif op == 0x7A20 and mod == 0x400000:
            x, y = [emit("f", ("mov.b32", v)) for v in (get(src), constant(imm))]
            put(dst, emit("r", ("mov.b32", emit("f", ("mul.f32", f"{x}, {y}")))))
        elif op in (0x7A23, 0x7623) and mod == extra:
            x, y, z = (
                emit("f", ("mov.b32", v)) for v in (get(src), constant(imm), get(extra))
            )
            if op == 0x7623:
                y, z = z, y
            val = emit("f", ("fma.rn.f32", f"{x}, {y}, {z}"))
            put(dst, emit("r", ("mov.b32", val)))
        elif op == 0x7211 and mod == 0x78E08FF:
            v = emit("r", ("shl.b32", f"{get(src)}, 1"))
            put(dst, emit("r", ("add.u32", f"{v}, {get(imm)}")))
        elif op == 0x7210 and mod >> 8 == 0x7FFE0:
            v = emit("r", ("add.s32", f"{get(src)}, {get(imm)}"))
            put(dst, emit("r", ("add.s32", f"{v}, {get(extra)}")))
        elif op == 0x7210 and mod == 0x7F1E0FF:
            x = get(src)
            v = emit("r", ("add.u32", f"{x}, {get(imm)}"))
            lines.append(f"setp.lt.u32 %p0, {v}, {x};")
            writes[pc][512] = "predicate"
            put(dst, v)
        elif (op == 0x7211 and mod == 0xF0EFF) or (
            op == 0x7824 and mod >> 8 == 0xE06 and imm == 1
        ):
            hi = emit("r", ("shr.s32", f"{get(src)}, 31")) if op == 0x7211 else get(src)
            v = emit("r", ("add.u32", f"{hi}, {get(imm if op == 0x7211 else extra)}"))
            c = emit("r", ("selp.u32", f"1, 0, {pred(0)}"))
            put(dst, emit("r", ("add.u32", f"{v}, {c}")))
        elif op in (0x720C, 0x780C, 0x7A0C, 0x7C0C) and not dst:
            rel = mod >> 12 & 7
            out = mod >> 17 & 7
            require(
                1 <= rel <= 6
                and out < 7
                and mod & ~0xE7200 == (0xBF00070 if op == 0x7C0C else 0x3F00070),
                "Invalid SASS comparison",
            )
            cmp = ("", "lt", "eq", "le", "gt", "ne", "ge")[rel]
            kind = "s32" if mod & 512 else "u32"
            writes[pc][512 + out] = "predicate"
            lines.append(f"setp.{cmp}.{kind} %p{out}, {get(src)}, {input_b()};")
        elif op in (0x7217, 0x7817, 0x7A17, 0x7C17) and mod & ~512 in (
            (0xB800000, 0xF800000) if op == 0x7C17 else (0x3800000, 0x7800000)
        ):
            ins = "max" if mod & 0x4000000 else "min"
            put(
                dst,
                emit(
                    "r",
                    (
                        ins + (".s32" if mod & 512 else ".u32"),
                        f"{get(src)}, {input_b()}",
                    ),
                ),
            )
        elif op in (0x7224, 0x7824, 0x7A24, 0x7624) and mod >> 8 in (0x78E02, 0x78E00):
            b, c = (
                (get(extra), constant(imm)) if op == 0x7624 else (input_b(), get(extra))
            )
            put(dst, emit("r", ("mad.lo.s32", f"{get(src)}, {b}, {c}")))
        elif op == 0x7A10 and mod >> 8 == 0x7FFE0:
            v = emit("r", ("add.s32", f"{get(src)}, {constant(imm)}"))
            put(
                dst, v if extra == 255 else emit("r", ("add.s32", f"{v}, {get(extra)}"))
            )
        elif op == 0x7812 and mod & ~0xE0000 == 0x780C0FF and mod >> 17 & 7 < 7:
            out = mod >> 17 & 7
            put(dst, emit("r", ("and.b32", f"{get(src)}, {imm}")))
            writes[pc][512 + out] = "predicate"
            lines.append(f"setp.ne.u32 %p{out}, %r{dst}, 0;")
        elif (
            op in (0x7625, 0x7825, 0x7A25)
            and mod >> 8 in (0x78E00, 0x78E02)
            or op == 0x7C25
            and mod >> 8 in (0xF8E02, 0xF8E00)
        ):
            signed = bool(mod & 512)
            base, scale = (
                (constant(imm, 8), get(extra))
                if op == 0x7625
                else (ptr(extra), input_b())
            )
            delta = emit(
                "d",
                ("mul.wide.s32" if signed else "mul.wide.u32", f"{get(src)}, {scale}"),
            )
            lines.append(f"add.s64 {ptr(dst, True)}, {base}, {delta};")
            if op == 0x7625:
                parameter_offsets[pc] = (dst, dst + 1, params[imm >> 6][0], delta)
            elif hopper and extra != 255:
                origin = parameter_root(pc, extra, parents, writes, parameter_offsets)
                if origin is not None:
                    parameter_offsets[pc] = (
                        dst,
                        dst + 1,
                        parameter_offsets[origin][2],
                        delta,
                    )
                elif (
                    blackwell and hints.get(extra + 1) != "offset-high" and not promote
                ):
                    parameter_offsets[pc] = (dst, dst + 1, (extra, pc), delta)
            if op != 0x7625 and hints.get(extra + 1) == "offset-high":
                # Keep the same representation at loop backedges. The
                # pointer already includes the previous high displacement.
                writes[pc][dst + 1] = "offset-high"
                definitions[pc] = (dst, dst + 1)
                lines.append(f"mov.u32 %r{dst + 1}, 0;")
        elif op in (0x7981, 0x7986):
            desc = imm & 255 if op == 0x7981 else extra
            if direct and desc != 62:
                require(desc < 62 and not desc % 2 and helpers is not None)
                key = 256 + desc
                if hints.get(key) == "address":
                    need(key, "address")
                    need(key + 1, "high")
                    accesses.setdefault(pc, set()).add(key)
                    base = f"%d{key}"
                    if mod == 0x81E9900:
                        delta = emit("d", ("cvt.u64.u32", get(src)))
                    else:
                        require(mod & 0x4000000)
                        delta = integer.pair(src)
                else:
                    require(mod & 0x4000000)
                    base = ptr(src)
                    delta = integer.join(uniform(desc), uniform(desc + 1))
                address = emit("d", ("add.s64", f"{base}, {delta}"))
            else:
                if cuda128 and op == 0x7981 and mod == 0x200C2E1900:
                    require(desc < 62 and not desc % 2)
                    need(256 + desc, "cache-low")
                    need(257 + desc, "cache-high")
                    mod = 0xC1E1900
                else:
                    check_descriptor(desc)
                address = ptr(src)
            offset = imm >> 8
            byte = (
                op == 0x7981
                and mod in (0xC1E1100, 0xC1E9100, 0xC1E1300)
                or op == 0x7986
                and mod >> 8 == 0xC1011
            )
            require(byte or offset % 4 == 0)
            if offset >= 1 << 23:
                require(helpers is not None)
                offset -= 1 << 24
                addr = emit("d", ("add.s64", f"{address}, {offset}"))
            else:
                addr = address + (f"+{offset}" if offset else "")
            if (
                helpers is not None
                and op == 0x7981
                and mod in (0xC1E1D00, 0xC1E9D00, 0xC1EFD00)
            ):
                require(not dst % 4 and not offset % 16)
                base = emit("d", ("add.s64", f"{address}, {offset}"))
                for k in range(4):
                    # Only permit a strong read when the PTX provenance
                    # checker proves its entire argument is read-only.
                    load = "ld.global.nc.u32" if mod == 0xC1EFD00 else "ld.global.u32"
                    put(dst + k, emit("r", (load, f"[{base}+{4 * k}]")))
            elif (
                helpers is not None and op == 0x7986 and not dst and mod >> 8 == 0xC101D
            ):
                reg = imm & 255
                require(not reg % 4 and reg + 3 < limit and not offset % 16)
                base = emit("d", ("add.s64", f"{ptr(src)}, {offset}"))
                for k in range(4):
                    lines.append(f"st.global.u32 [{base}+{4 * k}], {get(reg + k)};")
                stores += 1
            elif helpers is not None and op == 0x7981 and mod in (0xC1E1B00, 0xC1E9B00):
                require(dst % 2 == 0 and not offset % 8)
                if (
                    hopper
                    and not (table_reads and pc in table_reads)
                    and mod == 0xC1E1B00
                    and src < limit
                    and not promote
                ):
                    from .sass_hopper import uniform_address

                    if uniform_address(
                        pc, src, words, edges, labels, returns, writes, moves
                    ):
                        uniform_reads[pc] = len(lines)
                value = emit("d", ("ld.global.u64", f"[{addr}]"))
                if table_reads and pc in table_reads:
                    base = ptr(dst, True)
                    lines.append(f"cvta.to.global.u64 {base}, {value};")
                    if hopper:
                        table_nulls[dst] = pc
                else:
                    lo, hi = integer.split(value)
                    put(dst, lo)
                    put(dst + 1, hi)
            elif (
                helpers is not None and op == 0x7986 and not dst and mod >> 8 == 0xC101B
            ):
                require(not offset % 8)
                reg = imm & 255
                if hints.get(reg) == "address":
                    require(reg in exports, "Unsupported SASS pointer export")
                    prior, hi, raw_base, delta = exports[reg]
                    require(
                        hi == reg + 1
                        and all(
                            j not in labels
                            and reg not in writes[j]
                            and hi not in writes[j]
                            for j in range(prior + 1, pc)
                        )
                        and pc not in labels,
                        "Reassigned SASS table entry",
                    )
                    ptr(reg)
                    # Preserve the checked OffsetTable ABI. Emit the
                    # element scale explicitly from the proven alignment.
                    index = emit("d", ("shr.u64", f"{delta}, 2"))
                    scaled = emit("d", ("shl.b64", f"{index}, 2"))
                    base = emit(
                        "d", ("ld.param.u64", f"[arg{params[raw_base >> 6][0]}]")
                    )
                    payload = emit("d", ("add.s64", f"{base}, {scaled}"))
                else:
                    payload = integer.pair(reg)
                lines.append(f"st.global.u64 [{addr}], {payload};")
                stores += 1
            elif direct and op == 0x7981 and mod == 0x81E9900:
                put(dst, emit("r", ("ld.global.nc.u32", f"[{addr}]")))
            elif op == 0x7981 and mod == 0xC1E1300:
                put(dst, emit("r", ("ld.global.s8", f"[{addr}]")))
            elif op == 0x7981 and mod in (0xC1E1100, 0xC1E9100):
                put(dst, emit("r", ("ld.global.u8", f"[{addr}]")))
            elif op == 0x7981 and mod in (0xC1E1900, 0xC1E9900):
                if table_reads and any(pc in users for users in table_reads.values()):
                    value = emit("f", ("ld.global.f32", f"[{addr}]"))
                    put(dst, emit("r", ("mov.b32", value)))
                else:
                    put(dst, emit("r", ("ld.global.u32", f"[{addr}]")))
            elif op == 0x7986 and not dst and mod >> 8 == 0xC1011:
                lines.append(f"st.global.u8 [{addr}], {get(imm & 255)};")
                stores += 1
            elif op == 0x7986 and not dst and mod >> 8 == 0xC1019:
                if table_reads and any(pc in users for users in table_reads.values()):
                    value = emit("f", ("mov.b32", get(imm & 255)))
                    lines.append(f"st.global.f32 [{addr}], {value};")
                else:
                    lines.append(f"st.global.u32 [{addr}], {get(imm & 255)};")
                stores += 1
            else:
                require(False, "Unsupported SASS access")
        elif (op, mod) in ((0x7220, 0x400000), (0x7221, 0)):
            x, y = (emit("f", ("mov.b32", get(i))) for i in (src, imm))
            f = emit("f", ("mul.f32" if op == 0x7220 else "add.f32", f"{x}, {y}"))
            put(dst, emit("r", ("mov.b32", f)))
        else:
            require(False, f"Unsupported SASS graph instruction 0x{a & 65535:04x}")
    require(
        all(key not in writes[i] for i, key in guards.items()),
        "SASS block modifies its own predicate",
    )
    require(
        stores and max(serial.values()) < (8192 if helpers or blackwell else 2048),
        "Invalid SASS graph size or stores",
    )
    require(
        not uniform_pending
        and not uniform_dual
        and not indexed
        and not partial
        and not pending_increments
        and not moved_low
        and not pending_halves
        and not two_offsets
        and not duplicate
        and not converging
        and not alternatives_in
        and not start_new_arm,
        "Dangling SASS pointer half",
    )
    barrier_checks = grouped and helpers is not None and (0x7B1D, 0x10000) in words
    dynamic = set() if barrier_checks or blackwell and scalar_index else None
    # A loop may reconstruct the same low word repeatedly. Kill the
    # proof token on every real assignment of the saved high register.
    for reg in saved_high:
        for row in writes:
            if reg in row:
                row.setdefault(1024 + reg, "clobbered")
    if scalar_index and table_reads is None:
        from .sass_tables import indirect_reads

        tables = indirect_reads(words, edges, labels, writes, split=blackwell)
        if tables:
            return lower(
                params,
                code,
                exits,
                limit,
                helpers,
                grouped=grouped,
                infer=infer,
                promote=promote,
                scalar_index=True,
                table_reads=tables,
            )
    if blackwell:
        from .sass_bits import unused_upper_half

        for j, (q, m) in enumerate(words):
            r = q >> 16 & 255
            if (
                q & 65535 == 0x7816
                and q >> 32 == 0x7610
                and m == r
                and q >> 24 & 255 != r
                and reads[j].get(r) == "word"
                and unused_upper_half(
                    j, r, edges, reads, writes, lines, beginnings, ends
                )
            ):
                idx = beginnings[j]
                before = lines[idx]
                if before.startswith("prmt.b32 ") and before.endswith(
                    f", %r{r}, 30224;"
                ):
                    lines[idx] = before.replace(f", %r{r}, 30224;", ", 0, 30224;")
                    del reads[j][r]
    recover = (
        {}
        if helpers is not None and grouped and (blackwell or not barrier_checks)
        else None
    )
    guarded = verify(
        edges,
        reads,
        writes,
        moves,
        advances,
        finishes,
        accesses,
        definitions,
        words if helpers is not None else None,
        roots,
        dynamic,
        recover,
    )
    insertions = {}
    if recover:
        # LLVM sees both edges of a conditional pointer definition. Carry
        # only an integer displacement through the join, and reconstruct
        # the pointer at the proven use from its unique parameter root.
        def conditional_base(origin, lo):
            # Accumulate displacements from immutable argument roots at the
            # definitions. Guarded branches can overwrite either physical
            # base before the final access, including in-place updates.
            row = parameter_offsets.get((origin, lo), parameter_offsets.get(origin))
            if row is None or row[:2] != (lo, lo + 1):
                return
            arg = row[2]
            if not isinstance(arg, tuple):
                return arg, row[3]
            reg, prior = arg
            if prior > origin or (reg, reg + 1) != tuple(
                sorted(i for i, k in reads[prior].items() if k in ("address", "high"))
            ):
                return
            sites = set()
            if (
                not guarded_word(words, parents, writes, prior, reg, "pair", sites)
                or len(sites) != 1
            ):
                return
            earlier = next(iter(sites))
            if earlier >= prior:
                return
            parent = parameter_offsets.get(
                (earlier, reg), parameter_offsets.get(earlier)
            )
            if parent is None or parent[:2] != (reg, reg + 1):
                return
            if parent[3] == "0":
                return parent[2], row[3]
            if earlier not in ends:
                return
            serial["d"] += 2
            carry = f"%d{serial['d'] - 1}"
            combined = f"%d{serial['d']}"
            insertions.setdefault(0, []).append(f"mov.u64 {carry}, 0;")
            insertions.setdefault(ends[earlier], []).append(
                f"mov.u64 {carry}, {parent[3]};"
            )
            insertions.setdefault(ends[origin], []).append(
                f"add.u64 {combined}, {carry}, {row[3]};"
            )
            return parent[2], combined

        for (use, lo), sites in sorted(recover.items()):
            require(len(sites) == 1, "Ambiguous conditional SASS pointer")
            origin = next(iter(sites))
            require(
                origin in parameter_offsets and origin < use and origin in ends,
                "Unproved conditional SASS pointer source",
            )
            low, high, arg, offset = parameter_offsets[origin]
            require((low, high) == (lo, lo + 1) and use in beginnings)
            if blackwell and isinstance(arg, tuple):
                merged = conditional_base(origin, lo)
                if merged is not None:
                    arg, offset = merged
            if isinstance(arg, tuple):
                # Register-based offsets may use a nonadjacent high word.
                # Reuse the previously proved low pointer only over a
                # forward region with no intervening reassignment.
                reg, prior = arg
                require(
                    reg != lo
                    and all(reg not in row for row in writes[prior:use])
                    and all(
                        j < target for j, target in targets.items() if prior <= j < use
                    )
                    and all(
                        j < target
                        for j, target in targets.items()
                        if prior < target <= use
                    ),
                    "Unstable conditional address base",
                )
            serial["d"] += 3
            serial["p"] += 1
            require(max(serial.values()) < (8192 if helpers or blackwell else 2048))
            number = serial["d"]
            base, ptr_value, saved = (f"%d{number - j}" for j in range(3))
            valid = f"%p{serial['p']}"
            label = f"address{use}_{lo}"
            insertions.setdefault(0, []).extend(
                (
                    f"mov.u64 {saved}, 0;",
                    f"setp.ne.u32 {valid}, 0, 0;",
                )
            )
            insertions.setdefault(ends[origin], []).extend(
                (
                    f"mov.u64 {saved}, {offset};",
                    f"setp.eq.u32 {valid}, 0, 0;",
                )
            )
            insertions.setdefault(beginnings[use], []).extend(
                (
                    f"@{valid} bra {label};",
                    "trap;",
                    "bra done;",
                    label + ":",
                    *(
                        [f"add.s64 {ptr_value}, %d{arg[0]}, 0;"]
                        if isinstance(arg, tuple)
                        else [
                            f"ld.param.u64 {base}, [arg{arg}];",
                            f"cvta.to.global.u64 {ptr_value}, {base};",
                        ]
                    ),
                    f"add.s64 %d{lo}, {ptr_value}, {saved};",
                )
            )
    if dynamic:
        # Record validity at physical writes. A read before a definition
        # aborts the transaction, including any stores preceding a barrier.
        for reg in sorted({reg for _, reg in dynamic}):
            serial["p"] += 1
            require(serial["p"] < 2048)
            flag = f"%p{serial['p']}"
            insertions.setdefault(0, []).append(f"setp.ne.u32 {flag}, 0, 0;")
            guarded.add(reg)
            for j, row in enumerate(writes):
                if reg in row:
                    require(j in ends and edges[j] == (j + 1,) and j not in consumed)
                    check = "eq" if row[reg] == "word" else "ne"
                    insertions.setdefault(ends[j], []).append(
                        f"setp.{check}.u32 {flag}, 0, 0;"
                    )
            for j, r in sorted(dynamic):
                if r == reg:
                    label = f"defined{j}_{r}"
                    insertions.setdefault(beginnings[j], []).extend(
                        (f"@{flag} bra {label};", "trap;", "bra done;", label + ":")
                    )
    for j, copy in copies.items():
        insertions.setdefault(j, []).extend(copy)
    for j in sorted(insertions, reverse=True):
        lines[j:j] = insertions[j]
    # LLVM SSA still requires an initial value on infeasible paths.
    # Only words proven above may receive one.
    return [
        f"mov.u32 %r{i}, 0;" if i < 255 else f"setp.ne.u32 %p{i - 512}, 0, 0;"
        for i in sorted(guarded)
        if i < 255 or i >= 512
    ] + lines
