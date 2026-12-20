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


def graph(words):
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
                and b == (0x383FFFF if delta < 0 else 0x3800000),
                "Invalid SASS direct branch",
            )
            targets[pc] = target
            edges[pc] = (target,) if pred == 7 else (target, pc + 1)
        elif op == 0x94D:
            require(a < 65536 and pred != 15 and b == 0x3800000, "Invalid SASS return")
            edges[pc] = () if pred == 7 else (pc + 1,)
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
    require(not active and not edges[len(words) - 1], "Missing SASS final exit")
    for pc, t in targets.items():
        require(regions[pc] == regions[t], "Branch crosses SASS join region")
    return edges, targets


def transfer(pairs, writes, move, advance, finish):
    # Facts (lo, hi, carry) relate physical register halves. A pending
    # carry invalidates the pair for memory use until its high add.
    keep = {
        (lo, hi, c)
        for lo, hi, c in pairs
        if lo not in writes and hi not in writes and c not in writes
    }
    if move:
        dst, src = move
        for lo, hi, c in pairs:
            if lo == src and hi != dst:
                keep.add((dst, hi, c))
            if hi == src and lo != dst:
                keep.add((lo, dst, c))
    elif advance:
        dst, flag = advance
        keep.update((lo, hi, flag) for lo, hi, c in pairs if lo == dst and c is None)
    elif finish:
        dst, flag = finish
        keep.update((lo, hi, None) for lo, hi, c in pairs if hi == dst and c == flag)
    else:
        keep.update(
            (i, i + 1, None)
            for i, k in writes.items()
            if k == "address" and writes.get(i + 1) == "high"
        )
    require(len(keep) <= 512, "Too many SASS address aliases")
    return keep


def verify(edges, reads, writes, moves, advances, finishes, accesses):
    """Meet incoming register types until stable, including loop-carried values."""
    incoming = {0: {}}
    pairs = {0: set()}
    pending = deque([0])
    while pending:
        pc = pending.popleft()
        state = incoming[pc]
        for reg, kind in reads[pc].items():
            require(
                state.get(reg) == kind, f"Undefined or inconsistent SASS {kind} at join"
            )
        for i in accesses.get(pc, ()):
            require((i, i + 1, None) in pairs[pc], "Mismatched SASS pointer halves")
        updated = transfer(
            pairs[pc], writes[pc], moves.get(pc), advances.get(pc), finishes.get(pc)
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


def lower(params, code, exits, limit):
    raw = list(struct.iter_unpack("<QQ", code))
    require(all(b >> 62 == 0 for a, b in raw), "Unknown SASS control flags")
    words = [(a, b & ((1 << 41) - 1)) for a, b in raw]
    stop = exits[-1] // 16 + 1
    require(
        stop < len(words)
        and words[stop] == _EPILOGUE
        and all(w == (0x7918, 0) for w in words[stop + 1 :]),
        "Unexpected SASS epilogue",
    )
    words = words[:stop]
    edges, targets = graph(words)
    labels = set(targets.values())
    heads = {t for pc, t in targets.items() if t < pc}
    require(heads and len(targets) <= 64, "Unsupported SASS loop graph")
    reads = [{} for _ in words]
    writes = [{} for _ in words]
    # A malformed increment must never make a lane spin forever. Count
    # all loop header visits together, even for data-dependent nested loops.
    # r0..254 are words, r256..318 uniform words, r320 is private.
    # Predicate facts use keys 512..518, p7 is private to the loop guard.
    lines = ["mov.u32 %r320, 65536;"]
    serial = 320
    stores = 0

    moves, advances, finishes, accesses = {}, {}, {}, {}
    # Use the linear pass only to propose the type of an untyped MOV.
    # The CFG verifier must independently prove it on every incoming edge.
    hints = {}

    def need(i, kind):
        require(reads[pc].setdefault(i, kind) == kind, "Conflicting SASS reads")

    def emit(kind, expr):
        nonlocal serial
        serial += 1
        out = f"%{kind}{serial}"
        lines.append(f"{expr[0]} {out}, {expr[1]};")
        return out

    def get(i):
        if i == 255:
            return "0"
        require(0 <= i < limit, "Invalid SASS register")
        need(i, "word")
        return f"%r{i}"

    def uniform(i):
        require(i < 63)
        need(i + 256, "uniform")
        return f"%r{i + 256}"

    def ptr(i, write=False):
        require(i % 2 == 0 and i + 1 < limit, "Invalid SASS address pair")
        for k, kind in enumerate(("address", "high")):
            if write:
                writes[pc][i + k] = kind
            else:
                need(i + k, kind)
        if not write:
            accesses.setdefault(pc, set()).add(i)
        return f"%d{i}"

    def pred(i):
        require(i < 7)
        need(i + 512, "predicate")
        return f"%p{i}"

    def constant(raw, width=4):
        require(not raw % 256, "Unaligned SASS constant")
        if raw // 256 < len(_GEOMETRY) and width == 4:
            return emit("r", ("mov.u32", _GEOMETRY[raw // 256]))
        offset = raw >> 6
        for base, (j, size) in params.items():
            if size == 12 and width == 4 and 0 <= offset - base < 12:
                return emit("r", ("ld.param.u32", f"[arg{j}+{offset - base}]"))
        require(
            offset in params and params[offset][1] == width,
            "Invalid SASS constant operand",
        )
        j = params[offset][0]
        if width == 8:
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

    consumed = set()

    def pair(end):
        require(
            end < len(words) and all(i not in labels for i in range(pc + 1, end + 1)),
            "Branch splits SASS pair",
        )
        consumed.update(range(pc + 1, end + 1))

    for pc, (a, mod) in enumerate(words):
        if pc:
            hints.update(writes[pc - 1])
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
        dst, src, imm, extra = (a >> 16) & 255, (a >> 24) & 255, a >> 32, mod & 255
        condition = a >> 12 & 15
        op = a & 4095 | 0x7000
        if pc == 0 and (a, mod) in ((0xA0000017A02, 0xF00), (0xA00FF017624, 0x78E00FF)):
            continue
        if op in (0x7941, 0x7945):
            continue
        if op in (0x7947, 0x794D):
            target = f"block{targets[pc]}" if op == 0x7947 else "done"
            gate = (
                ""
                if condition == 7
                else ("@!" if condition & 8 else "@") + pred(condition & 7) + " "
            )
            lines.append(f"{gate}bra {target};")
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
                need(256 + desc, "descriptor")
                need(257 + desc, "descriptor-high")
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
        if copy is not None and hints.get(copy) in ("address", "high"):
            require(dst < limit)
            need(copy, hints[copy])
            moves[pc] = (dst, copy)
            writes[pc][dst] = hints[copy]
            if hints[copy] == "address":
                lines.append(f"add.s64 %d{dst}, %d{copy}, 0;")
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
        elif op == 0x7AB9 and not src and dst < 62 and mod in (0x200, 0x800, 0xA00):
            if mod == 0xA00 and imm == 0x4600:
                require(dst % 2 == 0)
                writes[pc].update(
                    {256 + dst: "descriptor", 257 + dst: "descriptor-high"}
                )
            else:
                for k in range(1 + (mod == 0xA00)):
                    x = constant(imm + 256 * k, 1 if mod == 0x200 else 4)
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
        elif op == 0x7A23 and mod == extra:
            x, y, z = (
                emit("f", ("mov.b32", v)) for v in (get(src), constant(imm), get(extra))
            )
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
        elif op in (0x7217, 0x7A17, 0x7C17) and mod in (
            (0xB800200, 0xF800200) if op == 0x7C17 else (0x3800200, 0x7800200)
        ):
            ins = "max" if mod & 0x4000000 else "min"
            put(dst, emit("r", (ins + ".s32", f"{get(src)}, {input_b()}")))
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
        elif op in (0x7625, 0x7825, 0x7A25) and mod >> 8 == 0x78E02:
            base, scale = (
                (constant(imm, 8), get(extra))
                if op == 0x7625
                else (ptr(extra), input_b())
            )
            delta = emit("d", ("mul.wide.s32", f"{get(src)}, {scale}"))
            lines.append(f"add.s64 {ptr(dst, True)}, {base}, {delta};")
        elif op in (0x7981, 0x7986):
            desc = imm & 255 if op == 0x7981 else extra
            require(desc < 62 and desc % 2 == 0)
            need(256 + desc, "descriptor")
            need(257 + desc, "descriptor-high")
            offset = imm >> 8
            require(offset < 1 << 23 and offset % 4 == 0)
            addr = ptr(src) + (f"+{offset}" if offset else "")
            if op == 0x7981 and mod == 0xC1E1100:
                put(dst, emit("r", ("ld.global.u8", f"[{addr}]")))
            elif op == 0x7981 and mod in (0xC1E1900, 0xC1E9900):
                put(dst, emit("r", ("ld.global.u32", f"[{addr}]")))
            elif op == 0x7986 and not dst and mod >> 8 == 0xC1019:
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
    require(stores and serial < 2048, "Invalid SASS graph size or stores")
    verify(edges, reads, writes, moves, advances, finishes, accesses)
    return lines
