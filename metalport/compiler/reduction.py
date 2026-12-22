"""Register and arithmetic primitives for Triton reduction schedules."""

import re

from .ir import _type, require


def nibble(gen, inst, args):
    """Restrict four-bit values to unsigned masks, not a new storage ABI."""
    kind = _type(inst)
    if inst.opcode == "call":
        require(
            len(args) == 2
            and args[-1].name == "llvm.bitreverse.i4"
            and kind == _type(args[0]) == "i4"
        )
        return f"(reverse_bits(uint({gen.value(args[0])}))>>28)"
    if inst.opcode == "trunc":
        require(kind == "i4" and _type(args[0]) == "i32")
        return f"({gen.value(args[0])}&15u)"
    if inst.opcode == "zext":
        require(kind == "i32" and _type(args[0]) == "i4")
        return gen.value(args[0])
    if inst.opcode in ("and", "or", "xor"):
        require(kind == "i4" and all(_type(a) == "i4" for a in args))
        symbol = {"and": "&", "or": "|", "xor": "^"}[inst.opcode]
        return f"({gen.value(args[0])}{symbol}{gen.value(args[1])})"
    require(False, "Unsupported four-bit operation")


def intrinsic(gen, fn, inst, args):
    kind = _type(inst)
    binary = re.fullmatch(r"llvm\.nvvm\.(add|mul|sub)\.rn(\.ftz)?\.f", fn)
    if binary:
        require(
            len(args) == 2
            and kind == "float"
            and all(_type(a) == "float" for a in args)
        )
        symbol = {"add": "+", "mul": "*", "sub": "-"}[binary[1]]

        def flush(v):
            return f"(abs({v})<FLT_MIN ? copysign(0.f,{v}) : {v})" if binary[2] else v

        a, b = map(gen.value, args)
        return flush(f"({flush(a)}{symbol}{flush(b)})")
    if fn in ("llvm.minnum.v2f32", "llvm.maxnum.v2f32"):
        require(
            len(args) == 2
            and kind == "<2 x float>"
            and all(_type(a) == kind for a in args)
        )
        return f"f{fn[5:8]}({gen.value(args[0])},{gen.value(args[1])})"
    vec = re.fullmatch(r"llvm\.fabs\.v(2|4|8|16)f32", fn)
    if vec:
        width = int(vec[1])
        require(len(args) == 1 and _type(args[0]) == kind == f"<{width} x float>")
        x = gen.value(args[0])
        if width == 2:
            return f"abs({x})"
        return (
            gen.types[kind]
            + "{"
            + ",".join(f"abs({x}[{i}])" for i in range(width))
            + "}"
        )
    reduction = re.fullmatch(
        r"llvm\.vector\.reduce\.(or|and|xor|add|mul)\.v(2|4|8|16)i32", fn
    )
    if reduction:
        width = int(reduction[2])
        require(
            len(args) == 1 and kind == "i32" and _type(args[0]) == f"<{width} x i32>"
        )
        x = gen.value(args[0])
        symbol = {"or": "|", "and": "&", "xor": "^", "add": "+", "mul": "*"}[
            reduction[1]
        ]
        return "(" + symbol.join(f"{x}[{i}]" for i in range(width)) + ")"
    if fn in ("llvm.nvvm.trunc.f", "llvm.nvvm.round.f"):
        require(len(args) == 1 and kind == _type(args[0]) == "float")
        # NVVM round.f lowers to cvt.rni.f32.f32 (nearest, ties to even).
        # LLVM round and C roundf instead send exact ties away from zero.
        method = "rint" if fn == "llvm.nvvm.round.f" else "trunc"
        return f"{method}({gen.value(args[0])})"
    if fn in ("llvm.nvvm.add.rz.ftz.f", "llvm.nvvm.add.rz.f"):
        require(
            len(args) == 2
            and kind == "float"
            and all(_type(a) == "float" for a in args)
        )
        # TwoSum recovers the residual. Move a single ULP toward zero
        # only if the nearest representable value overshot the exact sum.
        a, b = map(gen.value, args)
        key = gen.env[inst] + "_rz"
        flush = ".ftz." in fn

        def normal(v):
            return f"(abs({v})<FLT_MIN ? copysign(0.f,{v}) : {v})" if flush else v

        gen.code.extend(
            [
                f"float {key};" + "{",
                f"float left={normal(a)},right={normal(b)},s=left+right;",
                "float w=s-left,e=(left-(s-w))+(right-w);",
                "bool away=(s>0.f && e<0.f)||(s<0.f && e>0.f)||(isinf(s)&&isfinite(left)&&isfinite(right));",
                "float near=as_type<float>(as_type<uint>(s)-uint(away));",
                f"{key}={normal('near')};" + "}",
            ]
        )
        return key
    return None


def first_warp_only(gen):
    """Eliminate redundant warps in lane-zero Triton reductions.

    No scratch, barriers, atomics or other side effects are allowed.
    Every store must be predicated on the block's linear thread ID
    being zero. A lane ID alone is not sufficient.
    """
    if not gen.warps or gen.warps == 1 or gen.shared or len(gen.blocks) != 1:
        return False
    from .ir import (
        _HINT_ALL,
        _HINT_LD,
        _HINT_OTHER,
        _LD,
        _POLICY,
        _ST,
        _ZERO_LD,
        cache_asm,
    )

    zero = set()
    tid = set()
    writes = 0

    def const(v, n):
        return v.value_kind.name == "constant_int" and v.get_constant_value() == n

    for inst in gen.ops:
        args = list(inst.operands)
        if inst.opcode in ("load", "store", "atomicrmw", "cmpxchg", "fence"):
            return False
        if inst.opcode == "call":
            fn = args[-1]
            if fn.value_kind.name == "inline_asm":
                asm = cache_asm(fn)
                if asm == _ST:
                    if len(args) != 4 or args[2] not in zero:
                        return False
                    writes += 1
                elif asm not in (
                    _HINT_LD,
                    _HINT_OTHER,
                    _HINT_ALL,
                    _POLICY,
                    _LD,
                    _ZERO_LD,
                ):
                    return False
            elif fn.name == "llvm.nvvm.read.ptx.sreg.tid.x":
                tid.add(inst)
            elif not fn.name.startswith(
                (
                    "llvm.nvvm.read.ptx.sreg.ctaid.",
                    "llvm.nvvm.shfl.sync.",
                    "llvm.nvvm.ex2.approx.f",
                    "llvm.nvvm.div.full",
                    "llvm.fabs.",
                    "llvm.exp2.",
                    "llvm.maxnum.",
                    "llvm.minnum.",
                    "llvm.fma.",
                )
            ):
                return False
        elif inst.opcode == "and":
            if args[0] in tid and const(args[1], gen.warps * 32 - 1):
                tid.add(inst)
            if _type(inst) == "i1" and any(v in zero for v in args):
                zero.add(inst)
        elif (
            inst.opcode == "icmp"
            and "icmp eq " in str(inst)
            and args[0] in tid
            and const(args[1], 0)
        ):
            zero.add(inst)
    return writes > 0


def replica_limit(gen):
    """Find the live prefix in a replicated, lane-local Triton program.

    All data and addresses must depend only on the low bits of tid.x.
    High bits may only guard stores, and *every* store must require those
    bits to be zero. Thus the discarded lanes only repeat the same reads
    as their low-bit counterparts. Keep all ordinary ownership checks on
    the remaining lanes. Never apply this to reductions or shared state.
    """
    if not gen.warps or not gen.mixed or gen.shared or len(gen.blocks) != 1:
        return None
    from .ir import _LD, _ST, _ZERO_LD, cache_asm

    full = gen.warps * 32 - 1
    tids = set()
    masks = {}
    guards = {}
    used = 0
    required = full
    stores = 0
    for inst in gen.ops:
        args = list(inst.operands)
        op = inst.opcode
        if op in ("load", "store", "atomicrmw", "cmpxchg", "fence"):
            return None
        if op == "call":
            fn = args[-1]
            if fn.value_kind.name == "inline_asm":
                asm = cache_asm(fn)
                if asm == _ST and len(args) == 4:
                    # Only the predicate may depend on the replica ID.
                    required &= guards.get(args[2], 0)
                    stores += 1
                    args = args[:2]
                elif asm not in (_LD, _ZERO_LD):
                    return None
            elif fn.name == "llvm.nvvm.read.ptx.sreg.tid.x":
                tids.add(inst)
                continue
            elif not fn.name.startswith(
                (
                    "llvm.nvvm.read.ptx.sreg.ctaid.",
                    "llvm.nvvm.ex2.approx.f",
                    "llvm.nvvm.div.full",
                    "llvm.fma.",
                    "llvm.fabs.",
                    "llvm.exp2.",
                    "llvm.maxnum.",
                    "llvm.minnum.",
                )
            ):
                return None
        if (
            op == "and"
            and args[0] in tids
            and args[1].value_kind.name == "constant_int"
        ):
            masks[inst] = args[1].get_constant_value() & full
            continue
        if (
            op == "icmp"
            and "icmp eq " in str(inst)
            and args[0] in masks
            and args[1].value_kind.name == "constant_int"
            and args[1].get_constant_value() == 0
        ):
            guards[inst] = masks[args[0]]
            continue
        if op == "and" and _type(inst) == "i1" and any(a in guards for a in args):
            guards[inst] = guards.get(args[0], 0) | guards.get(args[1], 0)
            continue
        for arg in args:
            if arg in tids:
                return None
            used |= masks.get(arg, 0) | guards.get(arg, 0)
    width = (full ^ required) + 1
    if (
        stores
        and required
        and width > 1
        and not width & (width - 1)
        and not used & required
    ):
        return width
    return None


def snapshots(gen):
    """Prove a phase of broadcast reads followed by one reduced write.

    Prove that the only read is in the entry or the unique return
    block, with synchronization and one store in the latter. Neither
    block may repeat. Work in a loop between them must not access this
    buffer. Dynamic checks reject cross-block reuse and duplicate stores.
    """
    if not gen.warps or not gen.mixed:
        return set()
    entry, last = gen.blocks[0], gen.blocks[-1]
    if list(last.instructions)[-1].opcode != "ret":
        return set()
    if any(i.opcode == "ret" and i.block != last for i in gen.ops):
        return set()
    from .tile import _LOADS as plain

    if any(
        t == entry for inst in gen.ops if inst.opcode == "br" for t in inst.operands
    ):
        return set()
    from .ir import _HINT_LD, _HINT_OTHER, _LD, _ST, _ZERO_LD, cache_asm

    result = set()
    for slot in gen.mixed:
        accesses = []
        sync = False
        for inst in gen.ops:
            args = list(inst.operands)
            if inst.opcode == "call":
                if (
                    inst.block == last
                    and len(accesses) == 1
                    and (
                        args[-1].name
                        in (
                            "llvm.nvvm.barrier.cta.sync.aligned.all",
                            "llvm.nvvm.barrier0",
                        )
                        or (gen.warps == 1 or gen.first_warp)
                        and args[-1].name == "llvm.nvvm.shfl.sync.bfly.i32"
                    )
                ):
                    sync = True
            else:
                if inst.opcode in ("load", "store", "atomicrmw", "cmpxchg") and any(
                    gen.ptr.get(v) == slot for v in args
                ):
                    break
                continue
            pointers = [v for v in args if gen.ptr.get(v) == slot]
            if not pointers:
                continue
            if len(pointers) != 1 or args[-1].value_kind.name != "inline_asm":
                break
            asm = cache_asm(args[-1])
            if inst.block != last and (inst.block != entry or asm == _ST):
                break
            if (
                asm not in (_LD, _HINT_LD, _HINT_OTHER, _ZERO_LD, _ST)
                and plain.get(asm) != "i32"
            ):
                break
            accesses.append((asm == _ST, pointers[0]))
        else:
            if (
                sync
                and len(accesses) == 2
                and not accesses[0][0]
                and accesses[1] == (True, accesses[0][1])
            ):
                result.add(slot)
    return result
