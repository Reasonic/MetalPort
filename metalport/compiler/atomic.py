"""Typed relaxed atomics shared by the source, PTX and Triton paths."""

import re


def _relaxed_atomics():
    # The inactive value, scope and memory ordering are part of the contract.
    result = {}
    for bits, reg in ((32, "r"), (64, "l")):
        for op in ("add", "and", "or", "xor"):
            suffix = ("u" if op == "add" else "b") + str(bits)
            asm = (
                rf'ptr asm sideeffect "mov.u{bits} $0, 0x0;\0A\09@$3 '
                rf'atom.global.gpu.relaxed.{op}.{suffix} $0, [ $1 + 0 ], $2;", "={reg},l,{reg},b"'
            )
            result[asm] = (op, "i" + str(bits))
            if op == "add" and bits == 32:
                for word, method in (
                    ("add.f32", "fadd"),
                    ("min.s32", "min"),
                    ("max.s32", "max"),
                    ("exch.b32", "xchg"),
                ):
                    kind = "float" if method == "fadd" else "i32"
                    result[asm.replace("add.u32", word)] = (method, kind)
    return result


TRITON = _relaxed_atomics()
_LLVM = re.compile(r"atomicrmw (add|fadd|max|min|umax|umin|xchg|and|or|xor) ptr ")


def method(inst, inline):
    if inst in inline:
        return inline[inst]
    match = _LLVM.search(str(inst))
    return match[1] if match else None


def ordered_slots(gen):
    """An observed 64-bit result must come from a single consistent word.

    Keep the parallel fast path for unobserved reductions and unit tickets.
    A ticket already has a checked fast path that rejects low-word overflow.
    """
    result = set()
    for inst in gen.ops:
        if inst.opcode != "atomicrmw" and inst not in gen.triton_atomics:
            continue
        if str(inst.type) != "i64":
            continue
        ptr, value, *_ = inst.operands
        slot = gen.ptr.get(ptr)
        if slot not in range(len(gen.args)):
            continue
        op = method(inst, gen.triton_atomics)
        if op == "add" and value.is_constant and value.get_constant_value() == 1:
            continue
        if op in ("add", "and", "or", "xor", "umax", "umin", "xchg") and (
            op == "xchg" or any(inst in use.operands for use in gen.ops)
        ):
            result.add(slot)
    return result


def independent_lanes(gen, memory):
    """Admit only straight-line Triton with scalar transfers and lane IDs."""
    if len(gen.blocks) != 1 or gen.mixed_atomics or gen.double_add:
        return False
    for inst in gen.ops:
        if inst.opcode != "call" or inst in gen.triton_atomics:
            continue
        fn = list(inst.operands)[-1]
        if fn.value_kind.name == "inline_asm":
            if str(fn) not in memory:
                return False
        elif not re.fullmatch(
            r"llvm\.nvvm\.read\.ptx\.sreg\.(?:tid|ctaid|ntid|nctaid)\.[xyz]", fn.name
        ):
            return False
    return True


def read_word(address):
    """Read a writable atomic word without changing its bits.

    The M2 Metal compiler can fail or stall on adjacent 32-bit atomic
    loads used to reconstruct a 64-bit value. OR with zero returns the
    same word. Only use this on the staged, writable atomic buffers.
    """
    return f"atomic_fetch_or_explicit({address},0u,memory_order_relaxed)"


def ordered_update(slot, offset, value, prior, op):
    """Only the ordered grid's single physical lane accesses either half."""
    expression = {
        "add": "old + operand",
        "xor": "old ^ operand",
        "and": "old & operand",
        "or": "old | operand",
        "umin": "old < operand ? old : operand",
        "umax": "old > operand ? old : operand",
        "xchg": "operand",
    }[op]
    return [
        "{",
        f"ulong pos=ulong({offset})/8ul;",
        f"if(ulong({offset})%8ul || pos>=ulong(n{slot}))" + "{fail(1u);return;}",
        f"device atomic_uint* words=b{slot}+2ul*pos;",
        f"ulong old=ulong({read_word('words')}) | "
        f"(ulong({read_word('words+1')})<<32);",
        f"ulong operand={value}, updated={expression};",
        f"{prior}=old;",
        "atomic_store_explicit(words,uint(updated),memory_order_relaxed);",
        "atomic_store_explicit(words+1,uint(updated>>32),memory_order_relaxed);",
        "}",
    ]
