"""SM89 scalar integer and conversion instructions shared by index calculations."""

from .ir import require


def scalar(op, src, imm, mod, get, param, emit, predicates):
    """Return an SSA word for a supported register operation, else None."""

    def word(r):
        v = "0" if r == 255 else get(r)
        require(v.isdecimal() or v.startswith("%r"), "Expected SASS scalar source")
        return v

    def binary(ins, a, b):
        return emit("r", (ins, f"{a}, {b}"))

    if op == 0x7202 and src == 0 and mod == 0xF00:
        return word(imm)
    if op == 0x7224 and src == imm == 255 and mod >> 8 in (0x78E00, 0x78E02):
        return word(mod & 255)
    if op == 0x7224 and src == imm == 255 and mod >> 8 == 0x78E0A:
        return binary("sub.s32", "0", word(mod & 255))
    if op == 0x7824 and imm == 1 and mod >> 8 == 0x78E0A:
        return binary("sub.s32", word(src), word(mod & 255))
    if op in (0x7213, 0x7A13) and not mod and not src:
        return emit("r", ("abs.s32", word(imm) if op == 0x7213 else param(imm)))
    if op == 0x7210 and mod in (0x7FFE0FF, 0x7FFE1FF):
        a, b = word(src), word(imm & 0x7FFFFFFF)
        if mod == 0x7FFE1FF:
            require(imm < 256)
            return binary("sub.s32", b, a)
        return binary("sub.s32" if imm >> 31 else "add.s32", a, b)
    if op == 0x7810 and mod in (0x7FFE0FF, 0x7FFE1FF):
        return (
            binary("add.s32", word(src), str(imm))
            if mod == 0x7FFE0FF
            else binary("sub.s32", str(imm), word(src))
        )
    if op == 0x7A10 and mod == 0x7FFE0FF and imm >> 31:
        return binary("sub.s32", word(src), param(imm & 0x7FFFFFFF))
    if op in (0x7212, 0x7A12, 0x7812) and mod in (0x78E3CFF, 0x78E33FF, 0x78EC0FF):
        b = param(imm) if op == 0x7A12 else word(imm) if op == 0x7212 else str(imm)
        if mod == 0x78E33FF:
            require(src == 255)
            return emit("r", ("not.b32", b))
        return binary("xor.b32" if mod == 0x78E3CFF else "and.b32", word(src), b)
    if op == 0x7227 and mod >> 8 == 0x78E00:
        # IMAD.HI.U32 includes the carry from the low half of the addend.
        mul = emit("d", ("mul.wide.u32", f"{word(src)}, {word(imm)}"))
        base = mod & 255
        if base != 255:
            require(base % 2 == 0)
            lo = emit("d", ("cvt.u64.u32", word(base)))
            mul = emit("d", ("add.u64", f"{mul}, {lo}"))
        hi = emit("d", ("shr.u64", f"{mul}, 32"))
        result = emit("r", ("cvt.u32.u64", hi))
        return result if base == 255 else binary("add.u32", result, word(base + 1))
    if (
        op in (0x7306, 0x7B06)
        and not src
        and mod in (0x209400, 0x209000, 0x201400, 0x201000)
    ):
        x = word(imm) if op == 0x7306 else param(imm)
        v = emit("f", ("cvt.rn.f32.s32" if mod & 0x400 else "cvt.rn.f32.u32", x))
        return emit("r", ("mov.b32", v))
    if op == 0x7308 and not src and mod == 0x1000:
        f = emit("f", ("mov.b32", word(imm)))
        return emit("r", ("mov.b32", emit("f", ("rcp.approx.ftz.f32", f))))
    if op == 0x7305 and not src and mod in (0x21F000, 0x20F100):
        f = emit("f", ("mov.b32", word(imm)))
        return emit(
            "r", ("cvt.rzi.u32.f32" if mod == 0x21F000 else "cvt.rzi.s32.f32", f)
        )
    if op in (0x7207, 0x7807) and mod & ~0x7800000 == 0:
        pred = mod >> 23 & 7
        require(pred in predicates, "Missing SASS selection predicate")
        a, b = word(src), word(imm) if op == 0x7207 else str(imm)
        if mod & 0x4000000:
            a, b = b, a
        return emit("r", ("selp.u32", f"{a}, {b}, {predicates[pred]}"))
    return None
