"""Scalarize fixed-width LLVM register vectors, including loop-carried reductions."""

import re
from .ir import _type, require, _BINARY, _TEST, _TYPES

SHAPE = {
    f"<{width} x {kind}>": (width, kind)
    for width in (4, 8, 16)
    for kind in ("float", "i32", "i64", "i1")
}
TYPES = {
    ty: f"metal::array<{_TYPES[kind]},{width}>" for ty, (width, kind) in SHAPE.items()
}


def constant(v):
    ty = _type(v)
    width, kind = SHAPE[ty]
    body = str(v).removeprefix(ty + " ")
    # Unspecified lanes of a shuffle may be filled arbitrarily. No dynamic
    # indexing or address calculation is generated from the mask text.
    if body in ("zeroinitializer", "poison", "undef"):
        return TYPES[ty] + "{}"
    if kind=="float":
        import struct
        m=re.fullmatch(r"splat \(float (0x[0-9A-Fa-f]{16}|[-+]?\d+\.\d+e[+-]\d+)\)",body)
        require(m,'Unsupported float vector constant')
        val=struct.unpack(">d",bytes.fromhex(m[1][2:]))[0] if m[1].startswith('0x') else float(m[1])
        bits=struct.unpack('I',struct.pack('f',val))[0]
        return TYPES[ty]+'{'+','.join([f'as_type<float>({bits}u)']*width)+'}'
    require(kind == "i32", "Unsupported register vector constant")
    if body.startswith("splat "):
        match = re.fullmatch(r"splat \(i32 (-?\d+)\)", body)
        require(match)
        values = [match[1]] * width
    else:
        # Triton leaves lanes overwritten by a later shuffle unspecified.
        require(
            re.fullmatch(r"<i32 (?:-?\d+|poison)(?:, i32 (?:-?\d+|poison))*>", body)
        )
        values = re.findall(r"i32 (-?\d+)", body.replace("poison", "0"))
    require(len(values) == width)
    return TYPES[ty] + "{" + ",".join(f"{int(i) & 0xFFFFFFFF}u" for i in values) + "}"


def shuffle(i, width):
    # llvmlite exposes only the two value operands. The verified permutation
    # is an LLVM instruction attribute, so parse just that constant.
    mask = re.search(
        rf", <{width} x i32> (zeroinitializer|<i32 (?:poison|\d+)(?:, i32 (?:poison|\d+))*>)(?:, !|$)",
        str(i).strip(),
    )
    require(mask, "Unsupported shuffle mask")
    if mask[1] == "zeroinitializer":
        return [0] * width
    result = [
        None if n == "poison" else int(n)
        for n in re.findall(r"i32 (poison|\d+)", mask[1])
    ]
    require(len(result) == width)
    return result


def emit(g, i, args):
    op = i.opcode
    dst = g.env[i]
    if op == "extractelement":
        width, _ = SHAPE[_type(args[0])]
        require(args[1].value_kind.name == "constant_int")
        lane = args[1].get_constant_value()
        require(0 <= lane < width)
        g.code.append(f"{dst}={g.value(args[0])}[{lane}];")
        return
    ty = _type(i)
    width, kind = SHAPE[ty]
    if op == "insertelement":
        require(args[2].value_kind.name == "constant_int")
        lane = args[2].get_constant_value()
        require(0 <= lane < width)
        g.code.append(f"{dst}={g.value(args[0])}; {dst}[{lane}]={g.value(args[1])};")
        return
    if op == "shufflevector":
        # Two-lane sources already use native Metal vectors.
        size = (
            2
            if _type(args[0]) in ("<2 x i32>", "<2 x float>")
            else SHAPE[_type(args[0])][0]
        )
        for lane, idx in enumerate(shuffle(i, width)):
            if idx is None:
                expr = "0"
            else:
                require(0 <= idx < 2 * size)
                expr = f"{g.value(args[idx // size])}[{idx % size}]"
            g.code.append(f"{dst}[{lane}]={expr};")
        return
    require(
        all(_type(a) in SHAPE and SHAPE[_type(a)][0] == width for a in args),
        "Invalid vector dimensions",
    )
    for lane in range(width):
        x, *ys = [f"{g.value(a)}[{lane}]" for a in args]
        if op in _BINARY:
            expr = f"{x} {_BINARY[op]} {ys[0]}"
        elif op in ("shl", "lshr", "ashr"):
            require(kind in ("i32","i64"))
            bits = int(kind[1:])
            g.code.append(f"if({ys[0]}>={bits}u)" + "{fail(4u);return;}")
            if op == "ashr":
                x = ("long" if bits == 64 else "int") + f"({x})"
            shift = "<<" if op == "shl" else ">>"
            expr = f"{x} {shift} {ys[0]}"
        elif op == "fcmp":
            require(kind=="i1" and SHAPE[_type(args[0])][1]=="float")
            match=re.search(r'\bfcmp (o|u)(eq|ne|gt|ge|lt|le) ',str(i))
            require(match,'Unsupported vector comparison')
            y=ys[0]
            equal=f'({x} {_TEST[match[2]]} {y})'
            nan=f'(isnan({x}) || isnan({y}))'
            expr=f'{nan} || {equal}' if match[1]=='u' else f'!{nan} && {equal}'
        elif op == "bitcast":
            require({kind, SHAPE[_type(args[0])][1]} == {"float", "i32"})
            expr = f"as_type<{_TYPES[kind]}>({x})"
        elif op == "select":
            expr = f"{x} ? {ys[0]} : {ys[1]}"
        elif op in ("zext", "sext"):
            require(kind == "i64" and SHAPE[_type(args[0])][1] == "i32")
            expr = f"ulong(long(int({x})))" if op == "sext" else f"ulong({x})"
        elif op == "icmp":
            cond = re.search(r"\bicmp (?:samesign )?(\w+) ", str(i))[1]
            operand = SHAPE[_type(args[0])][1]
            require(operand in ("i32", "i64"))
            cast = "long" if operand == "i64" else "int"
            if not cond.startswith("s"):
                cast = "u" + cast
            expr = f"{cast}({x}) {_TEST[cond[-2:]]} {cast}({ys[0]})"
        else:
            require(False, "Unsupported vector instruction " + op)
        g.code.append(f"{dst}[{lane}]={expr};")
