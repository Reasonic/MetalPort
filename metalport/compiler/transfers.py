"""Checked direct copies and byte fills between distinct global allocations."""

import re

from .ir import _type, require


def element(gen, slot):
    types = set()
    for op in gen.ops:
        if op.opcode in ("store", "load"):
            args = list(op.operands)
            if gen.ptr.get(args[-1]) == slot:
                types.add(_type(op if op.opcode == "load" else args[0]))
        if op.opcode == "getelementptr" and gen.ptr.get(op) == slot:
            vector = re.search(r"%struct\.(float|uint|int)[234],", str(op))
            if vector:
                types.add("float" if vector[1] == "float" else "i32")
    require(len(types) <= 1, "Inconsistent copy element widths")
    return next(iter(types), "i8")


def transfer(gen, inst, dst, src, length, volatile, fn):
    d = gen.ptr.get(dst)
    fill = fn.name == "llvm.memset.p0.i64"
    s = None if fill else gen.ptr.get(src)
    if (
        d is None
        or not 0 <= d < len(gen.args)
        or not fill
        and (s is None or not 0 <= s < len(gen.args))
    ):
        return False
    require(
        not gen.warps
        and not gen.segments
        and s != d
        and _type(length) == "i64"
        and volatile.is_constant
        and not volatile.get_constant_value()
    )
    kind = element(gen, d)
    require(kind in ("i8", "i32", "float", "i64"))
    width = {"i8": 1, "i32": 4, "float": 4, "i64": 8}[kind]
    word = {1: "uchar", 4: "uint", 8: "ulong"}[width]
    for ptr, slot, role in ((dst, d, "write"), (src, s, "read")):
        if slot is None:
            continue
        require(
            ptr not in gen.load_choices
            and ptr not in gen.offset_choices
            and ptr not in gen.pixel_offsets
            and slot not in gen.mixed
            and gen.access.setdefault(slot, (role, kind)) == (role, kind),
            "Ambiguous global memory transfer",
        )
    if not fill:
        require(element(gen, s) == kind, "Different copy layouts")
    out = gen.code.append
    out("{")
    out(f"ulong count=ulong({gen.value(length)});")
    out(f"if(count>65536ul || count%{width}ul)" + "{fail(1u);return;}")
    out(f"count/={width}ul;")
    for name, ptr, j in [("to", dst, d), ("from_index", src, s)]:
        if j is None:
            continue
        off = gen.value(ptr)
        out(f"ulong {name}=ulong({off})/{width}ul;")
        out(
            f"if(ulong({off})%{width}ul || {name}>ulong(n{j}) || count>ulong(n{j})-{name})"
            + "{fail(1u);return;}"
        )
        if kind == "i32":
            out(f"#ifdef MP_TEMP_{j}\nfail(256u);return;\n#endif")
    if fill:
        require(_type(src) == "i8")
        value = f"{word}(ulong(uchar({gen.value(src)}))*0x0101010101010101ul)"
    else:
        value = f"b{s}[from_index+u]"
    out(
        "uint owner=1u+lane.x+size.x*(lane.y+size.y*(lane.z+size.z*(group_id.x+groups.x*(group_id.y+groups.y*group_id.z))));"
    )
    out("for(ulong u=0;u<count;u++){")
    out(
        f"uint old=atomic_fetch_max_explicit(&seen{d}[to+u],owner,memory_order_relaxed);"
    )
    out("if(old && old!=owner){fail(2u);return;}")
    out(f"b{d}[to+u]={value};")
    out("}}")
    return True


def vector_gep(gen, inst, args, text):
    """Flatten GEPs indexing arrays of four-lane, 32-bit vector records."""
    from math import prod

    from .ir import _SIGN

    spec = re.search(
        r"getelementptr (?:(?:inbounds|nuw|nusw) )*((?:\[\d+ x ){0,2})%struct\.(float|int|uint)4\]*,",
        text,
    )
    require(spec)
    dims = list(map(int, re.findall(r"\d+", spec[1])))
    n, kind = gen.shared[gen.ptr[inst]]
    require(
        kind == ("float" if spec[2] == "float" else "i32")
        and gen.layouts.get("struct." + spec[2] + "4") == (kind,) * 4
    )
    require(
        n
        and 0 < prod(dims) * 4 <= n
        and n % (prod(dims) * 4) == 0
        and 2 <= len(args) <= 3 + len(dims)
    )
    terms = [f"ulong({gen.value(args[0])})"]
    for index, a in enumerate(args[1:]):
        require(_type(a) in _SIGN)
        if index > len(dims):
            require(a.is_constant and a.get_constant_value() < 4)
            stride = 1
        else:
            stride = prod(dims[index:]) * 4
        terms.append(f"ulong({_SIGN[_type(a)]}({gen.value(a)}))*{stride}ul")
    gen.code.append(f"{gen.env[inst]}=long(" + "+".join(terms) + ");")


def vector_fill(gen, dst, src, length, volatile, fn):
    from .ir import _TYPES
    from .shared import access

    slot = gen.ptr[dst]
    n, kind = gen.shared[slot]
    require(
        not gen.warps
        and not gen.segments
        and n
        and kind in ("i32", "float")
        and volatile.is_constant
        and not volatile.get_constant_value()
        and length.is_constant
    )
    count = length.get_constant_value()
    zero = fn.name == "llvm.memset.p0.i64"
    require(count == 16 or zero and 0 < count <= 128 and count % 4 == 0)
    count //= 4
    out = gen.code.append
    out("{")
    start = gen.value(dst)
    out(f"ulong begin=ulong({start});")
    out(f"if(begin>={n}ul || begin+{count}ul>{n}ul)" + "{fail(1u);return;}")
    if fn.name == "llvm.memset.p0.i64":
        require(src.is_constant and src.get_constant_value() == 0)
        value = "0.f" if kind == "float" else "0u"
    else:
        j = gen.ptr.get(src)
        require(
            j is not None
            and 0 <= j < len(gen.args)
            and src not in gen.load_choices
            and src not in gen.offset_choices
            and src not in gen.pixel_offsets
            and gen.access.setdefault(j, ("read", kind)) == ("read", kind)
        )
        out(f"ulong offset=ulong({gen.value(src)});")
        out(f"if(offset%16ul || offset/4ul+4ul>ulong(n{j}))" + "{fail(1u);return;}")
        value = f"as_type<{_TYPES[kind]}>(b{j}[offset/4ul+u])"
    # Unroll to keep a rejected access inside the enclosing phase switch.
    for u in range(count):
        out("{" + f"const uint u={u}u;")
        gen.code.extend(access(slot, "(begin+u)", value, _TYPES[kind], True, n))
        out("}")
    out("}")
